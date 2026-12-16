//! Tests of `r620_faults` (managed plan S3a): the probe's controls on the wire (through the fake GSP-RM) and their
//! answers, the VF register offsets, the Ada packet decode against stock's Turing / Ampere HAL tables, and the ring
//! arithmetic of stock's fetch and flush against a simulated fault buffer (VALID spin, wrap, two-step GET, OVERFLOW
//! and GETPTR_CORRUPTED recovery, coalescing, a model fuzz). Stock citations are to open-gpu-kernel-modules 620.73.04.
extern crate std;

use super::r620_faults::*;
use super::replayable_faults::{FaultBufferRegMap, PTR_MASK};
use crate::gpu::gsp_rpc::{func, RmControlHeader, RM_CONTROL_HEADER_BYTES};
use std::boxed::Box;
use std::collections::BTreeMap;
use std::vec;
use std::vec::Vec;

/// Wire-level loopback for `GSP_RM_CONTROL` (`RmControlHeader` + parameter block), recording each
/// encoded request and returning optional scripted reply parameter blocks.
pub(super) struct ControlWire {
    pub(super) requests: Vec<(u32, Vec<u8>)>,
    replies: BTreeMap<u32, Vec<u8>>,
}

impl ControlWire {
    pub(super) fn new() -> Self {
        Self {
            requests: Vec::new(),
            replies: BTreeMap::new(),
        }
    }

    pub(super) fn set_control_reply(&mut self, cmd: u32, reply: Vec<u8>) {
        self.replies.insert(cmd, reply);
    }

    pub(super) fn send_control(
        &mut self,
        client: u32,
        object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Result<u32, i32> {
        let mut out = vec![0u8; RM_CONTROL_HEADER_BYTES + params.len()];
        RmControlHeader {
            client,
            object,
            cmd,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(params, &mut out)
        .unwrap();
        let (dec, body) = RmControlHeader::decode(&out).unwrap();
        assert_eq!(
            (dec.client, dec.object, dec.cmd, dec.params_size as usize),
            (client, object, cmd, params.len())
        );
        assert_eq!(body.len(), params.len());
        self.requests.push((func::GSP_RM_CONTROL, out));
        if let Some(reply) = self.replies.get(&cmd) {
            assert_eq!(reply.len(), params.len());
            params.copy_from_slice(reply);
        }
        Ok(0)
    }
}

// ---- the module parameter and the control table ----

#[test]
fn the_parameter_accepts_0_to_3_and_reads_anything_else_as_0() {
    for (param, mode) in [(0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (u32::MAX, 0)] {
        assert_eq!(faults_mode(param), mode, "{param}");
    }
}

#[test]
fn mode_3_needs_managed_1_to_4_and_kchan_2_else_it_runs_as_2() {
    assert_eq!(service_mode(3, 1, 2), (3, None));
    // stage S4b: the lazy mode 2 is serviced too (it needs mode 3, `managed::managed_mode`)
    assert_eq!(service_mode(3, 2, 2), (3, None));
    // stage S5: VRAM residency mode 3 is serviced too
    assert_eq!(service_mode(3, 3, 2), (3, None));
    // stage S6: VRAM eviction + thrashing mode 4 is serviced too
    assert_eq!(service_mode(3, 4, 2), (3, None));
    for (managed, kchan, why) in [
        (0, 2, ServiceFallback::ManagedMode(0)),
        (5, 2, ServiceFallback::ManagedMode(5)),
        (4, 1, ServiceFallback::KchanMode(1)),
        (3, 1, ServiceFallback::KchanMode(1)),
        (2, 1, ServiceFallback::KchanMode(1)),
        (1, 1, ServiceFallback::KchanMode(1)),
        (1, 0, ServiceFallback::KchanMode(0)),
    ] {
        assert_eq!(service_mode(3, managed, kchan), (2, Some(why)));
    }
    // the lower modes are what they were, whatever the other parameters say
    for (faults, mode) in [(0, 0), (1, 1), (2, 2), (9, 0)] {
        for managed in 0..5 {
            for kchan in 0..3 {
                assert_eq!(service_mode(faults, managed, kchan), (mode, None));
            }
        }
    }
}

fn control_table_580_size(id: u32) -> Option<usize> {
    crate::rmapi::control_table::METHODS
        .iter()
        .find(|m| m.id == id)
        .map(|m| m.param_size as usize)
}

/// The RM API control table is 580.178.04's (control_table.rs header). For GMMU_GET_STATIC_INFO, REGISTER and
/// UNREGISTER_FAULT_BUFFER its sizes are 620's too: 16 / 2064 / 0 (ctrl2080internal.h:1433-1438, 1836-1841, 1851;
/// the 620 method table's `paramSize`, g_subdevice_nvoc.c:6850-6851, 7750-7751, 7765-7766). INTR_GET_KERNEL_TABLE is
/// not checked against it: its 580 size is not 620's (next test).
#[test]
fn control_table_580_entries_match_620_where_the_headers_agree() {
    assert_eq!(
        control_table_580_size(GMMU_GET_STATIC_INFO_CMD),
        Some(GMMU_GET_STATIC_INFO_PARAMS)
    );
    assert_eq!(GMMU_GET_STATIC_INFO_PARAMS, 16);
    assert_eq!(
        control_table_580_size(GMMU_REGISTER_FAULT_BUFFER_CMD),
        Some(GMMU_REGISTER_FAULT_BUFFER_PARAMS)
    );
    assert_eq!(
        control_table_580_size(GMMU_UNREGISTER_FAULT_BUFFER_CMD),
        Some(0)
    );
    // hClient, hObject, faultBufferSize, 4 bytes of alignment, 256 NvU64
    assert_eq!(
        GMMU_REGISTER_FAULT_BUFFER_PARAMS,
        16 + 8 * FAULT_BUFFER_MAX_PAGES as usize
    );
    assert_eq!(GMMU_REGISTER_FAULT_BUFFER_PARAMS, 2064);
}

/// `NV2080_CTRL_INTERNAL_INTR_GET_KERNEL_TABLE_PARAMS` laid out by C's rules from the 620 headers (620.70.06 and
/// 620.73.04 alike): `tableLen` NvU32 at 0; `table[NV2080_CTRL_INTERNAL_INTR_MAX_TABLE_SIZE = 128]` of 16-byte,
/// 4-aligned entries at 4 (ctrl2080internal.h:1482-1489); `subtreeMap[NV2080_INTR_CATEGORY_ENUM_COUNT = 8]`, each an
/// 8-aligned NvU64, `NV_DECLARE_ALIGNED(.., 8)` (ctrl2080internal.h:1496, ctrl2080mc.h:340-357); `disabledGinMessage`
/// NvU32 (ctrl2080internal.h:1497); the struct padded to its 8-byte alignment. GSP-RM takes nothing but that sizeof
/// (rs_resource.c:134-142, g_subdevice_nvoc.c:6880-6881), which stock sends (intr.c:1110-1118). 580.178.04's table
/// (the RM API control table) says 2112 = 0x840: 7 categories and no `disabledGinMessage`, the size GSP-RM 620 refuses.
#[test]
fn the_kernel_interrupt_table_has_the_620_layout() {
    const fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
    }
    let table_end = INTR_TABLE_OFFSET + INTR_MAX_TABLE_SIZE as usize * INTR_TABLE_ENTRY_BYTES;
    assert_eq!((INTR_TABLE_OFFSET, table_end), (4, 0x804));
    let subtree_map = align_up(table_end, 8);
    assert_eq!(subtree_map, INTR_SUBTREE_MAP_OFFSET);
    assert_eq!(INTR_SUBTREE_MAP_OFFSET, 0x808);
    assert_eq!(INTR_CATEGORY_ENUM_COUNT, 8);
    let gin = subtree_map + 8 * INTR_CATEGORY_ENUM_COUNT;
    assert_eq!(gin, INTR_DISABLED_GIN_MESSAGE_OFFSET);
    assert_eq!(INTR_DISABLED_GIN_MESSAGE_OFFSET, 0x848);
    assert_eq!(align_up(gin + 4, 8), INTR_GET_KERNEL_TABLE_PARAMS);
    assert_eq!(INTR_GET_KERNEL_TABLE_PARAMS, 0x850);
    // the 580 size: one category fewer, no disabledGinMessage
    assert_eq!(
        control_table_580_size(INTR_GET_KERNEL_TABLE_CMD),
        Some(subtree_map + 8 * (INTR_CATEGORY_ENUM_COUNT - 1))
    );
    assert_eq!(
        control_table_580_size(INTR_GET_KERNEL_TABLE_CMD),
        Some(0x840)
    );
    assert_ne!(
        control_table_580_size(INTR_GET_KERNEL_TABLE_CMD),
        Some(INTR_GET_KERNEL_TABLE_PARAMS)
    );
}

// ---- static info ----

fn static_info_bytes(r: u32, rm: u32, n: u32, nm: u32) -> [u8; 16] {
    let mut p = [0u8; 16];
    for (i, v) in [r, rm, n, nm].into_iter().enumerate() {
        p[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    p
}

#[test]
fn static_info_decodes_in_header_order() {
    let s = GmmuStaticInfo::decode(&static_info_bytes(0x2_0000, 1, 0x4000, 2)).unwrap();
    assert_eq!(s.replayable_size, 0x2_0000);
    assert_eq!(s.replayable_shadow_metadata_size, 1);
    assert_eq!(s.non_replayable_size, 0x4000);
    assert_eq!(s.non_replayable_shadow_metadata_size, 2);
    assert_eq!(GmmuStaticInfo::decode(&[0u8; 15]), None);
}

/// kern_gmmu.c:1244-1295: pages are the size rounded up to 4 KiB, at most 256; stock UVM wants whole packets.
#[test]
fn the_replayable_geometry_follows_cpu_rm_and_uvm() {
    let g = |size: u32| {
        GmmuStaticInfo {
            replayable_size: size,
            ..Default::default()
        }
        .replayable()
    };
    assert_eq!(g(0), Err(Unfit::Empty));
    assert_eq!(g(33), Err(Unfit::NotEntryMultiple));
    assert_eq!(
        g(0x2_0000),
        Ok(Geometry {
            size: 0x2_0000,
            pages: 32,
            max_faults: 4096
        })
    );
    // a partial last page still counts as a page
    assert_eq!(
        g(0x1020),
        Ok(Geometry {
            size: 0x1020,
            pages: 2,
            max_faults: 0x81
        })
    );
    assert_eq!(
        g(256 * 4096),
        Ok(Geometry {
            size: 256 * 4096,
            pages: 256,
            max_faults: 32768
        })
    );
    assert_eq!(g(256 * 4096 + 32), Err(Unfit::TooManyPages(257)));
    assert_eq!(g(u32::MAX - 31), Err(Unfit::TooManyPages(1 << 20)));
}

// ---- the kernel interrupt table ----

fn table(entries: &[(u16, u32, u32, u32)], len: u32) -> Vec<u8> {
    let mut p = vec![0u8; INTR_GET_KERNEL_TABLE_PARAMS];
    p[..4].copy_from_slice(&len.to_le_bytes());
    for (i, &(e, mask, stall, nonstall)) in entries.iter().enumerate() {
        let at = 4 + 16 * i;
        p[at..at + 2].copy_from_slice(&e.to_le_bytes());
        // the padding after engineIdx is not read
        p[at + 2] = 0xee;
        p[at + 4..at + 8].copy_from_slice(&mask.to_le_bytes());
        p[at + 8..at + 12].copy_from_slice(&stall.to_le_bytes());
        p[at + 12..at + 16].copy_from_slice(&nonstall.to_le_bytes());
    }
    p
}

#[test]
fn the_interrupt_table_gives_the_first_entry_of_the_engine() {
    let t = table(
        &[
            (84, 0, 0x90, 0x91),
            (59, 0x100, 0x81, u32::MAX),
            (59, 0, 0x99, 0),
        ],
        3,
    );
    assert_eq!(
        intr_table_entry(&t, MC_ENGINE_IDX_REPLAYABLE_FAULT),
        Ok(Some(IntrEntry {
            engine_idx: 59,
            pmc_intr_mask: 0x100,
            vector_stall: 0x81,
            vector_non_stall: u32::MAX,
        }))
    );
    // entries past tableLen are not read
    let t = table(&[(84, 0, 0x90, 0x91), (59, 0, 0x81, 0)], 1);
    assert_eq!(intr_table_entry(&t, 59), Ok(None));
    // intr.c:1119-1123
    let t = table(&[], 129);
    assert_eq!(intr_table_entry(&t, 59), Err(TableError::OutOfRange(129)));
    let t = table(&[], 0);
    assert_eq!(
        intr_table_entry(&t[..INTR_GET_KERNEL_TABLE_PARAMS - 1], 59),
        Err(TableError::Short)
    );
    // the 580-sized table (0x840) is short for 620
    assert_eq!(intr_table_entry(&t[..0x840], 59), Err(TableError::Short));
}

// ---- the VF registers ----

#[test]
fn vf_offsets_are_stocks_tu102_mapping() {
    assert_eq!(VF_FAULT_BUFFER_GET, 0x00b8_3028);
    assert_eq!(VF_FAULT_BUFFER_PUT, 0x00b8_302c);
    assert_eq!(VF_PAGE_FAULT_CTRL, 0x00b8_3070);
    let lb = LeafBit::of(0x81).unwrap();
    assert_eq!((lb.leaf, lb.bit, lb.mask()), (4, 1, 2));
    assert_eq!(lb.leaf_reg(), 0x00b8_1010);
    assert_eq!(lb.leaf_en_set_reg(), 0x00b8_1210);
    assert_eq!(lb.leaf_en_clear_reg(), 0x00b8_1410);
    // the existing VF-window map (`_nv040802rm`) gives the same registers for buffer 1
    let m = FaultBufferRegMap::gh100(REPLAY_FAULT_BUFFER, VF_BASE, 0x81).unwrap();
    assert_eq!(
        (
            m.get,
            m.put,
            m.intr_status,
            m.intr_en_set,
            m.intr_en_clear,
            m.replayable_mask,
            m.fault_status
        ),
        (
            VF_FAULT_BUFFER_GET,
            VF_FAULT_BUFFER_PUT,
            lb.leaf_reg(),
            lb.leaf_en_set_reg(),
            lb.leaf_en_clear_reg(),
            lb.mask(),
            VF_PAGE_FAULT_CTRL
        )
    );
    // NV_INTR_VECTOR_INVALID and vectors past the 8 leaf registers name no register
    assert_eq!(LeafBit::of(NV_INTR_VECTOR_INVALID), None);
    assert_eq!(LeafBit::of(255).map(|l| l.leaf), Some(7));
    assert_eq!(LeafBit::of(256), None);
}

// ---- the probe ----

#[derive(Clone, Debug, PartialEq, Eq)]
enum Op {
    Control(u32, usize),
    Read(u32),
}

/// A scripted driver: control answers (status, bytes to put into the parameters), register values.
struct ScriptIo {
    ops: Vec<Op>,
    answers: Vec<Result<(u32, Vec<u8>), i32>>,
    regs: Vec<(u32, Option<u32>)>,
}

impl ProbeIo for ScriptIo {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        self.ops.push(Op::Control(cmd, params.len()));
        assert!(params.iter().all(|&b| b == 0), "parameters go out zeroed");
        let (st, bytes) = self.answers.remove(0)?;
        if st == 0 {
            params[..bytes.len()].copy_from_slice(&bytes);
        }
        Ok(st)
    }

    fn read32(&mut self, offset: u32) -> Option<u32> {
        self.ops.push(Op::Read(offset));
        self.regs.iter().find(|r| r.0 == offset).and_then(|r| r.1)
    }
}

#[test]
fn the_probe_asks_static_info_then_the_table_then_reads_the_registers() {
    let mut io = ScriptIo {
        ops: Vec::new(),
        answers: vec![
            Ok((0, static_info_bytes(0x2_0000, 0, 0x2_0000, 0).to_vec())),
            Ok((0, table(&[(84, 0, 0x90, 0x91), (59, 0, 0x81, u32::MAX)], 2))),
        ],
        regs: vec![
            (VF_FAULT_BUFFER_GET, Some(0)),
            (VF_FAULT_BUFFER_PUT, Some(0)),
            (VF_PAGE_FAULT_CTRL, Some(0)),
            (0x00b8_1010, Some(0x2)),
            (0x00b8_1210, Some(0)),
        ],
    };
    let mut t = vec![0xa5u8; INTR_GET_KERNEL_TABLE_PARAMS];
    let r = probe(&mut io, &mut t);
    assert_eq!(
        io.ops,
        vec![
            Op::Control(GMMU_GET_STATIC_INFO_CMD, 16),
            Op::Control(INTR_GET_KERNEL_TABLE_CMD, 0x850),
            Op::Read(0x00b8_3028),
            Op::Read(0x00b8_302c),
            Op::Read(0x00b8_3070),
            Op::Read(0x00b8_1010),
            Op::Read(0x00b8_1210),
        ]
    );
    assert_eq!(
        r.geometry,
        Some(Ok(Geometry {
            size: 0x2_0000,
            pages: 32,
            max_faults: 4096
        }))
    );
    assert_eq!(r.leaf.map(|l| (l.leaf, l.bit)), Some((4, 1)));
    assert_eq!(r.regs.get_index(), Some(0));
    assert_eq!(r.regs.put_index(), Some(0));
    assert_eq!(r.regs.put_flags(), Some((false, false)));
    assert_eq!(r.regs.prf_filter(), Some(PRF_FILTER_SEND_ALL));
    assert_eq!(r.leaf_bits(), Some((true, false)));
}

/// A refused control is reported and the register reads still run; without a vector no leaf is read.
#[test]
fn the_probe_reports_refusals_and_still_reads_get_put() {
    let mut io = ScriptIo {
        ops: Vec::new(),
        answers: vec![Ok((0x56, Vec::new())), Err(-110)],
        regs: vec![
            (VF_FAULT_BUFFER_GET, Some(3)),
            (VF_FAULT_BUFFER_PUT, Some(0xc000_0005)),
        ],
    };
    let mut t = vec![0u8; INTR_GET_KERNEL_TABLE_PARAMS];
    let r = probe(&mut io, &mut t);
    assert_eq!(r.static_info, Answer::Status(0x56));
    assert_eq!(r.geometry, None);
    assert_eq!(r.intr, Answer::Errno(-110));
    assert_eq!(r.leaf, None);
    assert_eq!(
        io.ops[2..],
        [
            Op::Read(VF_FAULT_BUFFER_GET),
            Op::Read(VF_FAULT_BUFFER_PUT),
            Op::Read(VF_PAGE_FAULT_CTRL)
        ]
    );
    assert_eq!(r.regs.page_fault_ctrl, None);
    assert_eq!(r.regs.put_index(), Some(5));
    assert_eq!(r.regs.put_flags(), Some((true, true)));
    assert_eq!(r.leaf_bits(), None);

    // an invalid vector names no leaf; a short table buffer is not sent
    let mut io = ScriptIo {
        ops: Vec::new(),
        answers: vec![
            Ok((0, static_info_bytes(0, 0, 0, 0).to_vec())),
            Ok((0, table(&[(59, 0, u32::MAX, 0)], 1))),
        ],
        regs: Vec::new(),
    };
    let r = probe(&mut io, &mut t);
    assert_eq!(r.geometry, Some(Err(Unfit::Empty)));
    assert!(matches!(r.intr, Answer::Ok(Some(_))));
    assert_eq!(r.leaf, None);
    assert_eq!(io.ops.len(), 5);
    let mut io = ScriptIo {
        ops: Vec::new(),
        answers: vec![Ok((0, static_info_bytes(0x1000, 0, 0, 0).to_vec()))],
        regs: Vec::new(),
    };
    let mut short = vec![0u8; 0x100];
    let r = probe(&mut io, &mut short);
    assert_eq!(r.intr, Answer::Malformed);
    assert_eq!(io.ops[1], Op::Read(VF_FAULT_BUFFER_GET));
}

/// The probe's two controls on the wire, through the fake GSP-RM's R620 queues: GSP_RM_CONTROL on GSP-RM's internal
/// client and subdevice (kern_gmmu.c:179-182, intr.c:1112-1117), the commands and the 620 headers' parameter sizes
/// (16 and 0x850), parameters zeroed, header status 0, in this order and nothing else.
#[test]
fn the_probe_controls_on_the_wire() {
    const INTERNAL_CLIENT: u32 = 0xc1d0_0000;
    const INTERNAL_SUBDEVICE: u32 = 0x5d1d_0000;
    struct OverWire {
        wire: ControlWire,
    }
    impl ProbeIo for OverWire {
        fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
            self.wire
                .send_control(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, cmd, params)
        }
        fn read32(&mut self, _offset: u32) -> Option<u32> {
            Some(0)
        }
    }
    let mut io = OverWire {
        wire: ControlWire::new(),
    };
    let mut t = vec![0x5au8; INTR_GET_KERNEL_TABLE_PARAMS];
    let r = probe(&mut io, &mut t);
    let sent = &io.wire.requests;
    assert_eq!(sent.len(), 2);
    // the 620 sizes: params_size must equal the method's sizeof or GSP-RM refuses it (rs_resource.c:134-142)
    for ((function, p), (cmd, len)) in sent.iter().zip([(0x2080_0a59, 16), (0x2080_0a5c, 0x850)]) {
        assert_eq!(*function, func::GSP_RM_CONTROL);
        let w = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        assert_eq!(
            (w(0), w(4), w(8), w(0xc), w(0x10)),
            (INTERNAL_CLIENT, INTERNAL_SUBDEVICE, cmd, 0, len as u32)
        );
        assert_eq!(p.len(), RM_CONTROL_HEADER_BYTES + len);
        assert!(p[RM_CONTROL_HEADER_BYTES..].iter().all(|&b| b == 0));
    }
    // the loopback echoes zeroed parameters: a 0-byte buffer and an empty table, so no leaf is read
    assert_eq!(r.geometry, Some(Err(Unfit::Empty)));
    assert_eq!(r.intr, Answer::Ok(None));
    assert_eq!(r.leaf, None);
    assert!(!r.leaf_in_uvm_subtree());
}

/// Managed plan S7a: 620 `0x850`-byte `INTR_GET_KERNEL_TABLE` response over the RM control wire
/// carrying `MC_ENGINE_IDX_GSP` (50), `MC_ENGINE_IDX_REPLAYABLE_FAULT` (59, vector 0x40 -> leaf 2
/// bit 0 subtree 1), and `subtreeMap[8]` (`subtreeMap[5] == 1 << 1`), plus full S7a read-only IRQ
/// tree dump.
#[test]
fn fake_gsp_s7a_probe_extracts_subtree_map_gsp_entry_and_full_irq_tree() {
    const INTERNAL_CLIENT: u32 = 0xc1d0_0000;
    const INTERNAL_SUBDEVICE: u32 = 0x5d1d_0000;
    struct OverWire {
        wire: ControlWire,
        reads: Vec<u32>,
    }
    impl ProbeIo for OverWire {
        fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
            self.wire
                .send_control(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, cmd, params)
        }
        fn read32(&mut self, offset: u32) -> Option<u32> {
            self.reads.push(offset);
            Some(offset & 0xffff)
        }
    }

    assert_eq!(VF_CPU_INTR_TOP, 0x00b8_1600);
    assert_eq!(VF_CPU_INTR_TOP_EN_SET, 0x00b8_1608);
    assert_eq!(VF_CPU_INTR_TOP_EN_CLEAR, 0x00b8_1610);
    assert_eq!(PCFG_XVE_CYA_2, 0x0008_8704);
    assert_eq!(MC_ENGINE_IDX_GSP, 50);
    assert_eq!(INTR_CATEGORY_UVM_OWNED, 5);

    let mut intr_reply = table(
        &[
            (MC_ENGINE_IDX_GSP, 0, 0x32, u32::MAX),
            (MC_ENGINE_IDX_REPLAYABLE_FAULT, 0, 0x40, u32::MAX),
        ],
        2,
    );
    // subtreeMap[5] (UVM_OWNED) = 1 << 1 (subtree 1 covers leaves 2..3, vectors 64..127)
    let uvm_mask = 1u64 << 1;
    let map_off = INTR_SUBTREE_MAP_OFFSET + 8 * INTR_CATEGORY_UVM_OWNED;
    intr_reply[map_off..map_off + 8].copy_from_slice(&uvm_mask.to_le_bytes());

    let mut wire = ControlWire::new();
    wire.set_control_reply(
        GMMU_GET_STATIC_INFO_CMD,
        static_info_bytes(0x2_0000, 0, 0x4000, 0).to_vec(),
    );
    wire.set_control_reply(INTR_GET_KERNEL_TABLE_CMD, intr_reply);

    let mut io = OverWire {
        wire,
        reads: Vec::new(),
    };
    let mut t = vec![0u8; INTR_GET_KERNEL_TABLE_PARAMS];
    let r = probe_with_irq_tree(&mut io, &mut t, true);

    let lb = r.leaf.unwrap();
    assert_eq!(
        (lb.vector, lb.leaf, lb.bit, lb.subtree(), lb.top_bit()),
        (0x40, 2, 0, 1, 2)
    );
    assert_eq!(r.uvm_subtree_mask, Some(0x2));
    assert!(r.leaf_in_uvm_subtree());
    assert_eq!(
        r.gsp_entry,
        Some(IntrEntry {
            engine_idx: MC_ENGINE_IDX_GSP,
            pmc_intr_mask: 0,
            vector_stall: 0x32,
            vector_non_stall: u32::MAX,
        })
    );
    assert_eq!(r.regs.top, Some(0x1600));
    assert_eq!(r.regs.top_en_set, Some(0x1608));
    for i in 0..CPU_INTR_LEAVES as usize {
        assert_eq!(r.regs.all_leaves[i], Some(0x1000 + 4 * i as u32));
        assert_eq!(r.regs.all_leaf_en[i], Some(0x1200 + 4 * i as u32));
    }

    // Mismatched subtreeMap[5] fails leaf_in_uvm_subtree() (fail safe to polling)
    let mut bad = r;
    bad.uvm_subtree_mask = Some(0x1);
    assert!(!bad.leaf_in_uvm_subtree());
}

// ---- the packet decode ----

const CTX: DecodeCtx = DecodeCtx {
    utlb_per_gpc: 13,
    utlb_count: 12 * 13,
    cpu_va_bits: 48,
};

/// One `NVC369_BUF_ENTRY` (clc369.h) from its fields.
#[allow(clippy::too_many_arguments)]
fn packet(
    inst: u64,
    inst_ap: u32,
    addr: u64,
    engine: u32,
    fault_type: u32,
    client: u32,
    access: u32,
    hub: bool,
    gpc: u32,
) -> [u32; 8] {
    [
        (inst as u32 & !0xfff) | (inst_ap << 8),
        (inst >> 32) as u32,
        (addr as u32 & !0xfff) | 0x3,
        (addr >> 32) as u32,
        0x89ab_cdef,
        0x0123_4567,
        engine,
        fault_type
            | (1 << 7)
            | (client << 8)
            | (access << 16)
            | (u32::from(hub) << 20)
            | (gpc << 24)
            | (1 << 30)
            | (1 << 31),
    ]
}

#[test]
fn a_gr_fault_decodes_as_the_turing_hal_parses_it() {
    // VID instance block 0x5_ff30_0000, VEID 3 (engine 64 + 3), T1_5 of GPC 2, a virtual write, invalid PTE
    let w = packet(
        0x5_ff30_0000,
        0,
        0x7f12_3456_7000,
        64 + 3,
        0x2,
        0x05,
        0x1,
        false,
        2,
    );
    assert!(entry_is_valid(&w));
    let f = decode(&w, &CTX);
    assert_eq!(f.inst_aperture, Aperture::Vid);
    assert_eq!(f.inst_ptr, 0x5_ff30_0000);
    assert_eq!(f.fault_address, 0x7f12_3456_7000);
    assert_eq!(f.timestamp, 0x0123_4567_89ab_cdef);
    assert_eq!(f.fault_type, FaultType::InvalidPte);
    assert_eq!(f.access, Access::Write);
    assert_eq!(f.client_type, ClientType::Gpc);
    assert_eq!((f.client_id, f.gpc_id), (0x05, 2));
    // gpc_id * utlb_per_gpc + LTP5 (6)
    assert_eq!(f.utlb_id, 2 * 13 + 6);
    assert_eq!(f.mmu_engine_id, 67);
    assert_eq!(f.engine_type, EngineType::Graphics);
    assert_eq!(f.ve_id, 3);
    assert!(f.is_replayable && f.is_virtual && f.replayable_fault_en && !f.in_protected_mode);
    assert!(!f.is_fatal);
}

/// `uvm_hal_turing_fault_buffer_get_fault_type` (uvm_turing_fault_buffer.c:490-533), `is_fatal`
/// (uvm_gpu_replayable_faults.c:905-906): every fatal type except on a prefetch.
#[test]
fn fault_types_and_fatality_follow_the_turing_table() {
    let expect = [
        FaultType::InvalidPde,
        FaultType::PdeSize,
        FaultType::InvalidPte,
        FaultType::VaLimitViolation,
        FaultType::UnboundInstBlock,
        FaultType::PrivViolation,
        FaultType::Write,
        FaultType::Read,
        FaultType::PitchMaskViolation,
        FaultType::WorkCreation,
        FaultType::UnsupportedAperture,
        FaultType::CompressionFailure,
        FaultType::UnsupportedKind,
        FaultType::RegionViolation,
        FaultType::Poisoned,
        FaultType::Atomic,
    ];
    for (hw, t) in expect.into_iter().enumerate() {
        assert_eq!(FaultType::from_hw(hw as u32), t, "{hw:#x}");
        let serviceable = matches!(hw, 0x0 | 0x2 | 0x6 | 0x7 | 0xf);
        assert_eq!(t.is_fatal_type(), !serviceable, "{hw:#x}");
        let w = packet(0x1000, 0, 0x1000, 64, hw as u32, 0, 0x0, false, 0);
        assert_eq!(decode(&w, &CTX).is_fatal, !serviceable, "{hw:#x}");
        // a prefetch is never fatal (uvm_gpu_replayable_faults.c:899-906)
        let w = packet(0x1000, 0, 0x1000, 64, hw as u32, 0, 0x3, false, 0);
        let f = decode(&w, &CTX);
        assert!(!f.is_fatal);
        let expected_kind = matches!(hw, 0x9 | 0xa | 0xd | 0xe);
        assert_eq!(
            is_unexpected_fatal_prefetch(&f),
            !serviceable && !expected_kind,
            "{hw:#x}"
        );
    }
    for hw in 0x10..0x20 {
        assert_eq!(FaultType::from_hw(hw), FaultType::Count);
        assert!(FaultType::Count.is_fatal_type());
    }
}

/// `get_fault_access_type` and `is_fault_address_virtual` (uvm_turing_fault_buffer.c:267-314).
#[test]
fn access_types_follow_the_turing_table() {
    let expect = [
        (0x0, Access::Read, true),
        (0x1, Access::Write, true),
        (0x2, Access::AtomicStrong, true),
        (0x3, Access::Prefetch, true),
        (0x4, Access::AtomicWeak, true),
        (0x8, Access::Read, false),
        (0x9, Access::Write, false),
        (0xa, Access::AtomicStrong, false),
        (0xb, Access::Prefetch, false),
    ];
    for hw in 0..16u32 {
        let (access, virt) = expect
            .iter()
            .find(|e| e.0 == hw)
            .map_or((Access::Count, true), |e| (e.1, e.2));
        assert_eq!(Access::from_hw(hw), access, "{hw:#x}");
        let f = decode(&packet(0x1000, 0, 0x1000, 64, 0x2, 0, hw, false, 0), &CTX);
        assert_eq!((f.access, f.is_virtual), (access, virt), "{hw:#x}");
    }
    // ordered by intrusiveness (cmp_access_type, uvm_gpu_replayable_faults.c:712-724)
    assert!(Access::AtomicStrong > Access::AtomicWeak);
    assert!(Access::AtomicWeak > Access::Write);
    assert!(Access::Write > Access::Read);
    assert!(Access::Read > Access::Prefetch);
}

/// `uvm_hal_ampere_fault_buffer_get_mmu_engine_type` (uvm_ampere_fault_buffer.c:30-75) and the Turing `get_ve_id`
/// (uvm_turing_fault_buffer.c:136-151).
#[test]
fn engine_types_and_veids_follow_ga100() {
    for c in 0..0x80u16 {
        let ce = matches!(c, 0x01 | 0x02 | 0x18 | 0x20..=0x29 | 0x40..=0x45);
        let host = matches!(c, 0x06 | 0x63);
        let hub = engine_type(ClientType::Hub, c);
        assert_eq!(
            hub,
            if ce {
                EngineType::Ce
            } else if host {
                EngineType::Host
            } else {
                EngineType::Graphics
            },
            "{c:#x}"
        );
        assert_eq!(engine_type(ClientType::Gpc, c), EngineType::Graphics);
    }
    // a CE fault on engine CE3 (18) has no subcontext; a GR one counts from engine 64
    let f = decode(
        &packet(0x1000, 0, 0x1000, 18, 0x2, 0x20, 0x1, true, 0),
        &CTX,
    );
    assert_eq!((f.engine_type, f.ve_id, f.utlb_id), (EngineType::Ce, 0, 0));
    assert_eq!(ve_id(64, EngineType::Graphics), 0);
    assert_eq!(ve_id(127, EngineType::Graphics), 63);
    assert_eq!(ve_id(128, EngineType::Graphics), 0);
    assert_eq!(ve_id(10, EngineType::Graphics), 0);
    assert_eq!(ve_id(70, EngineType::Ce), 0);
}

/// `uvm_hal_ampere_mmu_client_id_to_utlb_id` (uvm_ampere_mmu.c:79-140).
#[test]
fn gpc_clients_map_to_ampere_utlbs() {
    let expect: &[(&[u16], u16)] = &[
        (&[0x10, 0x11, 0x12], 0),
        (&[0x00], 1),
        (&[0x01, 0x08, 0x29], 2),
        (&[0x02], 3),
        (&[0x03, 0x09, 0x2a], 4),
        (&[0x04], 5),
        (&[0x05, 0x0a, 0x2b], 6),
        (&[0x06], 7),
        (&[0x07, 0x0b, 0x2c], 8),
        (&[0x21], 9),
        (&[0x22, 0x0c, 0x2d], 10),
        (&[0x23], 11),
        (&[0x24, 0x0d, 0x2e], 12),
        (&[0x25], 13),
        (&[0x26, 0x0e, 0x2f], 14),
        (&[0x27], 15),
        (&[0x28, 0x0f, 0x30], 16),
    ];
    for c in 0..0x80u16 {
        let want = expect.iter().find(|e| e.0.contains(&c)).map_or(0, |e| e.1);
        assert_eq!(gpc_utlb_id(c), want, "{c:#x}");
    }
    // a uTLB past utlb_per_gpc or utlb_count counts as uTLB 0
    let small = DecodeCtx {
        utlb_per_gpc: 13,
        utlb_count: 13,
        cpu_va_bits: 48,
    };
    let f = decode(
        &packet(0x1000, 0, 0x1000, 64, 0x2, 0x28, 0x1, false, 0),
        &small,
    );
    assert_eq!(f.utlb_id, 0);
    let f = decode(
        &packet(0x1000, 0, 0x1000, 64, 0x2, 0x05, 0x1, false, 1),
        &small,
    );
    assert_eq!(f.utlb_id, 0);
}

#[test]
fn instance_apertures() {
    for (ap, want) in [
        (0, Aperture::Vid),
        (1, Aperture::Invalid),
        (2, Aperture::Sys),
        (3, Aperture::Sys),
    ] {
        let f = decode(&packet(0x1000, ap, 0x1000, 64, 0x2, 0, 0x1, false, 0), &CTX);
        assert_eq!(f.inst_aperture, want);
    }
}

/// `uvm_parent_gpu_canonical_address` (uvm_gpu.c:459-489) for a 49-bit GPU: sign extension from bit 47 with a 48-bit
/// or 57-bit CPU, unless that changes the GPU-visible bits.
#[test]
fn canonical_addresses() {
    for cpu in [48u8, 57] {
        assert_eq!(
            canonical_address(0x0000_7fff_ffff_f000, cpu),
            0x0000_7fff_ffff_f000
        );
        assert_eq!(
            canonical_address(0x0001_8000_0000_0000, cpu),
            0xffff_8000_0000_0000
        );
        // bit 47 alone: extending it would change bit 48 the GPU sees, so it stays
        assert_eq!(
            canonical_address(0x0000_8000_0000_0000, cpu),
            0x0000_8000_0000_0000
        );
    }
    let f = decode(
        &packet(0x1000, 0, 0x0001_8000_0000_5000, 64, 0x2, 0, 0x1, false, 0),
        &CTX,
    );
    assert_eq!(f.fault_address, 0xffff_8000_0000_5000);
}

// ---- the ring ----

/// A replayable fault buffer as the GPU and the VF registers behave toward the driver: the GPU writes a packet at PUT
/// (VALID set at once, or after some spins to model a write still in flight) unless the ring is full, which latches
/// OVERFLOW and drops the packet; GET writes with the CLEAR bits clear the flags; a GET index past the buffer latches
/// GETPTR_CORRUPTED (a test model, not a claim about the hardware).
struct Sim {
    size: u32,
    mem: Vec<[u32; 8]>,
    get: u32,
    put: u32,
    overflow: bool,
    corrupted: bool,
    get_writes: Vec<u32>,
    late: Vec<(u32, u32)>,
    relaxes: u32,
    budget: u32,
    dropped: u32,
    reads: Vec<u32>,
}

impl Sim {
    fn new(size: u32) -> Self {
        Self {
            size,
            mem: vec![[0; 8]; size as usize],
            get: 0,
            put: 0,
            overflow: false,
            corrupted: false,
            get_writes: Vec::new(),
            late: Vec::new(),
            relaxes: 0,
            budget: 1000,
            dropped: 0,
            reads: Vec::new(),
        }
    }

    /// The GPU reports a fault; `late` spins before its VALID is visible. False: dropped (overflow).
    fn fault(&mut self, mut w: [u32; 8], late: u32) -> bool {
        if (self.put + 1) % self.size == self.get {
            self.overflow = true;
            self.dropped += 1;
            return false;
        }
        if late > 0 {
            w[7] &= !(1 << 31);
            self.late.push((self.put, late));
        }
        self.mem[self.put as usize] = w;
        self.put = (self.put + 1) % self.size;
        true
    }
}

impl FaultHw for Sim {
    fn read_put(&mut self) -> u32 {
        self.put | (u32::from(self.corrupted) << 30) | (u32::from(self.overflow) << 31)
    }
    fn read_get(&mut self) -> u32 {
        self.get
    }
    fn write_get(&mut self, raw: u32) {
        self.get_writes.push(raw);
        let idx = raw & PTR_MASK;
        if idx >= self.size {
            self.corrupted = true;
        } else {
            self.get = idx;
        }
        if raw & (1 << 31) != 0 {
            self.overflow = false;
        }
        if raw & (1 << 30) != 0 {
            self.corrupted = false;
        }
    }
    fn entry_is_valid(&mut self, index: u32) -> bool {
        self.mem[index as usize][7] >> 31 != 0
    }
    fn read_entry(&mut self, index: u32) -> [u32; 8] {
        assert!(self.mem[index as usize][7] >> 31 != 0, "read before VALID");
        self.reads.push(index);
        self.mem[index as usize]
    }
    fn clear_valid(&mut self, index: u32) {
        self.mem[index as usize][7] &= !(1 << 31);
    }
    fn relax(&mut self) -> bool {
        self.relaxes += 1;
        for l in self.late.iter_mut() {
            if l.1 > 0 {
                l.1 -= 1;
                if l.1 == 0 {
                    self.mem[l.0 as usize][7] |= 1 << 31;
                }
            }
        }
        self.late.retain(|l| l.1 > 0);
        self.relaxes <= self.budget
    }
}

/// A distinct page per fault `i` on one instance (so nothing coalesces).
fn fault_at(i: u64) -> [u32; 8] {
    packet(
        0x5_ff30_0000,
        0,
        0x7f00_0000_0000 + (i << 12),
        64,
        0x2,
        0x00,
        0x0,
        false,
        0,
    )
}

fn batch() -> Box<Batch> {
    Box::default()
}

#[test]
fn a_fetch_takes_every_ready_entry_and_writes_get_once_in_two_steps() {
    let mut sim = Sim::new(16);
    let mut ring = Ring::new(16);
    ring.reinit(&mut sim);
    for i in 0..3 {
        assert!(sim.fault(fault_at(i), 0));
    }
    let mut b = batch();
    assert!(ring.pending(&mut sim));
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!((b.num_cached_faults, b.num_coalesced_faults), (3, 3));
    assert_eq!(b.faults[2].fault_address, 0x7f00_0000_2000);
    // uvm_turing_fault_buffer.c:105-134: the index, then the index with GETPTR_CORRUPTED_CLEAR | OVERFLOW_CLEAR
    assert_eq!(sim.get_writes, vec![3, 3 | 0xc000_0000]);
    assert_eq!((ring.cached_get, sim.get), (3, 3));
    assert!((0..3).all(|i| sim.mem[i][7] >> 31 == 0), "VALID cleared");
    // nothing new: no further GET write (write_get only writes a changed GET)
    assert!(!ring.pending(&mut sim));
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!(b.num_cached_faults, 0);
    assert_eq!(sim.get_writes.len(), 2);
}

#[test]
fn the_ring_wraps() {
    let mut sim = Sim::new(8);
    sim.get = 6;
    sim.put = 6;
    let mut ring = Ring::new(8);
    ring.reinit(&mut sim);
    for i in 0..4 {
        assert!(sim.fault(fault_at(i), 0));
    }
    let mut b = batch();
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert_eq!(sim.reads, vec![6, 7, 0, 1]);
    assert_eq!(b.num_cached_faults, 4);
    assert_eq!(sim.get_writes, vec![2, 2 | 0xc000_0000]);
}

/// Stock spins on each entry's VALID bit (entries can be written out of order, uvm_gpu_replayable_faults.c:874-885):
/// the first entry of a batch is waited for; a later one that is not ready ends the batch, GET pointing at it.
#[test]
fn valid_is_spun_on_and_a_late_entry_ends_a_ready_batch() {
    let mut sim = Sim::new(16);
    let mut ring = Ring::new(16);
    ring.reinit(&mut sim);
    sim.fault(fault_at(0), 3);
    let mut b = batch();
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!((sim.relaxes, b.num_cached_faults), (3, 1));

    sim.fault(fault_at(1), 0);
    sim.fault(fault_at(2), 5);
    sim.fault(fault_at(3), 0);
    let before = sim.relaxes;
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert_eq!(
        sim.relaxes, before,
        "BatchReady does not wait once it has an entry"
    );
    assert_eq!(b.num_cached_faults, 1);
    assert_eq!((ring.cached_get, sim.get), (2, 2));
    // the next fetch waits for it (it is the batch's first), then takes the rest
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert_eq!(b.num_cached_faults, 2);
    assert_eq!(sim.reads, vec![0, 1, 2, 3]);

    // ALL waits for every entry
    sim.fault(fault_at(4), 0);
    sim.fault(fault_at(5), 2);
    ring.fetch(&mut sim, FetchMode::All, 256, &CTX, &mut b);
    assert_eq!(b.num_cached_faults, 2);
}

/// The bounded spin (deviation: stock spins until VALID or a global error): GET stays at the entry, which the next
/// fetch takes once it is valid.
#[test]
fn a_spin_that_gives_up_leaves_get_at_the_entry() {
    let mut sim = Sim::new(16);
    sim.budget = 4;
    let mut ring = Ring::new(16);
    ring.reinit(&mut sim);
    sim.fault(fault_at(0), 10);
    let mut b = batch();
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::GaveUp
    );
    assert_eq!(b.num_cached_faults, 0);
    assert!(sim.get_writes.is_empty(), "GET unchanged, not written");
    sim.budget = 100;
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!(b.num_cached_faults, 1);
}

#[test]
fn a_batch_holds_at_most_max_batch_entries() {
    let mut sim = Sim::new(16);
    let mut ring = Ring::new(16);
    ring.reinit(&mut sim);
    for i in 0..5 {
        sim.fault(fault_at(i), 0);
    }
    let mut b = batch();
    ring.fetch(&mut sim, FetchMode::BatchReady, 2, &CTX, &mut b);
    assert_eq!((b.num_cached_faults, ring.cached_get), (2, 2));
    // the cached PUT is not re-read while GET has not caught up with it
    ring.fetch(&mut sim, FetchMode::BatchReady, 2, &CTX, &mut b);
    assert_eq!((b.num_cached_faults, ring.cached_get), (2, 4));
    ring.fetch(&mut sim, FetchMode::BatchReady, 2, &CTX, &mut b);
    assert_eq!((b.num_cached_faults, ring.cached_get), (1, 5));
}

/// OVERFLOW: a full ring drops the packet and latches the flag; the driver's next GET write (its second step) clears
/// it, after which the GPU writes again.
#[test]
fn overflow_is_cleared_by_the_next_get_write() {
    let mut sim = Sim::new(4);
    let mut ring = Ring::new(4);
    ring.reinit(&mut sim);
    for i in 0..3 {
        assert!(sim.fault(fault_at(i), 0));
    }
    assert!(!sim.fault(fault_at(3), 0));
    assert!(sim.overflow);
    let mut b = batch();
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert_eq!(ring.overflow_seen, 1);
    assert_eq!(b.num_cached_faults, 3);
    assert!(!sim.overflow, "cleared by GET | OVERFLOW_CLEAR");
    assert!(sim.fault(fault_at(4), 0));
}

/// GETPTR_CORRUPTED is noticed on a PUT read (stock asserts it is clear) and cleared by the next GET write; a PUT past
/// the buffer is not trusted.
#[test]
fn getptr_corrupted_is_counted_and_cleared() {
    let mut sim = Sim::new(8);
    let mut ring = Ring::new(8);
    ring.reinit(&mut sim);
    sim.corrupted = true;
    sim.fault(fault_at(0), 0);
    let mut b = batch();
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert_eq!(ring.corrupted_seen, 1);
    assert!(!sim.corrupted);
    assert_eq!(b.num_cached_faults, 1);

    sim.put = 9;
    assert_eq!(ring.read_put(&mut sim), 1, "the cached PUT stays");
    assert_eq!(ring.put_out_of_range, 1);
}

/// `fetch_fault_buffer_try_merge_entry` (uvm_gpu_replayable_faults.c:766-804).
#[test]
fn duplicates_coalesce_as_stock_does() {
    let inst = 0x5_ff30_0000;
    let page = 0x7f00_0000_0000;
    // client T1_0 (uTLB 1) and T1_2 (uTLB 3), GPC 0
    let f = |client: u32, access: u32, ty: u32, addr: u64, inst: u64| {
        packet(inst, 0, addr, 64, ty, client, access, false, 0)
    };
    let run = |faults: &[[u32; 8]]| {
        let mut sim = Sim::new(32);
        let mut ring = Ring::new(32);
        ring.reinit(&mut sim);
        for w in faults {
            sim.fault(*w, 0);
        }
        let mut b = batch();
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
        b
    };
    // same uTLB, READ then WRITE: the WRITE becomes the representative
    let b = run(&[f(0x00, 0x0, 0x2, page, inst), f(0x00, 0x1, 0x2, page, inst)]);
    assert_eq!((b.num_cached_faults, b.num_coalesced_faults), (2, 1));
    assert!(b.faults[0].filtered && !b.faults[1].filtered);
    assert_eq!(b.faults[1].num_instances, 2);
    assert_eq!(
        b.faults[1].access_type_mask,
        Access::Read.mask_bit() | Access::Write.mask_bit()
    );
    assert_eq!(b.utlbs[1].last_fault, 1);
    assert_eq!(b.utlbs[1].num_pending_faults, 1);
    // another uTLB, same instance and page, no more intrusive: merged into the batch's last fault
    let b = run(&[f(0x00, 0x1, 0x2, page, inst), f(0x02, 0x0, 0x2, page, inst)]);
    assert_eq!(b.num_coalesced_faults, 1);
    assert!(b.faults[1].filtered);
    assert_eq!(b.faults[0].num_instances, 2);
    // another uTLB, more intrusive: a fault of its own
    let b = run(&[f(0x00, 0x0, 0x2, page, inst), f(0x02, 0x1, 0x2, page, inst)]);
    assert_eq!(b.num_coalesced_faults, 2);
    assert_eq!(b.max_utlb_id, 3);
    // fatal faults never merge
    let b = run(&[f(0x00, 0x1, 0x5, page, inst), f(0x00, 0x1, 0x5, page, inst)]);
    assert_eq!(b.num_coalesced_faults, 2);
    // another instance: not merged, and the batch has more than one instance
    let b = run(&[
        f(0x00, 0x1, 0x2, page, inst),
        f(0x00, 0x1, 0x2, page, inst + 0x1000),
    ]);
    assert_eq!(b.num_coalesced_faults, 2);
    assert!(!b.is_single_instance_ptr);
    let b = run(&[
        f(0x00, 0x1, 0x2, page, inst),
        f(0x00, 0x1, 0x2, page + 0x1000, inst),
    ]);
    assert!(b.is_single_instance_ptr);
    // another VEID on the same instance is another instance key (cmp_fault_instance_ptr :679-688)
    let mut other_ve = f(0x00, 0x1, 0x2, page, inst);
    other_ve[6] = 65;
    let b = run(&[f(0x00, 0x1, 0x2, page, inst), other_ve]);
    assert_eq!(b.num_coalesced_faults, 2);
}

/// `fault_buffer_flush_locked` (uvm_gpu_replayable_faults.c:600-658): every entry to PUT is waited for and skipped,
/// GET written once.
#[test]
fn a_flush_skips_every_entry_up_to_put() {
    let mut sim = Sim::new(8);
    let mut ring = Ring::new(8);
    ring.reinit(&mut sim);
    sim.fault(fault_at(0), 0);
    sim.fault(fault_at(1), 2);
    assert_eq!(ring.flush(&mut sim, false), FetchEnd::Done);
    assert!(sim.get_writes.is_empty(), "the cached PUT was still 0");
    assert_eq!(ring.flush(&mut sim, true), FetchEnd::Done);
    assert_eq!(sim.get_writes, vec![2, 2 | 0xc000_0000]);
    assert!(sim.reads.is_empty(), "flushed entries are not parsed");
    assert!(sim.mem.iter().all(|w| w[7] >> 31 == 0));
    // a flush that gives up writes GET at the entry it waited for
    sim.budget = sim.relaxes + 1;
    sim.fault(fault_at(2), 0);
    sim.fault(fault_at(3), 50);
    assert_eq!(ring.flush(&mut sim, true), FetchEnd::GaveUp);
    assert_eq!(ring.cached_get, 3);
}

/// A model fuzz: random faults (some late, some dropped by overflow), fetches and flushes. Every packet the GPU kept is
/// read at most once and in order; GET is only ever written as (index, index | clear bits); after each call the GET
/// register equals the cached GET.
#[test]
fn ring_model_fuzz() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for size in [2u32, 3, 8, 64] {
        let mut sim = Sim::new(size);
        sim.budget = u32::MAX;
        let mut ring = Ring::new(size);
        ring.reinit(&mut sim);
        let mut b = batch();
        let mut produced: Vec<u64> = Vec::new();
        let mut consumed: Vec<u64> = Vec::new();
        let mut flushed = 0u64;
        let mut n = 0u64;
        for _ in 0..4000 {
            match rnd(10) {
                0..=4 => {
                    if sim.fault(fault_at(n), rnd(3) as u32) {
                        produced.push(n);
                    }
                    n += 1;
                }
                5..=8 => {
                    let mode = if rnd(4) == 0 {
                        FetchMode::All
                    } else {
                        FetchMode::BatchReady
                    };
                    ring.fetch(&mut sim, mode, 1 + rnd(8) as u32, &CTX, &mut b);
                    for f in &b.faults[..b.num_cached_faults as usize] {
                        consumed.push((f.fault_address - 0x7f00_0000_0000) >> 12);
                    }
                }
                _ => {
                    let before = ring.cached_get;
                    ring.flush(&mut sim, rnd(2) == 0);
                    let after = ring.cached_get;
                    let skipped = (after + size - before) % size;
                    for _ in 0..skipped {
                        consumed.push(u64::MAX);
                        flushed += 1;
                    }
                }
            }
            assert_eq!(sim.get, ring.cached_get);
            assert!(!sim.corrupted);
        }
        // every consumed packet is the next produced one, in order (flushed ones skipped)
        let mut it = produced.iter();
        for c in consumed {
            let p = *it.next().expect("consumed more than produced");
            if c != u64::MAX {
                assert_eq!(c, p);
            }
        }
        for pair in sim.get_writes.chunks(2) {
            assert_eq!(pair.len(), 2);
            assert_eq!(pair[1], pair[0] | 0xc000_0000);
        }
        let _ = flushed;
        assert!(sim.dropped > 0 || size == 64);
    }
}

// ---- the instance table ----

#[test]
fn faults_find_their_va_space_as_stock_looks_them_up() {
    let ch = |inst: u64, tsg: u32, sub: Option<u32>, vas: u64| InstanceEntry {
        aperture: Aperture::Vid,
        inst_ptr: inst,
        runlist: 1,
        tsg_id: tsg,
        in_subctx: sub.is_some(),
        subctx_id: sub.unwrap_or(0),
        tsg_max_subctx: 64,
        smc_ve_id_offset: 0,
        va_space: vas,
        chid: 0,
    };
    let table = [
        ch(0x10_0000, 5, Some(0), 0xa),
        ch(0x10_1000, 5, Some(3), 0xb),
        ch(0x10_2000, 6, Some(3), 0xc),
        ch(0x10_3000, 7, None, 0xd),
    ];
    let fault = |inst: u64, ve: u32, hub: bool| {
        decode(
            &packet(
                inst,
                0,
                0x1000,
                if hub { 18 } else { 64 + ve },
                0x2,
                if hub { 0x20 } else { 0 },
                0x1,
                hub,
                0,
            ),
            &CTX,
        )
    };
    // the faulting channel's TSG decides which VA space a VEID names
    assert_eq!(
        lookup(&table, &fault(0x10_0000, 3, false)),
        Lookup::VaSpace(0xb)
    );
    assert_eq!(
        lookup(&table, &fault(0x10_1000, 0, false)),
        Lookup::VaSpace(0xa)
    );
    assert_eq!(
        lookup(&table, &fault(0x10_2000, 3, false)),
        Lookup::VaSpace(0xc)
    );
    assert_eq!(
        lookup(&table, &fault(0x10_2000, 0, false)),
        Lookup::NoSubcontextVaSpace
    );
    // not in a subcontext, or a HUB fault: the channel's own VA space
    assert_eq!(
        lookup(&table, &fault(0x10_3000, 9, false)),
        Lookup::VaSpace(0xd)
    );
    assert_eq!(
        lookup(&table, &fault(0x10_1000, 0, true)),
        Lookup::VaSpace(0xb)
    );
    // an instance no retained channel has, or the other aperture
    assert_eq!(
        lookup(&table, &fault(0x20_0000, 0, false)),
        Lookup::UnknownInstance
    );
    let mut sys = fault(0x10_0000, 0, false);
    sys.inst_aperture = Aperture::Sys;
    assert_eq!(lookup(&table, &sys), Lookup::UnknownInstance);
    // a VEID past the TSG's subcontexts or below its SMC offset
    let mut t = table;
    t[0].tsg_max_subctx = 2;
    assert_eq!(
        lookup(&t, &fault(0x10_0000, 3, false)),
        Lookup::NoSubcontextVaSpace
    );
    t[0].smc_ve_id_offset = 4;
    assert_eq!(
        lookup(&t, &fault(0x10_0000, 3, false)),
        Lookup::NoSubcontextVaSpace
    );
}

/// A batch is valid all-zero apart from `is_single_instance_ptr`, which every fetch sets first, so a zeroed heap
/// allocation can hold one.
#[test]
fn a_zeroed_batch_is_a_default_one_after_a_fetch() {
    let mut sim = Sim::new(4);
    let mut ring = Ring::new(4);
    ring.reinit(&mut sim);
    let mut b = batch();
    b.is_single_instance_ptr = false;
    ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b);
    assert!(b.is_single_instance_ptr);
    assert_eq!(Fault::default().fault_type as u8, 0);
}

#[test]
fn fatal_fault_is_never_filtered_by_subsequent_nonfatal_on_same_utlb() {
    let mut sim = Sim::new(8);
    let mut ring = Ring::new(8);
    ring.reinit(&mut sim);
    // Fatal Read (PdeSize = 0x1, access = Read = 0) followed by nonfatal Write (InvalidPte = 0x2, Write = 1)
    // on the same instance, page, and uTLB: the fatal Read must NOT be filtered or replaced.
    let fatal_read = packet(0x4_0000_0000, 0, 0x7f00_0000_1000, 64, 0x01, 0, 0, false, 0);
    let nonfatal_write = packet(0x4_0000_0000, 0, 0x7f00_0000_1000, 64, 0x02, 0, 1, false, 0);
    sim.fault(fatal_read, 0);
    sim.fault(nonfatal_write, 0);

    let mut b = batch();
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!(b.num_cached_faults, 2);
    assert_eq!(b.num_coalesced_faults, 2);
    assert!(b.faults[0].is_fatal);
    assert!(!b.faults[0].filtered);
    assert!(!b.faults[1].is_fatal);
    assert!(!b.faults[1].filtered);
}

#[test]
fn utlb_promotion_updates_batch_last_fault_for_subsequent_cross_utlb_merge() {
    let mut sim = Sim::new(8);
    let mut ring = Ring::new(8);
    ring.reinit(&mut sim);
    // Read then Write on uTLB A (gpc=0, client=0), then Prefetch on uTLB B (gpc=1, client=0) for the same
    // instance and page: promotion moves both uTLB A and batch last_fault to Write so Prefetch merges into
    // the live Write representative rather than the filtered Read.
    let read_a = packet(0x4_0000_0000, 0, 0x7f00_0000_2000, 64, 0x02, 0, 0, false, 0);
    let write_a = packet(0x4_0000_0000, 0, 0x7f00_0000_2000, 64, 0x02, 0, 1, false, 0);
    let prefetch_b = packet(0x4_0000_0000, 0, 0x7f00_0000_2000, 64, 0x02, 0, 3, false, 1);
    sim.fault(read_a, 0);
    sim.fault(write_a, 0);
    sim.fault(prefetch_b, 0);

    let mut b = batch();
    assert_eq!(
        ring.fetch(&mut sim, FetchMode::BatchReady, 256, &CTX, &mut b),
        FetchEnd::Done
    );
    assert_eq!(b.num_cached_faults, 3);
    assert_eq!(b.num_coalesced_faults, 1);
    assert!(b.faults[0].filtered);
    assert!(!b.faults[1].filtered);
    assert!(b.faults[2].filtered);
    assert_eq!(b.faults[1].access, Access::Write);
    assert_eq!(b.faults[1].num_instances, 3);
    assert_eq!(
        b.faults[1].access_type_mask,
        Access::Read.mask_bit() | Access::Write.mask_bit() | Access::Prefetch.mask_bit()
    );
}
