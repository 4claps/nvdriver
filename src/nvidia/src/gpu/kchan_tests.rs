use super::*;
extern crate std;

use crate::gpu::fake_gsp::LegacyGsp;
use crate::gpu::ga10x_gsp as fw;
use crate::gpu::gsp_gmc::rm_layout::{ChannelAlloc, CHANNEL_ALLOC_580};
use crate::gpu::gsp_rpc::{
    func, pack_message, RmAllocHeader, RmControlHeader, RpcHeader, MSG_PAGE_BYTES,
    RM_ALLOC_HEADER_BYTES, RM_CONTROL_HEADER_BYTES,
};
use crate::gpu::gsp_transport::write_ring_pages;
use crate::profile::{v615_71_09, v620_85_02, v621_73_03, DriverProfile};
use std::vec;
use std::vec::Vec;

fn rd(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn layout_of(profile: &DriverProfile) -> ChannelAlloc {
    let c = &profile.layout.rm.channel_alloc;
    ChannelAlloc {
        bytes: c.bytes as usize,
        user_end: c.user_end as usize,
        h_userd_memory: c.h_userd_memory as usize,
        userd_offset: c.userd_offset as usize,
        engine_type: c.engine_type as usize,
        cid: c.cid as usize,
        sub_device_id: c.sub_device_id as usize,
        instance_mem: c.instance_mem as usize,
        userd_mem: c.userd_mem as usize,
        ramfc_mem: c.ramfc_mem as usize,
        mthdbuf_mem: c.mthdbuf_mem as usize,
        h_phys_channel_group: c.h_phys_channel_group as usize,
        internal_flags: c.internal_flags as usize,
        error_notifier_mem: c.error_notifier_mem as usize,
        process_id: c.process_id as usize,
    }
}

/// Scrubber-like 8-RPC spec (`CeUtils`, `ce_utils.c:248-404`): uncached channel buffer,
/// VRAM USERD, `SKIP_SCRUBBER`, no `UVM_OWNED`, no `Extra` object.
const SCRUB_SPEC: Spec = Spec {
    handles: Handles {
        client: kernel_client::SCRUB,
        device: 0xcaf0_0010,
        subdevice: 0xcaf0_0011,
        vaspace: 0xbaba_0052,
        channel: 0xbaba_0055,
        copy: 0xbaba_0056,
        group: 0xcaf0_0012,
        error_notifier: 0xbaba_0053,
        userd: 0xbaba_0054,
    },
    request_flags: OS04_FLAGS_CHANNEL_SKIP_SCRUBBER,
    uvm_owned: false,
    extra: None,
    geometry: Geometry {
        channel_pages: 109,
        channel_size: 4096 * 0x64 + 4096 * 8 + 8,
        gpfifo_offset: 4096 * 0x64,
        gpfifo_entries: 4096,
        pb_va: 0x0000_0010_0000_0000,
        notifier_va: 0x0000_0010_0010_0000,
        notifier_size: 0x30,
        zero_word: Some(4096 * 0x64 + 4096 * 8),
        channel_cache: MEMORY_UNCACHED,
        userd_page: None,
    },
};

/// Stock-UVM-like 9-RPC spec (`nv_gpu_ops.c:6122-6447`): cached channel buffer, optional sysmem
/// USERD on page 258, `UVM_OWNED`, `GP100_UVM_SW` (`0xc076`) under the channel.
const UVM_SPEC: Spec = Spec {
    handles: Handles {
        client: kernel_client::UVM,
        device: 0xcaf0_0020,
        subdevice: 0xcaf0_0021,
        vaspace: 0xbaba_0062,
        channel: 0xbaba_0065,
        copy: 0xbaba_0066,
        group: 0xcaf0_0022,
        error_notifier: 0xbaba_0063,
        userd: 0xbaba_0064,
    },
    request_flags: 0,
    uvm_owned: true,
    extra: Some(Extra {
        handle: 0xbaba_0067,
        class: CLASS_UVM_SW,
    }),
    geometry: Geometry {
        channel_pages: 259,
        channel_size: 259 * 0x1000,
        gpfifo_offset: 256 * 0x1000,
        gpfifo_entries: 1024,
        pb_va: 0x0000_0020_0000_0000,
        notifier_va: 0x0000_0020_0020_0000,
        notifier_size: 0x30,
        zero_word: None,
        channel_cache: MEMORY_CACHED,
        userd_page: Some(258),
    },
};

const CE: u32 = 3;

const MEM_GMC: ChannelMemory = ChannelMemory {
    chid: 2,
    tsg: 2,
    encode_internal_tsg_id: true,
    inst: 0x5_ff30_0000,
    userd: 0x5_ff30_1000,
    mthd: 0x1_2347_0000,
    mthd_size: 0x3000,
    notifier: 0x1_2348_0000,
    process_id: 4242,
    userd_sysmem: false,
};

const MEM_580: ChannelMemory = ChannelMemory {
    encode_internal_tsg_id: false,
    ..MEM_GMC
};

fn encode_rpc_params(
    spec: &Spec,
    rpc: Rpc,
    layout: &ChannelAlloc,
    ce: u32,
    m: &ChannelMemory,
) -> Vec<u8> {
    let mut p = vec![0u8; rpc.params_len(layout)];
    match rpc {
        Rpc::Client => client_params(&mut p, spec).unwrap(),
        Rpc::Device => device_params(&mut p, spec).unwrap(),
        Rpc::Subdevice => subdevice_params(&mut p).unwrap(),
        Rpc::VaSpace => vaspace_params(&mut p).unwrap(),
        Rpc::ServerPdes => {
            // Mirror `vas_server_pdes` 0xb8-byte control payload shape.
            fw::wr64(&mut p, 0, 0x0000_0002_0000_0000).unwrap();
            fw::wr32(&mut p, 0x10, 4).unwrap();
        }
        Rpc::Channel => channel_params(&mut p, layout, ce, m, spec).unwrap(),
        Rpc::Extra => {}
        Rpc::Copy => copy_params(&mut p, ce).unwrap(),
        Rpc::Schedule => schedule_params(&mut p).unwrap(),
    }
    p
}

fn wire_rpc(
    spec: &Spec,
    rpc: Rpc,
    layout: &ChannelAlloc,
    classes: Classes,
    ce: u32,
    m: &ChannelMemory,
) -> (u32, Vec<u8>) {
    let params = encode_rpc_params(spec, rpc, layout, ce, m);
    let (client, a, b, class) = rpc.header_of(spec, classes);
    let mut out = vec![0u8; RM_ALLOC_HEADER_BYTES.max(RM_CONTROL_HEADER_BYTES) + params.len()];
    if rpc.control() {
        let n = RmControlHeader {
            client,
            object: a,
            cmd: b,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        out.truncate(n);
        (func::GSP_RM_CONTROL, out)
    } else {
        let n = RmAllocHeader {
            client,
            parent: a,
            object: b,
            class,
            status: 0,
            params_size: params.len() as u32,
        }
        .encode(&params, &mut out)
        .unwrap();
        out.truncate(n);
        (func::GSP_RM_ALLOC, out)
    }
}

/// Sends all RPCs for `spec` through `LegacyGsp`'s page-ring transport and returns the decoded
/// requests together with the resulting [`Build`] state.
fn build_over_fake_gsp(
    spec: &Spec,
    layout: &ChannelAlloc,
    classes: Classes,
    ce: u32,
    m: &ChannelMemory,
) -> (Vec<(u32, Vec<u8>)>, Build) {
    let ring_pages = 64u32;
    let mut cmdq = vec![0u8; ring_pages as usize * MSG_PAGE_BYTES];
    let mut gsp = LegacyGsp::new(ring_pages);
    let mut b = Build::default();
    for (seq, rpc) in Rpc::order(spec).enumerate() {
        let seq = seq as u32;
        let (function, payload) = wire_rpc(spec, rpc, layout, classes, ce, m);
        let hdr = RpcHeader::request(function, payload.len() as u32, seq, 0);
        let mut frame = vec![0u8; MSG_PAGE_BYTES];
        let (_bytes, pages) = pack_message(&mut frame, seq, &hdr, &payload).unwrap();
        assert_eq!(pages, 1);
        write_ring_pages(&mut cmdq, ring_pages, gsp.cmd_head, &frame).unwrap();
        gsp.cmd_head = (gsp.cmd_head + pages) % ring_pages;
        b.sending(rpc);
        gsp.process(&cmdq);
        assert!(
            gsp.violations.is_empty(),
            "violations: {:?}",
            gsp.violations
        );
        assert!(b.answered(rpc, Ok(0)));
    }
    let sent = gsp
        .requests
        .into_iter()
        .map(|r| (r.function, r.payload))
        .collect();
    (sent, b)
}

#[test]
fn specs_fit_and_have_disjoint_kernel_handles() {
    assert!(SCRUB_SPEC.geometry.fits());
    assert!(UVM_SPEC.geometry.fits());
    assert!(kernel_client::contains(SCRUB_SPEC.handles.client));
    assert!(kernel_client::contains(UVM_SPEC.handles.client));
    assert!(kernel_client::contains(kernel_client::GOLDEN));
    assert!(!kernel_client::contains(0xc1d0_0001));
    assert_ne!(SCRUB_SPEC.handles.client, UVM_SPEC.handles.client);
    assert_ne!(SCRUB_SPEC.handles.client, kernel_client::GOLDEN);
    assert_ne!(UVM_SPEC.handles.client, kernel_client::GOLDEN);
}

#[test]
fn geometry_fits_rejects_out_of_bounds_and_overlaps() {
    let base = UVM_SPEC.geometry;
    assert!(base.fits());

    assert!(!(Geometry {
        channel_pages: 0,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        channel_size: base.channel_pages * 0x1000 + 1,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        gpfifo_entries: 0,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        gpfifo_offset: base.channel_size,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        pb_va: base.pb_va + 4,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: base.notifier_va + 0x800,
        ..base
    })
    .fits());
    // Notifier overlapping channel buffer.
    assert!(!(Geometry {
        notifier_va: base.pb_va,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: base.pb_va + 0x1000,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_size: 0,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_size: MIN_NOTIFIER_SIZE - 1,
        ..base
    })
    .fits());
    assert!((Geometry {
        notifier_size: MIN_NOTIFIER_SIZE,
        ..base
    })
    .fits());
    assert!((Geometry {
        notifier_size: 0x1000,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_size: 0x1001,
        ..base
    })
    .fits());
    // Misaligned or out-of-range zero_word.
    assert!(!(Geometry {
        zero_word: Some(2),
        ..base
    })
    .fits());
    assert!(!(Geometry {
        zero_word: Some(base.channel_size),
        ..base
    })
    .fits());
    // USERD page overlapping GPFIFO (pages 256..258) or past channel_size.
    assert!(!(Geometry {
        userd_page: Some(256),
        ..base
    })
    .fits());
    assert!(!(Geometry {
        userd_page: Some(257),
        ..base
    })
    .fits());
    assert!(!(Geometry {
        userd_page: Some(259),
        ..base
    })
    .fits());
    // Overflowing VA arithmetic.
    assert!(!(Geometry {
        pb_va: !0xfffu64,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: !0xfffu64,
        ..base
    })
    .fits());

    // Decoded VA-space ceiling: MMU v2 (2^49) vs MMU v3 (2^57).
    let pb_bytes = (base.channel_pages as u64) << 12;
    let hi_v2 = Geometry {
        pb_va: VA_LIMIT_V2,
        notifier_va: 0x0000_0020_0020_0000,
        ..base
    };
    assert!(!hi_v2.fits());
    assert!(hi_v2.fits_va_space(VA_LIMIT_V3, SPLIT_VAS_START, SPLIT_VAS_SIZE));
    assert!(!(Geometry {
        pb_va: VA_LIMIT_V2 - pb_bytes + 0x1000,
        ..base
    })
    .fits());
    assert!((Geometry {
        pb_va: VA_LIMIT_V2 - pb_bytes,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: VA_LIMIT_V2,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        pb_va: VA_LIMIT_V3,
        ..base
    })
    .fits_va_space(VA_LIMIT_V3, SPLIT_VAS_START, SPLIT_VAS_SIZE));
    assert!(!(Geometry {
        notifier_va: VA_LIMIT_V3,
        ..base
    })
    .fits_va_space(VA_LIMIT_V3, SPLIT_VAS_START, SPLIT_VAS_SIZE));

    // GSP-RM split-VAS reserved interval [SPLIT_VAS_START, SPLIT_VAS_START + SPLIT_VAS_SIZE).
    let split_end = SPLIT_VAS_START + SPLIT_VAS_SIZE;
    assert!(!(Geometry {
        pb_va: SPLIT_VAS_START,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        pb_va: SPLIT_VAS_START - 0x1000,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        pb_va: split_end - 0x1000,
        ..base
    })
    .fits());
    assert!((Geometry {
        pb_va: split_end,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: SPLIT_VAS_START,
        ..base
    })
    .fits());
    assert!(!(Geometry {
        notifier_va: split_end - 0x1000,
        ..base
    })
    .fits());
    assert!((Geometry {
        notifier_va: split_end,
        ..base
    })
    .fits());
}

#[test]
fn rpc_order_with_and_without_extra() {
    let scrub_order: Vec<Rpc> = Rpc::order(&SCRUB_SPEC).collect();
    assert_eq!(scrub_order, Rpc::ORDER);

    let uvm_order: Vec<Rpc> = Rpc::order(&UVM_SPEC).collect();
    assert_eq!(uvm_order, Rpc::ALL);
    assert_eq!(uvm_order[5], Rpc::Channel);
    assert_eq!(uvm_order[6], Rpc::Extra);
    assert_eq!(uvm_order[7], Rpc::Copy);
    assert_eq!(uvm_order[8], Rpc::Schedule);
}

#[test]
fn fake_gsp_roundtrip_580_and_gmcapi_profiles() {
    let layouts = [
        ("580", CHANNEL_ALLOC_580, MEM_580),
        ("615.71.09", layout_of(&v615_71_09::PROFILE), MEM_GMC),
        ("620.85.02", layout_of(&v620_85_02::PROFILE), MEM_GMC),
        ("621.73.03", layout_of(&v621_73_03::PROFILE), MEM_GMC),
    ];
    let classes = Classes::AMPERE_ADA;

    for (name, layout, mem) in layouts {
        // 8-RPC scrubber spec
        let (sent8, b8) = build_over_fake_gsp(&SCRUB_SPEC, &layout, classes, CE, &mem);
        assert_eq!(sent8.len(), 8, "{name}: scrubber rpc count");
        assert_eq!(
            b8,
            Build {
                client: true,
                channel: true
            }
        );
        assert_eq!(sent8[5].0, func::GSP_RM_ALLOC);
        assert_eq!(rd(&sent8[5].1, 0x0c), classes.channel);
        assert_eq!(rd(&sent8[5].1, 0x14) as usize, layout.bytes);
        assert_eq!(sent8[7].0, func::GSP_RM_CONTROL);
        assert_eq!(rd(&sent8[7].1, 0x08), GPFIFO_SCHEDULE_CMD);
        assert_eq!(rd(&sent8[7].1, 0x10), 3);

        // 9-RPC UVM spec with GP100_UVM_SW
        let (sent9, b9) = build_over_fake_gsp(&UVM_SPEC, &layout, classes, CE, &mem);
        assert_eq!(sent9.len(), 9, "{name}: uvm rpc count");
        assert_eq!(
            b9,
            Build {
                client: true,
                channel: true
            }
        );
        // Rpc::Extra = GP100_UVM_SW with 0 parameter bytes
        assert_eq!(sent9[6].0, func::GSP_RM_ALLOC);
        assert_eq!(sent9[6].1.len(), RM_ALLOC_HEADER_BYTES);
        assert_eq!(rd(&sent9[6].1, 0x00), UVM_SPEC.handles.client);
        assert_eq!(rd(&sent9[6].1, 0x04), UVM_SPEC.handles.channel);
        assert_eq!(rd(&sent9[6].1, 0x08), 0xbaba_0067);
        assert_eq!(rd(&sent9[6].1, 0x0c), CLASS_UVM_SW);
        assert_eq!(rd(&sent9[6].1, 0x14), 0);
        // Rpc::Copy = AMPERE_DMA_COPY_B, version=1, engineType=COPY3 (0x0c)
        assert_eq!(sent9[7].0, func::GSP_RM_ALLOC);
        assert_eq!(rd(&sent9[7].1, 0x0c), classes.copy);
        assert_eq!(
            rd(&sent9[7].1, RM_ALLOC_HEADER_BYTES),
            COPY_PARAMS_VERSION_1
        );
        assert_eq!(rd(&sent9[7].1, RM_ALLOC_HEADER_BYTES + 4), 0x0c);
    }
}

#[test]
fn channel_params_r580_vs_gmcapi_field_offsets_and_internal_flags() {
    let l580 = CHANNEL_ALLOC_580;
    let l620 = layout_of(&v620_85_02::PROFILE);
    assert_eq!(l580.bytes, 0x170);
    assert_eq!(l620.bytes, 0x178);

    let mut p580 = vec![0u8; l580.bytes];
    let mut p620 = vec![0u8; l620.bytes];
    channel_params(&mut p580, &l580, CE, &MEM_580, &UVM_SPEC).unwrap();
    channel_params(&mut p620, &l620, CE, &MEM_GMC, &UVM_SPEC).unwrap();

    let expected_flags = OS04_FLAGS_PRIVILEGED_CHANNEL
        | OS04_FLAGS_USERD_INDEX_PAGE_FIXED
        | ((MEM_GMC.chid % 8) << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
        | ((MEM_GMC.chid / 8) << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT);

    for (label, p, l, has_tsg_bits) in [("580", &p580, &l580, false), ("620", &p620, &l620, true)] {
        assert_eq!(rd(p, 0x00), UVM_SPEC.handles.error_notifier, "{label}");
        assert_eq!(rd(p, 0x04), 0, "{label} hObjectBuffer cleared");
        assert_eq!(
            rd64(p, 0x08),
            UVM_SPEC.geometry.pb_va + u64::from(UVM_SPEC.geometry.gpfifo_offset),
            "{label} gpFifoOffset"
        );
        assert_eq!(rd(p, 0x10), UVM_SPEC.geometry.gpfifo_entries, "{label}");
        assert_eq!(rd(p, 0x14), expected_flags, "{label} flags");
        assert_eq!(rd(p, 0x18), 0, "{label} hContextShare");
        assert_eq!(rd(p, 0x1c), UVM_SPEC.handles.vaspace, "{label} hVASpace");
        assert_eq!(rd(p, l.h_userd_memory), UVM_SPEC.handles.userd, "{label}");
        assert_eq!(rd64(p, l.userd_offset), 0, "{label}");
        assert_eq!(rd(p, l.engine_type), 0x0c, "{label} COPY3");
        assert_eq!(rd(p, l.cid), 0, "{label} cid");

        // instanceMem / userdMem / ramfcMem / mthdbufMem / errorNotifierMem
        assert_eq!(rd64(p, l.instance_mem), MEM_GMC.inst, "{label}");
        assert_eq!(rd64(p, l.instance_mem + 8), INSTANCE_BYTES, "{label}");
        assert_eq!(rd(p, l.instance_mem + 16), ADDR_FBMEM, "{label}");
        assert_eq!(rd(p, l.instance_mem + 20), MEMORY_UNCACHED, "{label}");

        assert_eq!(rd64(p, l.userd_mem), MEM_GMC.userd, "{label}");
        assert_eq!(rd64(p, l.userd_mem + 8), USERD_BYTES, "{label}");
        assert_eq!(rd(p, l.userd_mem + 16), ADDR_FBMEM, "{label}");
        assert_eq!(rd(p, l.userd_mem + 20), MEMORY_UNCACHED, "{label}");

        assert_eq!(rd64(p, l.ramfc_mem), MEM_GMC.inst, "{label}");
        assert_eq!(rd64(p, l.ramfc_mem + 8), RAMFC_BYTES, "{label}");
        assert_eq!(rd(p, l.ramfc_mem + 16), ADDR_FBMEM, "{label}");
        assert_eq!(rd(p, l.ramfc_mem + 20), MEMORY_UNCACHED, "{label}");

        assert_eq!(rd64(p, l.mthdbuf_mem), MEM_GMC.mthd, "{label}");
        assert_eq!(rd64(p, l.mthdbuf_mem + 8), MEM_GMC.mthd_size, "{label}");
        assert_eq!(rd(p, l.mthdbuf_mem + 16), ADDR_SYSMEM, "{label}");
        assert_eq!(rd(p, l.mthdbuf_mem + 20), MEMORY_CACHED, "{label}");

        assert_eq!(
            rd(p, l.h_phys_channel_group),
            UVM_SPEC.handles.group,
            "{label}"
        );
        let mut want_internal = PRIVILEGE_KERNEL
            | (ERROR_NOTIFIER_CTXDMA << 2)
            | (ERROR_NOTIFIER_NONE << 4)
            | INTERNAL_FLAGS_UVM_OWNED;
        if has_tsg_bits {
            want_internal |= (MEM_GMC.tsg << INTERNAL_TSG_ID_SHIFT) | INTERNAL_TSG_ID_VALID;
        }
        assert_eq!(
            rd(p, l.internal_flags),
            want_internal,
            "{label} internalFlags"
        );

        assert_eq!(rd64(p, l.error_notifier_mem), MEM_GMC.notifier, "{label}");
        assert_eq!(
            rd64(p, l.error_notifier_mem + 8),
            u64::from(UVM_SPEC.geometry.notifier_size),
            "{label}"
        );
        assert_eq!(rd(p, l.error_notifier_mem + 16), ADDR_SYSMEM, "{label}");
        assert_eq!(rd(p, l.error_notifier_mem + 20), MEMORY_CACHED, "{label}");
        assert_eq!(rd(p, l.process_id), MEM_GMC.process_id, "{label}");
    }
}

#[test]
fn uvm_owned_sets_only_its_internal_flag_on_both_abis() {
    for (layout, mem) in [
        (CHANNEL_ALLOC_580, MEM_580),
        (layout_of(&v620_85_02::PROFILE), MEM_GMC),
    ] {
        let plain = Spec {
            uvm_owned: false,
            ..UVM_SPEC
        };
        let mut a = vec![0u8; layout.bytes];
        let mut b = vec![0u8; layout.bytes];
        channel_params(&mut a, &layout, CE, &mem, &UVM_SPEC).unwrap();
        channel_params(&mut b, &layout, CE, &mem, &plain).unwrap();
        assert_eq!(
            rd(&a, layout.internal_flags) ^ rd(&b, layout.internal_flags),
            INTERNAL_FLAGS_UVM_OWNED
        );
        let diffs: Vec<usize> = a
            .iter()
            .zip(b.iter())
            .enumerate()
            .filter_map(|(i, (x, y))| (x != y).then_some(i))
            .collect();
        assert_eq!(diffs, vec![layout.internal_flags]);
    }
}

#[test]
fn userd_sysmem_encoding_and_40bit_reachability() {
    assert!(userd_sysmem_reachable(0));
    assert!(userd_sysmem_reachable(0x1000));
    assert!(userd_sysmem_reachable((1u64 << 40) - 0x1000));
    assert!(!userd_sysmem_reachable(0x1001));
    assert!(!userd_sysmem_reachable(1u64 << 40));
    assert!(!userd_sysmem_reachable(!0xfffu64));

    let l = layout_of(&v620_85_02::PROFILE);
    let m_sys = ChannelMemory {
        userd: 0x0000_0001_2345_6000,
        userd_sysmem: true,
        ..MEM_GMC
    };
    let mut p = vec![0u8; l.bytes];
    channel_params(&mut p, &l, CE, &m_sys, &UVM_SPEC).unwrap();
    assert_eq!(rd64(&p, l.userd_mem), 0x0000_0001_2345_6000);
    assert_eq!(rd64(&p, l.userd_mem + 8), USERD_BYTES);
    assert_eq!(rd(&p, l.userd_mem + 16), ADDR_SYSMEM);
    assert_eq!(rd(&p, l.userd_mem + 20), MEMORY_CACHED);
}

#[test]
fn channel_params_rejects_bad_chid_tsg_ce_and_truncated_buffer() {
    let l = layout_of(&v620_85_02::PROFILE);
    let mut p = vec![0u8; l.bytes];

    // ChID >= 4096
    let bad_chid = ChannelMemory {
        chid: 4096,
        ..MEM_GMC
    };
    assert_eq!(
        channel_params(&mut p, &l, CE, &bad_chid, &UVM_SPEC),
        Err(Error::Truncated)
    );

    // TSG > 0xffff when encode_internal_tsg_id is true
    let bad_tsg = ChannelMemory {
        tsg: 0x1_0000,
        ..MEM_GMC
    };
    assert_eq!(
        channel_params(&mut p, &l, CE, &bad_tsg, &UVM_SPEC),
        Err(Error::BadLayout)
    );
    // Allowed when encode_internal_tsg_id is false (R580 ignores tsg field).
    let ok_580 = ChannelMemory {
        tsg: 0x1_0000,
        encode_internal_tsg_id: false,
        ..MEM_GMC
    };
    assert!(channel_params(&mut p, &CHANNEL_ALLOC_580, CE, &ok_580, &UVM_SPEC).is_ok());

    // CE >= 20
    assert_eq!(
        channel_params(&mut p, &l, 20, &MEM_GMC, &UVM_SPEC),
        Err(Error::BadLayout)
    );
    assert_eq!(copy_params(&mut [0u8; 8], 20), Err(Error::BadLayout));

    // Truncated buffer
    let mut short = vec![0u8; l.bytes - 1];
    assert_eq!(
        channel_params(&mut short, &l, CE, &MEM_GMC, &UVM_SPEC),
        Err(Error::Truncated)
    );
}

#[test]
fn copy_engine_types_match_ga10x_gsp_mapping() {
    for ce in 0..20u32 {
        let nv2080 = copy_engine_nv2080_type(ce).unwrap();
        let rm = copy_engine_rm_type(ce).unwrap();
        assert!(is_copy_engine(rm));
        assert!(!is_gr_engine(rm));
        assert_eq!(copy_engine_index_from_rm(rm), Some(ce));
        assert_eq!(fw::nv2080_to_rm_engine_type(nv2080), Some(rm as usize));
    }
    assert_eq!(copy_engine_nv2080_type(20), None);
    assert_eq!(copy_engine_rm_type(20), None);
    assert_eq!(copy_engine_index_from_rm(0x01), None);
}

#[test]
fn ce_is_grce_and_select_first_async_ce() {
    let engines = [
        DeviceInfoEngine {
            rm_engine_type: 0x01,
            runlist: 0,
            pbdma: [0, 1],
            num_pbdmas: 2,
        }, // GR0
        DeviceInfoEngine {
            rm_engine_type: 0x09,
            runlist: 0,
            pbdma: [0, 0],
            num_pbdmas: 1,
        }, // COPY0 (GRCE)
        DeviceInfoEngine {
            rm_engine_type: 0x0a,
            runlist: 0,
            pbdma: [1, 0],
            num_pbdmas: 1,
        }, // COPY1 (GRCE)
        DeviceInfoEngine {
            rm_engine_type: 0x0b,
            runlist: 1,
            pbdma: [2, 0],
            num_pbdmas: 1,
        }, // COPY2 (async)
        DeviceInfoEngine {
            rm_engine_type: 0x0c,
            runlist: 2,
            pbdma: [3, 0],
            num_pbdmas: 1,
        }, // COPY3 (async)
    ];

    assert!(!ce_is_grce(&engines, 0x01)); // GR0 is not a CE
    assert!(ce_is_grce(&engines, 0x09)); // shares RL 0 + PBDMA 0 with GR0
    assert!(ce_is_grce(&engines, 0x0a)); // shares RL 0 + PBDMA 1 with GR0
    assert!(!ce_is_grce(&engines, 0x0b)); // independent RL 1
    assert!(!ce_is_grce(&engines, 0x0c)); // independent RL 2
                                          // Absent CE falls back to true when a GR engine exists (kernel_ce_shared.c:90-124).
    assert!(ce_is_grce(&engines, 0x0d));

    // All exposed -> picks COPY2 (ce=2)
    assert_eq!(select_first_async_ce(&engines, |_| true), Some(2));
    // COPY2 stubbed -> picks COPY3 (ce=3)
    assert_eq!(select_first_async_ce(&engines, |t| t != 0x0b), Some(3));
    // All async stubbed -> None
    assert_eq!(select_first_async_ce(&engines, |t| t < 0x0b), None);
}

#[test]
fn work_submit_token_ga100_and_gb20x_and_notification_layout() {
    let time = 0x1122_3344_5566_7788u64;
    let (tok, at, rec) = work_submit_token(0x15, 0x007, time, false);
    assert_eq!(tok, (0x15 << 16) | 0x007);
    assert_eq!(at, 0x10);
    // notifyFillNvNotification: nanoseconds[0] = TimeHi, nanoseconds[1] = TimeLo
    assert_eq!(rd(&rec, 0), 0x1122_3344);
    assert_eq!(rd(&rec, 4), 0x5566_7788);
    assert_eq!(rd(&rec, 8), tok);
    assert_eq!(u16::from_le_bytes([rec[12], rec[13]]), 0);
    assert_eq!(
        u16::from_le_bytes([rec[14], rec[15]]),
        WORK_SUBMIT_TOKEN_STATUS
    );

    let (tok_gb, _, rec_gb) = work_submit_token(0x15, 0x007, time, true);
    assert_eq!(tok_gb, (1 << 30) | (0x15 << 16) | 0x007);
    assert_eq!(rd(&rec_gb, 8), tok_gb);
}

#[test]
fn build_state_machine_and_release_policies() {
    // Refused client clears client flag -> everything can go immediately.
    let mut b = Build::default();
    b.sending(Rpc::Client);
    assert!(b.client);
    assert!(!b.answered(Rpc::Client, Ok(0x1f)));
    assert!(!b.client);
    assert_eq!(
        b.release(false),
        Release {
            free_client: false,
            buffers: true,
            channel_ids: true,
        }
    );

    // Transport error on client leaves client flag set -> must hold until free confirmed.
    let mut b = Build::default();
    b.sending(Rpc::Client);
    assert!(!b.answered(Rpc::Client, Err(-5)));
    assert!(b.client);
    assert!(b.teardown_free());
    assert_eq!(
        b.release(false),
        Release {
            free_client: true,
            buffers: false,
            channel_ids: false,
        }
    );
    assert_eq!(
        b.release(true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: true,
        }
    );

    // Channel accepted -> non-idle release keeps channel_ids even after confirmed client free;
    // idle release frees channel_ids too once client free is confirmed.
    let mut b = Build {
        client: true,
        channel: false,
    };
    b.sending(Rpc::Channel);
    assert!(b.answered(Rpc::Channel, Ok(0)));
    assert_eq!(
        b.release(true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: false,
        }
    );
    assert_eq!(
        b.release_idle(false),
        Release {
            free_client: true,
            buffers: false,
            channel_ids: false,
        }
    );
    assert_eq!(
        b.release_idle(true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: true,
        }
    );

    // Refused channel clears channel flag so ids can go once client free is confirmed.
    let mut b = Build {
        client: true,
        channel: false,
    };
    b.sending(Rpc::Channel);
    assert!(!b.answered(Rpc::Channel, Ok(0x40)));
    assert!(!b.channel);
    assert_eq!(
        b.release(true),
        Release {
            free_client: true,
            buffers: true,
            channel_ids: true,
        }
    );

    // teardown_freed only clears on Ok(0).
    let b = Build {
        client: true,
        channel: true,
    };
    assert_eq!(b.teardown_freed(Err(-5)), b);
    assert_eq!(b.teardown_freed(Ok(0x57)), b);
    assert_eq!(b.teardown_freed(Ok(0)), Build::default());
}

#[test]
fn kernel_chid_bounds_and_page_runs_coalescing() {
    assert_eq!(kernel_chid(|_| false), Some(1));
    assert_eq!(kernel_chid(|c| c < 5), Some(5));
    assert_eq!(kernel_chid(|c| c < 8), None);

    let mut runs = PageRuns::new(0x10_0000);
    assert_eq!(runs.finish(), None);
    assert_eq!(runs.push(0x4000_0000), None);
    assert_eq!(runs.push(0x4000_1000), None);
    assert_eq!(runs.push(0x4000_2000), None);
    assert_eq!(
        runs.push(0x5000_0000),
        Some((0x10_0000, 0x4000_0000, 0x3000))
    );
    assert_eq!(runs.push(0x5000_1000), None);
    assert_eq!(runs.finish(), Some((0x10_3000, 0x5000_0000, 0x2000)));
    assert_eq!(runs.finish(), None);
}

#[test]
fn multi_arch_classes_and_request_flags_sanitization() {
    use crate::gpu::chip_arch::{primary_classes, ArchFamily};

    for (family, boot42_impl, want_chan, want_copy) in [
        (ArchFamily::Turing, 2, 0xc46f, 0xc5b5),
        (ArchFamily::Ampere, 0, 0xc56f, 0xc6b5),
        (ArchFamily::Ampere, 2, 0xc56f, 0xc7b5),
        (ArchFamily::Ada, 2, 0xc56f, 0xc7b5),
        (ArchFamily::Hopper, 0, 0xc86f, 0xc8b5),
        (ArchFamily::Blackwell1, 0, 0xc96f, 0xc9b5),
        (ArchFamily::Blackwell2, 2, 0xca6f, 0xcab5),
    ] {
        let p = primary_classes(family, boot42_impl);
        let classes = Classes {
            channel: u32::from(p.channel),
            copy: u32::from(p.copy),
        };
        assert_eq!(classes.channel, want_chan);
        assert_eq!(classes.copy, want_copy);
        assert_eq!(Rpc::Channel.header_of(&SCRUB_SPEC, classes).3, want_chan);
        assert_eq!(Rpc::Copy.header_of(&SCRUB_SPEC, classes).3, want_copy);
    }

    // Request with stale USERD_INDEX_FIXED / page/index bits is sanitized while preserving
    // SKIP_SCRUBBER and setting PRIVILEGED + USERD_INDEX_PAGE_FIXED for chid=19 (page 2, idx 3).
    let dirty = Spec {
        request_flags: OS04_FLAGS_CHANNEL_SKIP_SCRUBBER
            | OS04_FLAGS_USERD_INDEX_FIXED
            | (7 << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
            | (0x1ff << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT),
        ..SCRUB_SPEC
    };
    let mem = ChannelMemory {
        chid: 19,
        ..MEM_580
    };
    let mut p = vec![0u8; CHANNEL_ALLOC_580.bytes];
    channel_params(&mut p, &CHANNEL_ALLOC_580, 2, &mem, &dirty).unwrap();
    let got_flags = rd(&p, 0x14);
    assert_eq!(
        got_flags,
        OS04_FLAGS_CHANNEL_SKIP_SCRUBBER
            | OS04_FLAGS_PRIVILEGED_CHANNEL
            | OS04_FLAGS_USERD_INDEX_PAGE_FIXED
            | (3 << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
            | (2 << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT)
    );
}
