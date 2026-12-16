//! GSP-RM 615.71.09 interface for the GA10x/Ada path (branch `nv615`).
//!
//! 615 belongs to the 620 protocol generation (see `reports/nv615-port-scope.md`): queue elements are
//! MCTP/NVDM framed (the shared constants and encoders are in `gsp_rpc.rs`), the boot handshake is GMCAPI
//! `GSP_INIT` with NVKV-encoded system info in and NVKV-encoded static info out (`GspStaticConfigInfo` is no longer
//! sent as a struct on the native path), and `GSP_ARGUMENTS_CACHED` has a new layout. Every layout constant here is checked by
//! `tools/oracle_gsp_615.py` against NVIDIA's open kernel modules at tag 615.71.09, compiled with that tree's own
//! include paths and defines; the procedures cite the reference function they follow.
use crate::gpu::ga10x_gsp::{wr16, wr32, wr64, Result};

/// `RM_PAGE_SIZE` / `RM_PAGE_SHIFT` (`rm_page_size.h`).
pub const RM_PAGE_SIZE: u64 = 4096;
pub const RM_PAGE_SHIFT: u32 = 12;

/// Queue parameters of the RM task queue, `_getMsgQueueParams` (`message_queue_cpu.c:60`), on silicon without
/// Confidential Computing and without the status-queue registry override, from the active driver profile.
pub mod queue {
    fn p() -> &'static crate::profile::QueueParams {
        &crate::profile::current().layout.queue
    }
    /// `GSP_MSG_QUEUE_ELEMENT_SIZE_NO_ENCRYPTION` (MCTP/NVDM 16 bytes + `nvdmPayloadSize` + `reserved`).
    pub fn element_hdr_bytes() -> u32 {
        p().element_hdr_bytes
    }
    pub fn element_size_min() -> u32 {
        p().element_size_min
    }
    pub fn element_size_max() -> u32 {
        p().element_size_max
    }
    pub fn header_align() -> u32 {
        p().header_align
    }
    /// `queueElementAlign = RM_PAGE_SHIFT` (a shift, not a byte count).
    pub fn element_align() -> u32 {
        p().element_align
    }
    /// `defaultCommandQueueSize` / `defaultStatusQueueSize` (256 KiB each).
    pub fn command_queue_bytes() -> u64 {
        p().command_queue_bytes as u64
    }
    pub fn status_queue_bytes() -> u64 {
        p().status_queue_bytes as u64
    }
}

/// `numPtes` and `pageTableSize` of `_getMsgQueueParams`: one PTE per queue page plus the pages holding the PTEs,
/// the table rounded up to a page so the command queue that follows it is page aligned.
pub const fn queue_page_table(command_bytes: u64, status_bytes: u64) -> (u32, u64) {
    let pages = (command_bytes + status_bytes) >> RM_PAGE_SHIFT;
    let ptes = pages + (pages * 8).div_ceil(RM_PAGE_SIZE);
    let table = (ptes * 8).div_ceil(RM_PAGE_SIZE) * RM_PAGE_SIZE;
    (ptes as u32, table)
}

/// `GSP_ARGUMENTS_CACHED` (`gsp_init_args.h`; 184 bytes in 615.71.09), from the active driver profile.
pub mod rm_args {
    fn p() -> &'static crate::profile::RmArgs {
        &crate::profile::current().layout.rm_args
    }
    pub fn bytes() -> usize {
        p().bytes as usize
    }
    pub fn magic() -> usize {
        p().magic as usize
    }
    pub fn size() -> usize {
        p().size as usize
    }
    pub fn flags() -> usize {
        p().flags as usize
    }
    pub fn mq_flags() -> usize {
        p().mq_flags as usize
    }
    pub fn mq_shared_mem_pa() -> usize {
        p().mq_shared_mem_pa as usize
    }
    pub fn mq_cmd_queue_offset() -> usize {
        p().mq_cmd_queue_offset as usize
    }
    pub fn mq_stat_queue_offset() -> usize {
        p().mq_stat_queue_offset as usize
    }
    pub fn mq_element_hdr_size() -> usize {
        p().mq_element_hdr_size as usize
    }
    pub fn mq_element_size_min() -> usize {
        p().mq_element_size_min as usize
    }
    pub fn mq_element_size_max() -> usize {
        p().mq_element_size_max as usize
    }
    pub fn mq_header_align() -> usize {
        p().mq_header_align as usize
    }
    pub fn mq_element_align() -> usize {
        p().mq_element_align as usize
    }
    pub fn mq_pte_count() -> usize {
        p().mq_pte_count as usize
    }
    pub fn sr_init() -> usize {
        p().sr_init as usize
    }
    pub fn gpu_instance() -> usize {
        p().gpu_instance as usize
    }
    pub fn profiler() -> usize {
        p().profiler as usize
    }
    pub fn sysmem_heap() -> usize {
        p().sysmem_heap as usize
    }
    pub fn rm_state_monitor() -> usize {
        p().rm_state_monitor as usize
    }
    pub fn bindata() -> usize {
        p().bindata as usize
    }
    pub fn vbios_override() -> usize {
        p().vbios_override as usize
    }
    /// `GSP_ARGUMENTS_MAGIC_VALUE` = `' ' << 24 | 'P' << 16 | 'S' << 8 | 'G'` ("GSP ").
    pub fn magic_value() -> u32 {
        p().magic_value
    }
    pub fn flag_in_pm_transition() -> u64 {
        p().flag_in_pm_transition as u64
    }
    pub fn flag_stack_in_dmem() -> u64 {
        p().flag_stack_in_dmem as u64
    }
    /// `MESSAGE_QUEUE_INIT_FLAG_ENCRYPTION`
    pub fn mq_flag_encryption() -> u64 {
        p().mq_flag_encryption as u64
    }
}

/// Inputs of `kgspPopulateGspRmInitArgs` for a normal (not PM-transition) boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RmArgs {
    /// Physical address of the queues' shared memory (page table first, then command and status queue).
    pub shared_mem_pa: u64,
    pub pte_count: u32,
    /// Size of the page table, i.e. the command queue's offset in the shared memory.
    pub page_table_bytes: u64,
    pub command_queue_bytes: u64,
    /// `GSP_ARGUMENTS_FLAG_STACK_IN_DMEM`: set by stock 615 when `RmGspStackPlacement` is default/DMEM and
    /// `RmGspPagingConfig` does not enable the RM stack (both unset on a default install).
    pub stack_in_dmem: bool,
    pub gpu_instance: u32,
}

/// `kgspPopulateGspRmInitArgs_IMPL` (`kernel_gsp.c:6138`) for `pGspInitArgs == NULL`, no Confidential Computing,
/// no profiler, sysmem heap, state-monitor buffer or external bindata: `out` must be at least `rm_args::bytes()` and
/// is zeroed first, as `portMemSet` does.
pub fn write_rm_args(out: &mut [u8], a: &RmArgs) -> Result<()> {
    use crate::gpu::ga10x_gsp::{span_mut, zero};
    let l = &crate::profile::current().layout.rm_args;
    let at = |offset: u32| offset as usize;
    zero(span_mut(out, 0, at(l.bytes))?);
    wr32(out, at(l.magic), l.magic_value)?;
    wr16(out, at(l.size), l.bytes as u16)?;
    wr64(out, at(l.mq_shared_mem_pa), a.shared_mem_pa)?;
    wr32(out, at(l.mq_pte_count), a.pte_count)?;
    wr64(out, at(l.mq_cmd_queue_offset), a.page_table_bytes)?;
    wr64(
        out,
        at(l.mq_stat_queue_offset),
        a.page_table_bytes + a.command_queue_bytes,
    )?;
    wr32(out, at(l.mq_element_hdr_size), queue::element_hdr_bytes())?;
    wr32(out, at(l.mq_element_size_min), queue::element_size_min())?;
    wr32(out, at(l.mq_element_size_max), queue::element_size_max())?;
    wr32(out, at(l.mq_header_align), queue::header_align())?;
    wr32(out, at(l.mq_element_align), queue::element_align())?;
    // srInitArguments.oldLevel / flags stay 0 on a normal boot
    wr64(
        out,
        at(l.flags),
        if a.stack_in_dmem {
            u64::from(l.flag_stack_in_dmem)
        } else {
            0
        },
    )?;
    wr32(out, at(l.gpu_instance), a.gpu_instance)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::ga10x_gsp::{rd32, rd64};

    #[test]
    fn default_queue_page_table_matches_get_msg_queue_params() {
        // 2 x 256 KiB = 128 pages -> 128 PTEs + ceil(128 * 8 / 4096) = 1 page of PTEs = 129; table 1032 B -> 4 KiB
        assert_eq!(
            queue_page_table(queue::command_queue_bytes(), queue::status_queue_bytes()),
            (129, 0x1000)
        );
        // a 1 MiB + 256 KiB layout: 320 pages + 1 PTE page = 321 PTEs, 2568 B -> 4 KiB
        assert_eq!(queue_page_table(0x10_0000, 0x4_0000), (321, 0x1000));
        // 4 MiB + 4 MiB: 2048 pages + 4 PTE pages = 2052 PTEs, 16416 B -> 20 KiB
        assert_eq!(queue_page_table(0x40_0000, 0x40_0000), (2052, 0x5000));
    }

    #[test]
    fn rm_args_layout_follows_populate_gsp_rm_init_args() {
        let mut page = [0xa5u8; 0x1000];
        let (ptes, table) =
            queue_page_table(queue::command_queue_bytes(), queue::status_queue_bytes());
        let a = RmArgs {
            shared_mem_pa: 0x1_2345_6000,
            pte_count: ptes,
            page_table_bytes: table,
            command_queue_bytes: queue::command_queue_bytes(),
            stack_in_dmem: true,
            gpu_instance: 0,
        };
        write_rm_args(&mut page, &a).unwrap();
        assert_eq!(&page[0..4], b"GSP ");
        assert_eq!(rd32(&page, rm_args::size()).unwrap() & 0xffff, 184);
        assert_eq!(
            rd64(&page, rm_args::flags()).unwrap(),
            rm_args::flag_stack_in_dmem()
        );
        assert_eq!(rd64(&page, rm_args::mq_flags()).unwrap(), 0);
        assert_eq!(
            rd64(&page, rm_args::mq_shared_mem_pa()).unwrap(),
            0x1_2345_6000
        );
        assert_eq!(rd64(&page, rm_args::mq_cmd_queue_offset()).unwrap(), 0x1000);
        assert_eq!(
            rd64(&page, rm_args::mq_stat_queue_offset()).unwrap(),
            0x41000
        );
        assert_eq!(rd32(&page, rm_args::mq_element_hdr_size()).unwrap(), 0x18);
        assert_eq!(rd32(&page, rm_args::mq_element_size_min()).unwrap(), 0x1000);
        assert_eq!(
            rd32(&page, rm_args::mq_element_size_max()).unwrap(),
            0x10000
        );
        assert_eq!(rd32(&page, rm_args::mq_header_align()).unwrap(), 4);
        assert_eq!(rd32(&page, rm_args::mq_element_align()).unwrap(), 12);
        assert_eq!(rd32(&page, rm_args::mq_pte_count()).unwrap(), 129);
        // srInitArguments and the optional buffer arguments are zero; bytes past the struct are untouched
        assert!(page[rm_args::sr_init()..rm_args::gpu_instance()]
            .iter()
            .all(|&b| b == 0));
        assert!(page[rm_args::profiler()..rm_args::bytes()]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(page[rm_args::bytes()], 0xa5);
        assert!(write_rm_args(&mut page[..rm_args::bytes() - 1], &a).is_err());
    }

    /// Every profile's `vectors/sysinfo.rs`, with the profile it was recorded from.
    macro_rules! sysinfo_vectors {
        ($($m:ident),*) => {
            $(mod $m {
                include!(concat!("../profile/", stringify!($m), "/vectors/sysinfo.rs"));
            })*
            const SYSINFO_PROFILES: &[(
                &crate::profile::DriverProfile,
                &[(u64, u64, Option<u64>)],
            )] = &[$((&crate::profile::$m::PROFILE, $m::SYSINFO_CALLS)),*];
        };
    }
    crate::profile::with_profiles!(sysinfo_vectors);

    /// (opcode, key, count) of every instruction in an NVKV buffer, payload words skipped.
    fn instructions(kv: &[u8], words: u64) -> std::vec::Vec<(u64, u64, u64)> {
        let mut out = std::vec::Vec::new();
        let mut i = 0u64;
        while i < words {
            let w = rd64(kv, (i * 8) as usize).unwrap();
            let (key, op, count) = (w & 0xffff, (w >> 28) & 0xf, w >> 32);
            out.push((op, key, if op == 0 { 1 } else { count }));
            i += 1 + match op {
                0 => 0,
                1 => (count * 4).div_ceil(8),
                2 | 5 => count,
                3 => count.div_ceil(8),
                4 => (count * 4).div_ceil(8),
                _ => panic!("bad opcode"),
            };
        }
        out
    }

    fn full_system_info<'a>(
        dod: &'a [u32],
        mux: &'a [(AcpiMuxEntry, AcpiMuxEntry, AcpiMuxEntry)],
        registry: &'a [RegEntry<'a>],
    ) -> SystemInfo<'a> {
        SystemInfo {
            pci_device_id: 0x2684_10de,
            pci_sub_device_id: 0x8890_1043,
            pci_revision_id: 0xa1,
            gpu_phys_addr: 0xfb00_0000,
            gpu_phys_fb_addr: 0x78_0000_0000,
            gpu_phys_inst_addr: 0x7f_f000_0000,
            nv_domain_bus_device_func: 0x0d00,
            host_arch: 1,
            host_os_type: 1,
            bif: Some(Bif {
                link_cap: 0x0047_0d04,
                flr_supported: true,
                ..Bif::default()
            }),
            sim_access_buf_phys_addr: Some(0x1000),
            notify_op_shared_surf_phys_addr: Some(0x2000),
            max_user_va: 0x7fff_ffff_f000,
            core_logic: Some(CoreLogic {
                flags: 1,
                ..CoreLogic::default()
            }),
            host_page_size: 4096,
            acpi: Some(Acpi {
                dod_status: 0xffff,
                dod_acpi_ids: dod,
                mux,
                ..Acpi::default()
            }),
            is_primary: true,
            display: Some((false, false)),
            fsp_clock_boost: Some(false),
            driver_version: driver_version(),
            driver_changelist: driver_changelist(),
            registry,
            ..SystemInfo::default()
        }
    }

    #[test]
    fn system_info_follows_reference_call_sequence() {
        let dod = [0x8000_0100u32, 0x8000_0200];
        let mux = [(
            AcpiMuxEntry::default(),
            AcpiMuxEntry::default(),
            AcpiMuxEntry::default(),
        )];
        let reg = [
            RegEntry {
                name: b"RMSecBusResetEnable\0",
                value: RegValue::Dword(1),
            },
            RegEntry {
                name: b"RmBinary\0",
                value: RegValue::Binary(&[1, 2, 3]),
            },
            RegEntry {
                name: b"RmString\0",
                value: RegValue::String(b"on\0"),
            },
        ];
        for &(profile, want) in SYSINFO_PROFILES {
            crate::profile::set_thread_override(Some(Some(profile)));
            system_info_matches(profile, want, &dod, &mux, &reg);
        }
        crate::profile::set_thread_override(None);
    }

    /// `encode_system_info` under `profile` against the reference calls recorded from that release's tree.
    fn system_info_matches(
        profile: &crate::profile::DriverProfile,
        want: &[(u64, u64, Option<u64>)],
        dod: &[u32],
        mux: &[(AcpiMuxEntry, AcpiMuxEntry, AcpiMuxEntry)],
        reg: &[RegEntry<'_>],
    ) {
        let s = full_system_info(dod, mux, reg);
        let mut buf = [0u8; 4096];
        let n = encode_system_info(&mut buf, &s).unwrap();
        let got = instructions(&buf, n);
        assert_eq!(got.len(), want.len(), "{}", profile.version);
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(
                (g.0, g.1),
                (w.0, w.1),
                "{}: instruction {g:?} vs reference {w:?}",
                profile.version
            );
            if let Some(count) = w.2 {
                assert_eq!(g.2, count, "{}: count of key {:#x}", profile.version, w.1);
            }
        }
        // the whole payload decodes cleanly with the reference decoder's rules
        assert_eq!(crate::gpu::nvkv::decode(&buf, n, |_| true), Ok(()));
        // spot values: version string with its NUL, unstable support RPC|EVENTS, IS_PRIMARY in platform flags
        let mut version = None;
        let mut flags = [0u64; 4];
        let mut timeouts = [0u32; 3];
        crate::gpu::nvkv::decode(&buf, n, |it| {
            let si = &crate::profile::keys().si;
            use crate::gpu::nvkv::Value;
            match (it.key, it.value) {
                (k, Value::Array8(b)) if k == si.kernel_driver_version_string => {
                    version = Some(b.to_vec())
                }
                (k, Value::U64(v)) if (si.pcie_flags..=si.vf_flags).contains(&k) => {
                    flags[(k - si.pcie_flags) as usize] = v
                }
                (k, Value::U32(v)) if k == si.unstable_interface_support => assert_eq!(v, 3),
                (k, Value::U32(v))
                    if si.default_timeout_us_vgpu != crate::profile::gmc_keys::NO_KEY
                        && (si.default_timeout_us_vgpu..si.default_timeout_us_vgpu + 3)
                            .contains(&k) =>
                {
                    timeouts[(k - si.default_timeout_us_vgpu) as usize] = v
                }
                _ => {}
            }
            true
        })
        .unwrap();
        assert_eq!(version.as_deref(), Some(profile.identity.driver_version_z));
        assert_eq!(flags[1], 1 << 2, "PLATFORM_FLAGS: only IS_PRIMARY");
        assert_eq!(flags[0], 1 << 1, "PCIE_FLAGS: only FLR_SUPPORTED");
        let si = &profile.keys.si;
        // FEATURE_FLAGS: DEFAULT_CHANNEL_INTERLEAVED_SCHED where the release has it (Unix), the rest off here
        assert_eq!(
            flags[2],
            si.feature_flags_default_channel_interleaved_sched.num64(1),
            "{}: FEATURE_FLAGS",
            profile.version
        );
        // TDISP_ENABLED follows its input where the release has the bit (620.85.02 and later: bit 7); under a release
        // without it (NO_FIELD) the feature word does not change
        let tdisp = SystemInfo {
            tdisp_enabled: true,
            ..full_system_info(dod, mux, reg)
        };
        let n2 = encode_system_info(&mut buf, &tdisp).unwrap();
        let mut feature = None;
        crate::gpu::nvkv::decode(&buf, n2, |it| {
            if let (k, crate::gpu::nvkv::Value::U64(v)) = (it.key, it.value) {
                if k == si.feature_flags {
                    feature = Some(v);
                }
            }
            true
        })
        .unwrap();
        let tdisp_bit = si.feature_flags_tdisp_enabled.num64(1);
        assert_eq!(
            feature,
            Some(flags[2] | tdisp_bit),
            "{}: FEATURE_FLAGS with TDISP",
            profile.version
        );
        if si.feature_flags_tdisp_enabled == crate::profile::gmc_keys::NO_FIELD {
            assert_eq!(tdisp_bit, 0, "{}: no TDISP bit", profile.version);
        } else {
            assert_ne!(
                flags[2] & tdisp_bit,
                tdisp_bit,
                "{}: TDISP off by default",
                profile.version
            );
        }
        let d = &profile.defaults;
        assert_eq!(
            timeouts,
            [
                d.timeout_us_vgpu,
                d.timeout_us_graphics_mode,
                d.timeout_us_compute_mode
            ],
            "{}: DEFAULT_TIMEOUT_US",
            profile.version
        );
    }

    #[test]
    fn system_info_registry_and_bounds_rules() {
        let long = [b'a'; 300];
        let empty: [RegEntry<'_>; 0] = [];
        let big = [0u8; 4097];
        let mut buf = [0u8; 4096];
        let base = encode_system_info(&mut buf, &full_system_info(&[], &[], &empty)).unwrap();
        // zero-length and >4096-byte values add nothing
        let skipped = [
            RegEntry {
                name: b"Empty\0",
                value: RegValue::Binary(&[]),
            },
            RegEntry {
                name: b"Big\0",
                value: RegValue::Binary(&big),
            },
            RegEntry {
                name: b"EmptyStr\0",
                value: RegValue::String(&[]),
            },
        ];
        assert_eq!(
            encode_system_info(&mut buf, &full_system_info(&[], &[], &skipped)),
            Ok(base)
        );
        // a name of 256 bytes with its NUL is accepted, 257 is not
        let ok = [RegEntry {
            name: &long[..255],
            value: RegValue::Dword(0),
        }];
        assert!(encode_system_info(&mut buf, &full_system_info(&[], &[], &ok)).is_ok());
        let too_long = [RegEntry {
            name: &long[..256],
            value: RegValue::Dword(0),
        }];
        assert_eq!(
            encode_system_info(&mut buf, &full_system_info(&[], &[], &too_long)),
            Err(SystemInfoError::RegistryNameTooLong)
        );
        // a too small buffer reports the size it needs
        let mut small = [0u8; 64];
        assert_eq!(
            encode_system_info(&mut small, &full_system_info(&[], &[], &empty)),
            Err(SystemInfoError::BufferTooSmall { needed_words: base })
        );
    }

    #[test]
    fn boot_registry_sends_the_580_keys_and_logon_rc() {
        use crate::gpu::ga10x_gsp::REGISTRY;
        for (e, &(name, value)) in BOOT_REGISTRY.iter().zip(REGISTRY.iter()) {
            assert_eq!((e.name, e.value), (name, RegValue::Dword(value)));
        }
        // stock nv-reg.h `__NV_RM_LOGON_RC` default, as the 580 path's SET_REGISTRY sends it
        assert!(BOOT_REGISTRY
            .iter()
            .any(|e| e.name == b"RmLogonRC\0" && e.value == RegValue::Dword(1)));
        assert_eq!(BOOT_REGISTRY.len(), REGISTRY.len() + 1);
        let mut buf = [0u8; 4096];
        let n = encode_system_info(&mut buf, &full_system_info(&[], &[], &BOOT_REGISTRY)).unwrap();
        assert!(buf[..n as usize * 8]
            .windows(10)
            .any(|w| w == b"RmLogonRC\0"));
    }

    mod static_vectors {
        include!("../profile/v615_71_09/vectors/static_info.rs");
    }

    /// The value the reference harness printed for `name`, from the Rust decoder's result.
    fn field(o: &StaticInfo, name: &str) -> std::string::String {
        use std::format;
        let hex = |b: &[u8]| {
            b.iter()
                .map(|x| format!("{x:02x}"))
                .collect::<std::string::String>()
        };
        if let Some(rest) = name.strip_prefix("fbRegionInfoParams.fbRegion[") {
            let (idx, f) = rest.split_once("].").unwrap();
            let r = &o.fb_regions[idx.parse::<usize>().unwrap()];
            let v: u64 = match f {
                "base" => r.base,
                "limit" => r.limit,
                "reserved" => r.reserved,
                "performance" => u64::from(r.performance),
                "regionTag" => u64::from(r.tag),
                "supportCompressed" => u64::from(r.support_compressed),
                "supportISO" => u64::from(r.support_iso),
                "bProtected" => u64::from(r.protected),
                _ => panic!("{name}"),
            };
            return format!("{v}");
        }
        let branding = [
            "bIsQuadroGeneric",
            "bIsQuadroAd",
            "bIsNvidiaNvs",
            "bIsVgx",
            "bIsTesla",
            "bIsTitan",
            "bIsMobile",
            "bGeforceSmb",
            "bIsCmpSku",
        ];
        let power = [
            "bIsGc6Rtd3Allowed",
            "bIsGc8Rtd3Allowed",
            "bIsGcOffRtd3Allowed",
            "bIsGcoffLegacyAllowed",
        ];
        let misc = [
            "bIsMigSupported",
            "bSelfHostedMode",
            "bAtsSupported",
            "bIsGpuUefi",
            "bIsEfiInit",
            "bBusResetRequired",
            "bPageRetirementSupported",
            "bSplitVasBetweenServerClientRm",
            "bClRootportNeedsNosnoopWAR",
            "poisonFuseEnabled",
            "bSysL2CacheCoherentMode",
        ];
        if let Some(i) = branding.iter().position(|&n| n == name) {
            return format!("{}", u8::from(o.branding[i]));
        }
        if let Some(i) = power.iter().position(|&n| n == name) {
            return format!("{}", u8::from(o.power[i]));
        }
        if let Some(i) = misc.iter().position(|&n| n == name) {
            return format!("{}", u8::from(o.misc[i]));
        }
        let v: u64 = match name {
            "gpuNameString" => return hex(&o.gpu_name),
            "gpuShortNameString" => return hex(&o.gpu_short_name),
            "gidInfo.data" => return hex(&o.gid),
            "SKUInfo.chipSKU" => return hex(&o.chip_sku),
            "SKUInfo.chipSKUMod" => return hex(&o.chip_sku_mod),
            "SKUInfo.project" => return hex(&o.project),
            "SKUInfo.projectSKU" => return hex(&o.project_sku),
            "SKUInfo.projectSKUMod" => return hex(&o.project_sku_mod),
            "SKUInfo.CDP" => return hex(&o.cdp),
            "vmmuSegmentSize" => o.vmmu_segment_size,
            "ipVersion" => u64::from(o.vgx_version.unwrap_or(u32::MAX)),
            "SKUInfo.BoardID" => u64::from(o.sku_board_id),
            "SKUInfo.skuConfigVersion" => u64::from(o.sku_config_version),
            "SKUInfo.businessCycle" => u64::from(o.sku_business_cycle),
            "chipSubRev" => u64::from(o.chip_sub_rev),
            "emulationRev1" => u64::from(o.emulation_rev1),
            "hInternalClient" => u64::from(o.internal_client),
            "hInternalDevice" => u64::from(o.internal_device),
            "hInternalSubdevice" => u64::from(o.internal_subdevice),
            "fbRegionInfoParams.numFBRegions" => u64::from(o.num_fb_regions),
            "RTD3GC6TotalBoardPower" => u64::from(o.rtd3_gc6_total_board_power),
            "RTD3GC6PerstDelay" => u64::from(o.rtd3_gc6_perst_delay),
            "fb_length" => o.fb_length,
            "sriovMaxGfid" => u64::from(o.sriov_max_gfid),
            "sriovCaps.bar0Size" => o.sriov_bar_size[0],
            "sriovCaps.bar1Size" => o.sriov_bar_size[1],
            "sriovCaps.bar2Size" => o.sriov_bar_size[2],
            "bar1PdeBase" => o.bar1_pde_base,
            "bar2PdeBase" => o.bar2_pde_base,
            "ecidInfo.info[0]" => o.ecid[0],
            "ecidInfo.info[1]" => o.ecid[1],
            "pdi" => o.pdi,
            "bPdiValid" => u64::from(o.pdi_valid),
            "vbiosSubVendor" => u64::from(o.vbios_sub_vendor),
            "vbiosSubDevice" => u64::from(o.vbios_sub_device),
            "vbiosRevision" => u64::from(o.vbios_revision),
            "vbiosOemRevision" => u64::from(o.vbios_oem_revision),
            "bVbiosValid" => u64::from(o.vbios_valid),
            "fwWprLayoutOffset.nonWprHeapOffset" => o.non_wpr_heap_offset,
            "fwWprLayoutOffset.frtsOffset" => o.frts_offset,
            "engineCaps[0]" => u64::from(o.engine_caps[0]),
            "engineCaps[1]" => u64::from(o.engine_caps[1]),
            "engineCaps[2]" => u64::from(o.engine_caps[2]),
            _ => panic!("unmapped reference field {name}"),
        };
        format!("{v}")
    }

    #[test]
    fn static_info_matches_reference_key_handler() {
        let mut o = std::boxed::Box::new(StaticInfo::ZERO);
        for &(case, words, status, fields) in static_vectors::CASES {
            let kv: std::vec::Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let r = decode_static_info(&kv, words.len() as u64, &mut o);
            let got_status = r.err().map_or(0, |e| e.nv_status());
            assert_eq!(got_status, status, "{case}: status");
            for &(name, value) in fields {
                assert_eq!(field(&o, name), value, "{case}: {name}");
            }
        }
    }
}

/// `BUSINFO` of the first host bridge / the chipset (`clSyncWithGsp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusInfo {
    pub device_id: u16,
    pub vendor_id: u16,
    pub subdevice_id: u16,
    pub subvendor_id: u16,
    pub revision_id: u8,
}

impl BusInfo {
    /// `NVKV_NUM64(BUSINFO_DEVICE_ID, ...) | VENDOR_ID | SUBDEVICE_ID | SUBVENDOR_ID`
    pub fn packed(&self) -> u64 {
        let si = &crate::profile::keys().si;
        si.businfo_device_id.num64(self.device_id as u64)
            | si.businfo_vendor_id.num64(self.vendor_id as u64)
            | si.businfo_subdevice_id.num64(self.subdevice_id as u64)
            | si.businfo_subvendor_id.num64(self.subvendor_id as u64)
    }
}

/// `OBJCL` state sent when the core logic object exists (always on a PCIe host).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreLogic {
    /// `clPdbProperties` (`NVGMC_SI_CL_FLAGS_*`)
    pub flags: u64,
    pub chipset_id: u32,
    pub fhb: BusInfo,
    pub chipset: BusInfo,
}

/// `KernelBif` state (present on every discrete GPU).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bif {
    pub pci_config_mirror_base: u32,
    pub pci_config_mirror_size: u32,
    pub mnoc_available: bool,
    pub flr_supported: bool,
    pub pcie_power_control_present: bool,
    pub bar0_64b_supported: bool,
    pub chipset_l1ss_enable: u32,
    pub pcie_power_control_value: u32,
    pub pf0_device_control2: u32,
    pub link_cap: u32,
    pub pcie_atomics_op_mask: u64,
    pub pcie_atomics_cpl_dev_cap_mask: u32,
}

/// One `acpiIdMux*Table` row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcpiMuxEntry {
    pub acpi_id: u32,
    pub mode: u32,
    pub status: u32,
}

/// `ACPI_METHOD_DATA` when `bValid` (any ACPI key tells GSP-RM the data is valid).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Acpi<'a> {
    pub dod_status: u32,
    /// `acpiIdList[acpiIdListLen / 4]`
    pub dod_acpi_ids: &'a [u32],
    pub jt_status: u32,
    pub jt_caps: u32,
    pub jt_rev_id: u32,
    pub jt_sbios_caps: u32,
    /// (mode, part, state) per mux table row; `ACPI_MUX_TABLE_LEN` is its length.
    pub mux: &'a [(AcpiMuxEntry, AcpiMuxEntry, AcpiMuxEntry)],
    pub caps_status: u32,
    pub optimus_caps: u32,
}

/// One `PACKED_REGISTRY_ENTRY` (`_kgspEncodePackedRegistryKeys`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegValue<'a> {
    Dword(u32),
    /// Entries longer than 4096 bytes are skipped, as stock does.
    Binary(&'a [u8]),
    /// The string's bytes as stored (`length` includes its NUL in a packed table).
    String(&'a [u8]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegEntry<'a> {
    /// NUL-terminated name.
    pub name: &'a [u8],
    pub value: RegValue<'a>,
}

/// The registry the 615 `GSP_INIT` sends in [`SystemInfo::registry`]: the 580 path's base
/// [`crate::gpu::ga10x_gsp::REGISTRY`] keys and [`crate::gpu::ga10x_gsp::LOGON_RC`], which the 580 path sends in
/// `SET_REGISTRY` and stock CPU-RM sends with its other `nv-reg.h` defaults.
pub const BOOT_REGISTRY: [RegEntry<'static>; 4] = {
    use crate::gpu::ga10x_gsp::{LOGON_RC, REGISTRY};
    const fn dword(e: (&'static [u8], u32)) -> RegEntry<'static> {
        RegEntry {
            name: e.0,
            value: RegValue::Dword(e.1),
        }
    }
    [
        dword(REGISTRY[0]),
        dword(REGISTRY[1]),
        dword(REGISTRY[2]),
        dword(LOGON_RC),
    ]
};

/// Everything `_kgspEncodeSystemInfo` (`kernel_gsp.c:4975`) reads from GPU and RM state, in its terms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemInfo<'a> {
    /// `idInfo.PCIDeviceID` = `device << 16 | vendor`
    pub pci_device_id: u32,
    /// `idInfo.PCISubDeviceID` = `subdevice << 16 | subvendor`
    pub pci_sub_device_id: u32,
    pub pci_revision_id: u32,
    pub gpu_phys_addr: u64,
    pub gpu_phys_fb_addr: u64,
    pub gpu_phys_inst_addr: u64,
    pub gpu_phys_io_addr: u64,
    /// `gpuEncodeDomainBusDevice`: `(domain << 32) | (bus << 8) | slot`
    pub nv_domain_bus_device_func: u64,
    /// `NVGMC_SI_HOST_ARCH_*`
    pub host_arch: u32,
    /// `NVGMC_SI_HOST_OS_TYPE_*`
    pub host_os_type: u32,
    pub bif: Option<Bif>,
    pub sim_access_buf_phys_addr: Option<u64>,
    pub notify_op_shared_surf_phys_addr: Option<u64>,
    /// `NVGMC_SI_CONSOLE_MEM_SIZE`: `Ram.ReservedConsoleDispMemSize` ([`reserved_console_size`]).
    pub console_mem_size: u64,
    pub max_user_va: u64,
    pub core_logic: Option<CoreLogic>,
    pub host_page_size: u32,
    pub acpi: Option<Acpi<'a>>,
    pub hypervisor_type: u32,
    pub virtual_config_bits: u32,
    pub vf_total_vfs: u32,
    pub vf_first_vf_offset: u32,
    pub vf_first_bar_address: [u64; 3],
    pub sys_timer_offset_ns: u64,
    pub grid_build_csp: u32,
    pub gpu_behind_bridge: bool,
    pub upstream_l0s_unsupported: bool,
    pub upstream_l1_unsupported: bool,
    pub upstream_l1_por_supported: bool,
    pub upstream_l1_por_mobile_only: bool,
    pub is_cxl_device: bool,
    pub upstream_address_valid: bool,
    pub system_has_mux: bool,
    pub is_passthru: bool,
    pub is_primary: bool,
    pub s0ix_support: bool,
    pub gsp_nocat_enabled: bool,
    pub enable_dyn_gran_page_arrays: bool,
    pub is_grid_build: bool,
    pub reserve_zero_fb_addr_as_region: bool,
    pub unix_hdmi_frl_compliance: bool,
    pub preserve_video_mem_allocs: bool,
    pub tdr_event_supported: bool,
    /// `gpuIsTdispFeatureEnabled` (620.85.02 and later: `NVGMC_SI_FEATURE_FLAGS_TDISP_ENABLED`)
    pub tdisp_enabled: bool,
    /// `KernelDisplay` present: its two properties.
    pub display: Option<(bool, bool)>,
    /// `KernelFsp` present: `bClockBoostSupported`.
    pub fsp_clock_boost: Option<bool>,
    pub vf_64bit_bar: [bool; 3],
    /// `NV_VERSION_STRING` (and its `sizeof`, including the NUL, as the length bound).
    pub driver_version: &'a [u8],
    /// `NV_BUILD_CHANGELIST_NUM`
    pub driver_changelist: u32,
    pub registry: &'a [RegEntry<'a>],
}

/// `RmSetConsolePreservationParams` (615.71.09 osinit.c:1084): `Ram.ReservedConsoleDispMemSize`, which
/// `kernel_gsp.c` sends to GSP-RM as `NVGMC_SI_CONSOLE_MEM_SIZE` and GSP-RM reserves as its console region at the bottom
/// of video memory. `fb_console` is `nv_get_screen_info`'s size of a firmware framebuffer console mapped on this GPU
/// (0 when there is none); without one, the boot VGA device (`primary_vga`) gets the 256 KiB of the VGA text modes.
/// Rounded up to 64 KiB (`NV_ALIGN_UP(fbConsoleSize, 0x10000)`; the Tegra branch does not apply to a PCIe GPU).
pub const fn reserved_console_size(fb_console: u64, primary_vga: bool) -> u64 {
    let size = if fb_console == 0 && primary_vga {
        0x4_0000
    } else {
        fb_console
    };
    size.div_ceil(0x1_0000).saturating_mul(0x1_0000)
}

/// `MemoryManager.bReserveZeroFbAddressAsRegion`, which `_kgspEncodeSystemInfo` sends as
/// `NVGMC_SI_PLATFORM_FLAGS_RESERVE_ZERO_FB_ADDR_AS_REGION` (615.71.09 kernel_gsp.c:5165) and on which GSP-RM keeps the
/// first 64 KiB of video memory out of use (the CPU-RM's own reservation, `memmgrReserveZeroFbAddressAsRegion`
/// mem_mgr.c:633, runs only without GSP-RM, mem_mgr.c:699). Its HAL default (g_mem_mgr_nvoc.c:248-257) is set on TU10x,
/// TU11x, GA102-GA107 and AD10x; `memmgrConstructEngine` (mem_mgr.c:103-121) clears it on zero-FB and broken-FB GPUs
/// and with SR-IOV enabled, none of which applies to a discrete GPU this path runs (it sends `VF_TOTAL_VFS` 0).
/// GA100 is left out: 620.85.02 and 621.73.03 add it to the HAL list, 615.71.09 does not, and no GMCAPI release boots
/// a GA100 here (`gsp_ucode::booters_for`); running one makes this profile data.
pub const fn reserve_zero_fb_addr_as_region(
    family: crate::gpu::gsp_boot::GspFirmwareChipFamily,
) -> bool {
    use crate::gpu::gsp_boot::GspFirmwareChipFamily as F;
    matches!(family, F::Tu10x | F::Tu11x | F::Ga10x | F::Ad10x)
}

/// The driver version (NUL-terminated) and changelist the system info carries (`NVGMC_SI_KERNEL_DRIVER_VERSION_STRING`,
/// `NVGMC_SI_KERNEL_DRIVER_CHANGELIST`): the active driver profile's.
pub fn driver_version() -> &'static [u8] {
    crate::profile::current().identity.driver_version_z
}
pub fn driver_changelist() -> u32 {
    crate::profile::current().driver_changelist
}
/// `NVGMC_SI_REGKEY_NAME_MAX_LEN`
pub const REGKEY_NAME_MAX_LEN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemInfoError {
    /// `NV_ERR_INVALID_ARGUMENT`: a registry name (with its NUL) longer than `REGKEY_NAME_MAX_LEN`.
    RegistryNameTooLong,
    /// `NV_ERR_BUFFER_TOO_SMALL`: the encoding needs `needed_words`.
    BufferTooSmall { needed_words: u64 },
}

fn flag(field: crate::profile::gmc_keys::Field, on: bool) -> u64 {
    field.num64(u64::from(on))
}

/// `_kgspEncodeSystemInfo` with `_kgspEncodePackedRegistryKeys`: the NVKV payload of `GMCAPI_CMD_GSP_INIT`.
/// Returns the number of NVKV words. Key order, opcodes and grouping follow the reference call by call
/// (checked by `tools/oracle_sysinfo_615.py`).
pub fn encode_system_info(
    out: &mut [u8],
    s: &SystemInfo<'_>,
) -> core::result::Result<u64, SystemInfoError> {
    let si = &crate::profile::keys().si;
    use crate::gpu::nvkv::Encoder;
    let mut e = Encoder::new(out, 0);

    e.seq32(
        0,
        si.pci_device_id,
        &[s.pci_device_id, s.pci_sub_device_id, s.pci_revision_id],
    );
    e.seq64(
        0,
        si.gpu_phys_addr,
        &[
            s.gpu_phys_addr,
            s.gpu_phys_fb_addr,
            s.gpu_phys_inst_addr,
            s.gpu_phys_io_addr,
        ],
    );
    e.seq64(
        0,
        si.nv_domain_bus_device_func,
        &[s.nv_domain_bus_device_func],
    );
    e.imm32(0, si.host_arch, s.host_arch);
    e.imm32(0, si.host_os_type, s.host_os_type);

    let mut pcie_flags = 0u64;
    if let Some(b) = &s.bif {
        e.seq32(
            0,
            si.pci_config_mirror_base,
            &[b.pci_config_mirror_base, b.pci_config_mirror_size],
        );
        pcie_flags |= flag(si.pcie_flags_mnoc_available, b.mnoc_available)
            | flag(si.pcie_flags_flr_supported, b.flr_supported)
            | flag(
                si.pcie_flags_pcie_power_control_present,
                b.pcie_power_control_present,
            )
            | flag(si.pcie_flags_64b_bar0_supported, b.bar0_64b_supported);
        e.imm32(0, si.chipset_l1ss_enable, b.chipset_l1ss_enable);
        e.seq32(
            0,
            si.pcie_power_control_value,
            &[
                b.pcie_power_control_value,
                b.pf0_device_control2,
                b.link_cap,
            ],
        );
        e.seq64(0, si.pcie_atomics_op_mask, &[b.pcie_atomics_op_mask]);
        e.imm32(
            0,
            si.pcie_atomics_cpl_dev_cap_mask,
            b.pcie_atomics_cpl_dev_cap_mask,
        );
    }
    if let Some(pa) = s.sim_access_buf_phys_addr {
        e.seq64(0, si.sim_access_buf_phys_addr, &[pa]);
    }
    if let Some(pa) = s.notify_op_shared_surf_phys_addr {
        e.seq64(0, si.notify_op_shared_surf_phys_addr, &[pa]);
    }
    e.seq64(0, si.console_mem_size, &[s.console_mem_size, s.max_user_va]);
    if let Some(cl) = &s.core_logic {
        e.seq64(0, si.cl_flags, &[cl.flags]);
        e.seq64(0, si.fhb_businfo, &[cl.fhb.packed(), cl.chipset.packed()]);
        e.seq32(
            0,
            si.fhb_businfo_revision_id,
            &[
                u32::from(cl.fhb.revision_id),
                u32::from(cl.chipset.revision_id),
            ],
        );
        e.imm32(0, si.chipset, cl.chipset_id);
    }
    e.imm32(0, si.host_page_size, s.host_page_size);
    // 620.85.02 and later: "Send default timeout values to GSP" (NV_GPU_DEFAULT_TIMEOUT_US_*, the profile's)
    if si.default_timeout_us_vgpu != crate::profile::gmc_keys::NO_KEY {
        let d = &crate::profile::current().defaults;
        e.seq32(
            0,
            si.default_timeout_us_vgpu,
            &[
                d.timeout_us_vgpu,
                d.timeout_us_graphics_mode,
                d.timeout_us_compute_mode,
            ],
        );
    }
    if let Some(a) = &s.acpi {
        e.imm32(0, si.acpi_dod_status, a.dod_status);
        e.array32(0, si.acpi_dod_acpi_ids, a.dod_acpi_ids);
        e.seq32(
            0,
            si.acpi_jt_status,
            &[a.jt_status, a.jt_caps, a.jt_rev_id, a.jt_sbios_caps],
        );
        e.imm32(0, si.acpi_mux_table_len, a.mux.len() as u32);
        for (i, (mode, part, state)) in a.mux.iter().enumerate() {
            let i = i as u64;
            e.seq32(
                i,
                si.acpi_mux_mode_acpi_id,
                &[mode.acpi_id, mode.mode, mode.status],
            );
            e.seq32(
                i,
                si.acpi_mux_part_acpi_id,
                &[part.acpi_id, part.mode, part.status],
            );
            e.seq32(
                i,
                si.acpi_mux_state_acpi_id,
                &[state.acpi_id, state.mode, state.status],
            );
        }
        e.seq32(0, si.acpi_caps_status, &[a.caps_status, a.optimus_caps]);
    }
    e.seq32(
        0,
        si.hypervisor_type,
        &[s.hypervisor_type, s.virtual_config_bits],
    );
    e.seq32(0, si.vf_total_vfs, &[s.vf_total_vfs, s.vf_first_vf_offset]);
    e.seq64(0, si.vf_first_bar0_address, &s.vf_first_bar_address);
    e.seq64(0, si.sys_timer_offset_ns, &[s.sys_timer_offset_ns]);
    e.imm32(0, si.grid_build_csp, s.grid_build_csp);

    pcie_flags |= flag(si.pcie_flags_gpu_behind_bridge, s.gpu_behind_bridge)
        | flag(
            si.pcie_flags_upstream_l0s_unsupported,
            s.upstream_l0s_unsupported,
        )
        | flag(
            si.pcie_flags_upstream_l1_unsupported,
            s.upstream_l1_unsupported,
        )
        | flag(
            si.pcie_flags_upstream_l1_por_supported,
            s.upstream_l1_por_supported,
        )
        | flag(
            si.pcie_flags_upstream_l1_por_mobile_only,
            s.upstream_l1_por_mobile_only,
        )
        | flag(si.pcie_flags_is_cxl_device, s.is_cxl_device)
        | flag(
            si.pcie_flags_upstream_address_valid,
            s.upstream_address_valid,
        );
    let platform_flags = flag(si.platform_flags_system_has_mux, s.system_has_mux)
        | flag(si.platform_flags_is_passthru, s.is_passthru)
        | flag(si.platform_flags_is_primary, s.is_primary)
        | flag(si.platform_flags_s0ix_support, s.s0ix_support)
        | flag(si.platform_flags_gsp_nocat_enabled, s.gsp_nocat_enabled)
        | flag(
            si.platform_flags_enable_dyn_gran_page_arrays,
            s.enable_dyn_gran_page_arrays,
        )
        | flag(si.platform_flags_is_grid_build, s.is_grid_build)
        | flag(
            si.platform_flags_reserve_zero_fb_addr_as_region,
            s.reserve_zero_fb_addr_as_region,
        );
    // DEFAULT_CHANNEL_INTERLEAVED_SCHED is `!!RMCFG_FEATURE_PLATFORM_UNIX`: Unix hosts default GR runlists to
    // channel-interleaved scheduling (620.85.02 and later; NO_FIELD before)
    let mut feature_flags = flag(
        si.feature_flags_unix_hdmi_frl_compliance,
        s.unix_hdmi_frl_compliance,
    ) | flag(si.feature_flags_default_channel_interleaved_sched, true)
        | flag(
            si.feature_flags_preserve_video_mem_allocs,
            s.preserve_video_mem_allocs,
        )
        | flag(si.feature_flags_tdisp_enabled, s.tdisp_enabled)
        | flag(si.feature_flags_tdr_event_supported, s.tdr_event_supported);
    if let Some((stretch_vblank, window_channel_always_mapped)) = s.display {
        feature_flags |= flag(si.feature_flags_stretch_vblank_capable, stretch_vblank)
            | flag(
                si.feature_flags_window_channel_always_mapped,
                window_channel_always_mapped,
            );
    }
    if let Some(clock_boost) = s.fsp_clock_boost {
        feature_flags |= flag(si.feature_flags_clock_boost_supported, clock_boost);
    }
    let vf_flags = flag(si.vf_flags_64bit_bar0, s.vf_64bit_bar[0])
        | flag(si.vf_flags_64bit_bar1, s.vf_64bit_bar[1])
        | flag(si.vf_flags_64bit_bar2, s.vf_64bit_bar[2]);
    e.seq64(
        0,
        si.pcie_flags,
        &[pcie_flags, platform_flags, feature_flags, vf_flags],
    );

    // NVKV_SET_STRING8 bounds by sizeof(the literal), i.e. the string plus its NUL
    e.string8(0, si.kernel_driver_name, b"NVRM\0", 5);
    e.string8(
        0,
        si.kernel_driver_version_string,
        s.driver_version,
        s.driver_version.len(),
    );
    e.imm32(0, si.kernel_driver_changelist, s.driver_changelist);
    let unstable =
        si.unstable_interface_support_rpc.num64(1) | si.unstable_interface_support_events.num64(1);
    e.imm32(0, si.unstable_interface_support, unstable as u32);

    for r in s.registry {
        // `pEntry->length == 0` entries are skipped before anything else (a DWORD's length is 4)
        if matches!(r.value, RegValue::Binary(b) | RegValue::String(b) if b.is_empty()) {
            continue;
        }
        let name_len = r.name.iter().position(|&b| b == 0).unwrap_or(r.name.len()) + 1;
        if name_len > REGKEY_NAME_MAX_LEN {
            return Err(SystemInfoError::RegistryNameTooLong);
        }
        match r.value {
            RegValue::Dword(v) => {
                e.string8(0, si.regkey_name, r.name, name_len);
                e.imm32(0, si.regkey_value_u32, v);
            }
            RegValue::Binary(b) => {
                if b.len() <= 4096 {
                    e.string8(0, si.regkey_name, r.name, name_len);
                    e.array8(0, si.regkey_value_binary, b);
                }
            }
            RegValue::String(v) => {
                e.string8(0, si.regkey_name, r.name, name_len);
                e.string8(0, si.regkey_value_string, v, v.len());
            }
        }
    }
    if !e.fits() {
        return Err(SystemInfoError::BufferTooSmall {
            needed_words: e.index(),
        });
    }
    Ok(e.index())
}

/// `NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_MAX_ENTRIES`
pub const FB_REGION_MAX: usize = 16;

/// One `NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO` as the static info decoder fills it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbRegion {
    pub base: u64,
    pub limit: u64,
    pub reserved: u64,
    pub performance: u32,
    pub tag: u32,
    pub support_compressed: bool,
    pub support_iso: bool,
    pub protected: bool,
}

/// The `GspStaticConfigInfo` fields `_kgspStaticInfoKeyHandler` (`kernel_gsp.c:7730`) sets from the NVKV answer to
/// `GMCAPI_CMD_GSP_INIT`, at the widths of the reference fields (narrower ones truncate as the C assignments do),
/// plus `OBJGPU::vmmuSegmentSize` and the `VGX_VERSION` handed to `rpcSetIpVersion`.
///
/// About 1.3 KiB: callers keep it in heap memory (the kernel build allows no stack frame over 1 KiB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticInfo {
    pub gpu_name: [u8; 64],
    pub gpu_short_name: [u8; 64],
    /// `gidInfo.data` (the 16-byte SHA-1 GID lands in its first bytes)
    pub gid: [u8; 256],
    pub sku_board_id: u32,
    pub sku_config_version: u32,
    pub sku_business_cycle: u32,
    pub chip_sku: [u8; 9],
    pub chip_sku_mod: [u8; 5],
    pub project: [u8; 5],
    pub project_sku: [u8; 5],
    pub project_sku_mod: [u8; 2],
    pub cdp: [u8; 6],
    pub chip_sub_rev: u8,
    pub emulation_rev1: u32,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub num_fb_regions: u32,
    pub fb_regions: [FbRegion; FB_REGION_MAX],
    pub rtd3_gc6_total_board_power: u16,
    pub rtd3_gc6_perst_delay: u16,
    pub fb_length: u64,
    pub sriov_max_gfid: u32,
    pub sriov_bar_size: [u64; 3],
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub ecid: [u64; 2],
    pub vmmu_segment_size: u64,
    pub pdi: u64,
    pub pdi_valid: bool,
    pub vbios_sub_vendor: u32,
    pub vbios_sub_device: u32,
    pub vbios_revision: u32,
    pub vbios_oem_revision: u32,
    pub vbios_valid: bool,
    pub non_wpr_heap_offset: u64,
    pub frts_offset: u64,
    /// `BRANDING` bits 0..8 in `NVGMC_SC_BRANDING_*` order (quadro generic, quadro AD, NVS, VGX, Tesla, Titan,
    /// mobile, GeForce SMB, CMP SKU).
    pub branding: [bool; 9],
    /// `POWER_FEATURES` bits 0..3 (GC6 RTD3, GC8 RTD3, GCOFF RTD3, GCOFF legacy).
    pub power: [bool; 4],
    /// `MISC_FEATURES` bits 0..10 (MIG, self-hosted, ATS, GPU UEFI, EFI init, bus reset required, page
    /// retirement, split VAS, CL root port no-snoop WAR, poison fuse, sys L2 coherent).
    pub misc: [bool; 11],
    /// `engineCaps[NVGPU_ENGINE_CAPS_MASK_ARRAY_MAX]`, bit = RM_ENGINE_TYPE (same numbering as 580.178.04).
    pub engine_caps: [u32; 3],
    pub vgx_version: Option<u32>,
}

impl StaticInfo {
    pub const ZERO: Self = Self {
        gpu_name: [0; 64],
        gpu_short_name: [0; 64],
        gid: [0; 256],
        sku_board_id: 0,
        sku_config_version: 0,
        sku_business_cycle: 0,
        chip_sku: [0; 9],
        chip_sku_mod: [0; 5],
        project: [0; 5],
        project_sku: [0; 5],
        project_sku_mod: [0; 2],
        cdp: [0; 6],
        chip_sub_rev: 0,
        emulation_rev1: 0,
        internal_client: 0,
        internal_device: 0,
        internal_subdevice: 0,
        num_fb_regions: 0,
        fb_regions: [FbRegion {
            base: 0,
            limit: 0,
            reserved: 0,
            performance: 0,
            tag: 0,
            support_compressed: false,
            support_iso: false,
            protected: false,
        }; FB_REGION_MAX],
        rtd3_gc6_total_board_power: 0,
        rtd3_gc6_perst_delay: 0,
        fb_length: 0,
        sriov_max_gfid: 0,
        sriov_bar_size: [0; 3],
        bar1_pde_base: 0,
        bar2_pde_base: 0,
        ecid: [0; 2],
        vmmu_segment_size: 0,
        pdi: 0,
        pdi_valid: false,
        vbios_sub_vendor: 0,
        vbios_sub_device: 0,
        vbios_revision: 0,
        vbios_oem_revision: 0,
        vbios_valid: false,
        non_wpr_heap_offset: 0,
        frts_offset: 0,
        branding: [false; 9],
        power: [false; 4],
        misc: [false; 11],
        engine_caps: [0; 3],
        vgx_version: None,
    };

    /// `portMemSet(pSCI, 0, sizeof(*pSCI))`, field by field: in the kernel object a whole-struct store would become
    /// a `memset` call. `black_box` keeps the stores from being merged back into one.
    pub fn clear(&mut self) {
        use crate::gpu::ga10x_gsp::zero;
        use core::hint::black_box as z;
        zero(&mut self.gpu_name);
        zero(&mut self.gpu_short_name);
        zero(&mut self.gid);
        self.sku_board_id = z(0);
        self.sku_config_version = z(0);
        self.sku_business_cycle = z(0);
        zero(&mut self.chip_sku);
        zero(&mut self.chip_sku_mod);
        zero(&mut self.project);
        zero(&mut self.project_sku);
        zero(&mut self.project_sku_mod);
        zero(&mut self.cdp);
        self.chip_sub_rev = z(0);
        self.emulation_rev1 = z(0);
        self.internal_client = z(0);
        self.internal_device = z(0);
        self.internal_subdevice = z(0);
        self.num_fb_regions = z(0);
        for r in self.fb_regions.iter_mut() {
            r.base = z(0);
            r.limit = z(0);
            r.reserved = z(0);
            r.performance = z(0);
            r.tag = z(0);
            r.support_compressed = z(false);
            r.support_iso = z(false);
            r.protected = z(false);
        }
        self.rtd3_gc6_total_board_power = z(0);
        self.rtd3_gc6_perst_delay = z(0);
        self.fb_length = z(0);
        self.sriov_max_gfid = z(0);
        for v in self.sriov_bar_size.iter_mut() {
            *v = z(0);
        }
        self.bar1_pde_base = z(0);
        self.bar2_pde_base = z(0);
        for v in self.ecid.iter_mut() {
            *v = z(0);
        }
        self.vmmu_segment_size = z(0);
        self.pdi = z(0);
        self.pdi_valid = z(false);
        self.vbios_sub_vendor = z(0);
        self.vbios_sub_device = z(0);
        self.vbios_revision = z(0);
        self.vbios_oem_revision = z(0);
        self.vbios_valid = z(false);
        self.non_wpr_heap_offset = z(0);
        self.frts_offset = z(0);
        for v in self
            .branding
            .iter_mut()
            .chain(self.power.iter_mut())
            .chain(self.misc.iter_mut())
        {
            *v = z(false);
        }
        for v in self.engine_caps.iter_mut() {
            *v = z(0);
        }
        self.vgx_version = z(None);
    }
}

/// Why `_kgspDecodeGspStaticInfo` failed, as its NV_STATUS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaticInfoError {
    /// `NV_ERR_INVALID_ARGUMENT` from the key handler: a known key with the wrong type, count or index (decoding
    /// stops there; fields set before it stay).
    BadKey { key: u64, index: u64 },
    /// `nvkvDecode` itself failed.
    Nvkv(crate::gpu::nvkv::DecodeError),
}

impl StaticInfoError {
    pub const fn nv_status(&self) -> u32 {
        match self {
            Self::BadKey { .. } => 0x1f,
            Self::Nvkv(crate::gpu::nvkv::DecodeError::OutOfRange { .. }) => 0x5b,
            Self::Nvkv(crate::gpu::nvkv::DecodeError::InvalidCommand { .. }) => 0x24,
        }
    }
}

/// `portStringCopy(dest, sizeof(dest), src, count)` into a zeroed destination.
fn string_copy(dest: &mut [u8], src: &[u8]) {
    let mut len = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    if len == src.len() {
        len -= 1;
    }
    let n = dest.len().min(len + 1);
    crate::gpu::ga10x_gsp::copy(&mut dest[..n - 1], &src[..n - 1]);
    dest[n - 1] = 0;
}

/// `gpuGetRmEngineTypeCapsFromGMCEngineIdMasks_IMPL`: mask `i` covers NVGMC engine type `start + i`, bit `j` its
/// instance `j`; mapped RM engine types other than NULL set their caps bit.
fn engine_caps_from_gmc_masks(caps: &mut [u32; 3], masks: &[u8], start: u64) {
    let gmc_to_rm = crate::profile::keys().gmc_to_rm;
    for (i, chunk) in masks.as_chunks::<8>().0.iter().enumerate() {
        let mask = u64::from_le_bytes(*chunk);
        let engine_type = (start + i as u64) as u32;
        for j in 0..64u32 {
            if mask & (1u64 << j) == 0 {
                continue;
            }
            let id = (engine_type & 0xffff) | ((j & 0xffff) << 16);
            if let Some(&(_, rm)) = gmc_to_rm.iter().find(|&&(gmc, _)| gmc == id) {
                // every mapped type is below RM_ENGINE_TYPE_LAST, which fits the 3 words (tools/gmc_keys.py
                // refuses a release where it does not); `get_mut` keeps a bad profile from becoming an oops
                if rm != 0 {
                    if let Some(word) = caps.get_mut((rm / 32) as usize) {
                        *word |= 1 << (rm % 32);
                    }
                }
            }
        }
    }
}

/// `_kgspDecodeGspStaticInfo` (`kernel_gsp.c:7864`): `out` is reset to zero first (`portMemSet`), then every key
/// is applied as `_kgspStaticInfoKeyHandler` does; unknown keys are ignored.
pub fn decode_static_info(
    kv: &[u8],
    words: u64,
    out: &mut StaticInfo,
) -> core::result::Result<(), StaticInfoError> {
    let sc = &crate::profile::keys().sc;
    use crate::gpu::nvkv::{decode, Item, Value};
    out.clear();
    let mut failure = None;
    // one scalar of `ty` (2 = u32, 3 = u64) at index 0, or at an index below `max_index`
    let single = |it: &Item<'_>, want_u64: bool, max_index: u64| -> Option<u64> {
        match (it.value, want_u64) {
            (Value::U32(v), false) if it.index < max_index => Some(u64::from(v)),
            (Value::U64(v), true) if it.index < max_index => Some(v),
            (Value::Array32(b), false) if b.len() == 4 && it.index < max_index => {
                Some(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            }
            (Value::Array64(b), true) if b.len() == 8 && it.index < max_index => {
                let mut w = [0u8; 8];
                crate::gpu::ga10x_gsp::copy(&mut w, b);
                Some(u64::from_le_bytes(w))
            }
            _ => None,
        }
    };
    fn array8<'a>(it: &Item<'a>, cap: usize) -> Option<&'a [u8]> {
        match it.value {
            Value::Array8(b) if it.index == 0 && b.len() <= cap => Some(b),
            _ => None,
        }
    }
    let r = decode(kv, words, |it| {
        let o = &mut *out;
        let ok = match it.key {
            k if k == sc.gpu_name_string || k == sc.gpu_short_name_string => match it.value {
                Value::Array8(b) if it.index == 0 && !b.is_empty() => {
                    let dest = if k == sc.gpu_name_string {
                        &mut o.gpu_name
                    } else {
                        &mut o.gpu_short_name
                    };
                    string_copy(dest, b);
                    true
                }
                _ => false,
            },
            k if k == sc.gpu_gid_sha1 => array8(&it, 256)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.gid[..b.len()], b))
                .is_some(),
            k if k == sc.chip_sku => array8(&it, 9)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.chip_sku[..b.len()], b))
                .is_some(),
            k if k == sc.chip_sku_modifier => array8(&it, 5)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.chip_sku_mod[..b.len()], b))
                .is_some(),
            k if k == sc.project => array8(&it, 5)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.project[..b.len()], b))
                .is_some(),
            k if k == sc.project_sku => array8(&it, 5)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.project_sku[..b.len()], b))
                .is_some(),
            k if k == sc.project_sku_modifier => array8(&it, 2)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.project_sku_mod[..b.len()], b))
                .is_some(),
            k if k == sc.cdp => array8(&it, 6)
                .map(|b| crate::gpu::ga10x_gsp::copy(&mut o.cdp[..b.len()], b))
                .is_some(),
            k if k == sc.ecid_info => match it.value {
                Value::Array64(b) if it.index == 0 && b.len() <= 16 => {
                    for (i, c) in b.as_chunks::<8>().0.iter().enumerate() {
                        o.ecid[i] = u64::from_le_bytes(*c);
                    }
                    true
                }
                _ => false,
            },
            k if k == sc.fb_region_count => match single(&it, false, 1) {
                Some(v) if v <= FB_REGION_MAX as u64 => {
                    o.num_fb_regions = v as u32;
                    true
                }
                _ => false,
            },
            k if (sc.fb_region_base..=sc.fb_region_reserved).contains(&k) => {
                match single(&it, true, u64::from(o.num_fb_regions)) {
                    Some(v) => {
                        let r = &mut o.fb_regions[it.index as usize];
                        match k - sc.fb_region_base {
                            0 => r.base = v,
                            1 => r.limit = v,
                            _ => r.reserved = v,
                        }
                        true
                    }
                    None => false,
                }
            }
            k if k == sc.fb_region_performance
                || k == sc.fb_region_tag
                || k == sc.fb_region_flags =>
            {
                match single(&it, false, u64::from(o.num_fb_regions)) {
                    Some(v) => {
                        let r = &mut o.fb_regions[it.index as usize];
                        if k == sc.fb_region_performance {
                            r.performance = v as u32;
                        } else if k == sc.fb_region_tag {
                            r.tag = v as u32;
                        } else {
                            r.support_compressed =
                                sc.fb_region_flags_is_compression_supported.val64(v) != 0;
                            r.support_iso = sc.fb_region_flags_is_iso_supported.val64(v) != 0;
                            r.protected = sc.fb_region_flags_is_protected.val64(v) != 0;
                        }
                        true
                    }
                    None => false,
                }
            }
            k if k == sc.engine_mask => match it.value {
                Value::U64(v) => {
                    engine_caps_from_gmc_masks(&mut o.engine_caps, &v.to_le_bytes(), it.index);
                    true
                }
                Value::Array64(b) => {
                    engine_caps_from_gmc_masks(&mut o.engine_caps, b, it.index);
                    true
                }
                _ => false,
            },
            k => {
                // the single-value keys: u32 ones, then u64 ones; anything else is ignored
                let u32_keys = [
                    sc.sku_board_id,
                    sc.sku_config_version,
                    sc.sku_business_cycle,
                    sc.chip_sub_rev,
                    sc.emulation_rev1,
                    sc.internal_client_handle,
                    sc.internal_device_handle,
                    sc.internal_subdevice_handle,
                    sc.gc6_rtd3_total_board_power,
                    sc.gc6_rtd3_perst_delay,
                    sc.sriov_max_gfid,
                    sc.vbios_sub_vendor,
                    sc.vbios_sub_device,
                    sc.vbios_revision,
                    sc.vbios_oem_revision,
                    sc.vgx_version,
                ];
                let u64_keys = [
                    sc.fb_length,
                    sc.sriov_bar0_size,
                    sc.sriov_bar1_size,
                    sc.sriov_bar2_size,
                    sc.bar1_pde_base,
                    sc.bar2_pde_base,
                    sc.vmmu_segment_size,
                    sc.pdi,
                    sc.wpr_layout_non_wpr_heap_offset,
                    sc.wpr_layout_frts_offset,
                    sc.branding,
                    sc.power_features,
                    sc.misc_features,
                ];
                if u32_keys.contains(&k) {
                    match single(&it, false, 1) {
                        Some(v) => {
                            let v32 = v as u32;
                            match k {
                                _ if k == sc.sku_board_id => o.sku_board_id = v32,
                                _ if k == sc.sku_config_version => o.sku_config_version = v32,
                                _ if k == sc.sku_business_cycle => o.sku_business_cycle = v32,
                                _ if k == sc.chip_sub_rev => o.chip_sub_rev = v as u8,
                                _ if k == sc.emulation_rev1 => o.emulation_rev1 = v32,
                                _ if k == sc.internal_client_handle => o.internal_client = v32,
                                _ if k == sc.internal_device_handle => o.internal_device = v32,
                                _ if k == sc.internal_subdevice_handle => {
                                    o.internal_subdevice = v32
                                }
                                _ if k == sc.gc6_rtd3_total_board_power => {
                                    o.rtd3_gc6_total_board_power = v as u16
                                }
                                _ if k == sc.gc6_rtd3_perst_delay => {
                                    o.rtd3_gc6_perst_delay = v as u16
                                }
                                _ if k == sc.sriov_max_gfid => o.sriov_max_gfid = v32,
                                _ if k == sc.vbios_sub_vendor => o.vbios_sub_vendor = v32,
                                _ if k == sc.vbios_sub_device => o.vbios_sub_device = v32,
                                _ if k == sc.vbios_revision => o.vbios_revision = v32,
                                _ if k == sc.vbios_oem_revision => o.vbios_oem_revision = v32,
                                _ => o.vgx_version = Some(v32),
                            }
                            if (sc.vbios_sub_vendor..=sc.vbios_oem_revision).contains(&k) {
                                o.vbios_valid = true;
                            }
                            true
                        }
                        None => false,
                    }
                } else if u64_keys.contains(&k) {
                    match single(&it, true, 1) {
                        Some(v) => {
                            match k {
                                _ if k == sc.fb_length => o.fb_length = v,
                                _ if k == sc.sriov_bar0_size => o.sriov_bar_size[0] = v,
                                _ if k == sc.sriov_bar1_size => o.sriov_bar_size[1] = v,
                                _ if k == sc.sriov_bar2_size => o.sriov_bar_size[2] = v,
                                _ if k == sc.bar1_pde_base => o.bar1_pde_base = v,
                                _ if k == sc.bar2_pde_base => o.bar2_pde_base = v,
                                _ if k == sc.vmmu_segment_size => o.vmmu_segment_size = v,
                                _ if k == sc.pdi => {
                                    o.pdi = v;
                                    o.pdi_valid = true;
                                }
                                _ if k == sc.wpr_layout_non_wpr_heap_offset => {
                                    o.non_wpr_heap_offset = v
                                }
                                _ if k == sc.wpr_layout_frts_offset => o.frts_offset = v,
                                _ if k == sc.branding => {
                                    for (i, b) in o.branding.iter_mut().enumerate() {
                                        *b = (v >> i) & 1 != 0;
                                    }
                                }
                                _ if k == sc.power_features => {
                                    for (i, b) in o.power.iter_mut().enumerate() {
                                        *b = (v >> i) & 1 != 0;
                                    }
                                }
                                _ => {
                                    for (i, b) in o.misc.iter_mut().enumerate() {
                                        *b = (v >> i) & 1 != 0;
                                    }
                                }
                            }
                            true
                        }
                        None => false,
                    }
                } else {
                    true // `default:` ignored key
                }
            }
        };
        if !ok {
            failure = Some(StaticInfoError::BadKey {
                key: it.key,
                index: it.index,
            });
        }
        ok
    });
    if let Some(f) = failure {
        return Err(f);
    }
    r.map_err(StaticInfoError::Nvkv)
}

// ---- GMCAPI over the RM task queue -------------------------------------------------------------------------
// `gmcapiDispatch` (src/kernel/core/gmcapi_impl.c), `gpuSendGmcRpc_KERNEL` (src/kernel/gpu/gpu.c),
// `_kgspRpcDrainOneEvent` and `kgspSendInitRpcs_IMPL` (src/kernel/gpu/gsp/kernel_gsp.c).

pub mod gmc {
    fn p() -> &'static crate::profile::Gmc {
        &crate::profile::current().layout.gmc
    }
    /// `pRpc->maxRpcSize` = `gspMsgQueueGetMaxRpcSize(queueElementSizeMax, queueElementHdrSize)` (`kernel_gsp.c:3550`).
    pub fn max_rpc_size() -> u32 {
        p().max_rpc_size
    }
    /// `maxStaticInfoDataSize` of `kgspSendInitRpcs_IMPL`: the `max_response_size` of `GSP_INIT`.
    pub fn gsp_init_max_response() -> u32 {
        p().gsp_init_max_response
    }
    pub fn err_invalid_command_id() -> u32 {
        p().err_invalid_command_id
    }
    pub fn err_request_size_too_large() -> u32 {
        p().err_request_size_too_large
    }
    pub fn err_request_size_too_small() -> u32 {
        p().err_request_size_too_small
    }
    pub fn err_max_response_size_too_small() -> u32 {
        p().err_max_response_size_too_small
    }
    pub fn err_internal_rm_error() -> u32 {
        p().err_internal_rm_error
    }
}

/// Whether the active profile's `gpuSendGmcRpc_KERNEL` uses the 620+ `GMCAPI_CONTEXT` shape,
/// which rejects `max_response_size` above `max_rpc_size - sizeof(GMCAPI_HEADER)` before staging.
/// 615.71.09 takes the caller's buffers directly and does not reject oversized `max_response_size`.
fn gmc_enforces_max_response_limit() -> bool {
    crate::profile::current().major() >= 620
}

/// `gpuSendGmcRpc_KERNEL` up to `kgspSendRpc`: writes the `GMCAPI_HEADER` (command, request size, `sequence`
/// from the RPC sequence counter, `max_response_size`, reserved words zero) at the start of `payload` (the queue
/// element's `noEncryption.payload`). The request data must already be at `payload[GMCAPI_HEADER_BYTES..]`.
/// On 620+ profiles (`gpu.c:8055-8057`), rejects both `request_size` and `max_response_size` above
/// `max_rpc_size - sizeof(GMCAPI_HEADER)` with `NV_ERR_GMCAPI_REQUEST_SIZE_TOO_LARGE`; on 615.71.09,
/// only `request_size` is checked against the single-element payload limit.
/// Returns the NVDM payload size to send (`size + sizeof(GMCAPI_HEADER)`) or an `NV_STATUS`.
pub fn stage_gmc_request(
    payload: &mut [u8],
    command: u32,
    sequence: u32,
    request_size: u32,
    max_response_size: u32,
) -> core::result::Result<u32, u32> {
    use crate::gpu::gsp_rpc::{GmcApiHeader, GMCAPI_HEADER_BYTES};
    let max_payload = gmc::max_rpc_size().saturating_sub(GMCAPI_HEADER_BYTES as u32);
    if request_size > max_payload
        || (gmc_enforces_max_response_limit() && max_response_size > max_payload)
    {
        return Err(gmc::err_request_size_too_large());
    }
    GmcApiHeader::request(
        command,
        request_size,
        u64::from(sequence),
        max_response_size,
    )
    .encode(payload)
    .map_err(|_| gmc::err_internal_rm_error())?;
    Ok(request_size + GMCAPI_HEADER_BYTES as u32)
}

/// What `_kgspRpcDrainOneEvent` makes of one status record that `receive_status` returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusRecord {
    /// The awaited answer (RM RPC `function` + `sequence`, or GMCAPI command ID + `sequence`); left in the staging area.
    Awaited,
    /// An RM RPC event (`_kgspProcessRpcEvent`).
    RpcEvent { function: u32, sequence: u32 },
    /// A GMCAPI request from GSP-RM, dispatched locally (`gmcapiCommand` with no output buffer); its `size` data
    /// bytes lie within the record.
    GmcEvent { command: u32, size: u32 },
    /// nvdriver only: a GMCAPI record whose header declares more data than the record holds. The reference hands
    /// `pGmcHdr->size` to `gmcapiCommand` unchecked; here the event is not dispatched.
    OversizedGmcEvent { command: u32, size: u32 },
    /// Any other NVDM type: dropped without a status.
    Ignored,
}

/// `_kgspRpcDrainOneEvent` (`kernel_gsp.c:1959`) after a successful `GspMsgQueueReceiveStatus`. `payload` is the
/// record's NVDM payload as far as its `mctpPayloadSize` reaches (its logical extent, not the staging copy rounded
/// up to whole elements); `expected_func` is the RPC function or GMCAPI command ID being waited for (0 = none: no
/// GMCAPI record matches).
pub fn classify_status_record(
    nvdm_type: u8,
    payload: &[u8],
    expected_func: u32,
    expected_sequence: u32,
) -> StatusRecord {
    use crate::gpu::gsp_rpc::{
        GmcApiHeader, GMCAPI_HEADER_BYTES, NVDM_TYPE_GMCAPI, NVDM_TYPE_RM_RPC,
    };
    let le32 =
        |o: usize| u32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    if nvdm_type == NVDM_TYPE_RM_RPC {
        // rpc_message_header_v: function at 12, sequence at 24; a record too short to hold them is no RPC
        if payload.len() < 28 {
            return StatusRecord::Ignored;
        }
        let (function, sequence) = (le32(12), le32(24));
        if function == expected_func && sequence == expected_sequence {
            return StatusRecord::Awaited;
        }
        return StatusRecord::RpcEvent { function, sequence };
    }
    if nvdm_type == NVDM_TYPE_GMCAPI {
        let Ok(h) = GmcApiHeader::decode(payload) else {
            return StatusRecord::Ignored;
        };
        let cmd = h.command_id();
        if expected_func != 0 && cmd == expected_func && h.sequence == u64::from(expected_sequence)
        {
            return StatusRecord::Awaited;
        }
        // decode checked that the header fits
        if h.size as usize > payload.len() - GMCAPI_HEADER_BYTES {
            return StatusRecord::OversizedGmcEvent {
                command: cmd,
                size: h.size,
            };
        }
        return StatusRecord::GmcEvent {
            command: cmd,
            size: h.size,
        };
    }
    StatusRecord::Ignored
}

/// The GMCAPI response handling of `gpuSendGmcRpc_KERNEL` and `gmcapiCommand` for the awaited record in `payload`:
/// a response larger than `max_response_size` is `NV_ERR_GMCAPI_INTERNAL_RM_ERROR`; otherwise the result is
/// `Ok((status, size))`, where `size` is the response data length at `payload[GMCAPI_HEADER_BYTES..]` when
/// `status` is `NV_OK` and 0 otherwise.
pub fn finish_gmc_response(
    payload: &[u8],
    max_response_size: u32,
) -> core::result::Result<(u32, u32), u32> {
    use crate::gpu::gsp_rpc::GmcApiHeader;
    let h = GmcApiHeader::decode(payload).map_err(|_| gmc::err_internal_rm_error())?;
    if h.size > max_response_size {
        return Err(gmc::err_internal_rm_error());
    }
    // `payload` is the record (`status_payload`): data the header declares but the record does not hold is refused
    // like an oversized answer, so the caller never reads past the record. The reference's record always holds it.
    let room = payload
        .len()
        .saturating_sub(crate::gpu::gsp_rpc::GMCAPI_HEADER_BYTES);
    if h.param == 0 && h.size as usize > room {
        return Err(gmc::err_internal_rm_error());
    }
    Ok((h.param, if h.param == 0 { h.size } else { 0 }))
}

/// `GspLoadExecHsBinaryParams` (`rmgspseq.h`), the request of `GMCAPI_CMD_EXEC_HS_BINARY`.
pub mod hs_params {
    fn p() -> &'static crate::profile::HsParams {
        &crate::profile::current().layout.hs
    }
    pub fn bytes() -> usize {
        p().bytes as usize
    }
    pub fn imem_phys_addr() -> usize {
        p().imem_phys_addr as usize
    }
    pub fn dmem_phys_addr() -> usize {
        p().dmem_phys_addr as usize
    }
    pub fn ucode_imem_va() -> usize {
        p().ucode_imem_va as usize
    }
    pub fn ucode_imem_pa() -> usize {
        p().ucode_imem_pa as usize
    }
    pub fn ucode_imem_size() -> usize {
        p().ucode_imem_size as usize
    }
    pub fn ucode_dmem_va() -> usize {
        p().ucode_dmem_va as usize
    }
    pub fn ucode_dmem_pa() -> usize {
        p().ucode_dmem_pa as usize
    }
    pub fn ucode_dmem_size() -> usize {
        p().ucode_dmem_size as usize
    }
    pub fn hs_sig_dmem_addr() -> usize {
        p().hs_sig_dmem_addr as usize
    }
    pub fn engine_id_mask() -> usize {
        p().engine_id_mask as usize
    }
    pub fn ucode_id() -> usize {
        p().ucode_id as usize
    }
    /// `FLCN_DMEM_VA_INVALID` (`falcon_common.h`): no DMEM tag.
    pub fn dmem_va_invalid() -> u32 {
        p().dmem_va_invalid
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsBinaryParams {
    pub imem_phys_addr: u64,
    pub dmem_phys_addr: u64,
    pub ucode_imem_va: u32,
    pub ucode_imem_pa: u32,
    pub ucode_imem_size: u32,
    pub ucode_dmem_va: u32,
    pub ucode_dmem_pa: u32,
    pub ucode_dmem_size: u32,
    pub hs_sig_dmem_addr: u32,
    pub engine_id_mask: u32,
    pub ucode_id: u32,
}

impl HsBinaryParams {
    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < hs_params::bytes() {
            return None;
        }
        let r32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let r64 = |o: usize| u64::from(r32(o)) | (u64::from(r32(o + 4)) << 32);
        Some(Self {
            imem_phys_addr: r64(hs_params::imem_phys_addr()),
            dmem_phys_addr: r64(hs_params::dmem_phys_addr()),
            ucode_imem_va: r32(hs_params::ucode_imem_va()),
            ucode_imem_pa: r32(hs_params::ucode_imem_pa()),
            ucode_imem_size: r32(hs_params::ucode_imem_size()),
            ucode_dmem_va: r32(hs_params::ucode_dmem_va()),
            ucode_dmem_pa: r32(hs_params::ucode_dmem_pa()),
            ucode_dmem_size: r32(hs_params::ucode_dmem_size()),
            hs_sig_dmem_addr: r32(hs_params::hs_sig_dmem_addr()),
            engine_id_mask: r32(hs_params::engine_id_mask()),
            ucode_id: r32(hs_params::ucode_id()),
        })
    }
}

/// GSP falcon registers the `EXEC_HS_BINARY` handler touches (`kgspConfigureFalcon_GA102`: `registerBase`
/// `NV_PGSP`, `riscvRegisterBase` `NV_FALCON2_GSP_BASE`, `fbifBase` `NV_PGSP_FBIF_BASE`; `dev_falcon_v4.h`,
/// `dev_falcon_second_pri.h`, `dev_fbif_v4.h` of GA102).
pub mod hs_regs {
    pub const FALCON: u32 = 0x0011_0000;
    pub const RISCV: u32 = 0x0011_1000;
    pub const FBIF: u32 = 0x0011_0600;
    pub const MAILBOX0: u32 = FALCON + 0x040;
    pub const DMACTL: u32 = FALCON + 0x10c;
    pub const DMATRFBASE: u32 = FALCON + 0x110;
    pub const DMATRFMOFFS: u32 = FALCON + 0x114;
    pub const DMATRFCMD: u32 = FALCON + 0x118;
    pub const DMATRFFBOFFS: u32 = FALCON + 0x11c;
    pub const DMATRFBASE1: u32 = FALCON + 0x128;
    pub const BOOTVEC: u32 = FALCON + 0x104;
    pub const FBIF_TRANSCFG0: u32 = FBIF;
    pub const FBIF_CTL: u32 = FBIF + 0x24;
    pub const BROM_PARAADDR0: u32 = RISCV + 0x210;
    pub const BROM_ENGIDMASK: u32 = RISCV + 0x19c;
    pub const BROM_CURR_UCODE_ID: u32 = RISCV + 0x198;
    pub const MOD_SEL: u32 = RISCV + 0x180;
    /// `NV_PFALCON_FALCON_DMATRFCMD_FULL` / `_IDLE`
    pub const DMATRFCMD_FULL: u32 = 1 << 0;
    pub const DMATRFCMD_IDLE: u32 = 1 << 1;
    /// `FLCN_ERR_BINARY_NOT_STARTED`
    pub const ERR_BINARY_NOT_STARTED: u32 = 0xfe;
    /// `FLCN_BLK_ALIGNMENT`
    pub const BLK: u32 = 256;
}

/// The operations of `kgspLoadAndExecuteHsBinary_GA102` that are whole HAL calls of their own, plus register access.
/// `poll` is `gpuTimeoutCondWait` on `(rd(addr) & mask) == value` and returns the timeout status.
pub trait HsFalconIo {
    fn rd(&mut self, addr: u32) -> u32;
    fn wr(&mut self, addr: u32, value: u32);
    fn poll(&mut self, addr: u32, mask: u32, value: u32) -> core::result::Result<(), u32>;
    /// `kgspWaitForProcessorSuspend_HAL(..., NV_FALSE)`: `MAILBOX0 & 0x80000000` without processing RPCs.
    fn wait_processor_suspend(&mut self) -> core::result::Result<(), u32>;
    /// `kflcnReset_HAL`
    fn falcon_reset(&mut self) -> core::result::Result<(), u32>;
    /// `kflcnStartCpu_HAL`
    fn start_cpu(&mut self);
    /// `kflcnWaitForHalt_HAL(GPU_TIMEOUT_DEFAULT, 0)`
    fn wait_for_halt(&mut self) -> core::result::Result<(), u32>;
    /// `kgspExecuteCoreResume_HAL` (`kgspExecuteCoreResume_TU102`)
    fn core_resume(&mut self) -> core::result::Result<(), u32>;
}

/// The largest IMEM or DMEM transfer `exec_hs_binary` accepts. Not in the reference: falcon memories are far
/// smaller, the sizes come from GSP-RM, and a larger one would loop for minutes (or wrap `bytesXfered`).
const HS_DMA_MAX: u32 = 16 << 20;

/// `s_dmaTransfer_GA102`. A transfer larger than [`HS_DMA_MAX`] is refused (`NV_ERR_INVALID_ARGUMENT`) instead of
/// being looped over; `exec_hs_binary` already refused it before touching the falcon, this keeps the helper safe.
fn hs_dma_transfer(
    io: &mut impl HsFalconIo,
    mut dest: u32,
    mut mem_off: u32,
    src: u64,
    size: u32,
    cmd: u32,
) -> core::result::Result<(), u32> {
    use hs_regs::*;
    if size > HS_DMA_MAX {
        return Err(0x1f);
    }
    io.poll(DMATRFCMD, DMATRFCMD_FULL, 0)?;
    io.wr(DMATRFBASE, (src >> 8) as u32);
    io.wr(DMATRFBASE1, ((src >> 8) >> 32) as u32 & 0x1ff);
    let mut done = 0u32;
    while done < size {
        io.poll(DMATRFCMD, DMATRFCMD_FULL, 0)?;
        io.wr(DMATRFMOFFS, dest & 0x00ff_ffff);
        io.wr(DMATRFFBOFFS, mem_off);
        io.wr(DMATRFCMD, cmd);
        done += BLK;
        dest = dest.wrapping_add(BLK);
        mem_off = mem_off.wrapping_add(BLK);
    }
    io.poll(DMATRFCMD, DMATRFCMD_IDLE, DMATRFCMD_IDLE)
}

/// `kgspLoadAndExecuteHsBinary_GA102` (`kernel_gsp_falcon_ga102.c`), the CPU side of GMCAPI `EXEC_HS_BINARY`:
/// wait for the GSP core to suspend, reset the falcon, DMA IMEM and DMEM from the given FB addresses, program
/// the PKC boot ROM registers, `MAILBOX0 = FLCN_ERR_BINARY_NOT_STARTED`, `BOOTVEC`, start, wait for halt, then
/// resume the GSP core. Returns the reference's `NV_STATUS` on failure. An IMEM or DMEM size above [`HS_DMA_MAX`]
/// is refused with `NV_ERR_INVALID_ARGUMENT` before anything else, so the falcon's state is left as it was.
pub fn exec_hs_binary(
    io: &mut impl HsFalconIo,
    p: &HsBinaryParams,
) -> core::result::Result<(), u32> {
    use hs_regs::*;
    if p.ucode_imem_size > HS_DMA_MAX || p.ucode_dmem_size > HS_DMA_MAX {
        return Err(0x1f);
    }
    if let Err(s) = io.wait_processor_suspend() {
        let _ = io.rd(MAILBOX0); // printed by the reference
        return Err(s);
    }
    io.falcon_reset()?;
    // kflcnDisableCtxReq_TU102
    let ctl = io.rd(FBIF_CTL);
    io.wr(FBIF_CTL, ctl | (1 << 7)); // ALLOW_PHYS_NO_CTX
    io.wr(DMACTL, 0);
    // TRANSCFG(0): TARGET LOCAL_FB, MEM_TYPE PHYSICAL, ENGINE_ID_FLAG BAR2_FN0
    let cfg = io.rd(FBIF_TRANSCFG0);
    io.wr(FBIF_TRANSCFG0, (cfg & !0x0001_0007) | (1 << 2));
    // DMATRFCMD: WRITE false, SIZE 256B, CTXDMA 0; IMEM true, SEC 1
    let imem_cmd = (6 << 8) | (1 << 4) | (1 << 2);
    hs_dma_transfer(
        io,
        p.ucode_imem_pa,
        p.ucode_imem_va,
        p.imem_phys_addr,
        p.ucode_imem_size,
        imem_cmd,
    )?;
    // IMEM false, SEC 0; SET_DMTAG with a DMEM VA
    let mut dmem_cmd = imem_cmd & !((1 << 4) | (3 << 2));
    let mut mem_off = 0;
    if p.ucode_dmem_va != hs_params::dmem_va_invalid() {
        dmem_cmd |= 1 << 16;
        mem_off = p.ucode_dmem_va;
    }
    hs_dma_transfer(
        io,
        p.ucode_dmem_pa,
        mem_off,
        p.dmem_phys_addr,
        p.ucode_dmem_size,
        dmem_cmd,
    )?;
    // _kgspSetupPkcParams
    io.wr(BROM_PARAADDR0, p.hs_sig_dmem_addr);
    io.wr(BROM_ENGIDMASK, p.engine_id_mask);
    io.wr(BROM_CURR_UCODE_ID, p.ucode_id & 0xff);
    io.wr(MOD_SEL, 1); // ALGO RSA3K
    io.wr(MAILBOX0, ERR_BINARY_NOT_STARTED);
    io.wr(BOOTVEC, p.ucode_imem_va);
    io.start_cpu();
    io.wait_for_halt()?;
    io.core_resume()
}

/// A GMCAPI event after the checks of `gmcapiDispatch` (called with no output buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GmcEvent {
    /// `gmcapiLoadAndExecHsBinary` -> `kgspLoadAndExecuteHsBinary_GA102`.
    ExecHsBinary(HsBinaryParams),
    /// Another `GMCAPI_KERNEL` command (generic bootloader, resume done, vGPU, MMU fault queued).
    Kernel(&'static crate::profile::gmc_keys::gmcapi::Entry),
    /// A `GMCAPI_PHYSICAL` command: the reference would forward it to GSP-RM again.
    Physical(&'static crate::profile::gmc_keys::gmcapi::Entry),
}

/// `gmcapiDispatch` for an event (`gmcapiCommand(pGpu, cmd, data, size, NULL, NULL)`): unknown ID, request too
/// small for a fixed-size type and an output type that does not fit the zero-byte output are refused with the
/// reference's status, in its order.
pub fn check_gmc_event(command: u32, data: &[u8]) -> core::result::Result<GmcEvent, u32> {
    use crate::profile::gmc_keys::gmcapi::DYNAMIC;
    let table = crate::profile::keys().gmcapi;
    if command == 0 {
        return Err(gmc::err_internal_rm_error()); // NV_ASSERT_OR_RETURN(pCtx->command != 0, ...)
    }
    let Some(e) = table.iter().find(|e| e.id == command) else {
        return Err(gmc::err_invalid_command_id());
    };
    if e.request_size != DYNAMIC && (data.len() as u64) < u64::from(e.request_size) {
        return Err(gmc::err_request_size_too_small());
    }
    if e.response_size != DYNAMIC && e.response_size > 0 {
        return Err(gmc::err_max_response_size_too_small());
    }
    if !e.kernel {
        return Ok(GmcEvent::Physical(e));
    }
    if e.id == crate::gpu::gsp_rpc::gmcapi_cmd::EXEC_HS_BINARY {
        // request_size (80) was checked above
        return HsBinaryParams::decode(data)
            .map(GmcEvent::ExecHsBinary)
            .ok_or(gmc::err_request_size_too_small());
    }
    Ok(GmcEvent::Kernel(e))
}

/// `gmcapiDispatch` + `gpuSendGmcRpc_KERNEL` validation for an outgoing CPU -> Physical RM GMCAPI
/// request (`command`, `request_size`, `max_response_size`): checks command validity, fixed input /
/// output minimums (unless `DYNAMIC`), and the single-element payload limit for remote (`!kernel`)
/// commands, in the exact order of `gmcapi_impl.c:57-124` and `gpu.c:8054-8057`.
pub fn check_gmc_request(
    command: u32,
    request_size: u32,
    max_response_size: u32,
) -> core::result::Result<&'static crate::profile::gmc_keys::gmcapi::Entry, u32> {
    use crate::gpu::gsp_rpc::GMCAPI_HEADER_BYTES;
    use crate::profile::gmc_keys::gmcapi::DYNAMIC;
    if command == 0 {
        return Err(gmc::err_internal_rm_error());
    }
    let table = crate::profile::keys().gmcapi;
    let Some(e) = table.iter().find(|e| e.id == command) else {
        return Err(gmc::err_invalid_command_id());
    };
    if e.request_size != DYNAMIC && request_size < e.request_size {
        return Err(gmc::err_request_size_too_small());
    }
    if e.response_size != DYNAMIC && max_response_size < e.response_size {
        return Err(gmc::err_max_response_size_too_small());
    }
    if !e.kernel {
        let max_payload = gmc::max_rpc_size().saturating_sub(GMCAPI_HEADER_BYTES as u32);
        if request_size > max_payload
            || (gmc_enforces_max_response_limit() && max_response_size > max_payload)
        {
            return Err(gmc::err_request_size_too_large());
        }
    }
    Ok(e)
}

/// `GmcApiSchedRcDoneParams` / `GmcApiSchedRcRecoverRunlistParams` (`gmcapi_sched.h:278-286`,
/// 4 bytes): request body for `GMCAPI_CMD_SCHED_RC_DONE` (`0x30002`) and
/// `GMCAPI_CMD_SCHED_RC_RECOVER_RUNLIST` (`0x30003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedRcParams {
    pub runlist_id: u32,
}

impl SchedRcParams {
    pub const BYTES: usize = 4;

    pub fn encode(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < Self::BYTES {
            return None;
        }
        crate::le::idx::put_u32(out, 0, self.runlist_id);
        Some(Self::BYTES)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::BYTES {
            return None;
        }
        Some(Self {
            runlist_id: crate::le::idx::u32(bytes, 0),
        })
    }
}

/// `GmcApiGrGoldenCtxImageInfo` (`gmcapi_gr.h:58-65`, 24 bytes): response body for
/// `GMCAPI_CMD_GR_GET_GOLDEN_CTX_IMAGE_INFO` (`0x50001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrGoldenCtxImageInfo {
    pub image_size: u32,
    pub page_size: u32,
    pub flags: u32,
    pub image_count: u32,
    pub reserved: [u32; 2],
}

impl GrGoldenCtxImageInfo {
    pub const BYTES: usize = 24;

    pub fn encode(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < Self::BYTES {
            return None;
        }
        crate::le::idx::put_u32(out, 0, self.image_size);
        crate::le::idx::put_u32(out, 4, self.page_size);
        crate::le::idx::put_u32(out, 8, self.flags);
        crate::le::idx::put_u32(out, 12, self.image_count);
        crate::le::idx::put_u32(out, 16, self.reserved[0]);
        crate::le::idx::put_u32(out, 20, self.reserved[1]);
        Some(Self::BYTES)
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::BYTES {
            return None;
        }
        Some(Self {
            image_size: crate::le::idx::u32(bytes, 0),
            page_size: crate::le::idx::u32(bytes, 4),
            flags: crate::le::idx::u32(bytes, 8),
            image_count: crate::le::idx::u32(bytes, 12),
            reserved: [
                crate::le::idx::u32(bytes, 16),
                crate::le::idx::u32(bytes, 20),
            ],
        })
    }
}

/// Ephemeral NVKV keys for `GMCAPI_CMD_GR_COPY_GOLDEN_CTX_IMAGE` (`0x50002`, `gmcapi_gr.h:42-56`,
/// `gmcapi_memory.h:27-28`).
pub mod gr_copy_keys {
    pub const DST_APERTURE: u64 = 0x0001;
    pub const DST_APERTURE_SYSMEM: u32 = 1;
    pub const DST_APERTURE_FBMEM: u32 = 2;
    pub const PAGE_SIZE: u64 = 0x0002;
    pub const FLAGS: u64 = 0x0003;
    pub const FLAGS_NONE: u32 = 0;
    pub const IMAGE_INDEX: u64 = 0x0004;
    pub const PAGE_ADDRESSES: u64 = 0x1001;
    pub const PAGE_ADDRESSES_MAX_COUNT: usize = 4096;
}

/// Request parameters for `GMCAPI_CMD_GR_COPY_GOLDEN_CTX_IMAGE` (`0x50002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrCopyGoldenCtxParams<'a> {
    pub dst_aperture: u32,
    pub page_size: u32,
    pub flags: u32,
    pub image_index: u32,
    pub page_addresses: &'a [u64],
}

/// Encodes `GMCAPI_CMD_GR_COPY_GOLDEN_CTX_IMAGE` (`0x50002`) NVKV payload into `buf`, returning
/// the encoded byte length, or `None` if `page_addresses` exceeds `PAGE_ADDRESSES_MAX_COUNT` or
/// `buf` is too small.
pub fn encode_gr_copy_golden_ctx_image(
    params: &GrCopyGoldenCtxParams<'_>,
    buf: &mut [u8],
) -> Option<usize> {
    if params.page_addresses.len() > gr_copy_keys::PAGE_ADDRESSES_MAX_COUNT {
        return None;
    }
    let mut enc = crate::gpu::nvkv::Encoder::new(buf, 0);
    enc.imm32(0, gr_copy_keys::DST_APERTURE, params.dst_aperture);
    enc.imm32(0, gr_copy_keys::PAGE_SIZE, params.page_size);
    enc.imm32(0, gr_copy_keys::FLAGS, params.flags);
    enc.imm32(0, gr_copy_keys::IMAGE_INDEX, params.image_index);
    enc.array64(0, gr_copy_keys::PAGE_ADDRESSES, params.page_addresses);
    if !enc.fits() {
        return None;
    }
    usize::try_from(enc.index().checked_mul(8)?).ok()
}

#[cfg(test)]
#[path = "gsp_gmc_tests.rs"]
mod gmc_tests;

// ---- the kernel-side RM on 615: control/alloc layouts that changed since 580.178.04 ----

/// Sizes and offsets of the RM structures the GA10x kernel side uses whose layout differs from 580.178.04 (found
/// by `tools/diff_rm_layouts.py`), from the active driver profile (`tools/gmc_facts.py` compiles each from the
/// release's headers).
pub mod rm_layout {
    fn rm() -> &'static crate::profile::RmLayout {
        &crate::profile::current().layout.rm
    }
    /// `sizeof(NV2080_CTRL_INTERNAL_STATIC_KGR_GET_INFO_PARAMS)` (580: 3712; 615: 4032, `infoList[63]`).
    pub fn kgr_get_info_bytes() -> usize {
        rm().kgr_get_info_bytes as usize
    }
    /// `NV0080_CTRL_GR_INFO_INDEX_MAX_SUBCONTEXT_COUNT`: its `data` sits at `8 * index + 4`.
    pub fn gr_info_index_max_subcontext_count() -> usize {
        rm().gr_info_index_max_subcontext_count as usize
    }
    /// `NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS` (580: 3212), the offset of its `entries` and the size of one
    /// `NV2080_CTRL_FIFO_DEVICE_ENTRY` (580: 100; 615: 104, `engineData[17]`).
    pub fn device_info_table_bytes() -> usize {
        rm().device_info_table_bytes as usize
    }
    pub fn device_info_entries() -> usize {
        rm().device_info_entries as usize
    }
    pub fn device_info_entry_bytes() -> usize {
        rm().device_info_entry_bytes as usize
    }
    /// `ENGINE_INFO_TYPE_RM_ENGINE_TYPE` / `ENGINE_INFO_TYPE_RUNLIST` (indices into `engineData`).
    pub fn engine_info_type_rm_engine_type() -> usize {
        rm().engine_info_type_rm_engine_type as usize
    }
    pub fn engine_info_type_runlist() -> usize {
        rm().engine_info_type_runlist as usize
    }
    /// `NV2080_CTRL_GR_GET_INFO_V2_PARAMS` (580: 488, route at 472, 58 entries): size, offset of `grRouteInfo`,
    /// and `NV2080_CTRL_GR_INFO_MAX_SIZE`.
    pub fn gr_get_info_v2_bytes() -> usize {
        rm().gr_get_info_v2_bytes as usize
    }
    pub fn gr_get_info_v2_route() -> usize {
        rm().gr_get_info_v2_route as usize
    }
    pub fn gr_info_max_size() -> usize {
        rm().gr_info_max_size as usize
    }
    /// `sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS)` (580: 20).
    pub fn channel_group_alloc_bytes() -> usize {
        rm().channel_group_alloc_bytes as usize
    }

    /// The fields of `NV_CHANNEL_ALLOC_PARAMS` the kernel side reads or fills, by offset. 615.71.09 inserts
    /// `hHandleVASpace` (+0x20) after `hVASpace`, which moves everything from `hUserdMemory` on by 4 and, from the
    /// 8-aligned `userdOffset` on, by 8 (376 bytes instead of 368). `hObjectError` (+0), `hObjectBuffer` (+4),
    /// `gpFifoOffset` (+8), `gpFifoEntries` (+0x10), `flags` (+0x14), `hContextShare` (+0x18) and `hVASpace`
    /// (+0x1c) are where they were.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ChannelAlloc {
        pub bytes: usize,
        /// The end of the part a client fills (`hObjectEccError` included).
        pub user_end: usize,
        pub h_userd_memory: usize,
        pub userd_offset: usize,
        pub engine_type: usize,
        pub cid: usize,
        pub sub_device_id: usize,
        pub instance_mem: usize,
        pub userd_mem: usize,
        pub ramfc_mem: usize,
        pub mthdbuf_mem: usize,
        pub h_phys_channel_group: usize,
        pub internal_flags: usize,
        pub error_notifier_mem: usize,
        pub process_id: usize,
    }

    /// 580.178.04 (the offsets the GA10x path has used since trial 2).
    pub const CHANNEL_ALLOC_580: ChannelAlloc = ChannelAlloc {
        bytes: 0x170,
        user_end: 0x90,
        h_userd_memory: 0x20,
        userd_offset: 0x40,
        engine_type: 0x80,
        cid: 0x84,
        sub_device_id: 0x88,
        instance_mem: 0x90,
        userd_mem: 0xa8,
        ramfc_mem: 0xc0,
        mthdbuf_mem: 0xd8,
        h_phys_channel_group: 0xf0,
        internal_flags: 0xf4,
        error_notifier_mem: 0xf8,
        process_id: 0x128,
    };

    /// The active profile's (`alloc/alloc_channel.h` of the release).
    pub fn channel_alloc() -> ChannelAlloc {
        let c = &rm().channel_alloc;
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

    /// `kchannelConstruct_IMPL` of 615 (new there, `kernel_channel.c:180`): a nonzero `subDeviceId` must be
    /// one-hot and clear outside `DRF_MASK(NVA06F_DMA_SUBDEVICE_MASK)`, else INVALID_ARGUMENT. `DRF_MASK` of
    /// the 15:4 field is its width unshifted (`nvmisc.h:223`: 0xfff), not `DRF_SHIFTMASK` (0xfff0), so
    /// stock accepts 0x1..=0x800 (the X driver sends 1).
    pub const fn sub_device_id_valid(id: u32) -> bool {
        id == 0 || (id & !0xfff == 0 && id.count_ones() == 1)
    }
}

/// What the GA10x kernel side takes from the static info (`parse_static_info` of the 580 path), from the 615
/// `GSP_INIT` answer: the same fields, the UUID from `gidInfo.data` (16 bytes, `RM_SHA1_GID_SIZE`; all zero = none,
/// as `gpu_gspclient.c` treats it), split VAS from `MISC_FEATURES` bit 7, GC6 / GC-OFF from `POWER_FEATURES` bits
/// 0, 2 and 3 (`_kgspInitGpuProperties`), and the client heap chosen as the 580 path
/// chooses it (the largest unprotected region less its reserved part). `None`: no usable region.
pub fn static_info_for_ga10x(s: &StaticInfo) -> Option<crate::gpu::ga10x_gsp::StaticInfo> {
    let mut out = crate::gpu::ga10x_gsp::StaticInfo {
        fb_length: s.fb_length,
        bar1_pde: s.bar1_pde_base,
        bar2_pde: s.bar2_pde_base,
        split_vas: s.misc[7],
        client: s.internal_client,
        device: s.internal_device,
        subdevice: s.internal_subdevice,
        engine_caps: s.engine_caps,
        is_tesla: s.branding[4],
        is_mobile: s.branding[6],
        gcx: crate::gpu::ga10x_gsp::GcxSupport {
            gc6_rtd3: s.power[0],
            gcoff_rtd3: s.power[2],
            gcoff_legacy: s.power[3],
        },
        ..crate::gpu::ga10x_gsp::StaticInfo::default()
    };
    let gid = &s.gid[..16];
    if gid.iter().any(|&b| b != 0) {
        let mut u = [0u8; 16];
        crate::gpu::ga10x_gsp::copy(&mut u, gid);
        out.uuid = Some(u);
    }
    let mut best = 0u64;
    for r in s
        .fb_regions
        .iter()
        .take((s.num_fb_regions as usize).min(FB_REGION_MAX))
    {
        if r.protected || r.limit <= r.base {
            continue;
        }
        // limit > base here; a region of the whole 64-bit space (len 2^64) is not a heap candidate
        let Some(len) = (r.limit - r.base).checked_add(1) else {
            continue;
        };
        if len > r.reserved && len - r.reserved > best {
            best = len - r.reserved;
            out.heap_base = r.base;
            out.heap_limit = r.limit - r.reserved;
        }
    }
    if best == 0 {
        return None;
    }
    let regions = &s.fb_regions[..(s.num_fb_regions as usize).min(FB_REGION_MAX)];
    out.pma = crate::gpu::fb_heap_gmc::PmaRegions::of(regions).unwrap_or_default();
    Some(out)
}
