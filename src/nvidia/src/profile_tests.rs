use super::*;

#[test]
fn profiles_are_ordered_and_selectable() {
    assert!(!PROFILES.is_empty());
    for pair in PROFILES.windows(2) {
        assert!(
            pair[0].version < pair[1].version || pair[0].version.len() < pair[1].version.len(),
            "{} before {}",
            pair[0].version,
            pair[1].version
        );
    }
    assert_eq!(request(b"580"), Request::R580);
    assert_eq!(request(b""), Request::R580);
    assert_eq!(request(b"auto\n"), Request::Auto);
    assert_eq!(request(b"615.71.09"), Request::Profile(0));
    assert_eq!(request(b"615"), Request::Profile(0));
    assert_eq!(request(b"61"), Request::Unknown);
    assert_eq!(request(b"999.1.2"), Request::Unknown);
    set_thread_override(Some(None));
    assert!(active().is_none());
    set_thread_override(Some(Some(PROFILES[0])));
    assert_eq!(active().map(|p| p.version), Some("615.71.09"));
    set_thread_override(None);
}

#[test]
fn every_profile_is_consistent() {
    for p in PROFILES {
        assert_eq!(&p.version_z[..p.version.len()], p.version.as_bytes());
        assert_eq!(p.version_z.last(), Some(&0));
        assert_eq!(p.identity.driver_version, p.version.as_bytes());
        assert!(p.firmware.gsp_ga10x.ends_with(b"/gsp_ga10x.bin\0"));
        assert!(p.firmware.ucodes_ga10x.ends_with(b"/ucodes_ga10x.bin\0"));
        // the tables are sorted by (class, id) and the resource list names each class once
        for pair in p.tables.methods.windows(2) {
            assert!((pair[0].class, pair[0].id) < (pair[1].class, pair[1].id));
        }
        for (i, r) in p.tables.resources.iter().enumerate() {
            assert!(p.tables.resources[..i].iter().all(|q| q.class != r.class));
        }
        let l = &p.layout;
        assert!(l.rm.channel_alloc.user_end <= l.rm.channel_alloc.bytes);
        assert!(l.rm.gr_get_info_v2_route < l.rm.gr_get_info_v2_bytes);
        assert!(l.queue.element_size_min <= l.queue.element_size_max);
        assert!(!p.class_db.is_empty());
        assert!(p.uvm.routes.iter().all(|r| r.status + 4 <= r.size));
        assert!(p.major() >= 615, "{}", p.version);
        assert_eq!(p.open_items, 0, "{}", p.version);
    }
}

/// The 615.71.09 profile carries exactly the values the 615 port had as hand-checked constants before the profiles
/// (oracle-checked then by `tools/oracle_gsp_615.py`; now extracted by `tools/gmc_facts.py`).
#[test]
fn the_615_profile_equals_the_former_constants() {
    let p = PROFILES
        .iter()
        .find(|p| p.version == "615.71.09")
        .expect("615.71.09 profile");
    let l = &p.layout;
    assert_eq!(
        (
            l.queue.element_hdr_bytes,
            l.queue.element_size_min,
            l.queue.element_size_max,
            l.queue.header_align,
            l.queue.element_align,
            l.queue.command_queue_bytes,
            l.queue.status_queue_bytes
        ),
        (0x18, 4096, 0x1_0000, 4, 12, 0x4_0000, 0x4_0000)
    );
    let a = &l.rm_args;
    assert_eq!(
        [
            a.bytes,
            a.magic,
            a.size,
            a.flags,
            a.mq_flags,
            a.mq_shared_mem_pa,
            a.mq_cmd_queue_offset,
            a.mq_stat_queue_offset,
            a.mq_element_hdr_size,
            a.mq_element_size_min,
            a.mq_element_size_max,
            a.mq_header_align,
            a.mq_element_align,
            a.mq_pte_count,
            a.sr_init,
            a.gpu_instance,
            a.profiler,
            a.sysmem_heap,
            a.rm_state_monitor,
            a.bindata,
            a.vbios_override
        ],
        [184, 0, 4, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 80, 100, 104, 120, 136, 152, 168]
    );
    assert_eq!(
        (
            a.magic_value,
            a.flag_in_pm_transition,
            a.flag_stack_in_dmem,
            a.mq_flag_encryption
        ),
        (0x2050_5347, 1, 2, 1)
    );
    let g = &l.gmc;
    assert_eq!(
        [
            g.max_rpc_size,
            g.gsp_init_max_response,
            g.err_invalid_command_id,
            g.err_request_size_too_large,
            g.err_request_size_too_small,
            g.err_max_response_size_too_small,
            g.err_internal_rm_error
        ],
        [0x10000 - 0x18, 48 * 1024, 0x92, 0x93, 0x94, 0x95, 0x9e]
    );
    let h = &l.hs;
    assert_eq!(
        [
            h.bytes,
            h.imem_phys_addr,
            h.dmem_phys_addr,
            h.ucode_imem_va,
            h.ucode_imem_pa,
            h.ucode_imem_size,
            h.ucode_dmem_va,
            h.ucode_dmem_pa,
            h.ucode_dmem_size,
            h.hs_sig_dmem_addr,
            h.engine_id_mask,
            h.ucode_id,
            h.dmem_va_invalid
        ],
        [80, 0, 8, 32, 36, 40, 44, 48, 52, 56, 60, 64, 0xffff_ffff]
    );
    let r = &l.rm;
    assert_eq!(
        [
            r.kgr_get_info_bytes,
            r.gr_info_index_max_subcontext_count,
            r.device_info_table_bytes,
            r.device_info_entries,
            r.device_info_entry_bytes,
            r.engine_info_type_rm_engine_type,
            r.engine_info_type_runlist,
            r.gr_get_info_v2_bytes,
            r.gr_get_info_v2_route,
            r.gr_info_max_size,
            r.channel_group_alloc_bytes
        ],
        [4032, 0x2c, 3340, 12, 104, 2, 3, 528, 512, 63, 28]
    );
    let c = &r.channel_alloc;
    assert_eq!(
        [
            c.bytes,
            c.user_end,
            c.h_userd_memory,
            c.userd_offset,
            c.engine_type,
            c.cid,
            c.sub_device_id,
            c.instance_mem,
            c.userd_mem,
            c.ramfc_mem,
            c.mthdbuf_mem,
            c.h_phys_channel_group,
            c.internal_flags,
            c.error_notifier_mem,
            c.process_id
        ],
        [
            0x178, 0x98, 0x24, 0x48, 0x88, 0x8c, 0x90, 0x98, 0xb0, 0xc8, 0xe0, 0xf8, 0xfc, 0x100,
            0x130
        ]
    );
    let u = &p.rusd;
    assert_eq!(
        [
            u.shared_data_bytes,
            u.cmd_init,
            u.cmd_set_data_poll,
            u.cmd_get_supported_features,
            u.poll_interval_default_ms,
            u.poll_interval_tesla_ms,
            u.poll_interval_min_ms
        ],
        [3184, 0x2080_0afe, 0x2080_0aff, 0x2080_01ea, 500, 100, 100]
    );
    assert_eq!(p.defaults.imex_channel_count, 2048);
    assert_eq!(p.driver_changelist, 38_888_698);
    assert_eq!(
        p.identity,
        crate::rmapi::abi::Identity {
            driver_version: b"615.71.09",
            driver_version_z: b"615.71.09\0",
            version: b"rel/gpu_drv/r615/r616_69-202",
            version_z: b"rel/gpu_drv/r615/r616_69-202\0",
            branch: b"r616_69",
            title: b"Private r616_69 rel/gpu_drv/r615/r616_69-202 unknown",
            title_z: b"Private r616_69 rel/gpu_drv/r615/r616_69-202 unknown\0",
            changelist: 0,
            official_changelist: 0x0251_64fa,
        }
    );
    assert_eq!(p.firmware.gsp_ga10x, b"nvidia/615.71.09/gsp_ga10x.bin\0");
    assert_eq!(
        p.firmware.ucodes_ga10x,
        b"nvidia/615.71.09/ucodes_ga10x.bin\0"
    );
}
