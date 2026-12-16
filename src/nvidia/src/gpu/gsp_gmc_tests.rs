//! Replays `tools/oracle_gmcapi_615.py` on the GMCAPI functions of `gsp_gmc.rs` and compares the log with NVIDIA's
//! compiled 615.71.09 `gmcapiDispatch`, `gpuSendGmcRpc_KERNEL` and `_kgspRpcDrainOneEvent`
//! (`gsp_615_gmc_vectors.rs`).
extern crate std;

use super::*;
use crate::gpu::gsp_rpc::{
    GmcApiHeader, GMCAPI_HEADER_BYTES, GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE,
};
use crate::profile::gmc_keys::gmcapi::FLAGS_FIRE_AND_FORGET;
use std::format;
use std::string::String;
use std::vec::Vec;

#[allow(dead_code)]
pub(super) enum GmcStep {
    Event {
        command: u32,
        size: usize,
    },
    Request {
        command: u32,
        sequence: u32,
        size: u32,
        max_response: u32,
        status: u32,
        answer_size: u32,
    },
    Drain {
        nvdm_type: u8,
        word: u32,
        sequence: u32,
        expected_func: u32,
        expected_sequence: u32,
    },
}

mod vectors {
    use super::GmcStep;
    include!("../profile/v615_71_09/vectors/gmcapi.rs");
}

const NV_WARN_MORE_PROCESSING_REQUIRED: u32 = 0x10005;

fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `gmcapiCommand(pGpu, command, data, size, NULL, NULL)` as the reference harness logs it.
fn event(log: &mut Vec<String>, command: u32, data: &[u8]) -> u32 {
    match check_gmc_event(command, data) {
        Ok(GmcEvent::ExecHsBinary(_)) | Ok(GmcEvent::Kernel(_)) => {
            log.push(format!("H {command} {}", data.len()));
            0
        }
        Ok(GmcEvent::Physical(e)) => {
            let sync = u32::from(e.flags & FLAGS_FIRE_AND_FORGET == 0);
            log.push(format!("RPC {command} {} {sync}", data.len()));
            0
        }
        Err(s) => {
            if s == gmc::err_internal_rm_error() {
                log.push(String::from("ASSERT"));
            }
            s
        }
    }
}

#[test]
fn gmcapi_matches_reference_trace() {
    let mut data = std::vec![0u8; 0x10000];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(13).wrapping_add(5) as u8;
    }
    let mut buf = std::vec![0u8; 0x10000];
    let mut log: Vec<String> = Vec::new();
    for step in vectors::SCRIPT {
        match *step {
            GmcStep::Event { command, size } => replay_event(&mut log, &data, command, size),
            GmcStep::Request {
                command,
                sequence,
                size,
                max_response,
                status,
                answer_size,
            } => {
                log.push(format!("request {command:#x} {sequence} {size}"));
                // the caller places the request data behind the header (`portMemCopy(pRpcHdr->data, ...)`)
                let n = (size as usize).min(buf.len() - GMCAPI_HEADER_BYTES);
                buf[GMCAPI_HEADER_BYTES..GMCAPI_HEADER_BYTES + n].copy_from_slice(&data[..n]);
                match stage_gmc_request(&mut buf, command, sequence, size, max_response) {
                    Err(s) => {
                        log.push(String::from("ASSERT"));
                        log.push(format!("-> {s} {max_response} {size} 0"));
                    }
                    Ok(len) => {
                        log.push(format!("SEND 38 {len} 1 {}", fnv(&buf[..len as usize])));
                        // GSP-RM's answer, as the fake kgspSendRpc writes it
                        GmcApiHeader::response(command, answer_size, u64::from(sequence), status)
                            .encode(&mut buf)
                            .unwrap();
                        match finish_gmc_response(&buf, max_response) {
                            Err(s) => {
                                log.push(String::from("ASSERT"));
                                log.push(format!("-> {s} {max_response} {size} {sequence}"));
                            }
                            Ok((st, sz)) => {
                                assert_eq!(st, status);
                                assert_eq!(sz, if status == 0 { answer_size } else { 0 });
                                log.push(format!("-> 0 {st} {answer_size} {sequence}"));
                            }
                        }
                    }
                }
            }
            GmcStep::Drain {
                nvdm_type,
                word,
                sequence,
                expected_func,
                expected_sequence,
            } => replay_drain(
                &mut log,
                &mut buf,
                nvdm_type,
                word,
                sequence,
                expected_func,
                expected_sequence,
            ),
        }
    }
    assert_eq!(log.len(), vectors::TRACE.len(), "trace length");
    for (i, (got, want)) in log.iter().zip(vectors::TRACE.iter()).enumerate() {
        assert_eq!(got, want, "trace line {i}");
    }
}

/// One `GmcStep::Event` as the reference harness logs it.
fn replay_event(log: &mut Vec<String>, data: &[u8], command: u32, size: usize) {
    log.push(format!("event {command:#x} {size}"));
    let r = event(log, command, &data[..size]);
    log.push(format!("-> {r}"));
}

/// One `GmcStep::Drain` (`_kgspRpcDrainOneEvent` on a record of `nvdm_type`) as the reference harness logs it.
fn replay_drain(
    log: &mut Vec<String>,
    buf: &mut [u8],
    nvdm_type: u8,
    word: u32,
    sequence: u32,
    expected_func: u32,
    expected_sequence: u32,
) {
    log.push(format!(
        "drain {nvdm_type:#x} {word:#x} {sequence} {expected_func:#x} {expected_sequence}"
    ));
    buf[..64].fill(0);
    if nvdm_type == crate::gpu::gsp_rpc::NVDM_TYPE_RM_RPC {
        buf[12..16].copy_from_slice(&word.to_le_bytes());
        buf[24..28].copy_from_slice(&sequence.to_le_bytes());
    } else {
        buf[0..4].copy_from_slice(&word.to_le_bytes());
        buf[4..8].copy_from_slice(&24u32.to_le_bytes());
        buf[8..16].copy_from_slice(&u64::from(sequence).to_le_bytes());
    }
    let r = match classify_status_record(nvdm_type, buf, expected_func, expected_sequence) {
        StatusRecord::Awaited => {
            if nvdm_type == crate::gpu::gsp_rpc::NVDM_TYPE_GMCAPI
                && word & GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE == 0
            {
                log.push(String::from("ASSERT")); // NV_ASSERT(command & ..._RESPONSE)
            }
            NV_WARN_MORE_PROCESSING_REQUIRED
        }
        StatusRecord::RpcEvent { function, sequence } => {
            log.push(format!("EV {function} {sequence}"));
            0
        }
        StatusRecord::GmcEvent { command, size } => {
            let payload = buf[GMCAPI_HEADER_BYTES..GMCAPI_HEADER_BYTES + size as usize].to_vec();
            event(log, command, &payload);
            0 // a failed event is only logged
        }
        StatusRecord::OversizedGmcEvent { .. } | StatusRecord::Ignored => 0,
    };
    log.push(format!("-> {r}"));
}

/// One `GmcStep::Request` replayed against `stage_gmc_request` and `finish_gmc_response`.
/// `ctx_shape` matches `tools/oracle_gmc_gmcapi.py`: 615 passes `GMCAPI_HEADER` directly (4-field
/// result line `-> <ret> <hdr.status> <hdr.size> <hdr.seq>`); 620+ passes `GMCAPI_CONTEXT` and
/// clears the message buffer first (5-field line `-> <ret> <outParamSize> <hdr.status> <hdr.size> <hdr.seq>`).
#[allow(clippy::too_many_arguments)]
fn replay_request(
    log: &mut Vec<String>,
    data: &[u8],
    buf: &mut [u8],
    ctx_shape: bool,
    command: u32,
    sequence: u32,
    size: u32,
    max_response: u32,
    status: u32,
    answer_size: u32,
) {
    log.push(format!("request {command:#x} {sequence} {size}"));
    if ctx_shape {
        buf[..GMCAPI_HEADER_BYTES].fill(0);
    }
    let n = (size as usize).min(buf.len() - GMCAPI_HEADER_BYTES);
    buf[GMCAPI_HEADER_BYTES..GMCAPI_HEADER_BYTES + n].copy_from_slice(&data[..n]);
    match stage_gmc_request(buf, command, sequence, size, max_response) {
        Err(s) => {
            log.push(String::from("ASSERT"));
            if ctx_shape {
                log.push(format!("-> {s} 0 0 0 0"));
            } else {
                log.push(format!("-> {s} {max_response} {size} 0"));
            }
        }
        Ok(len) => {
            log.push(format!("SEND 38 {len} 1 {}", fnv(&buf[..len as usize])));
            // GSP-RM's answer, as the fake kgspSendRpc writes it
            GmcApiHeader::response(command, answer_size, u64::from(sequence), status)
                .encode(buf)
                .unwrap();
            match finish_gmc_response(buf, max_response) {
                Err(s) => {
                    log.push(String::from("ASSERT"));
                    if ctx_shape {
                        log.push(format!("-> {s} 0 {status} {answer_size} {sequence}"));
                    } else {
                        log.push(format!("-> {s} {max_response} {size} {sequence}"));
                    }
                }
                Ok((st, sz)) => {
                    assert_eq!(st, status);
                    assert_eq!(sz, if status == 0 { answer_size } else { 0 });
                    if ctx_shape {
                        log.push(format!("-> {st} {sz} {status} {answer_size} {sequence}"));
                    } else {
                        log.push(format!("-> 0 {st} {answer_size} {sequence}"));
                    }
                }
            }
        }
    }
}

/// Every step (`Event`, `Request`, and `Drain`) of every profile's `vectors/gmcapi.rs`, replayed
/// under that profile (its GMCAPI table, NVKV keys, and 615 vs 620+ `gpuSendGmcRpc_KERNEL` shape).
#[test]
fn gmcapi_events_and_drains_match_every_profile() {
    macro_rules! gmcapi_vectors {
        ($($m:ident),*) => {
            $(mod $m {
                use super::GmcStep;
                include!(concat!("../profile/", stringify!($m), "/vectors/gmcapi.rs"));
            })*
            const GMCAPI_PROFILES: &[(&crate::profile::DriverProfile, &[GmcStep], &[&str])] =
                &[$((&crate::profile::$m::PROFILE, $m::SCRIPT, $m::TRACE)),*];
        };
    }
    crate::profile::with_profiles!(gmcapi_vectors);
    let mut data = std::vec![0u8; 0x10000];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u32).wrapping_mul(13).wrapping_add(5) as u8;
    }
    let mut buf = std::vec![0u8; 0x10000];
    for &(profile, script, trace) in GMCAPI_PROFILES {
        crate::profile::set_thread_override(Some(Some(profile)));
        // 615 uses the 4-field GMCAPI_HEADER request log; 620+ uses the 5-field GMCAPI_CONTEXT log.
        let ctx_shape = !profile.version.starts_with("615.");
        // the trace split per step: each step's lines start with its own "event" / "request" / "drain" line
        let mut segments: Vec<Vec<&str>> = Vec::new();
        for &line in trace {
            if line.starts_with("event ")
                || line.starts_with("request ")
                || line.starts_with("drain ")
            {
                segments.push(Vec::new());
            }
            segments
                .last_mut()
                .expect("trace starts with a step")
                .push(line);
        }
        assert_eq!(segments.len(), script.len(), "{}: steps", profile.version);
        for (i, (step, want)) in script.iter().zip(segments.iter()).enumerate() {
            let mut log: Vec<String> = Vec::new();
            match *step {
                GmcStep::Event { command, size } => replay_event(&mut log, &data, command, size),
                GmcStep::Request {
                    command,
                    sequence,
                    size,
                    max_response,
                    status,
                    answer_size,
                } => replay_request(
                    &mut log,
                    &data,
                    &mut buf,
                    ctx_shape,
                    command,
                    sequence,
                    size,
                    max_response,
                    status,
                    answer_size,
                ),
                GmcStep::Drain {
                    nvdm_type,
                    word,
                    sequence,
                    expected_func,
                    expected_sequence,
                } => replay_drain(
                    &mut log,
                    &mut buf,
                    nvdm_type,
                    word,
                    sequence,
                    expected_func,
                    expected_sequence,
                ),
            }
            assert_eq!(log, *want, "{}: step {i}", profile.version);
        }
    }
    crate::profile::set_thread_override(None);
}

#[test]
fn gmcapi_620_commands_dispatch_and_codecs() {
    use crate::gpu::gsp_rpc::gmcapi_cmd;

    // 615.71.09 does not have the 4 new 620 commands, and its gpuSendGmcRpc_KERNEL does NOT
    // reject max_response_size above max_payload (0xffc0).
    crate::profile::set_thread_override(Some(Some(&crate::profile::v615_71_09::PROFILE)));
    for cmd in [
        gmcapi_cmd::SCHED_RC_DONE,
        gmcapi_cmd::SCHED_RC_RECOVER_RUNLIST,
        gmcapi_cmd::GR_GET_GOLDEN_CTX_IMAGE_INFO,
        gmcapi_cmd::GR_COPY_GOLDEN_CTX_IMAGE,
    ] {
        assert_eq!(
            check_gmc_request(cmd, 4, 24),
            Err(gmc::err_invalid_command_id())
        );
    }
    let max_pay_615 = gmc::max_rpc_size() - GMCAPI_HEADER_BYTES as u32;
    let mut buf_615 = std::vec![0u8; 0x100];
    assert_eq!(
        stage_gmc_request(&mut buf_615, gmcapi_cmd::GSP_INIT, 1, 64, max_pay_615 + 1),
        Ok(64 + GMCAPI_HEADER_BYTES as u32)
    );
    assert!(check_gmc_request(gmcapi_cmd::GSP_INIT, 64, max_pay_615 + 1).is_ok());

    // 620.85.02 and 621.73.03 include all 4 GMCAPI_PHYSICAL commands with exact sizes.
    for profile in [
        &crate::profile::v620_85_02::PROFILE,
        &crate::profile::v621_73_03::PROFILE,
    ] {
        crate::profile::set_thread_override(Some(Some(profile)));
        let max_pay = gmc::max_rpc_size() - GMCAPI_HEADER_BYTES as u32;

        // 0x30002 SCHED_RC_DONE and 0x30003 SCHED_RC_RECOVER_RUNLIST: 4 B request, 0 B response.
        for cmd in [
            gmcapi_cmd::SCHED_RC_DONE,
            gmcapi_cmd::SCHED_RC_RECOVER_RUNLIST,
        ] {
            assert_eq!(
                check_gmc_request(cmd, 3, 0),
                Err(gmc::err_request_size_too_small())
            );
            let e = check_gmc_request(cmd, 4, 0).unwrap();
            assert!(!e.kernel);
            assert_eq!(e.request_size, 4);
            assert_eq!(e.response_size, 0);
            assert_eq!(e.flags, 0);
            assert_eq!(
                check_gmc_request(cmd, max_pay + 1, 0),
                Err(gmc::err_request_size_too_large())
            );
        }

        // 0x50001 GR_GET_GOLDEN_CTX_IMAGE_INFO: 0 B request, 24 B response.
        assert_eq!(
            check_gmc_request(gmcapi_cmd::GR_GET_GOLDEN_CTX_IMAGE_INFO, 0, 23),
            Err(gmc::err_max_response_size_too_small())
        );
        let e = check_gmc_request(gmcapi_cmd::GR_GET_GOLDEN_CTX_IMAGE_INFO, 0, 24).unwrap();
        assert!(!e.kernel);
        assert_eq!(e.request_size, 0);
        assert_eq!(e.response_size, 24);
        assert_eq!(
            check_gmc_request(gmcapi_cmd::GR_GET_GOLDEN_CTX_IMAGE_INFO, 0, max_pay + 1),
            Err(gmc::err_request_size_too_large())
        );

        // 0x50002 GR_COPY_GOLDEN_CTX_IMAGE: DYNAMIC request, 0 B response.
        let e = check_gmc_request(gmcapi_cmd::GR_COPY_GOLDEN_CTX_IMAGE, 0, 0).unwrap();
        assert!(!e.kernel);
        assert_eq!(e.request_size, crate::profile::gmc_keys::gmcapi::DYNAMIC);
        assert_eq!(e.response_size, 0);
        assert!(check_gmc_request(gmcapi_cmd::GR_COPY_GOLDEN_CTX_IMAGE, max_pay, 0).is_ok());
        assert_eq!(
            check_gmc_request(gmcapi_cmd::GR_COPY_GOLDEN_CTX_IMAGE, max_pay + 1, 0),
            Err(gmc::err_request_size_too_large())
        );

        // stage_gmc_request enforces max_response_size <= max_payload (620 gpuSendGmcRpc_KERNEL).
        let mut buf = std::vec![0u8; 0x100];
        assert!(stage_gmc_request(&mut buf, gmcapi_cmd::GSP_INIT, 1, 64, max_pay).is_ok());
        assert_eq!(
            stage_gmc_request(&mut buf, gmcapi_cmd::GSP_INIT, 1, 64, max_pay + 1),
            Err(gmc::err_request_size_too_large())
        );
    }
    crate::profile::set_thread_override(None);

    // Typed wire codecs for the 4 commands.
    let rc = SchedRcParams { runlist_id: 7 };
    let mut raw4 = [0u8; 4];
    assert_eq!(rc.encode(&mut raw4), Some(4));
    assert_eq!(SchedRcParams::decode(&raw4), Some(rc));
    assert_eq!(SchedRcParams::decode(&raw4[..3]), None);

    let info = GrGoldenCtxImageInfo {
        image_size: 0x19_6000,
        page_size: 0x1000,
        flags: 0,
        image_count: 2,
        reserved: [0, 0],
    };
    let mut raw24 = [0u8; 24];
    assert_eq!(info.encode(&mut raw24), Some(24));
    assert_eq!(GrGoldenCtxImageInfo::decode(&raw24), Some(info));
    assert_eq!(GrGoldenCtxImageInfo::decode(&raw24[..23]), None);

    let pages = [0x1000_0000u64, 0x1000_1000, 0x2000_0000];
    let copy_req = GrCopyGoldenCtxParams {
        dst_aperture: gr_copy_keys::DST_APERTURE_FBMEM,
        page_size: 0x1000,
        flags: gr_copy_keys::FLAGS_NONE,
        image_index: 1,
        page_addresses: &pages,
    };
    // 4 imm32 items (4 * 8 B) + 1 array64 of 3 addresses (8 B hdr + 3 * 8 B) = 64 bytes exact.
    // Must return 64 (words written * 8), never buffer capacity, even with non-zero trailing bytes.
    let mut exact_buf = [0xaau8; 64];
    assert_eq!(
        encode_gr_copy_golden_ctx_image(&copy_req, &mut exact_buf),
        Some(64)
    );
    assert_eq!(
        encode_gr_copy_golden_ctx_image(&copy_req, &mut exact_buf[..63]),
        None
    );
    let mut kv_buf = std::vec![0xaau8; 256];
    let bytes = encode_gr_copy_golden_ctx_image(&copy_req, &mut kv_buf).unwrap();
    assert_eq!(bytes, 64);
    assert_eq!(&kv_buf[..64], &exact_buf[..]);
    let mut seen_aperture = 0u32;
    let mut seen_page_size = 0u32;
    let mut seen_image_index = 0u32;
    let mut seen_pages = Vec::new();
    crate::gpu::nvkv::decode(&kv_buf[..bytes], (bytes / 8) as u64, |it| {
        match (it.key, it.value) {
            (gr_copy_keys::DST_APERTURE, crate::gpu::nvkv::Value::U32(v)) => seen_aperture = v,
            (gr_copy_keys::PAGE_SIZE, crate::gpu::nvkv::Value::U32(v)) => seen_page_size = v,
            (gr_copy_keys::IMAGE_INDEX, crate::gpu::nvkv::Value::U32(v)) => seen_image_index = v,
            (gr_copy_keys::PAGE_ADDRESSES, crate::gpu::nvkv::Value::Array64(raw)) => {
                for &chunk in raw.as_chunks::<8>().0 {
                    seen_pages.push(u64::from_le_bytes(chunk));
                }
            }
            _ => {}
        }
        true
    })
    .unwrap();
    assert_eq!(seen_aperture, gr_copy_keys::DST_APERTURE_FBMEM);
    assert_eq!(seen_page_size, 0x1000);
    assert_eq!(seen_image_index, 1);
    assert_eq!(seen_pages, pages);

    // Oversized page list (> PAGE_ADDRESSES_MAX_COUNT) is rejected cleanly.
    let too_many = std::vec![0u64; gr_copy_keys::PAGE_ADDRESSES_MAX_COUNT + 1];
    let bad = GrCopyGoldenCtxParams {
        page_addresses: &too_many,
        ..copy_req
    };
    assert_eq!(encode_gr_copy_golden_ctx_image(&bad, &mut kv_buf), None);
}

#[test]
fn hs_binary_params_decode() {
    let mut b = std::vec![0u8; hs_params::bytes()];
    for (i, x) in b.iter_mut().enumerate() {
        *x = i as u8;
    }
    let p = HsBinaryParams::decode(&b).unwrap();
    assert_eq!(p.imem_phys_addr, 0x0706_0504_0302_0100);
    assert_eq!(p.dmem_phys_addr, 0x0f0e_0d0c_0b0a_0908);
    assert_eq!(p.ucode_imem_va, 0x2322_2120);
    assert_eq!(p.ucode_id, 0x4342_4140);
    assert_eq!(HsBinaryParams::decode(&b[..79]), None);
}

mod hs_vectors {
    include!("../profile/v615_71_09/vectors/hs_binary.rs");
}

/// The reference harness's register file, DMA queue pattern and composite steps.
struct HsLog {
    regs: Vec<u32>,
    mode: &'static str,
    dma_reads: u32,
    fail: &'static str,
    log: Vec<String>,
}

impl HsLog {
    fn op(&mut self, name: &str) -> core::result::Result<(), u32> {
        self.log.push(String::from(name));
        if self.fail == name {
            Err(0x65) // NV_ERR_TIMEOUT
        } else {
            Ok(())
        }
    }
}

impl HsFalconIo for HsLog {
    fn rd(&mut self, a: u32) -> u32 {
        let mut v = self.regs[((a - 0x110000) / 4) as usize];
        if a == hs_regs::DMATRFCMD {
            self.dma_reads += 1;
            v = match self.mode {
                "idle" => 2,
                "busy2" if self.dma_reads.is_multiple_of(3) => 2,
                "busy2" => 1,
                _ => 1,
            };
        }
        self.log.push(format!("R {a} {v}"));
        v
    }
    fn wr(&mut self, a: u32, v: u32) {
        self.log.push(format!("W {a} {v}"));
        self.regs[((a - 0x110000) / 4) as usize] = v;
    }
    fn poll(&mut self, addr: u32, mask: u32, value: u32) -> core::result::Result<(), u32> {
        for _ in 0..3 {
            if self.rd(addr) & mask == value {
                return Ok(());
            }
        }
        Err(0x65)
    }
    fn wait_processor_suspend(&mut self) -> core::result::Result<(), u32> {
        self.op("SUSPEND")
    }
    fn falcon_reset(&mut self) -> core::result::Result<(), u32> {
        self.op("RESET")
    }
    fn start_cpu(&mut self) {
        let _ = self.op("START");
    }
    fn wait_for_halt(&mut self) -> core::result::Result<(), u32> {
        self.op("HALT")
    }
    fn core_resume(&mut self) -> core::result::Result<(), u32> {
        self.op("RESUME")
    }
}

#[test]
fn exec_hs_binary_matches_reference_trace() {
    let mut io = HsLog {
        regs: std::vec![0; 0x4000],
        mode: "idle",
        dma_reads: 0,
        fail: "",
        log: Vec::new(),
    };
    for &(name, p, fail, mode) in hs_vectors::CASES {
        io.regs.fill(0);
        io.regs[0x600 / 4] = 0xffff_ffff;
        io.regs[0x624 / 4] = 0x5a5a_5a5a;
        io.mode = mode;
        io.dma_reads = 0;
        io.fail = fail;
        io.log.push(format!("case {name}"));
        let params = HsBinaryParams {
            imem_phys_addr: p[0],
            dmem_phys_addr: p[1],
            ucode_imem_va: p[2] as u32,
            ucode_imem_pa: p[3] as u32,
            ucode_imem_size: p[4] as u32,
            ucode_dmem_va: p[5] as u32,
            ucode_dmem_pa: p[6] as u32,
            ucode_dmem_size: p[7] as u32,
            hs_sig_dmem_addr: p[8] as u32,
            engine_id_mask: p[9] as u32,
            ucode_id: p[10] as u32,
        };
        let r = exec_hs_binary(&mut io, &params);
        io.log.push(format!("-> {}", r.err().unwrap_or(0)));
    }
    assert_eq!(io.log.len(), hs_vectors::TRACE.len(), "trace length");
    for (i, (got, want)) in io.log.iter().zip(hs_vectors::TRACE.iter()).enumerate() {
        assert_eq!(got, want, "trace line {i}");
    }
}

#[test]
fn gmc_response_data_must_fit_its_record() {
    use crate::gpu::gsp_rpc::{GmcApiHeader, GMCAPI_HEADER_BYTES};
    let record = |size: u32, status: u32, data: usize| {
        let mut b = std::vec![0u8; GMCAPI_HEADER_BYTES + data];
        GmcApiHeader::response(0x0102, size, 7, status)
            .encode(&mut b)
            .unwrap();
        b
    };
    // data that the record holds: accepted, as before
    assert_eq!(
        finish_gmc_response(&record(0x40, 0, 0x40), 0x100),
        Ok((0, 0x40))
    );
    // more data declared than the record holds (within the requested limit): refused
    assert_eq!(
        finish_gmc_response(&record(0x41, 0, 0x40), 0x100),
        Err(gmc::err_internal_rm_error())
    );
    // the requested limit stays its own check, even when the record would hold the data
    assert_eq!(
        finish_gmc_response(&record(0x80, 0, 0x80), 0x40),
        Err(gmc::err_internal_rm_error())
    );
    // a failed command carries no data: its declared size is not read
    assert_eq!(
        finish_gmc_response(&record(0x41, 0x1f, 0), 0x100),
        Ok((0x1f, 0))
    );
}

#[test]
fn exec_hs_binary_refuses_oversized_transfers_before_touching_the_falcon() {
    let base = HsBinaryParams {
        imem_phys_addr: 0x1_2345_6700,
        dmem_phys_addr: 0x1_2345_9a00,
        ucode_imem_va: 0x100,
        ucode_imem_pa: 0,
        ucode_imem_size: 0x400,
        ucode_dmem_va: 0,
        ucode_dmem_pa: 0,
        ucode_dmem_size: 0x200,
        hs_sig_dmem_addr: 0x10,
        engine_id_mask: 0x4,
        ucode_id: 0x9,
    };
    let limit = 16u32 << 20;
    for (imem, dmem, refused) in [
        (limit + 1, 0x200, true),
        (0x400, limit + 1, true),
        (u32::MAX, u32::MAX, true),
        (limit, limit, false),
    ] {
        let mut io = HsLog {
            regs: std::vec![0; 0x4000],
            mode: "idle",
            dma_reads: 0,
            fail: "",
            log: Vec::new(),
        };
        io.regs[0x600 / 4] = 0xffff_ffff;
        let p = HsBinaryParams {
            ucode_imem_size: imem,
            ucode_dmem_size: dmem,
            ..base
        };
        let r = exec_hs_binary(&mut io, &p);
        if refused {
            assert_eq!(r, Err(0x1f), "imem {imem:#x} dmem {dmem:#x}");
            // no suspend wait, no reset, no register access at all
            assert!(
                io.log.is_empty(),
                "imem {imem:#x} dmem {dmem:#x}: {:?}",
                io.log
            );
        } else {
            assert_eq!(io.log.first().map(String::as_str), Some("SUSPEND"));
        }
    }
}

#[test]
fn static_info_clear_is_zero() {
    // every field set to a non-zero value, then cleared: must equal the all-zero value field for field. One struct
    // literal without `..`: a field added to StaticInfo breaks this test until it is given a non-zero value here.
    let region = FbRegion {
        base: 1,
        limit: 1,
        reserved: 1,
        performance: 1,
        tag: 1,
        support_compressed: true,
        support_iso: true,
        protected: true,
    };
    let mut s = StaticInfo {
        gpu_name: [1; 64],
        gpu_short_name: [1; 64],
        gid: [1; 256],
        sku_board_id: 1,
        sku_config_version: 1,
        sku_business_cycle: 1,
        chip_sku: [1; 9],
        chip_sku_mod: [1; 5],
        project: [1; 5],
        project_sku: [1; 5],
        project_sku_mod: [1; 2],
        cdp: [1; 6],
        chip_sub_rev: 1,
        emulation_rev1: 1,
        internal_client: 1,
        internal_device: 1,
        internal_subdevice: 1,
        num_fb_regions: 1,
        fb_regions: [region; FB_REGION_MAX],
        rtd3_gc6_total_board_power: 1,
        rtd3_gc6_perst_delay: 1,
        fb_length: 1,
        sriov_max_gfid: 1,
        sriov_bar_size: [1; 3],
        bar1_pde_base: 1,
        bar2_pde_base: 1,
        ecid: [1; 2],
        vmmu_segment_size: 1,
        pdi: 1,
        pdi_valid: true,
        vbios_sub_vendor: 1,
        vbios_sub_device: 1,
        vbios_revision: 1,
        vbios_oem_revision: 1,
        vbios_valid: true,
        non_wpr_heap_offset: 1,
        frts_offset: 1,
        branding: [true; 9],
        power: [true; 4],
        misc: [true; 11],
        engine_caps: [1; 3],
        vgx_version: Some(1),
    };
    s.clear();
    assert_eq!(s, StaticInfo::ZERO);
}

#[test]
fn ucodes_615_fit_one_radix3_table() {
    // ucodes_ga10x.bin of 615.71.09 (58,215,936 bytes, from an installed driver): 14,213 pages, 28 level-2 pages,
    // one table; a 2 MiB-chunked allocator would need 28 runs for it, and 13 for the GSP image (27,043,992 bytes)
    let r = crate::gpu::ga10x_gsp::Radix3::new(58_215_936).unwrap();
    assert_eq!(
        (r.image_pages, r.l2_pages, r.table_bytes()),
        (14_213, 28, 30 * 4096)
    );
    assert_eq!(58_215_936u64.div_ceil(2 << 20), 28);
    assert_eq!(27_043_992u64.div_ceil(2 << 20), 13);
}

#[test]
fn static_info_for_ga10x_matches_the_580_parser() {
    use crate::gpu::ga10x_gsp::{parse_static_info, static_info::*, wr32, wr64, wr8};
    // five regions as on the RTX 4090 (one protected, one reserved part, one empty), handles, caps, binary GID
    let regions: [(u64, u64, u64, bool); 5] = [
        (0, 0x1_ffff_ffff, 0x1000_0000, false),
        (0x2_0000_0000, 0x5_93ff_ffff, 0x2000_0000, false),
        (0x5_9400_0000, 0x5_9f3f_ffff, 0, true),
        (0x5_9f40_0000, 0x5_9f3f_ffff, 0, false),
        (0x10, 0x20, 0, false),
    ];
    let mut s = StaticInfo::ZERO;
    let mut b = std::vec![0u8; BYTES];
    s.num_fb_regions = regions.len() as u32;
    wr32(&mut b, FB_REGIONS, regions.len() as u32).unwrap();
    for (i, &(base, limit, reserved, protected)) in regions.iter().enumerate() {
        s.fb_regions[i] = FbRegion {
            base,
            limit,
            reserved,
            protected,
            ..s.fb_regions[i]
        };
        let e = FB_REGIONS + 8 + i * FB_REGION_BYTES;
        wr64(&mut b, e, base).unwrap();
        wr64(&mut b, e + 8, limit).unwrap();
        wr64(&mut b, e + 16, reserved).unwrap();
        wr8(&mut b, e + 0x1e, u8::from(protected)).unwrap();
    }
    s.fb_length = 0x5_9f40_0000;
    s.bar1_pde_base = 0x5_9376_d000;
    s.bar2_pde_base = 0x5_9549_2000;
    s.internal_client = 0xc200_0007;
    s.internal_device = 0xabcd_0080;
    s.internal_subdevice = 0xabcd_2080;
    s.engine_caps = [0x3008_3e02, 0x80044, 0];
    s.misc[7] = true;
    for (i, v) in s.gid[..16].iter_mut().enumerate() {
        *v = 0xa0 + i as u8;
    }
    wr64(&mut b, FB_LENGTH, s.fb_length).unwrap();
    wr64(&mut b, BAR1_PDE, s.bar1_pde_base).unwrap();
    wr64(&mut b, BAR2_PDE, s.bar2_pde_base).unwrap();
    wr8(&mut b, SPLIT_VAS, 1).unwrap();
    wr32(&mut b, INTERNAL_CLIENT, s.internal_client).unwrap();
    wr32(&mut b, INTERNAL_DEVICE, s.internal_device).unwrap();
    wr32(&mut b, INTERNAL_SUBDEVICE, s.internal_subdevice).unwrap();
    for (i, c) in s.engine_caps.iter().enumerate() {
        wr32(&mut b, ENGINE_CAPS + 4 * i, *c).unwrap();
    }
    wr32(&mut b, GID + 8, 16).unwrap();
    b[GID + 12..GID + 28].copy_from_slice(&s.gid[..16]);
    let mut want = parse_static_info(&b).unwrap();
    // the 615 path adds the stock CPU-RM heap size of the region table, which the 580 parser does not know
    want.pma = crate::gpu::fb_heap_gmc::PmaRegions::of(&s.fb_regions[..s.num_fb_regions as usize])
        .unwrap();
    assert_ne!(want.pma.total(0, 0), 0);
    assert_eq!(static_info_for_ga10x(&s), Some(want));
    assert_eq!(want.heap_base, 0x2_0000_0000);
    // the 580 layout: bIsMobile 0x674 (kgspInitRm reads +0x674 into PDB_PROP_GPU_IS_MOBILE)
    assert!(!want.is_mobile);
    wr8(&mut b, IS_MOBILE, 1).unwrap();
    assert!(parse_static_info(&b).unwrap().is_mobile);
    // the Tesla branding (BRANDING bit 4) sets the RUSD default poll interval
    s.branding[4] = true;
    assert!(static_info_for_ga10x(&s).unwrap().is_tesla);
    s.branding = [true; 9];
    s.branding[4] = false;
    assert!(!static_info_for_ga10x(&s).unwrap().is_tesla);
    // BRANDING bit 6 (`bIsMobile`) is the MOBILE bit of the GPU id info; all-true but bit 6 clear is not mobile
    assert!(static_info_for_ga10x(&s).unwrap().is_mobile);
    s.branding[6] = false;
    assert!(!static_info_for_ga10x(&s).unwrap().is_mobile);
    // GC6 / GC-OFF: the 580 bytes 0x675 / 0x677 / 0x678 and POWER_FEATURES bits 0 / 2 / 3 (bit 1 and 0x676 are GC8)
    let gcx = |b: &[u8]| parse_static_info(b).unwrap().gcx;
    assert_eq!(gcx(&b), Default::default());
    wr8(&mut b, 0x676, 1).unwrap();
    assert!(!gcx(&b).gc6() && !gcx(&b).gcoff());
    wr8(&mut b, GC6_RTD3, 1).unwrap();
    assert!(gcx(&b).gc6() && !gcx(&b).gcoff());
    wr8(&mut b, GCOFF_LEGACY, 1).unwrap();
    assert!(gcx(&b).gcoff() && !gcx(&b).gcoff_rtd3);
    wr8(&mut b, GCOFF_LEGACY, 0).unwrap();
    wr8(&mut b, GCOFF_RTD3, 1).unwrap();
    assert!(gcx(&b).gcoff() && !gcx(&b).gcoff_legacy);
    s.power = [false, true, false, false];
    assert_eq!(static_info_for_ga10x(&s).unwrap().gcx, Default::default());
    s.power = [true, false, false, true];
    let g = static_info_for_ga10x(&s).unwrap().gcx;
    assert!(g.gc6() && g.gcoff() && g.gcoff_legacy && !g.gcoff_rtd3);
    s.power = [false, false, true, false];
    let g = static_info_for_ga10x(&s).unwrap().gcx;
    assert!(!g.gc6() && g.gcoff() && g.gcoff_rtd3);
    // all-zero GID: no UUID; no usable region: refused, as the 580 parser does
    s.gid.fill(0);
    assert_eq!(static_info_for_ga10x(&s).unwrap().uuid, None);
    s.num_fb_regions = 0;
    assert!(static_info_for_ga10x(&s).is_none());
}

#[test]
fn channel_alloc_layouts() {
    use crate::gpu::gsp_gmc::rm_layout::{channel_alloc, sub_device_id_valid, CHANNEL_ALLOC_580};
    // 615 inserts hHandleVASpace at +0x20: +4 up to hUserdMemory[], +8 from the 8-aligned userdOffset on (the
    // 615.71.09 profile, the oldest one, which `channel_alloc` falls back to without an active profile)
    let (a, b) = (CHANNEL_ALLOC_580, channel_alloc());
    assert_eq!((a.bytes, b.bytes), (368, 376));
    assert_eq!(b.h_userd_memory, a.h_userd_memory + 4);
    for (x, y) in [
        (a.userd_offset, b.userd_offset),
        (a.engine_type, b.engine_type),
        (a.cid, b.cid),
        (a.sub_device_id, b.sub_device_id),
        (a.instance_mem, b.instance_mem),
        (a.userd_mem, b.userd_mem),
        (a.ramfc_mem, b.ramfc_mem),
        (a.mthdbuf_mem, b.mthdbuf_mem),
        (a.h_phys_channel_group, b.h_phys_channel_group),
        (a.internal_flags, b.internal_flags),
        (a.error_notifier_mem, b.error_notifier_mem),
        (a.process_id, b.process_id),
        (a.user_end, b.user_end),
    ] {
        assert_eq!(y, x + 8);
    }
    // NVA06F_DMA_SUBDEVICE_MASK 15:4, one-hot
    assert!(sub_device_id_valid(0));
    assert!(sub_device_id_valid(0x1));
    assert!(sub_device_id_valid(0x10));
    assert!(sub_device_id_valid(0x800));
    assert!(!sub_device_id_valid(0x1000));
    assert!(!sub_device_id_valid(0x8000));
    assert!(!sub_device_id_valid(0x3));
    assert!(!sub_device_id_valid(0x30));
    assert!(!sub_device_id_valid(0x1_0000));
}

#[test]
fn gmc_event_data_must_fit_its_record() {
    use crate::gpu::gsp_rpc::{GMCAPI_HEADER_BYTES, NVDM_TYPE_GMCAPI};
    // a GMCAPI request (no response flag) declaring 8 data bytes: dispatched when the record holds them, not when
    // its logical extent ends earlier, however large the staging copy behind it
    let mut rec = std::vec![0u8; GMCAPI_HEADER_BYTES + 8];
    rec[0..4].copy_from_slice(&0x55u32.to_le_bytes());
    rec[4..8].copy_from_slice(&8u32.to_le_bytes());
    assert_eq!(
        classify_status_record(NVDM_TYPE_GMCAPI, &rec, 0, u32::MAX),
        StatusRecord::GmcEvent {
            command: 0x55,
            size: 8
        }
    );
    assert_eq!(
        classify_status_record(
            NVDM_TYPE_GMCAPI,
            &rec[..GMCAPI_HEADER_BYTES + 7],
            0,
            u32::MAX
        ),
        StatusRecord::OversizedGmcEvent {
            command: 0x55,
            size: 8
        }
    );
    rec[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        classify_status_record(NVDM_TYPE_GMCAPI, &rec, 0, u32::MAX),
        StatusRecord::OversizedGmcEvent {
            command: 0x55,
            size: u32::MAX
        }
    );
}

#[test]
fn rm_rpc_record_too_short_for_its_header_is_ignored() {
    use crate::gpu::gsp_rpc::NVDM_TYPE_RM_RPC;
    // function at 12, sequence at 24: a 27-byte record cannot hold them and is dropped, never read past its end
    let mut rec = std::vec![0u8; 28];
    rec[12..16].copy_from_slice(&0x1001u32.to_le_bytes());
    rec[24..28].copy_from_slice(&5u32.to_le_bytes());
    assert_eq!(
        classify_status_record(NVDM_TYPE_RM_RPC, &rec[..27], 0x1001, 5),
        StatusRecord::Ignored
    );
    assert_eq!(
        classify_status_record(NVDM_TYPE_RM_RPC, &rec, 0x1001, 5),
        StatusRecord::Awaited
    );
    assert_eq!(
        classify_status_record(NVDM_TYPE_RM_RPC, &rec, 0x1001, 6),
        StatusRecord::RpcEvent {
            function: 0x1001,
            sequence: 5
        }
    );
}

#[test]
fn reserved_console_size_is_the_stock_console_reservation() {
    // A firmware console's size wins over the VGA default; the RTX 4090's efifb console (1024x768x32) is 0x300000.
    assert_eq!(reserved_console_size(0x30_0000, true), 0x30_0000);
    assert_eq!(reserved_console_size(0x30_0000, false), 0x30_0000);
    // No firmware console: the boot VGA device keeps the 256 KiB of the VGA text modes, any other GPU nothing.
    assert_eq!(reserved_console_size(0, true), 0x4_0000);
    assert_eq!(reserved_console_size(0, false), 0);
    // Rounded up to 64 KiB.
    assert_eq!(reserved_console_size(1, false), 0x1_0000);
    assert_eq!(reserved_console_size(0x1_0001, true), 0x2_0000);
}

#[test]
fn zero_fb_address_region_is_the_hal_default() {
    use crate::gpu::gsp_boot::GspFirmwareChipFamily as F;
    // g_mem_mgr_nvoc.c (615.71.09): TU102..TU117, GA102..GA107, AD102..AD107
    for f in [F::Tu10x, F::Tu11x, F::Ga10x, F::Ad10x] {
        assert!(reserve_zero_fb_addr_as_region(f), "{f:?}");
    }
    for f in [
        F::Null,
        F::Ga100,
        F::Gh100,
        F::Gb10x,
        F::Gb20x,
        F::Gb10y,
        F::Gb20y,
    ] {
        assert!(!reserve_zero_fb_addr_as_region(f), "{f:?}");
    }
}
