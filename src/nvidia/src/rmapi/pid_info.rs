//! `NV2080_CTRL_CMD_GPU_GET_PIDS` (0x2080018d) and `NV2080_CTRL_CMD_GPU_GET_PID_INFO` (0x2080018e): what NVML asks
//! for its process list. Both are the kernel side's own controls (no `ROUTE_TO_PHYSICAL`), as in NVIDIA's open
//! kernel modules 580.178.04: `subdeviceCtrlCmdGpuGetPids_IMPL`, `subdeviceCtrlCmdGpuGetPidInfo_IMPL`
//! (`subdevice_ctrl_gpu_kernel.c`), `gpuGetProcWithObject_IMPL`, `gpuFindClientInfoWithPidIterator_IMPL` and
//! `_gpuCollectMemInfo` (`gpu_rmapi.c`).
//!
//! This module is the parameter side. Which clients hold which objects, and what memory they hold, comes from the
//! caller, which walks its own tables.
use crate::rmapi::memory::VideoShare;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const CMD_GET_PIDS: u32 = 0x2080_018d;
pub const CMD_GET_PID_INFO: u32 = 0x2080_018e;
/// `sizeof(NV2080_CTRL_GPU_GET_PIDS_PARAMS)`: idType, id, pidTblCount, pidTbl[950].
pub const GET_PIDS_PARAMS: usize = 12 + 4 * GET_PIDS_MAX;
/// `sizeof(NV2080_CTRL_GPU_GET_PID_INFO_PARAMS)`: pidInfoListCount, pad, pidInfoList[200].
pub const GET_PID_INFO_PARAMS: usize = 8 + PID_INFO * GET_PID_INFO_MAX;
/// `NV2080_CTRL_GPU_GET_PIDS_MAX_COUNT`.
pub const GET_PIDS_MAX: usize = 950;
/// `NV2080_CTRL_GPU_GET_PID_INFO_MAX_COUNT`.
pub const GET_PID_INFO_MAX: usize = 200;

const CLASS_SUBDEVICE: u32 = 0x2080;
const CLASS_MPS_COMPUTE: u32 = 0x900e;
/// `sizeof(NV2080_CTRL_GPU_PID_INFO)`: pid +0, index +4, result +8, data +16 (48 bytes), smcSubscription +64.
const PID_INFO: usize = 72;
const PID_INFO_DATA: usize = 16;
const PID_INFO_SMC: usize = 64;
/// `NV2080_CTRL_GPU_PID_INFO_INDEX_VIDEO_MEMORY_USAGE`.
const INDEX_VIDEO_MEMORY_USAGE: u32 = 0;
/// `PARTITIONID_INVALID`.
const PARTITION_INVALID: u32 = u32::MAX;

fn get(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
}

fn put(buf: &mut [u8], offset: usize, value: u32) {
    let bytes = value.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        buf[offset + i] = bytes[i];
        i += 1;
    }
}

fn get64(buf: &[u8], offset: usize) -> u64 {
    u64::from(get(buf, offset)) | (u64::from(get(buf, offset + 4)) << 32)
}

fn put64(buf: &mut [u8], offset: usize, value: u64) {
    put(buf, offset, value as u32);
    put(buf, offset + 4, (value >> 32) as u32);
}

/// Which clients `GET_PIDS` wants: those that hold such an object on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PidQuery {
    /// `id == NV20_SUBDEVICE_0`: any client with a subdevice of the GPU.
    Subdevice,
    /// A channel descendant (compute, 3D, copy, ... object) of this external class, on a channel of the GPU.
    ChannelObject(u32),
    /// Clients holding an `MPS_COMPUTE` (`0x900e`) root-child object and a subdevice on the GPU.
    MpsCompute,
    /// vGPU guests (`idType` 1): this driver has none, so no client matches.
    Nothing,
}

/// The query of a `GET_PIDS` request; `INVALID_ARGUMENT` for an `idType` RM does not know.
pub fn pid_query(params: &[u8]) -> Result<PidQuery, NvStatus> {
    if params.len() < GET_PIDS_PARAMS {
        return Err(status::INVALID_PARAM_STRUCT);
    }
    match (get(params, 0), get(params, 4)) {
        (0, CLASS_SUBDEVICE) => Ok(PidQuery::Subdevice),
        (0, CLASS_MPS_COMPUTE) => Ok(PidQuery::MpsCompute),
        (1, _) => Ok(PidQuery::Nothing),
        (0, class) => Ok(PidQuery::ChannelObject(class)),
        _ => Err(status::INVALID_ARGUMENT),
    }
}

/// Adds the process of a matching client to a `GET_PIDS` table that holds `count` entries; a process is listed
/// once, and one without a process id (a kernel client) not at all. Returns the new count; the table is full at
/// [`GET_PIDS_MAX`], where RM stops looking.
pub fn pids_add(params: &mut [u8], count: usize, pid: u32) -> usize {
    if pid == 0 || count >= GET_PIDS_MAX {
        return count;
    }
    let mut i = 0;
    while i < count {
        if get(params, 12 + 4 * i) == pid {
            return count;
        }
        i += 1;
    }
    put(params, 12 + 4 * count, pid);
    count + 1
}

/// `pidTblCount` of a finished `GET_PIDS` answer. Entries past it keep what the caller sent, as in RM.
pub fn pids_finish(params: &mut [u8], count: usize) {
    put(params, 8, count as u32);
}

/// Starts a `GET_PID_INFO` answer: every entry gets no MIG subscription, and for the video-memory index a zeroed
/// usage and the result RM gives (`OK`; `INVALID_ARGUMENT` for pid 0 or another index). Returns the entry count,
/// or the control's status when the count is not `1..=200`.
pub fn pid_info_begin(params: &mut [u8]) -> Result<usize, NvStatus> {
    if params.len() < GET_PID_INFO_PARAMS {
        return Err(status::INVALID_PARAM_STRUCT);
    }
    let count = get(params, 0) as usize;
    if count == 0 || count > GET_PID_INFO_MAX {
        return Err(status::INVALID_ARGUMENT);
    }
    let mut i = 0;
    while i < count {
        let entry = 8 + PID_INFO * i;
        put(params, entry + PID_INFO_SMC, PARTITION_INVALID);
        put(params, entry + PID_INFO_SMC + 4, PARTITION_INVALID);
        let mut result = status::INVALID_ARGUMENT;
        if get(params, entry + 4) == INDEX_VIDEO_MEMORY_USAGE {
            for b in params[entry + PID_INFO_DATA..entry + PID_INFO_SMC].iter_mut() {
                *b = core::hint::black_box(0);
            }
            if get(params, entry) != 0 {
                result = status::OK;
            }
        }
        put(params, entry + 8, result.0);
        i += 1;
    }
    Ok(count)
}

/// Adds one video memory object of a client of process `pid` to every entry of a begun `GET_PID_INFO` answer that
/// asks for that process: `memPrivate`, `memSharedOwned` or `memSharedDuped`. The protected counters stay 0
/// (no confidential computing here).
pub fn pid_info_add(params: &mut [u8], count: usize, pid: u32, bytes: u64, share: VideoShare) {
    if pid == 0 {
        return;
    }
    let field = match share {
        VideoShare::Private => 0,
        VideoShare::Owned => 8,
        VideoShare::Duped => 16,
    };
    let mut i = 0;
    while i < count {
        let entry = 8 + PID_INFO * i;
        if get(params, entry) == pid && get(params, entry + 4) == INDEX_VIDEO_MEMORY_USAGE {
            let at = entry + PID_INFO_DATA + field;
            put64(params, at, get64(params, at).saturating_add(bytes));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    #[test]
    fn sizes_match_the_control_table() {
        // control_table.rs: m(0x4b01b3, 0x2080018d, 0x8, 0, 3812, ..), m(0x4b01b3, 0x2080018e, 0x8, 0, 14408, ..)
        assert_eq!(GET_PIDS_PARAMS, 3812);
        assert_eq!(GET_PID_INFO_PARAMS, 14408);
        let table = |cmd| crate::rmapi::server::control_info(cmd).map(|m| m.param_size as usize);
        assert_eq!(table(CMD_GET_PIDS), Some(GET_PIDS_PARAMS));
        assert_eq!(table(CMD_GET_PID_INFO), Some(GET_PID_INFO_PARAMS));
    }

    fn pids_request(id_type: u32, id: u32) -> vec::Vec<u8> {
        let mut p = vec![0u8; GET_PIDS_PARAMS];
        put(&mut p, 0, id_type);
        put(&mut p, 4, id);
        p
    }

    #[test]
    fn pid_query_follows_id_type_and_class() {
        assert_eq!(pid_query(&pids_request(0, 0x2080)), Ok(PidQuery::Subdevice));
        // AMPERE_COMPUTE_B, as NVML asks on a GA10x GPU
        assert_eq!(
            pid_query(&pids_request(0, 0xc7c0)),
            Ok(PidQuery::ChannelObject(0xc7c0))
        );
        assert_eq!(
            pid_query(&pids_request(0, 0x900e)),
            Ok(PidQuery::MpsCompute)
        );
        assert_eq!(pid_query(&pids_request(1, 0xc7c0)), Ok(PidQuery::Nothing));
        assert_eq!(
            pid_query(&pids_request(2, 0x2080)),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(pid_query(&[0u8; 16]), Err(status::INVALID_PARAM_STRUCT));
    }

    #[test]
    fn pids_are_listed_once_and_kernel_clients_not_at_all() {
        let mut p = pids_request(0, 0x2080);
        let mut n = 0;
        for pid in [4100, 0, 4200, 4100, 4300, 4200] {
            n = pids_add(&mut p, n, pid);
        }
        pids_finish(&mut p, n);
        assert_eq!(get(&p, 8), 3);
        assert_eq!([get(&p, 12), get(&p, 16), get(&p, 20)], [4100, 4200, 4300]);
        // a full table takes no more
        let mut n = 0;
        for pid in 1..=(GET_PIDS_MAX as u32 + 5) {
            n = pids_add(&mut p, n, pid);
        }
        assert_eq!(n, GET_PIDS_MAX);
        assert_eq!(get(&p, 12 + 4 * (GET_PIDS_MAX - 1)), GET_PIDS_MAX as u32);
    }

    fn info_request(entries: &[(u32, u32)]) -> vec::Vec<u8> {
        let mut p = vec![0xa5u8; GET_PID_INFO_PARAMS];
        put(&mut p, 0, entries.len() as u32);
        for (i, &(pid, index)) in entries.iter().enumerate() {
            put(&mut p, 8 + PID_INFO * i, pid);
            put(&mut p, 12 + PID_INFO * i, index);
        }
        p
    }

    #[test]
    fn pid_info_count_is_checked() {
        assert_eq!(
            pid_info_begin(&mut info_request(&[])),
            Err(status::INVALID_ARGUMENT)
        );
        let mut p = info_request(&[(1, 0)]);
        put(&mut p, 0, GET_PID_INFO_MAX as u32 + 1);
        assert_eq!(pid_info_begin(&mut p), Err(status::INVALID_ARGUMENT));
        put(&mut p, 0, GET_PID_INFO_MAX as u32);
        assert_eq!(pid_info_begin(&mut p), Ok(GET_PID_INFO_MAX));
        assert_eq!(
            pid_info_begin(&mut [0u8; 64]),
            Err(status::INVALID_PARAM_STRUCT)
        );
    }

    #[test]
    fn pid_info_adds_up_per_process() {
        // entries: a process, the same process again, pid 0, an unknown index, a process with no memory
        let mut p = info_request(&[(4100, 0), (4100, 0), (0, 0), (4200, 1), (4300, 0)]);
        let n = pid_info_begin(&mut p).unwrap();
        assert_eq!(n, 5);
        pid_info_add(&mut p, n, 4100, 256 << 20, VideoShare::Private);
        pid_info_add(&mut p, n, 4100, 4 << 20, VideoShare::Private);
        pid_info_add(&mut p, n, 4100, 2 << 20, VideoShare::Owned);
        pid_info_add(&mut p, n, 4100, 1 << 20, VideoShare::Duped);
        pid_info_add(&mut p, n, 4200, 8 << 20, VideoShare::Private); // its entry asks another index
        pid_info_add(&mut p, n, 0, 8 << 20, VideoShare::Private); // a kernel client
        pid_info_add(&mut p, n, 9999, 8 << 20, VideoShare::Private); // not asked for

        for i in [0, 1] {
            let e = 8 + PID_INFO * i;
            assert_eq!(get(&p, e + 8), 0);
            assert_eq!(get64(&p, e + 16), 260 << 20);
            assert_eq!(get64(&p, e + 24), 2 << 20);
            assert_eq!(get64(&p, e + 32), 1 << 20);
            // protected counters
            assert_eq!(
                [get64(&p, e + 40), get64(&p, e + 48), get64(&p, e + 56)],
                [0; 3]
            );
            assert_eq!([get(&p, e + 64), get(&p, e + 68)], [u32::MAX; 2]);
        }
        // pid 0: INVALID_ARGUMENT, data zeroed
        let e = 8 + PID_INFO * 2;
        assert_eq!(get(&p, e + 8), status::INVALID_ARGUMENT.0);
        assert_eq!(get64(&p, e + 16), 0);
        // another index: INVALID_ARGUMENT, data left as the caller sent it, subscription still set
        let e = 8 + PID_INFO * 3;
        assert_eq!(get(&p, e + 8), status::INVALID_ARGUMENT.0);
        assert_eq!(get64(&p, e + 16), 0xa5a5_a5a5_a5a5_a5a5);
        assert_eq!([get(&p, e + 64), get(&p, e + 68)], [u32::MAX; 2]);
        // a process without video memory: OK and zero
        let e = 8 + PID_INFO * 4;
        assert_eq!(get(&p, e + 8), 0);
        assert_eq!(
            [get64(&p, e + 16), get64(&p, e + 24), get64(&p, e + 32)],
            [0; 3]
        );
        // the entry after the list is untouched
        assert_eq!(get(&p, 8 + PID_INFO * 5), 0xa5a5_a5a5);
    }
}
