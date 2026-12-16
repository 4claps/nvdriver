//! `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` as the 615.71.09 CPU-RM answers it on an AD10x GPU run by GSP-RM
//! (`deviceCtrlCmdGpuGetClasslistV2_IMPL` -> `gpuGetClassList(pGpu, .., ENG_INVALID)`, device_ctrl.c,
//! gpu_resource_desc.c), from the chip's class database ([`super::class_db_615`]).
//!
//! What the RM removes from the database before anyone asks, for a GSP client (`IS_FW_CLIENT`):
//! * an engine with no engine state in CPU-RM keeps its classes only when `gpuCheckEngineWithOrderList_KERNEL`
//!   (gpu.c) says GSP-RM has it: GR0 always, other GR and CE instances when FIFO knows them (`kfifoCheckEngine`,
//!   the device info table), NVDEC / NVENC / NVJPEG / OFA when their bit is set in the static info's engine caps,
//!   KERNEL_DISPLAY always on a GSP client; an engine of the default branch (HDACODEC) is not supported. The
//!   removal is per engine instance (`gpuDeleteClassFromClassDBByEngTag`), so a class stays while one of its
//!   instances does;
//! * `NVA083_GRID_DISPLAYLESS` unless `gpuIsGridDisplaylessClassSupported` (GRID boards without display: never on
//!   the GeForce boards this path serves);
//! * `RM_USER_SHARED_DATA` only under vGPU (not here).
//!
//! The list then skips consecutive duplicates of a class id (the database keeps the instances of one class
//! together) and fails with INVALID_PARAM_STRUCT when it does not fit, the count still reported.
//!
//! 580.178.04 builds the answer the same way from its own AD10x database ([`super::class_db_580`], closed-only engines
//! included: Gsp, OBJVMMU and Pmu fall to the unsupported branches and go), then re-adds the PMU's class at the end
//! when GSP-RM's own list has it ([`class_list_580_into`]).

/// The engine descriptor of a class database entry; indexed engines carry their NV2080 engine type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eng {
    Gpu,
    KernelFifo,
    Dma,
    Bus,
    Sw,
    HdaCodec,
    KernelMemorySystem,
    KernelDisplay,
    ConfCompute,
    Gr(u32),
    Ce(u32),
    Nvdec(u32),
    Nvenc(u32),
    Nvjpeg(u32),
    Ofa(u32),
    // 580.178.04 engines; arms of `gpuCheckEngineWithOrderList_KERNEL` = `_nv030192rm` [A] (switch on engdesc >> 8):
    /// `OBJFIFO` 0xb02365: `mov $1` arm, always supported [A].
    Fifo,
    /// `OBJSEC2` 0x28c408: bit 17 of RM engine caps word 1 (`RM_ENGINE_TYPE_SEC2`) [A], i.e. the static info's
    /// `NV2080_ENGINE_TYPE_SEC2` bit [S].
    Sec2,
    /// `Gsp` 0xda3de4, `OBJVMMU` 0xdf8918: no arm, default branch with `bCheckEngineOrder` FALSE: not supported [A].
    Gsp,
    Vmmu,
    /// `Pmu` 0xf3d722: `xor %r12d` arm, not supported [A] (re-added by [`class_list_580_into`]).
    Pmu,
    /// Explicitly classified future firmware-owned engine instance. An extractor
    /// must establish the report source before emitting this descriptor.
    Reported(ReportedEngine),
}

/// Known GSP report sources for class-list filtering, not activation evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportedEngine {
    Fifo(u32),
    Caps(u32),
}

impl ReportedEngine {
    fn present(self, engines: &impl Engines) -> bool {
        match self {
            Self::Fifo(t) => engines.in_fifo(t),
            Self::Caps(t) => engines.in_caps(t),
        }
    }
}

/// `NVA083_GRID_DISPLAYLESS`.
pub const GRID_DISPLAYLESS: u32 = 0xa083;
/// `NV2080_ENGINE_TYPE_GR0`.
const GR0: u32 = 1;
/// `NV2080_ENGINE_TYPE_SEC2`.
const SEC2: u32 = 0x26;
/// The class of the 580.178.04 AD10x database's `Pmu` row (`_nv042134rm` looks for it in GSP-RM's list).
pub const PMU_CLASS: u32 = 0x85b6;
/// `NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE`.
pub const CLASSLIST_MAX: usize = 200;

/// The GSP-RM transport stopped (a reply it could not skip): bring-up fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportStopped;

/// nvdriver's last bring-up step before the GPU is published [modelled, not stock]: a transport stopped by any boot
/// RPC (including a late, unskippable reply to an earlier timed-out one) fails bring-up, since every forwarded control
/// would fail on it; best-effort boot steps (display instmem, telemetry, events) do not propagate their errors.
pub fn boot_transport_check(transport_running: bool) -> Result<(), TransportStopped> {
    if transport_running {
        Ok(())
    } else {
        Err(TransportStopped)
    }
}

/// nvdriver's boot decision on GSP-RM's own NV0080 GET_CLASSLIST_V2 reply (`status`, `reply` = the parameters when
/// copied back in full) [modelled, not stock]: [`TransportStopped`] when the GSP-RM transport stopped, so bring-up
/// fails and the GPU is not published; `Ok(None)` when the reply is not trusted (GSP-RM's list stays in use);
/// otherwise whether it lists [`PMU_CLASS`]. Only a status-0 reply copied back in full is trusted.
pub fn boot_class_list_probe(
    status: u32,
    reply: Option<&[u8]>,
    transport_running: bool,
) -> Result<Option<bool>, TransportStopped> {
    boot_transport_check(transport_running)?;
    let Some(b) = reply.filter(|_| status == 0) else {
        return Ok(None);
    };
    let word = |i: usize| {
        b.get(4 * i..4 * i + 4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    let n = (word(0).unwrap_or(0) as usize).min(CLASSLIST_MAX);
    Ok(Some((1..=n).any(|i| word(i) == Some(PMU_CLASS))))
}

/// What GSP-RM reported about the GPU's engines.
pub trait Engines {
    /// The engine of this NV2080 type is in FIFO's device info table (`kfifoCheckEngine`).
    fn in_fifo(&self, engine_type: u32) -> bool;
    /// The engine caps of the static info have the bit of this NV2080 engine type. The reference converts the
    /// caps to an RM-engine-type mask (`gpuGetRmEngineTypeCapMask`) and tests `RM_ENGINE_TYPE_NVDEC(i)` etc.;
    /// that conversion maps each NV2080 instance to its RM instance one to one, so testing the NV2080 bit of
    /// `NV2080_ENGINE_TYPE_NVDEC(i)` (the database's engine type) is the same test.
    fn in_caps(&self, engine_type: u32) -> bool;
}

/// Whether the RM keeps a database entry of `eng`.
pub fn kept(eng: Eng, engines: &impl Engines) -> bool {
    match eng {
        Eng::Gpu
        | Eng::KernelFifo
        | Eng::Dma
        | Eng::Bus
        | Eng::Sw
        | Eng::KernelMemorySystem
        | Eng::ConfCompute
        | Eng::KernelDisplay
        | Eng::Fifo => true,
        Eng::HdaCodec | Eng::Gsp | Eng::Vmmu | Eng::Pmu => false,
        Eng::Sec2 => ReportedEngine::Caps(SEC2).present(engines),
        Eng::Gr(t) => t == GR0 || ReportedEngine::Fifo(t).present(engines),
        Eng::Ce(t) => ReportedEngine::Fifo(t).present(engines),
        Eng::Nvdec(t) | Eng::Nvenc(t) | Eng::Nvjpeg(t) | Eng::Ofa(t) => {
            ReportedEngine::Caps(t).present(engines)
        }
        Eng::Reported(report) => report.present(engines),
    }
}

/// `gpuGetClassList(.., ENG_INVALID)` over `db` with the removals above, into `out`. Returns the number of
/// classes; `Err(count)` when they do not fit (INVALID_PARAM_STRUCT, `out` filled as far as it goes).
pub fn class_list(
    db: &[(u32, Eng)],
    engines: &impl Engines,
    out: &mut [u32],
) -> Result<usize, usize> {
    let max = out.len();
    class_list_into(db, engines, max, |i, class| out[i] = class)
}

/// [`class_list`] handing each class to `put(index, class)` (indices below `max`), for a caller that writes the
/// list straight into a parameter block.
pub fn class_list_into(
    db: &[(u32, Eng)],
    engines: &impl Engines,
    max: usize,
    put: impl FnMut(usize, u32),
) -> Result<usize, usize> {
    list_rows(db.iter().map(|&(c, e)| (c, Some(e))), engines, max, put)
}

/// 580.178.04 on AD10x: [`class_list_into`], the database first edited by `_nv042134rm` (a GSP client's state
/// init, after the removal pass: [O] 0x85b6 is last in the stock answer): when GSP-RM's own GET_CLASSLIST_V2 answer
/// has [`PMU_CLASS`] (`gsp_has_pmu_class`), `_nv013518rm` [A] adds the first static `Pmu` row (a no-op while a `Pmu`
/// row is in the database), inserted after the last row of its class, or at the end when there is none. The removal
/// pass has deleted the only `Pmu` row and no other row has [`PMU_CLASS`] (pinned by `tools/generate_class_db_580.py`
/// and a test), so it goes at the end. When GSP-RM's answer fails, nothing is re-added.
pub fn class_list_580_into(
    db: &[(u32, Eng)],
    engines: &impl Engines,
    gsp_has_pmu_class: bool,
    max: usize,
    put: impl FnMut(usize, u32),
) -> Result<usize, usize> {
    let readd = db
        .iter()
        .filter(move |&&(_, e)| gsp_has_pmu_class && e == Eng::Pmu)
        .map(|&(c, _)| (c, None));
    list_rows(
        db.iter().map(|&(c, e)| (c, Some(e))).chain(readd),
        engines,
        max,
        put,
    )
}

/// `gpuGetClassList` over the database rows `(class, engine)`; an engine of `None` (a re-added row) is kept.
fn list_rows(
    rows: impl Iterator<Item = (u32, Option<Eng>)>,
    engines: &impl Engines,
    max: usize,
    mut put: impl FnMut(usize, u32),
) -> Result<usize, usize> {
    let mut count = 0usize;
    let mut last = 0u32;
    for (class, eng) in rows {
        // A previously emitted class is already represented, regardless of
        // the current instance's presence. If earlier instances were absent,
        // last is unchanged and this instance still gets its presence check.
        if class == GRID_DISPLAYLESS || class == last || eng.is_some_and(|e| !kept(e, engines)) {
            continue;
        }
        if count < max {
            put(count, class);
        }
        count += 1;
        last = class;
    }
    if count > max {
        Err(count)
    } else {
        Ok(count)
    }
}

/// Look up an exact chip ID in one explicit profile's class database.
/// Refuse malformed/ambiguous identities; never infer support from a family.
pub fn chip_db(
    databases: &[crate::profile::ChipClasses],
    architecture: u32,
    implementation: u32,
) -> Option<&'static [(u32, Eng)]> {
    if architecture == 0 || architecture & !0x3f0 != 0 || implementation > 0xf {
        return None;
    }
    let chip = architecture | implementation;
    let mut matches = databases.iter().filter(|row| row.chip_id == chip);
    let row = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    Some(row.classes)
}

/// Exact chips whose existing local class-list route is retained. This
/// records dispatch policy, not a physical qualification certificate. New
/// entries require review of class/report semantics and normal validation.
pub const LOCAL_CLASS_CHIPS: &[u32] = &[0x192, 0x193, 0x194, 0x196, 0x197];

/// Metadata and dispatch permission are intentionally separate. The caller
/// supplies the reviewed allowlist; no chip is admitted by metadata alone.
pub fn admitted_class_db(
    databases: &[crate::profile::ChipClasses],
    admitted: &[u32],
    architecture: u32,
    implementation: u32,
) -> Option<&'static [(u32, Eng)]> {
    if architecture == 0 || architecture & !0x3f0 != 0 || implementation > 0xf {
        return None;
    }
    let chip = architecture | implementation;
    if !admitted.contains(&chip) {
        return None;
    }
    chip_db(databases, architecture, implementation)
}

/// Select the reviewed local route for the exact active profile and chip.
/// Unknown chips continue to use the kernel caller's existing fallback.
pub fn local_class_db(
    profile: &crate::profile::DriverProfile,
    architecture: u32,
    implementation: u32,
) -> Option<&'static [(u32, Eng)]> {
    admitted_class_db(
        profile.class_db,
        LOCAL_CLASS_CHIPS,
        architecture,
        implementation,
    )
}

/// The class database of an AD10x chip from the active driver profile.
/// Compatibility accessor for callers that already know the Ada identity.
pub fn ad10x_db(implementation: u32) -> Option<&'static [(u32, Eng)]> {
    local_class_db(crate::profile::current(), 0x190, implementation)
}

/// The 580.178.04 class database of an AD10x chip ([`super::class_db_580`]).
pub fn ad10x_db_580(implementation: u32) -> Option<&'static [(u32, Eng)]> {
    chip_db(&super::class_db_580::CHIPS, 0x190, implementation)
}

/// Whether the 580 class database of AD10x `implementation` has a SEC2 class (0xb6b9 / 0x95a1): the engine is then
/// exposed in GET_ENGINES_V2 on the boards `class_list_580_boot` (kernel `ga10x`) admits, also when its boot query
/// fails and GSP-RM's class list is kept ([O] AD106M; per-chip membership of the other AD10x implementations is the
/// shared database's, not separately observed).
pub fn ad10x_580_has_sec2(implementation: u32) -> bool {
    ad10x_db_580(implementation).is_some_and(|db| db.iter().any(|&(_, e)| matches!(e, Eng::Sec2)))
}
#[cfg(test)]
#[path = "class_list_gmc_tests.rs"]
mod tests;
