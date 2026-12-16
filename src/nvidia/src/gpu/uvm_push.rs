//! The methods stock nvidia-uvm pushes on a copy-engine channel of an Ada GPU (managed plan S2 step A2), as pure
//! encoders for the UVM kernel channel of step B: nothing in the driver calls them yet.
//!
//! Stock (open-gpu-kernel-modules 620.73.04, kernel-open/nvidia-uvm; file:line citations are to that tree). An AD10x
//! GPU reports CE class AMPERE_DMA_COPY_B (0xC7B5) and host class AMPERE_CHANNEL_GPFIFO_A (0xC56F); uvm_hal.c's
//! `ce_table` and `host_table` resolve their HAL ops through the parent rows (`ops_init_from_parent`,
//! uvm_hal.c:527-561, 580-593):
//! - CE: `init`, `semaphore_release`, `offset_out`, `offset_in_out`, `memcopy`, `memset_1/4/8` from TURING_DMA_COPY_A
//!   (uvm_turing_ce.c), `phys_mode` from AMPERE_DMA_COPY_A (`uvm_hal_ampere_ce_phys_mode`, uvm_ampere_ce.c:85-111),
//!   `plc_mode` from AMPERE_DMA_COPY_B (`uvm_hal_ampere_ce_plc_mode_c7b5`, uvm_ampere_ce.c:113-116: DISABLE_PLC);
//! - host: `wait_for_idle`, `membar_sys/gpu`, `noop`, `semaphore_release/acquire`, `set_gpfifo_entry/noop`,
//!   `replay_faults`, `cancel_faults_global`, `cancel_faults_va` from TURING_CHANNEL_GPFIFO_A (uvm_turing_host.c),
//!   `tlb_invalidate_all/va` from AMPERE_CHANNEL_GPFIFO_A (uvm_ampere_host.c:209-372).
//!
//! `uvm_push_vectors.rs` holds what those stock functions themselves push: `tools/gen_uvm_push_vectors.py` resolves
//! the HAL from uvm_hal.c, extracts the functions verbatim, compiles them against a recording `uvm_push_t`
//! (`tools/gen_uvm_push_vectors.c`) and records their dwords; `uvm_push_tests.rs` checks every encoder here against
//! them dword for dword (`make check` runs the generator's `--check`).
//!
//! Every method is written one dword at a time through a [`Sink`], in stock's order, so a kernel sink can store each
//! word with a single volatile write into the channel's pushbuffer. An encoder either pushes all of its methods or
//! leaves the push as it was (its dwords count and its flags; words past the push's end may have been written).
//!
//! The encodings are those of the release build of nvidia-uvm, the default `UVM_BUILD_TYPE` that ships
//! (nvidia-uvm.Kbuild:20-36): its `UVM_ASSERT_MSG` does not evaluate its expression (uvm_common.h:126-170). A debug
//! build evaluates each method's data a second time inside `__NV_PUSH_1U`'s validity assertion
//! (uvm_push_macros.h:147-155), so its CE semaphore release, whose flush argument takes the membar flags, pushes a SYS
//! flush where the release build pushes none (`NEXT_MEMBAR_NONE`). The generator runs both builds: the debug one only
//! proves every case passes every stock assertion, the release one writes the vectors.
//!
//! Deviations, all fail-safe:
//! - Inputs stock only asserts on (`UVM_ASSERT`, compiled out of release builds, uvm_common.h:163-170, and the
//!   field-width checks of `HWVALUE`, uvm_push_macros.h:40-45) are refused with [`PushError::Invalid`] before
//!   anything is pushed: a misaligned PDB, instance block, fault address or semaphore, a memset size that is not a
//!   multiple of its element, a value too wide for its field.
//! - No peer, EGM or confidential-computing paths: an Ada GPU without peers only ever uses VID and SYS (COHERENT)
//!   apertures for these methods, which is all [`Aperture`] can say.
//! - A push has a capacity ([`Push::new`]); stock asserts against `UVM_MAX_PUSH_SIZE` (uvm_pushbuffer.h:146) instead.
#![forbid(unsafe_code)]

/// `UVM_SUBCHANNEL_HOST`: host methods ignore the subchannel, UVM uses 0 (uvm_push_macros.h:80-81).
pub const SUBCHANNEL_HOST: u32 = 0;
/// `UVM_SUBCHANNEL_CE` = `NVA06F_SUBCHANNEL_COPY_ENGINE` (uvm_push_macros.h:83-84, cla06fsubch.h:30).
pub const SUBCHANNEL_CE: u32 = 4;
/// `UVM_SUBCHANNEL_SW` = `UVM_SUBCHANNEL_C076`: GP100_UVM_SW methods (uvm_push_macros.h:86-89, 98).
pub const SUBCHANNEL_SW: u32 = 5;
/// `GP100_UVM_SW` (clc076.h).
pub const UVM_SW_CLASS: u32 = 0xc076;
/// `UVM_METHOD_COUNT_MAX` = `HWMASK(C46F, DMA, INCR_COUNT)` (uvm_push_macros.h:114-117, clc46f.h:310).
pub const METHOD_COUNT_MAX: u32 = 0x1fff;
/// `UVM_MAX_PUSH_SIZE` (uvm_pushbuffer.h:146), in dwords.
pub const MAX_PUSH_DWORDS: u32 = (128 * 1024) / 4;
/// `UVM_GPU_SEMAPHORE_MAX_JUMP` = 2 * `UVM_CHANNEL_NUM_GPFIFO_ENTRIES_MAX` (uvm_channel.h:52, 65).
pub const SEMAPHORE_MAX_JUMP: u64 = 2 * 1024 * 1024;

/// The method header (clc46f.h:298-320): SEC_OP 31:29 (INC_METHOD 1, NON_INC_METHOD 3), COUNT 28:16, SUBCHANNEL
/// 15:13, ADDRESS (method >> 2) 11:0.
const DMA_SEC_OP_INC_METHOD: u32 = 1 << 29;
const DMA_SEC_OP_NON_INC_METHOD: u32 = 3 << 29;

/// `UVM_METHOD_INC` (uvm_push_macros.h:119-123).
pub const fn method_inc(subch: u32, address: u32, count: u32) -> u32 {
    DMA_SEC_OP_INC_METHOD
        | (address >> 2) & 0xfff
        | (subch & 7) << 13
        | (count & METHOD_COUNT_MAX) << 16
}

/// `UVM_METHOD_NONINC` (uvm_push_macros.h:125-129).
pub const fn method_noninc(subch: u32, address: u32, count: u32) -> u32 {
    DMA_SEC_OP_NON_INC_METHOD
        | (address >> 2) & 0xfff
        | (subch & 7) << 13
        | (count & METHOD_COUNT_MAX) << 16
}

/// Host methods (clc46f.h / clc56f.h, the same addresses and fields on both classes).
pub mod host {
    pub const SET_OBJECT: u32 = 0x00;
    pub const NOP: u32 = 0x08;
    pub const MEM_OP_A: u32 = 0x28;
    pub const MEM_OP_B: u32 = 0x2c;
    pub const MEM_OP_C: u32 = 0x30;
    pub const MEM_OP_D: u32 = 0x34;
    pub const SEM_ADDR_LO: u32 = 0x5c;
    pub const SEM_ADDR_HI: u32 = 0x60;
    pub const SEM_PAYLOAD_LO: u32 = 0x64;
    pub const SEM_PAYLOAD_HI: u32 = 0x68;
    pub const SEM_EXECUTE: u32 = 0x6c;
    pub const WFI: u32 = 0x78;

    /// MEM_OP_A: TLB_INVALIDATE_SYSMEMBAR 11:11, TARGET_ADDR_LO 31:12, INVALIDATION_SIZE 5:0, CANCEL_MMU_ENGINE_ID
    /// 6:0 (clc46f.h:119-127); INVAL_SCOPE 7:6 NON_LINK_TLBS (clc56f.h:123-127).
    pub const MEM_OP_A_SYSMEMBAR_EN: u32 = 1 << 11;
    pub const MEM_OP_A_INVAL_SCOPE_NON_LINK_TLBS: u32 = 2 << 6;
    pub const MEM_OP_A_TARGET_ADDR_LO_SHIFT: u32 = 12;
    pub const MEM_OP_A_CANCEL_MMU_ENGINE_ID_MAX: u32 = 0x7f;
    /// MEM_OP_C (clc46f.h:130-173): MEMBAR_TYPE 2:0 (SYS_MEMBAR 0, MEMBAR 1); PDB 0:0 (ONE 0); GPC 1:1 (ENABLE 0);
    /// REPLAY 4:2; ACK_TYPE 6:5; ACCESS_TYPE and PAGE_TABLE_LEVEL 9:7; PDB_APERTURE 11:10; PDB_ADDR_LO 31:12.
    pub const MEM_OP_C_MEMBAR_TYPE_MEMBAR: u32 = 1;
    pub const MEM_OP_C_REPLAY_START: u32 = 1 << 2;
    pub const MEM_OP_C_REPLAY_START_ACK_ALL: u32 = 2 << 2;
    pub const MEM_OP_C_REPLAY_CANCEL_VA_GLOBAL: u32 = 5 << 2;
    pub const MEM_OP_C_ACK_TYPE_GLOBALLY: u32 = 1 << 5;
    pub const MEM_OP_C_ACCESS_TYPE_VIRT_WRITE_AND_ATOMIC: u32 = 6 << 7;
    pub const MEM_OP_C_ACCESS_TYPE_VIRT_ALL: u32 = 7 << 7;
    pub const MEM_OP_C_PAGE_TABLE_LEVEL_SHIFT: u32 = 7;
    pub const MEM_OP_C_PAGE_TABLE_LEVEL_PTE_ONLY: u32 = 1 << 7;
    /// `NVC56F_MEM_OP_C_TLB_INVALIDATE_PAGE_TABLE_LEVEL_UP_TO_PDE3`: the highest level on Turing-Ampere-Ada.
    pub const PAGE_TABLE_LEVEL_UP_TO_PDE3: u32 = 5;
    pub const MEM_OP_C_PDB_APERTURE_SYS_MEM_COHERENT: u32 = 2 << 10;
    pub const MEM_OP_C_PDB_ADDR_LO_SHIFT: u32 = 12;
    /// MEM_OP_D (clc46f.h:176-181): PDB_ADDR_HI 26:0, OPERATION 31:27 (MEMBAR 5, MMU_TLB_INVALIDATE 9,
    /// MMU_TLB_INVALIDATE_TARGETED 0xa).
    pub const MEM_OP_D_PDB_ADDR_HI_MAX: u64 = (1 << 27) - 1;
    pub const MEM_OP_D_OPERATION_MEMBAR: u32 = 5 << 27;
    pub const MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE: u32 = 9 << 27;
    pub const MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE_TARGETED: u32 = 0xa << 27;
    /// SEM_ADDR_HI OFFSET 7:0 (clc46f.h:203-204); SEM_EXECUTE OPERATION 2:0 (RELEASE 1, ACQ_CIRC_GEQ 3),
    /// ACQUIRE_SWITCH_TSG 12:12, PAYLOAD_SIZE 24:24 32BIT 0, RELEASE_WFI / RELEASE_TIMESTAMP DIS 0 (clc46f.h:209-229).
    pub const SEM_ADDR_HI_MAX: u32 = 0xff;
    pub const SEM_EXECUTE_OPERATION_RELEASE: u32 = 1;
    pub const SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ: u32 = 3;
    pub const SEM_EXECUTE_ACQUIRE_SWITCH_TSG_EN: u32 = 1 << 12;
    /// GP_ENTRY0 GET 31:2; GP_ENTRY1 GET_HI 7:0, LENGTH 30:10, SYNC 31:31 (WAIT 1), OPCODE 7:0 NOP 0
    /// (clc46f.h:265-282).
    pub const GP_ENTRY1_LENGTH_SHIFT: u32 = 10;
    pub const GP_ENTRY1_LENGTH_MAX: u32 = (1 << 21) - 1;
    pub const GP_ENTRY1_SYNC_WAIT: u32 = 1 << 31;
}

/// Copy-engine methods (clc5b5.h; clc6b5.h for the physical modes; clc7b5.h for DISABLE_PLC).
pub mod ce {
    pub const SET_SEMAPHORE_A: u32 = 0x240;
    pub const SET_SEMAPHORE_B: u32 = 0x244;
    pub const SET_SEMAPHORE_PAYLOAD: u32 = 0x248;
    pub const SET_SRC_PHYS_MODE: u32 = 0x260;
    pub const SET_DST_PHYS_MODE: u32 = 0x264;
    pub const LAUNCH_DMA: u32 = 0x300;
    pub const OFFSET_IN_UPPER: u32 = 0x400;
    pub const OFFSET_IN_LOWER: u32 = 0x404;
    pub const OFFSET_OUT_UPPER: u32 = 0x408;
    pub const OFFSET_OUT_LOWER: u32 = 0x40c;
    pub const LINE_LENGTH_IN: u32 = 0x418;
    pub const SET_REMAP_CONST_A: u32 = 0x700;
    pub const SET_REMAP_CONST_B: u32 = 0x704;
    pub const SET_REMAP_COMPONENTS: u32 = 0x708;

    /// SET_SEMAPHORE_A UPPER and OFFSET_{IN,OUT}_UPPER UPPER are 16:0 (clc5b5.h:40, 140, 144): addresses below 2^49.
    pub const UPPER_MAX: u32 = 0x1_ffff;
    /// SET_{SRC,DST}_PHYS_MODE TARGET 1:0: LOCAL_FB 0, COHERENT_SYSMEM 1 (clc5b5.h:56-66, clc6b5.h:56-61).
    pub const PHYS_MODE_TARGET_LOCAL_FB: u32 = 0;
    pub const PHYS_MODE_TARGET_COHERENT_SYSMEM: u32 = 1;
    /// LAUNCH_DMA (clc5b5.h:68-137, clc7b5.h:154-156).
    pub const LAUNCH_DMA_DATA_TRANSFER_TYPE_NONE: u32 = 0;
    pub const LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED: u32 = 1;
    pub const LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED: u32 = 2;
    pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
    pub const LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD: u32 = 1 << 3;
    pub const LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH: u32 = 1 << 7;
    pub const LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH: u32 = 1 << 8;
    pub const LAUNCH_DMA_REMAP_ENABLE: u32 = 1 << 10;
    pub const LAUNCH_DMA_SRC_TYPE_PHYSICAL: u32 = 1 << 12;
    pub const LAUNCH_DMA_DST_TYPE_PHYSICAL: u32 = 1 << 13;
    pub const LAUNCH_DMA_FLUSH_TYPE_GL: u32 = 1 << 25;
    pub const LAUNCH_DMA_DISABLE_PLC: u32 = 1 << 26;
    /// SET_REMAP_COMPONENTS (clc5b5.h:159-206): DST_X 2:0 and DST_Y 6:4 (CONST_A 4, CONST_B 5), COMPONENT_SIZE 17:16
    /// (ONE 0, FOUR 3), NUM_DST_COMPONENTS 25:24 (ONE 0, TWO 1).
    pub const REMAP_DST_X_CONST_A: u32 = 4;
    pub const REMAP_DST_X_CONST_B: u32 = 5;
    pub const REMAP_DST_Y_CONST_B: u32 = 5 << 4;
    pub const REMAP_COMPONENT_SIZE_FOUR: u32 = 3 << 16;
    pub const REMAP_NUM_DST_COMPONENTS_TWO: u32 = 1 << 24;
}

/// GP100_UVM_SW methods (clc076.h:35-57).
pub mod sw {
    pub const SET_OBJECT: u32 = 0x000;
    pub const FAULT_CANCEL_A: u32 = 0x104;
    pub const FAULT_CANCEL_B: u32 = 0x108;
    pub const FAULT_CANCEL_C: u32 = 0x10c;
    /// FAULT_CANCEL_A INST_APERTURE 1:0 (VID_MEM 0, SYS_MEM_COHERENT 2), INST_LOW 31:12; FAULT_CANCEL_C MODE 31:30
    /// GLOBAL 1.
    pub const FAULT_CANCEL_A_INST_APERTURE_SYS_MEM_COHERENT: u32 = 2;
    pub const FAULT_CANCEL_A_INST_LOW_SHIFT: u32 = 12;
    pub const FAULT_CANCEL_C_MODE_GLOBAL: u32 = 1 << 30;
}

/// The push flags (`uvm_push_flag_t`, uvm_push.h:38-65; bit n = flag n of the push's bitmap).
pub mod flag {
    /// The next CE transfer is pipelined.
    pub const CE_NEXT_PIPELINED: u8 = 1 << 0;
    /// The next operation uses no membar.
    pub const NEXT_MEMBAR_NONE: u8 = 1 << 1;
    /// The next operation uses a GPU membar.
    pub const NEXT_MEMBAR_GPU: u8 = 1 << 2;
}

/// Why an encoder pushed nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushError {
    /// The push has no room for the methods (stock asserts against `UVM_MAX_PUSH_SIZE`).
    Full,
    /// An input stock only asserts on.
    Invalid,
}

pub type Result<T> = core::result::Result<T, PushError>;

/// Where a push's dwords go, one at a time: dword `index` of the push gets `value`. A kernel sink stores each with a
/// single volatile write into the pushbuffer, so no copy of several words is ever made.
pub trait Sink {
    fn put(&mut self, index: u32, value: u32) -> Result<()>;
}

/// A sink over a slice (tests, or a buffer staged before it is copied): index past its end is [`PushError::Full`].
impl Sink for &mut [u32] {
    fn put(&mut self, index: u32, value: u32) -> Result<()> {
        let w = self.get_mut(index as usize).ok_or(PushError::Full)?;
        *w = value;
        Ok(())
    }
}

/// `uvm_membar_t` (uvm_hal_types.h:272-277).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Membar {
    None = 0,
    Gpu = 1,
    Sys = 2,
}

/// The apertures these methods use on a GPU without peers: `UVM_APERTURE_VID` (local video memory) and
/// `UVM_APERTURE_SYS` (system memory, encoded COHERENT; uvm_hal_types.h:53-61).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Vid,
    Sys,
}

/// `uvm_gpu_address_t` (uvm_hal_types.h:184-200) without the peer and CC fields: a virtual address, or a physical one
/// in an aperture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Address {
    Virtual(u64),
    Physical(Aperture, u64),
}

impl Address {
    pub const fn address(self) -> u64 {
        match self {
            Address::Virtual(a) | Address::Physical(_, a) => a,
        }
    }
}

/// `uvm_gpu_phys_address_t` (uvm_hal_types.h:158-163): a PDB or an instance block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phys {
    pub address: u64,
    pub aperture: Aperture,
}

/// `uvm_fault_replay_type_t` (uvm_hal_types.h:535-545).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replay {
    Start,
    StartAckAll,
}

/// `uvm_fault_cancel_va_mode_t` (uvm_hal_types.h:342-351).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelVaMode {
    All,
    WriteAndAtomic,
}

/// `uvm_gpfifo_sync_t` (uvm_hal_types.h:407-418).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpfifoSync {
    Proceed,
    Wait,
}

/// Linux `IS_ALIGNED(x, a)` as stock uses it: `x & (a - 1) == 0` (a 0 alignment accepts 0 only).
const fn is_aligned(x: u64, a: u64) -> bool {
    x & a.wrapping_sub(1) == 0
}

/// A CE-addressable address range: every offset the CE gets fits the 17-bit UPPER fields, i.e. lies below 2^49 (the
/// start, and the last byte of a non-empty range).
const fn ce_range_ok(address: u64, bytes: u64) -> bool {
    match address.checked_add(bytes) {
        Some(end) => address < (1 << 49) && end <= (1 << 49),
        None => false,
    }
}

/// A PDB or instance block address: 4 KiB aligned (uvm_ampere_host.c:228, uvm_turing_host.c:533), and its 4 KiB frame
/// number fits PDB_ADDR_LO 20 bits + PDB_ADDR_HI 27 bits.
const fn pdb_ok(pdb: u64) -> bool {
    is_aligned(pdb, 1 << 12) && (pdb >> 32) <= host::MEM_OP_D_PDB_ADDR_HI_MAX
}

/// `(lo, hi)` of a 4 KiB frame number split at 20 bits: `pdb_lo = pdb & HWMASK(.., PDB_ADDR_LO)`, `pdb_hi = pdb >>
/// HWSIZE(.., PDB_ADDR_LO)` (uvm_ampere_host.c:229-232), likewise the fault address, the VA and the instance block.
const fn split_frame(address: u64) -> (u32, u32) {
    let frame = address >> 12;
    ((frame & 0xf_ffff) as u32, (frame >> 20) as u32)
}

/// A push: methods written one dword at a time into a [`Sink`] of `limit` dwords, and the push's flags
/// (`uvm_push_t`'s next and flags, uvm_push.h:81-112).
pub struct Push<S: Sink> {
    sink: S,
    next: u32,
    limit: u32,
    flags: u8,
}

impl<S: Sink> Push<S> {
    /// An empty push of at most `limit` dwords, no flag set (`uvm_push_begin` starts with a zeroed push).
    pub const fn new(sink: S, limit: u32) -> Self {
        Self {
            sink,
            next: 0,
            limit,
            flags: 0,
        }
    }

    /// The dwords pushed so far (`uvm_push_get_size` / 4, uvm_push.h:387-390).
    pub const fn dwords(&self) -> u32 {
        self.next
    }

    /// The push's flags ([`flag`]).
    pub const fn flags(&self) -> u8 {
        self.flags
    }

    /// The push's capacity in dwords from here on. A kernel push keeps room for its end in reserve (the tracking
    /// semaphore release `uvm_channel_end_push` appends, uvm_channel.c:1513-1516) by starting with a smaller limit
    /// and raising it before the end; stock relies on `UVM_MAX_PUSH_SIZE` instead (uvm_pushbuffer.h:146). The sink
    /// still refuses what lies past its own room.
    pub fn set_limit(&mut self, limit: u32) {
        self.limit = limit;
    }

    /// `uvm_push_set_flag` (uvm_push.h:340-345).
    pub fn set_flag(&mut self, f: u8) {
        self.flags |=
            f & (flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_NONE | flag::NEXT_MEMBAR_GPU);
    }

    /// `uvm_push_set_membar` (uvm_push.h:376-384).
    pub fn set_membar(&mut self, membar: Membar) {
        match membar {
            Membar::None => self.set_flag(flag::NEXT_MEMBAR_NONE),
            Membar::Gpu => self.set_flag(flag::NEXT_MEMBAR_GPU),
            Membar::Sys => {}
        }
    }

    /// The sink back (the pushbuffer the methods went to).
    pub fn into_sink(self) -> S {
        self.sink
    }

    /// `uvm_push_get_and_reset_flag` (uvm_push.h:356-361).
    fn take_flag(&mut self, f: u8) -> bool {
        let set = self.flags & f != 0;
        self.flags &= !f;
        set
    }

    /// `uvm_push_get_and_reset_membar_flag` (uvm_push.h:364-373): NONE first, then GPU, else SYS.
    fn take_membar(&mut self) -> Membar {
        if self.take_flag(flag::NEXT_MEMBAR_NONE) {
            return Membar::None;
        }
        if self.take_flag(flag::NEXT_MEMBAR_GPU) {
            return Membar::Gpu;
        }
        Membar::Sys
    }

    /// `f` pushes all of its methods or, on an error, the push keeps its length and flags.
    fn atomic(&mut self, f: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let (next, flags) = (self.next, self.flags);
        let r = f(self);
        if r.is_err() {
            self.next = next;
            self.flags = flags;
        }
        r
    }

    /// `__NV_PUSH_nU` (uvm_push_macros.h:137-210): the incrementing method header for `data.len()` methods from
    /// `address` on `subch`, then each data word, one dword at a time. Room for all of them is checked first.
    fn methods(&mut self, subch: u32, address: u32, data: &[u32]) -> Result<()> {
        let count = data.len() as u32;
        let room = self.limit.saturating_sub(self.next);
        if count >= room {
            return Err(PushError::Full);
        }
        self.sink
            .put(self.next, method_inc(subch, address, count))?;
        self.next += 1;
        for &d in data {
            self.sink.put(self.next, d)?;
            self.next += 1;
        }
        Ok(())
    }

    // ---- copy engine (TURING_DMA_COPY_A / AMPERE_DMA_COPY_A / AMPERE_DMA_COPY_B) ----

    /// `uvm_hal_turing_ce_init` (uvm_turing_ce.c:29-37): SET_OBJECT with the CE class on subchannel 0 (C46F), which
    /// also verifies the channel is not on a GRCE.
    pub fn ce_init(&mut self, ce_class: u32) -> Result<()> {
        self.atomic(|p| p.methods(SUBCHANNEL_HOST, host::SET_OBJECT, &[ce_class]))
    }

    /// `turing_get_flush_value` (uvm_turing_ce.c:40-59): the push membar decides the LAUNCH_DMA flush: NONE no flush,
    /// GPU a GL flush, SYS a SYS flush. Takes the membar flags.
    fn flush_value(&mut self) -> u32 {
        match self.take_membar() {
            Membar::None => 0,
            Membar::Gpu => ce::LAUNCH_DMA_FLUSH_ENABLE | ce::LAUNCH_DMA_FLUSH_TYPE_GL,
            Membar::Sys => ce::LAUNCH_DMA_FLUSH_ENABLE,
        }
    }

    /// `uvm_hal_turing_ce_semaphore_release` (uvm_turing_ce.c:61-81): the semaphore's address and payload, then a
    /// LAUNCH_DMA without data releasing a one-word semaphore, flushed as the push membar says, DISABLE_PLC.
    pub fn ce_semaphore_release(&mut self, gpu_va: u64, payload: u32) -> Result<()> {
        if (gpu_va >> 32) > u64::from(ce::UPPER_MAX) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_CE,
                ce::SET_SEMAPHORE_A,
                &[(gpu_va >> 32) as u32, gpu_va as u32, payload],
            )?;
            let launch = p.flush_value()
                | ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_NONE
                | ce::LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD
                | ce::LAUNCH_DMA_DISABLE_PLC;
            p.methods(SUBCHANNEL_CE, ce::LAUNCH_DMA, &[launch])
        })
    }

    /// The end of a push on a CE channel (`uvm_channel_tracking_semaphore_release`, uvm_channel.c:1053-1063): always a
    /// SYS membar, so the GPU and NONE flags are dropped, then the CE semaphore release (`do_semaphore_release`,
    /// :1043-1051).
    pub fn end_semaphore_release(&mut self, gpu_va: u64, payload: u32) -> Result<()> {
        let flags = self.flags;
        self.take_flag(flag::NEXT_MEMBAR_GPU);
        self.take_flag(flag::NEXT_MEMBAR_NONE);
        let r = self.ce_semaphore_release(gpu_va, payload);
        if r.is_err() {
            self.flags = flags;
        }
        r
    }

    /// `uvm_hal_turing_ce_offset_out` (uvm_turing_ce.c:140-144).
    pub fn ce_offset_out(&mut self, offset_out: u64) -> Result<()> {
        if !ce_range_ok(offset_out, 0) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| p.offset_out(offset_out))
    }

    fn offset_out(&mut self, offset_out: u64) -> Result<()> {
        self.methods(
            SUBCHANNEL_CE,
            ce::OFFSET_OUT_UPPER,
            &[(offset_out >> 32) as u32, offset_out as u32],
        )
    }

    /// `uvm_hal_turing_ce_offset_in_out` (uvm_turing_ce.c:146-152).
    pub fn ce_offset_in_out(&mut self, offset_in: u64, offset_out: u64) -> Result<()> {
        if !ce_range_ok(offset_in, 0) || !ce_range_ok(offset_out, 0) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| p.offset_in_out(offset_in, offset_out))
    }

    fn offset_in_out(&mut self, offset_in: u64, offset_out: u64) -> Result<()> {
        self.methods(
            SUBCHANNEL_CE,
            ce::OFFSET_IN_UPPER,
            &[
                (offset_in >> 32) as u32,
                offset_in as u32,
                (offset_out >> 32) as u32,
                offset_out as u32,
            ],
        )
    }

    /// `uvm_hal_ampere_ce_phys_mode` (uvm_ampere_ce.c:85-111, `ce_aperture` :60-81): the LAUNCH_DMA source and
    /// destination types, after SET_SRC_PHYS_MODE / SET_DST_PHYS_MODE for the physical ones (both in one method pair
    /// when both are physical).
    fn phys_mode(&mut self, dst: Address, src: Address) -> Result<u32> {
        let target = |ap: Aperture| match ap {
            Aperture::Sys => ce::PHYS_MODE_TARGET_COHERENT_SYSMEM,
            Aperture::Vid => ce::PHYS_MODE_TARGET_LOCAL_FB,
        };
        let mut launch = 0;
        if let Address::Physical(..) = src {
            launch |= ce::LAUNCH_DMA_SRC_TYPE_PHYSICAL;
        }
        if let Address::Physical(..) = dst {
            launch |= ce::LAUNCH_DMA_DST_TYPE_PHYSICAL;
        }
        match (src, dst) {
            (Address::Physical(s, _), Address::Physical(d, _)) => self.methods(
                SUBCHANNEL_CE,
                ce::SET_SRC_PHYS_MODE,
                &[target(s), target(d)],
            )?,
            (Address::Physical(s, _), _) => {
                self.methods(SUBCHANNEL_CE, ce::SET_SRC_PHYS_MODE, &[target(s)])?
            }
            (_, Address::Physical(d, _)) => {
                self.methods(SUBCHANNEL_CE, ce::SET_DST_PHYS_MODE, &[target(d)])?
            }
            _ => {}
        }
        Ok(launch)
    }

    /// `uvm_hal_turing_ce_memcopy` (uvm_turing_ce.c:230-291) with Ada's ops: no copy type, no source patch
    /// (`uvm_hal_ce_memcopy_patch_src_stub`), Ampere's physical modes, DISABLE_PLC; pipelined if the push says so;
    /// copies of at most 0xFFFFFFFF bytes each, the later ones pipelined, the last one flushed as the push membar
    /// says. A size 0 still pushes one copy of 0 bytes, as stock's do-while does.
    pub fn memcopy(&mut self, dst: Address, src: Address, size: u64) -> Result<()> {
        if !ce_range_ok(dst.address(), size) || !ce_range_ok(src.address(), size) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            let launch_type = p.phys_mode(dst, src)?;
            let mut pipelined = if p.take_flag(flag::CE_NEXT_PIPELINED) {
                ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED
            } else {
                ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED
            };
            let (mut d, mut s, mut size) = (dst.address(), src.address(), size);
            loop {
                let this = size.min(0xffff_ffff);
                let flush = if size == this { p.flush_value() } else { 0 };
                p.offset_in_out(s, d)?;
                p.methods(SUBCHANNEL_CE, ce::LINE_LENGTH_IN, &[this as u32])?;
                p.methods(
                    SUBCHANNEL_CE,
                    ce::LAUNCH_DMA,
                    &[ce::LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH
                        | ce::LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH
                        | flush
                        | launch_type
                        | ce::LAUNCH_DMA_DISABLE_PLC
                        | pipelined],
                )?;
                pipelined = ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED;
                d = d.wrapping_add(this);
                s = s.wrapping_add(this);
                size -= this;
                if size == 0 {
                    return Ok(());
                }
            }
        })
    }

    /// `memset_common` (uvm_turing_ce.c:323-373) for `elements` elements of `element_size` bytes:
    /// `turing_memset_push_phys_mode` (:314-321) for a physical destination, then memsets of at most 0xFFFFFFFF
    /// elements, REMAP_ENABLE, DISABLE_PLC, the first one pipelined if the push says so and the later ones not, the
    /// last one flushed as the push membar says.
    fn memset_common(&mut self, dst: Address, elements: u64, element_size: u64) -> Result<()> {
        let dst_type = match dst {
            Address::Virtual(_) => 0,
            Address::Physical(ap, _) => {
                let target = match ap {
                    Aperture::Sys => ce::PHYS_MODE_TARGET_COHERENT_SYSMEM,
                    Aperture::Vid => ce::PHYS_MODE_TARGET_LOCAL_FB,
                };
                self.methods(SUBCHANNEL_CE, ce::SET_DST_PHYS_MODE, &[target])?;
                ce::LAUNCH_DMA_DST_TYPE_PHYSICAL
            }
        };
        let mut pipelined = if self.take_flag(flag::CE_NEXT_PIPELINED) {
            ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED
        } else {
            ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED
        };
        let (mut d, mut size) = (dst.address(), elements);
        loop {
            let this = size.min(0xffff_ffff);
            let flush = if size == this { self.flush_value() } else { 0 };
            self.offset_out(d)?;
            self.methods(SUBCHANNEL_CE, ce::LINE_LENGTH_IN, &[this as u32])?;
            self.methods(
                SUBCHANNEL_CE,
                ce::LAUNCH_DMA,
                &[ce::LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH
                    | ce::LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH
                    | ce::LAUNCH_DMA_REMAP_ENABLE
                    | flush
                    | dst_type
                    | ce::LAUNCH_DMA_DISABLE_PLC
                    | pipelined],
            )?;
            d = d.wrapping_add(this.wrapping_mul(element_size));
            size -= this;
            pipelined = ce::LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED;
            if size == 0 {
                return Ok(());
            }
        }
    }

    /// `uvm_hal_turing_ce_memset_1` (uvm_turing_ce.c:375-384): `size` bytes of `value`.
    pub fn memset_1(&mut self, dst: Address, value: u8, size: u64) -> Result<()> {
        if !ce_range_ok(dst.address(), size) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_CE,
                ce::SET_REMAP_CONST_B,
                &[u32::from(value), ce::REMAP_DST_X_CONST_B],
            )?;
            p.memset_common(dst, size, 1)
        })
    }

    /// `uvm_hal_turing_ce_memset_4` (uvm_turing_ce.c:386-399): `size` bytes (a multiple of 4) of `value`.
    pub fn memset_4(&mut self, dst: Address, value: u32, size: u64) -> Result<()> {
        if !size.is_multiple_of(4) || !ce_range_ok(dst.address(), size) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_CE,
                ce::SET_REMAP_CONST_B,
                &[
                    value,
                    ce::REMAP_DST_X_CONST_B | ce::REMAP_COMPONENT_SIZE_FOUR,
                ],
            )?;
            p.memset_common(dst, size / 4, 4)
        })
    }

    /// `uvm_hal_turing_ce_memset_8` (uvm_turing_ce.c:401-416): `size` bytes (a multiple of 8) of `value`, as two
    /// 4-byte components CONST_A (low word) and CONST_B (high word).
    pub fn memset_8(&mut self, dst: Address, value: u64, size: u64) -> Result<()> {
        if !size.is_multiple_of(8) || !ce_range_ok(dst.address(), size) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_CE,
                ce::SET_REMAP_CONST_A,
                &[
                    value as u32,
                    (value >> 32) as u32,
                    ce::REMAP_DST_X_CONST_A
                        | ce::REMAP_DST_Y_CONST_B
                        | ce::REMAP_COMPONENT_SIZE_FOUR
                        | ce::REMAP_NUM_DST_COMPONENTS_TWO,
                ],
            )?;
            p.memset_common(dst, size / 8, 8)
        })
    }

    // ---- host (TURING_CHANNEL_GPFIFO_A / AMPERE_CHANNEL_GPFIFO_A) and GP100_UVM_SW ----

    /// `uvm_hal_turing_host_init` (uvm_turing_host.c:31-35) on a CE channel: SET_OBJECT GP100_UVM_SW on the SW
    /// subchannel, so the C076 methods (fault cancels) reach it.
    pub fn host_init(&mut self) -> Result<()> {
        self.atomic(|p| p.methods(SUBCHANNEL_SW, sw::SET_OBJECT, &[UVM_SW_CLASS]))
    }

    /// `uvm_hal_turing_host_wait_for_idle` (uvm_turing_host.c:37-40).
    pub fn wait_for_idle(&mut self) -> Result<()> {
        self.atomic(|p| p.methods(SUBCHANNEL_HOST, host::WFI, &[0]))
    }

    /// `uvm_hal_turing_host_membar_sys` (uvm_turing_host.c:42-48).
    pub fn membar_sys(&mut self) -> Result<()> {
        self.atomic(|p| p.membar(0))
    }

    /// `uvm_hal_turing_host_membar_gpu` (uvm_turing_host.c:50-56).
    pub fn membar_gpu(&mut self) -> Result<()> {
        self.atomic(|p| p.membar(host::MEM_OP_C_MEMBAR_TYPE_MEMBAR))
    }

    fn membar(&mut self, membar_type: u32) -> Result<()> {
        self.methods(
            SUBCHANNEL_HOST,
            host::MEM_OP_A,
            &[0, 0, membar_type, host::MEM_OP_D_OPERATION_MEMBAR],
        )
    }

    /// `uvm_hal_wfi_membar` (uvm_hal.h:825-830) through `uvm_hal_membar` (:811-823).
    fn wfi_membar(&mut self, membar: Membar) -> Result<()> {
        self.methods(SUBCHANNEL_HOST, host::WFI, &[0])?;
        match membar {
            Membar::Sys => self.membar(0),
            Membar::Gpu => self.membar(host::MEM_OP_C_MEMBAR_TYPE_MEMBAR),
            Membar::None => Ok(()),
        }
    }

    /// `uvm_hal_turing_host_noop` (uvm_turing_host.c:58-78): `size` bytes (a multiple of 4) of NOPs, each a
    /// non-incrementing NOP header over up to `METHOD_COUNT_MAX` data words the push skips without writing
    /// (`__NV_PUSH_NU_NONINC`, uvm_push_macros.h:253-264: "the data is left untouched").
    pub fn noop(&mut self, size: u32) -> Result<()> {
        if !size.is_multiple_of(4) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            let mut words = size / 4;
            while words > 0 {
                let this = words.min(METHOD_COUNT_MAX + 1);
                if this > p.limit.saturating_sub(p.next) {
                    return Err(PushError::Full);
                }
                p.sink
                    .put(p.next, method_noninc(SUBCHANNEL_HOST, host::NOP, this - 1))?;
                p.next += this;
                words -= this;
            }
            Ok(())
        })
    }

    /// A host semaphore address: 4-byte aligned (SEM_ADDR_LO OFFSET 31:2) and below 2^40 (SEM_ADDR_HI OFFSET 7:0)
    /// (uvm_turing_host.c:93-94, clc46f.h:201-204).
    const fn sem_ok(gpu_va: u64) -> bool {
        gpu_va & 3 == 0 && (gpu_va >> 32) <= host::SEM_ADDR_HI_MAX as u64
    }

    /// `uvm_hal_turing_host_semaphore_release` (uvm_turing_host.c:85-107): WFI and the push's membar
    /// (`uvm_hal_wfi_membar`), then a 32-bit release without WFI or timestamp.
    pub fn host_semaphore_release(&mut self, gpu_va: u64, payload: u32) -> Result<()> {
        if !Self::sem_ok(gpu_va) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            let membar = p.take_membar();
            p.wfi_membar(membar)?;
            p.methods(
                SUBCHANNEL_HOST,
                host::SEM_ADDR_LO,
                &[
                    gpu_va as u32,
                    (gpu_va >> 32) as u32,
                    payload,
                    0,
                    host::SEM_EXECUTE_OPERATION_RELEASE,
                ],
            )
        })
    }

    /// `uvm_hal_turing_host_semaphore_acquire` (uvm_turing_host.c:109-127): a 32-bit circular >= acquire that lets
    /// the TSG switch away while it waits.
    pub fn host_semaphore_acquire(&mut self, gpu_va: u64, payload: u32) -> Result<()> {
        if !Self::sem_ok(gpu_va) {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_HOST,
                host::SEM_ADDR_LO,
                &[
                    gpu_va as u32,
                    (gpu_va >> 32) as u32,
                    payload,
                    0,
                    host::SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ
                        | host::SEM_EXECUTE_ACQUIRE_SWITCH_TSG_EN,
                ],
            )
        })
    }

    /// MEM_OP_C's PDB fields: PDB ONE, PDB_ADDR_LO, the aperture (VID_MEM or SYS_MEM_COHERENT); and MEM_OP_D's
    /// PDB_ADDR_HI (uvm_ampere_host.c:221-232).
    const fn pdb_fields(pdb: Phys) -> (u32, u32) {
        let (lo, hi) = split_frame(pdb.address);
        let aperture = match pdb.aperture {
            Aperture::Vid => 0,
            Aperture::Sys => host::MEM_OP_C_PDB_APERTURE_SYS_MEM_COHERENT,
        };
        (lo << host::MEM_OP_C_PDB_ADDR_LO_SHIFT | aperture, hi)
    }

    /// ACK_TYPE GLOBALLY for any membar, SYSMEMBAR for a SYS one (uvm_ampere_host.c:239-249).
    const fn membar_fields(membar: Membar) -> (u32, u32) {
        let ack = match membar {
            Membar::None => 0,
            _ => host::MEM_OP_C_ACK_TYPE_GLOBALLY,
        };
        let sysmembar = match membar {
            Membar::Sys => host::MEM_OP_A_SYSMEMBAR_EN,
            _ => 0,
        };
        (ack, sysmembar)
    }

    /// `uvm_hal_ampere_host_tlb_invalidate_all` (uvm_ampere_host.c:209-267): MMU_TLB_INVALIDATE of PDB `pdb` from
    /// page-table level `UP_TO_PDE3 - depth` down, NON_LINK_TLBS, GPC ENABLE, no replay; ACK_TYPE GLOBALLY with any
    /// membar and SYSMEMBAR with a SYS one; a GPU membar as a MEMBAR method after it. `depth` below 5.
    pub fn tlb_invalidate_all(&mut self, pdb: Phys, depth: u32, membar: Membar) -> Result<()> {
        if !pdb_ok(pdb.address) || depth >= host::PAGE_TABLE_LEVEL_UP_TO_PDE3 {
            return Err(PushError::Invalid);
        }
        self.atomic(|p| p.invalidate_all(pdb, depth, membar))
    }

    fn invalidate_all(&mut self, pdb: Phys, depth: u32, membar: Membar) -> Result<()> {
        let (pdb_c, pdb_hi) = Self::pdb_fields(pdb);
        let (ack, sysmembar) = Self::membar_fields(membar);
        let level = host::PAGE_TABLE_LEVEL_UP_TO_PDE3 - depth;
        self.methods(
            SUBCHANNEL_HOST,
            host::MEM_OP_A,
            &[
                sysmembar | host::MEM_OP_A_INVAL_SCOPE_NON_LINK_TLBS,
                0,
                pdb_c | level << host::MEM_OP_C_PAGE_TABLE_LEVEL_SHIFT | ack,
                host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE | pdb_hi,
            ],
        )?;
        if membar == Membar::Gpu {
            self.membar(host::MEM_OP_C_MEMBAR_TYPE_MEMBAR)?;
        }
        Ok(())
    }

    /// `uvm_hal_ampere_host_tlb_invalidate_va` (uvm_ampere_host.c:270-372): MMU_TLB_INVALIDATE_TARGETED of the
    /// smallest power-of-two range that holds `[base, base + size)`, aligned down by the hardware; a range of 2^64
    /// is a full invalidate ([`Self::tlb_invalidate_all`]). `page_size` must be a power-of-two GPU MMU page size
    /// (`>= 4 KiB`), `base` and `size` multiples of it, `size` > 0.
    pub fn tlb_invalidate_va(
        &mut self,
        pdb: Phys,
        depth: u32,
        base: u64,
        size: u64,
        page_size: u64,
        membar: Membar,
    ) -> Result<()> {
        if !page_size.is_power_of_two()
            || page_size < (1 << 12)
            || !is_aligned(base, page_size)
            || !is_aligned(size, page_size)
            || size == 0
            || !pdb_ok(pdb.address)
            || depth >= host::PAGE_TABLE_LEVEL_UP_TO_PDE3
        {
            return Err(PushError::Invalid);
        }
        let end = base.wrapping_add(size).wrapping_sub(1);
        // end != base: size is a non-zero multiple of 4 KiB, so the xor has a set bit; __fls + 1
        let log2 = 64 - (end ^ base).leading_zeros();
        if log2 == 64 {
            return self.atomic(|p| p.invalidate_all(pdb, depth, membar));
        }
        let (va_lo, va_hi) = split_frame(base);
        let (pdb_c, pdb_hi) = Self::pdb_fields(pdb);
        let (ack, sysmembar) = Self::membar_fields(membar);
        let level = host::PAGE_TABLE_LEVEL_UP_TO_PDE3 - depth;
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_HOST,
                host::MEM_OP_A,
                &[
                    (log2 - 12)
                        | host::MEM_OP_A_INVAL_SCOPE_NON_LINK_TLBS
                        | sysmembar
                        | va_lo << host::MEM_OP_A_TARGET_ADDR_LO_SHIFT,
                    va_hi,
                    pdb_c | level << host::MEM_OP_C_PAGE_TABLE_LEVEL_SHIFT | ack,
                    host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE_TARGETED | pdb_hi,
                ],
            )?;
            if membar == Membar::Gpu {
                p.membar(host::MEM_OP_C_MEMBAR_TYPE_MEMBAR)?;
            }
            Ok(())
        })
    }

    /// `uvm_hal_turing_replay_faults` (uvm_turing_host.c:497-528): a targeted invalidate of the dummy PDB 0 (VID,
    /// PTE_ONLY, GPC ENABLE) carrying REPLAY START or START_ACK_ALL, so the MMU forwards the replay to the uTLBs
    /// without invalidating any VA.
    pub fn replay_faults(&mut self, replay: Replay) -> Result<()> {
        let replay = match replay {
            Replay::Start => host::MEM_OP_C_REPLAY_START,
            Replay::StartAckAll => host::MEM_OP_C_REPLAY_START_ACK_ALL,
        };
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_HOST,
                host::MEM_OP_A,
                &[
                    0,
                    0,
                    host::MEM_OP_C_PAGE_TABLE_LEVEL_PTE_ONLY | replay,
                    host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE_TARGETED,
                ],
            )
        })
    }

    /// `uvm_hal_turing_cancel_faults_global` (uvm_turing_host.c:557-572, `instance_ptr_address_to_hw_values`
    /// :530-540, `instance_ptr_aperture_type_to_hw_value` :542-555): GP100_UVM_SW FAULT_CANCEL A/B/C on the SW
    /// subchannel, MODE GLOBAL, for the faults of instance block `instance` (4 KiB aligned).
    pub fn cancel_faults_global(&mut self, instance: Phys) -> Result<()> {
        if !is_aligned(instance.address, 1 << 12) {
            return Err(PushError::Invalid);
        }
        let (lo, hi) = split_frame(instance.address);
        let aperture = match instance.aperture {
            Aperture::Vid => 0,
            Aperture::Sys => sw::FAULT_CANCEL_A_INST_APERTURE_SYS_MEM_COHERENT,
        };
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_SW,
                sw::FAULT_CANCEL_A,
                &[
                    lo << sw::FAULT_CANCEL_A_INST_LOW_SHIFT | aperture,
                    hi,
                    sw::FAULT_CANCEL_C_MODE_GLOBAL,
                ],
            )
        })
    }

    /// `uvm_hal_turing_cancel_faults_va` (uvm_turing_host.c:610-658, `fault_cancel_va_mode_to_cancel_access_type`
    /// :591-608): a targeted invalidate of the 4 KiB page at `fault_address` in PDB `pdb` with REPLAY
    /// CANCEL_VA_GLOBAL, ACK_TYPE NONE and the access type `mode` cancels (VIRT_ALL or VIRT_WRITE_AND_ATOMIC), for
    /// MMU engine `mmu_engine_id` (7 bits).
    pub fn cancel_faults_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<()> {
        if !pdb_ok(pdb.address)
            || !is_aligned(fault_address, 1 << 12)
            || mmu_engine_id > host::MEM_OP_A_CANCEL_MMU_ENGINE_ID_MAX
        {
            return Err(PushError::Invalid);
        }
        let (pdb_c, pdb_hi) = Self::pdb_fields(pdb);
        let (addr_lo, addr_hi) = split_frame(fault_address);
        let access = match mode {
            CancelVaMode::All => host::MEM_OP_C_ACCESS_TYPE_VIRT_ALL,
            CancelVaMode::WriteAndAtomic => host::MEM_OP_C_ACCESS_TYPE_VIRT_WRITE_AND_ATOMIC,
        };
        self.atomic(|p| {
            p.methods(
                SUBCHANNEL_HOST,
                host::MEM_OP_A,
                &[
                    addr_lo << host::MEM_OP_A_TARGET_ADDR_LO_SHIFT | mmu_engine_id,
                    addr_hi,
                    pdb_c | host::MEM_OP_C_REPLAY_CANCEL_VA_GLOBAL | access,
                    host::MEM_OP_D_OPERATION_MMU_TLB_INVALIDATE_TARGETED | pdb_hi,
                ],
            )
        })
    }
}

// ---- GPFIFO entries, the ring and the tracking semaphore ----

/// `uvm_hal_turing_host_set_gpfifo_entry` (uvm_turing_host.c:189-208): GP_ENTRY0 GET (the pushbuffer VA's low word,
/// 4-byte aligned) and GP_ENTRY1 GET_HI (its bits 39:32), LENGTH (dwords) and SYNC. `None` for a misaligned VA or
/// length, a VA at or above 2^40 or a length over LENGTH's 21 bits of dwords.
pub const fn gpfifo_entry(pushbuffer_va: u64, length: u32, sync: GpfifoSync) -> Option<u64> {
    let hi = (pushbuffer_va >> 32) as u32;
    if !pushbuffer_va.is_multiple_of(4)
        || !length.is_multiple_of(4)
        || hi > 0xff
        || length / 4 > host::GP_ENTRY1_LENGTH_MAX
    {
        return None;
    }
    let sync = match sync {
        GpfifoSync::Proceed => 0,
        GpfifoSync::Wait => host::GP_ENTRY1_SYNC_WAIT,
    };
    let entry0 = pushbuffer_va as u32 & !3;
    let entry1 = hi | (length / 4) << host::GP_ENTRY1_LENGTH_SHIFT | sync;
    Some(entry0 as u64 | (entry1 as u64) << 32)
}

/// `uvm_hal_turing_host_set_gpfifo_noop` (uvm_turing_host.c:210-216): a control entry of OPCODE NOP, LENGTH 0.
pub const GPFIFO_NOOP: u64 = 0;

/// The put index after `put` (`new_cpu_put = (cpu_put + 1) % num_gpfifo_entries`, uvm_channel.c:1543; the same for
/// `gpu_get`, :226). `None` for a ring of no entries.
pub const fn next_put(put: u32, entries: u32) -> Option<u32> {
    if entries == 0 {
        return None;
    }
    Some(put.wrapping_add(1) % entries)
}

/// The GPFIFO entries between `gpu_get` and `cpu_put` (`uvm_channel_update_progress_with_max`, uvm_channel.c:234-237),
/// in stock's unsigned arithmetic.
pub const fn pending_gpfifo_entries(cpu_put: u32, gpu_get: u32, entries: u32) -> u32 {
    if cpu_put >= gpu_get {
        cpu_put - gpu_get
    } else {
        entries.wrapping_sub(gpu_get).wrapping_add(cpu_put)
    }
}

/// `channel_get_available_gpfifo_entries` (uvm_channel.c:278-299): the entries a push may still claim, the sentinel
/// entry, the ongoing pushes' and the pending ones taken off. `None` when `entries == 0`, either ring cursor is out
/// of range (`cpu_put >= entries || gpu_get >= entries`), or `ongoing + pending` exceeds the `entries - 1` usable
/// slots (where stock's `available < num_gpfifo_entries` assertion would fail).
pub const fn available_gpfifo_entries(
    entries: u32,
    ongoing: u32,
    cpu_put: u32,
    gpu_get: u32,
) -> Option<u32> {
    if entries == 0 || cpu_put >= entries || gpu_get >= entries {
        return None;
    }
    let pending = pending_gpfifo_entries(cpu_put, gpu_get, entries);
    let Some(rem) = (entries - 1).checked_sub(ongoing) else {
        return None;
    };
    rem.checked_sub(pending)
}

/// The payload of the next push's tracking-semaphore release: `++tracking_sem.queued_value`
/// (`uvm_channel_end_push`, uvm_channel.c:1513-1516; the semaphore gets its low word,
/// `uvm_channel_tracking_semaphore_release` :1053-1063). Wraps at 2^64 instead of trapping.
pub const fn next_payload(queued: u64) -> u64 {
    queued.wrapping_add(1)
}

/// `update_completed_value_locked` (uvm_gpu_semaphore.c:726-820): the completed value after the GPU semaphore read
/// `sem`: unchanged when the low word did not move, else the low word replaced, plus 2^32 when it wrapped. `None`
/// where stock's release assertion fails (a jump over `UVM_GPU_SEMAPHORE_MAX_JUMP`, :776-781: the semaphore cannot be
/// trusted).
pub const fn tracking_completed(completed: u64, sem: u32) -> Option<u64> {
    let old_sem = completed as u32;
    if old_sem == sem {
        return Some(completed);
    }
    let mut value = (completed & 0xffff_ffff_0000_0000) | sem as u64;
    if sem < old_sem {
        value = value.wrapping_add(1 << 32);
    }
    if value.wrapping_sub(completed) > SEMAPHORE_MAX_JUMP {
        return None;
    }
    Some(value)
}

#[cfg(test)]
#[path = "uvm_push_tests.rs"]
mod tests;
