#!/usr/bin/env python3
"""Compile production firmware selection and booter staging against fault injection.

The method and release/path declarations are extracted unchanged from the supplied
production Rust source. The attach entry point, flush register programming, booter
parsers, staging, DMA buffer ownership and signature patching use production code.
The fixture supplies PCI and firmware I/O, DMA allocation, heap allocation, fuse
reads, the version lock and gsprm_copy.
No kernel, firmware installation, GPU or Cargo dependency is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def extract_item(source: str, pattern: str) -> str:
    matches = list(re.finditer(pattern, source, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError(f"expected one declaration for {pattern!r}, found {len(matches)}")
    start = matches[0].start()
    opening = source.find("{", matches[0].end())
    if opening < 0:
        raise ValueError("missing body")
    depth = 0
    index = opening
    while index < len(source):
        if source.startswith("//", index):
            end = source.find("\n", index + 2)
            index = len(source) if end < 0 else end
        elif source.startswith("/*", index):
            nested = 1
            index += 2
            while index < len(source) and nested:
                if source.startswith("/*", index):
                    nested += 1
                    index += 2
                elif source.startswith("*/", index):
                    nested -= 1
                    index += 2
                else:
                    index += 1
            if nested:
                raise ValueError("unclosed comment")
        elif source[index] == '"':
            index += 1
            while index < len(source):
                if source[index] == "\\":
                    index += 2
                elif source[index] == '"':
                    index += 1
                    break
                else:
                    index += 1
            else:
                raise ValueError("unclosed string")
        else:
            if source[index] == "{":
                depth += 1
            elif source[index] == "}":
                depth -= 1
                if depth == 0:
                    return source[start:index + 1]
            index += 1
    raise ValueError("unclosed declaration")


FIXTURE = r'''
#![allow(dead_code)]
use core::{ffi::c_void, ptr};
use std::{cell::RefCell, collections::{HashMap, HashSet, VecDeque}, ffi::CStr};
use nv_rs_core::gpu::{gsp_boot::GspFirmwareChipFamily as Family, gsp_image::GspFwRelease as Release};

const EIO: i32 = -5;
const ENOMEM: i32 = -12;
const EINVAL: i32 = -22;
const EOPNOTSUPP: i32 = -95;
const GSP_PAGE: u64 = 0x1000;

mod fw {
    use super::Family as GspFirmwareChipFamily;
    @IS_TURING@
    @USES_TU_FALCONS@
    pub type Result<T> = core::result::Result<T, Error>;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    @FW_ERROR@
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    @HS_UCODE@
    @HS_UCODE_IMPL@
    @BOOTER_STRUCT@
    @PARSE_BOOTER@
    @FW_RD32@
    @FW_SPAN@
    @ALIGN_UP@
}

@FW_ERRNO@

mod le {
    @LE_GET@
}

mod firmware_pack {
    use super::{nv_rs_firmware_release, nv_rs_firmware_request};
    use core::{ffi::c_void, ptr::NonNull};
    @REQUESTED@
    @REQUEST_ALIAS@
    @REQUEST_CSTR@
}

mod nv_rs_core {
    pub mod rmapi {
        pub mod client {
            pub fn is_auto_driver_version() -> bool {
                crate::STATE.with(|state| {
                    let state = state.borrow();
                    assert!(state.version_locked);
                    state.auto
                })
            }
        }
    }
    pub mod gpu {
        pub mod chip_arch {
            pub struct BootId;
            impl BootId {
                pub fn from_pmc_boot(boot0: u32, boot42: u32) -> Self {
                    assert_eq!((boot0, boot42), (0x1700_00a1, 0x1700_0000));
                    Self
                }
            }
        }
        pub mod gsp_rpc {
            #[derive(PartialEq)]
            pub enum GspAbiVersion { R580 }
        }
        pub mod gsp_ucode {
            pub fn booter_firmware_names(_: super::gsp_boot::GspFirmwareChipFamily)
                -> Option<(&'static str, &'static str)> { None }
        }
        pub mod gsp_boot {
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum GspFirmwareChipFamily {
                Null, Tu10x, Tu11x, Ga100, Ga10x, Ad10x,
                Gh100, Gb10x, Gb20x, Gb10y, Gb20y,
            }
            impl GspFirmwareChipFamily {
                pub fn from_boot_id(_: &super::chip_arch::BootId) -> Self { Self::Ga100 }
            }
        }
        pub mod gsp_image {
            use super::gsp_boot::GspFirmwareChipFamily;
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            @RELEASE_ENUM@
            @PATH_FUNCTION@
            @CONTAINER_DECLARATIONS@
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            @REQUEST_ERROR@
            @REQUEST_ERROR_IMPL@
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            @PROBE_ERROR@
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            @PROBE_POLICY@
            @PROBE_FUNCTION@
        }
    }
}

mod gsp_bringup {
    use super::nv_rs_core::gpu::gsp_rpc::GspAbiVersion;
    pub fn gsp_abi() -> GspAbiVersion { GspAbiVersion::R580 }
}

mod rmapi_node {
    pub struct VersionLockGuard;
    impl VersionLockGuard {
        pub fn acquire() -> Self {
            crate::STATE.with(|state| {
                let mut state = state.borrow_mut();
                assert!(!state.version_locked);
                state.version_locked = true;
            });
            Self
        }
    }
    impl Drop for VersionLockGuard {
        fn drop(&mut self) {
            crate::STATE.with(|state| {
                let mut state = state.borrow_mut();
                assert!(state.version_locked);
                state.version_locked = false;
            });
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Request(String),
    Release(usize),
    FreeBooter(u8),
    BuildBooter(u8, Release),
    Copy(Release, Vec<u8>),
}

#[derive(Clone, Copy)]
struct Reply {
    rc: i32,
    data: Option<&'static [u8]>,
    handle: usize,
}

fn found(id: usize) -> Reply {
    Reply { rc: 0, data: Some(b"selected-firmware"), handle: id }
}

fn failed(rc: i32, handle: usize) -> Reply {
    Reply { rc, data: None, handle }
}

struct State {
    auto: bool,
    version_locked: bool,
    replies: VecDeque<Reply>,
    live_handles: HashSet<usize>,
    events: Vec<Event>,
    copy_result: Result<(), i32>,
    observations: Vec<usize>,
    booter_failure: Option<(u8, i32)>,
    map_failure: Option<(u8, i32)>,
    write_failure: Option<(u8, i32)>,
    heap_failure: bool,
    missing_booters: bool,
    bad_booter: Option<u8>,
    selected_release: Release,
    allocations: u8,
    live_heaps: usize,
    buffers: HashMap<u64, Vec<u8>>,
    freed: Vec<u64>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            auto: true, version_locked: false, replies: VecDeque::new(),
            live_handles: HashSet::new(), events: Vec::new(),
            copy_result: Ok(()), observations: Vec::new(), booter_failure: None,
            map_failure: None, write_failure: None, heap_failure: false,
            missing_booters: false, bad_booter: None,
            selected_release: Release::V580_178_04, allocations: 0, live_heaps: 0,
            buffers: HashMap::new(), freed: Vec::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

unsafe fn nv_rs_firmware_request(
    pci: *mut c_void, name: *const u8,
    data: *mut *const u8, size: *mut usize, handle: *mut *mut c_void,
) -> i32 {
    assert_eq!(pci as usize, 7);
    let name = unsafe { CStr::from_ptr(name.cast()) }.to_str().unwrap().to_owned();
    STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        assert!(!state.version_locked, "request_firmware must run outside the version lock");
        state.events.push(Event::Request(name));
        let reply = state.replies.pop_front().expect("unexpected extra firmware request");
        if reply.handle != 0 {
            assert!(state.live_handles.insert(reply.handle));
        }
        unsafe {
            *data = reply.data.map_or(ptr::null(), |blob| blob.as_ptr());
            *size = reply.data.map_or(0, |blob| blob.len());
            *handle = reply.handle as *mut c_void;
        }
        reply.rc
    })
}

unsafe fn nv_rs_firmware_release(handle: *mut c_void) {
    let id = handle as usize;
    STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        assert!(id != 0 && state.live_handles.remove(&id), "null, unknown or double release: {id}");
        state.events.push(Event::Release(id));
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Backing { id: u64, bytes: u64, which: u8 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceMapping { address: u64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
@DMA_BUF@
impl DmaBuf {
    @DMA_ALLOC@
    @DMA_FREE@
    @DMA_WRITE@
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
@HS_STRUCT@
struct DmaError(i32);
struct LinuxDma;
impl LinuxDma {
    fn allocate(&mut self, bytes: u64, _: u64) -> Result<Backing, DmaError> {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            assert_eq!(state.live_handles.len(), 1);
            let which = state.allocations;
            state.allocations += 1;
            let release = state.selected_release;
            state.events.push(Event::BuildBooter(which, release));
            if let Some((failed, error)) = state.booter_failure {
                if which == failed { return Err(DmaError(error)); }
            }
            let id = 100 + u64::from(which);
            assert!(state.buffers.insert(id, vec![0; bytes as usize]).is_none());
            Ok(Backing { id, bytes, which })
        })
    }
    fn map(&mut self, backing: &Backing) -> Result<DeviceMapping, DmaError> {
        STATE.with(|cell| {
            if let Some((which, error)) = cell.borrow().map_failure {
                if backing.which == which { return Err(DmaError(error)); }
            }
            Ok(DeviceMapping { address: backing.id * GSP_PAGE })
        })
    }
    fn unmap(&mut self, backing: &Backing, mapping: &DeviceMapping) -> Result<(), DmaError> {
        assert_eq!(mapping.address, backing.id * GSP_PAGE);
        Ok(())
    }
    fn release(&mut self, backing: &Backing) -> Result<(), DmaError> {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            assert!(state.buffers.remove(&backing.id).is_some(), "unknown or double DMA release");
            state.freed.push(backing.id);
            state.events.push(Event::FreeBooter(backing.which));
            Ok(())
        })
    }
    unsafe fn write_backing(&mut self, backing: &Backing, off: u64, data: &[u8]) -> Result<(), DmaError> {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            if backing.id >= 100 {
                if let Some((which, error)) = state.write_failure {
                    if backing.which == which { return Err(DmaError(error)); }
                }
            }
            let buffer = state.buffers.get_mut(&backing.id).expect("write to released DMA buffer");
            buffer[off as usize..off as usize + data.len()].copy_from_slice(data);
            Ok(())
        })
    }
}
struct Heap<T>(Box<T>);
impl<T> Heap<T> {
    unsafe fn zeroed() -> Option<Self> {
        let available = STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.heap_failure { return false; }
            state.live_heaps += 1;
            true
        });
        if !available { return None; }
        Some(Self(Box::new(unsafe { core::mem::zeroed() })))
    }
    fn get(&mut self) -> &mut T { &mut self.0 }
    fn into_raw(self) -> *mut T { panic!("unexpected DMA leak") }
}
impl<T> Drop for Heap<T> {
    fn drop(&mut self) {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            assert!(state.live_heaps > 0);
            state.live_heaps -= 1;
        });
    }
}

const fn put32(blob: &mut [u8; 768], at: usize, value: u32) {
    let bytes = value.to_le_bytes();
    let mut i = 0;
    while i < 4 { blob[at + i] = bytes[i]; i += 1; }
}
const fn fixture_blob(tag: u8, which: u8) -> [u8; 768] {
    let mut blob = [0u8; 768];
    put32(&mut blob, 0, 0x10de);
    put32(&mut blob, 12, 32); // HS header
    put32(&mut blob, 16, 256); // image offset
    put32(&mut blob, 20, 512); // IMEM + DMEM
    put32(&mut blob, 32, 128 + (tag as u32) * 16); // signature table
    put32(&mut blob, 36, 8);
    put32(&mut blob, 40, 64); // patch location pointer
    put32(&mut blob, 44, 68); // patch signature pointer
    put32(&mut blob, 48, 72); // metadata pointer
    put32(&mut blob, 56, 84); // signature count pointer
    put32(&mut blob, 60, 96); // load header pointer
    put32(&mut blob, 64, 256); // signature at DMEM image start
    put32(&mut blob, 72, 1); // fuse version
    put32(&mut blob, 76, 1); // SEC2 engine
    put32(&mut blob, 80, 1); // ucode ID
    put32(&mut blob, 84, 2); // two signatures
    put32(&mut blob, 104, 256); // DMEM image offset
    put32(&mut blob, 108, 256); // DMEM bytes
    put32(&mut blob, 120, 256); // IMEM bytes
    let mut i = 128 + (tag as usize) * 16;
    while i < 136 + (tag as usize) * 16 { blob[i] = 0xa0 + tag * 2 + which; i += 1; }
    i = 256;
    while i < 768 { blob[i] = tag * 2 + which; i += 1; }
    blob
}
static LOAD178: [u8; 768] = fixture_blob(1, 0);
static UNLOAD178: [u8; 768] = fixture_blob(1, 1);
static LOAD196: [u8; 768] = fixture_blob(2, 0);
static UNLOAD196: [u8; 768] = fixture_blob(2, 1);
static BAD_BOOTER: [u8; 4] = [0; 4];
fn blob_for(release: Release, which: u8) -> &'static [u8] {
    match (release, which) {
        (Release::V580_196_07, 0) => &LOAD196,
        (Release::V580_196_07, _) => &UNLOAD196,
        (_, 0) => &LOAD178,
        _ => &UNLOAD178,
    }
}
fn booters_for(family: Family, release: Release) -> Option<(&'static [u8], &'static [u8])> {
    match (family, release) {
        (Family::Tu10x | Family::Tu11x, Release::V580_178_04 | Release::V580_196_07)
        | (Family::Ga100, Release::V580_178_04) => return Some((blob_for(release, 0), blob_for(release, 1))),
        (Family::Ga10x, _) => {}
        _ => return None,
    }
    STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        state.selected_release = release;
        if state.missing_booters { return None; }
        Some((if state.bad_booter == Some(0) { &BAD_BOOTER[..] } else { blob_for(release, 0) },
              if state.bad_booter == Some(1) { &BAD_BOOTER[..] } else { blob_for(release, 1) }))
    })
}

fn old_hs(release: Release, which: u8) -> Hs {
    let blob = blob_for(release, which);
    let parsed = fw::parse_booter(blob).expect("valid fixture booter");
    let id = 10 + u64::from(which);
    let backing = Backing { id, bytes: GSP_PAGE, which };
    let mut data = vec![0; GSP_PAGE as usize];
    let image = fw::span(blob, parsed.data_off as usize, parsed.ucode.image_len as usize).unwrap();
    data[..image.len()].copy_from_slice(image);
    STATE.with(|cell| assert!(cell.borrow_mut().buffers.insert(id, data).is_none()));
    Hs { buf: DmaBuf { backing, mapping: DeviceMapping { address: id * GSP_PAGE }, live: true },
         ucode: parsed.ucode, sig_src: if which == 0 { 2 } else { 3 },
         sigs_off: parsed.sigs_off, patched: true }
}

struct Ga10xGsp {
    pci: *mut c_void,
    release: Release,
    fw_family: Family,
    dma: LinuxDma,
    booter_load: Hs,
    booter_unload: Hs,
    fwsec_sb: Hs,
    frts: Hs,
    vbios: *mut u8,
    gmc: bool,
}

impl Ga10xGsp {
    fn new(release: Release, family: Family) -> Self {
        Self {
            pci: 7usize as *mut c_void, release, fw_family: family, dma: LinuxDma,
            booter_load: old_hs(release, 0), booter_unload: old_hs(release, 1),
            fwsec_sb: unsafe { core::mem::zeroed() }, frts: unsafe { core::mem::zeroed() },
            vbios: ptr::null_mut(), gmc: false,
        }
    }

    fn error(&self, _what: &[u8], _a: u64, _b: u64, _c: u64, _d: u64) {}
    // The GMCAPI (615.71.09) loader is outside this fixture; `gmc` stays false here.
    fn gsprm_load_gmc(&mut self) -> Result<(), i32> {
        panic!("GMC GSP-RM load is outside this firmware-request fixture")
    }

    fn tu_falcons(&self) -> bool { fw::uses_tu_falcons(self.fw_family) }

    fn note(&self, _what: &[u8], _a: u64, _b: u64, _c: u64, _d: u64) {}
    fn rd(&self, _register: u32) -> u32 { 0 }
    fn request_fw_path(&mut self, _: &str) -> Result<(*const u8, usize, *mut c_void), i32> {
        panic!("non-GA10x booter firmware request is outside this fallback path")
    }
    @BOOTER_METHODS@
    @HS_PATCH@
    @HS_SELECT@
    @HS_AND_DMA@

    fn observe_aux(&self, _: u32, _: u32, _: &[u8]) {}
    fn observe_staged(&self, role: u32, handle: *mut c_void) {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            assert_eq!(role, 0);
            assert!(state.live_handles.contains(&(handle as usize)));
            assert!(state.copy_result.is_ok());
            assert!(matches!(state.events.last(), Some(Event::Copy(..))));
            state.observations.push(handle as usize);
        });
    }

    fn gsprm_copy(&mut self, file: &[u8]) -> Result<(), i32> {
        STATE.with(|cell| {
            let mut state = cell.borrow_mut();
            assert_eq!(state.live_handles.len(), 1, "copy must run before releasing selected firmware");
            state.events.push(Event::Copy(self.release, file.to_vec()));
            state.copy_result
        })
    }

    @LOAD_METHOD@
}

fn rom_slice(_: *mut u8) -> &'static [u8] { panic!("VBIOS signature is not a booter") }

fn reset(auto: bool, replies: Vec<Reply>) {
    STATE.with(|cell| {
        let mut state = cell.borrow_mut();
        assert!(state.live_handles.is_empty() && !state.version_locked);
        *state = State { auto, replies: replies.into(), ..State::default() };
    });
}

fn events() -> Vec<Event> {
    STATE.with(|cell| {
        let state = cell.borrow();
        assert!(state.live_handles.is_empty(), "firmware handle leak");
        assert!(!state.version_locked, "version lock leaked");
        assert_eq!(state.live_heaps, 0, "staging allocation leaked");
        state.events.clone()
    })
}

fn request_paths() -> Vec<String> {
    events().into_iter().filter_map(|event| {
        if let Event::Request(path) = event { Some(path) } else { None }
    }).collect()
}

const P178: &str = "nvidia/580.178.04/gsp_ga10x.bin";
const P196: &str = "nvidia/580.196.07/gsp_ga10x.bin";

mod attach {
    use core::cell::Cell;
    use super::{c_void, fw, nv_rs_core, DmaError, Family as GspFirmwareChipFamily, Heap,
                EINVAL, EIO, GSP_PAGE};

    const EACCES: i32 = -13;
    const EBUSY: i32 = -16;
    const ENOMEM: i32 = -12;

    fn gmc_active() -> bool { false }

    #[derive(Default)]
    struct Device {
        wpr2_hi: u32,
        dma_opens: u32,
        bus_master: Vec<bool>,
        bus_master_status: i32,
        flush_addr: u64,
        flush_error: i32,
        flush_writes: Vec<(u32, u32)>,
    }
    struct Regs(*mut c_void);
    impl Regs {
        fn rd(&self, reg: u32) -> u32 {
            match reg {
                0 => 0x1700_00a1,
                0xa00 => 0x1700_0000,
                0x1f_a824 => 0,
                0x1f_a828 => unsafe { (*self.0.cast::<Device>()).wpr2_hi },
                _ => panic!("unexpected register {reg:#x}"),
            }
        }
    }
    unsafe fn nv_rs_pci_bus_master(pci: *mut c_void, enable: bool) -> i32 {
        let dev = unsafe { &mut *pci.cast::<Device>() };
        dev.bus_master.push(enable);
        dev.bus_master_status
    }
    unsafe fn nv_rs_pci_bus_master_disable_for_gen(pci: *mut c_void, _: u64) -> i32 {
        unsafe { nv_rs_pci_bus_master(pci, false) }
    }
    @PCI_STATUS@
    struct BootBusMaster(bool);
    @BOOT_BUS_MASTER_IMPL@
    unsafe fn nv_rs_pci_widen_dma(_: *mut c_void, _: u32) -> i32 { 0 }
    struct LinuxDma(*mut Device);
    impl LinuxDma {
        unsafe fn from_owned_pci(pci: *mut c_void, _: u32) -> Result<Self, DmaError> {
            let dev = pci.cast::<Device>();
            unsafe { (*dev).dma_opens += 1 };
            Ok(Self(dev))
        }
    }
    fn note(_: *mut c_void, _: &[u8], _: u64, _: u64, _: u64, _: u64) {}
    use note as error;
    struct FlushPage(u64);
    impl FlushPage {
        fn alloc_into(&mut self, dma: &mut LinuxDma, _: u64) -> Result<(), i32> {
            let dev = unsafe { &*dma.0 };
            if dev.flush_error != 0 { return Err(dev.flush_error); }
            self.0 = if dev.flush_addr == 0 { 0x1234_5678_9000 } else { dev.flush_addr };
            Ok(())
        }
        fn addr(&self) -> u64 { self.0 }
        fn free(&mut self, _: &mut LinuxDma) { self.0 = 0; }
    }
    struct PciRegIo<'a>(*mut c_void, Option<&'a Cell<bool>>);
    mod fsp {
        pub fn boots_through_fsp(_: super::GspFirmwareChipFamily) -> bool { false }
        pub fn program_sysmem_flush(_: &mut super::PciRegIo<'_>, _: u64) -> Result<(), ()> { unreachable!() }
    }
    pub(crate) struct Ga10xGsp {
        pci: *mut c_void, regs: Regs, dma: LinuxDma, dma_open: bool, bus_master: BootBusMaster,
        fw_family: GspFirmwareChipFamily, sysmem_flush: FlushPage, sysmem_flush_programmed: bool,
        gmc: bool, launch_reached: bool, suspend_gen: u64,
    }
    impl Ga10xGsp {
        fn begin_provenance(&mut self) {}
        @NEW_INTO@
        @READ_REG@
        @SETUP_SYSMEM_FLUSH@
        fn wr(&self, reg: u32, value: u32) {
            let dev = unsafe { &mut *self.pci.cast::<Device>() };
            assert_eq!(dev.bus_master.last(), Some(&true));
            dev.flush_writes.push((reg, value));
        }
        fn turing(&self) -> bool { fw::is_turing(self.fw_family) }
        fn note(&self, _: &[u8], _: u64, _: u64, _: u64, _: u64) {}
        fn error(&self, _: &[u8], _: u64, _: u64, _: u64, _: u64) {}
        fn init(&mut self) -> Result<(), i32> { self.fw_family = GspFirmwareChipFamily::Ga100; Ok(()) }
        fn boot(&mut self) -> Result<(), i32> { self.setup_sysmem_flush() }
        fn fini(&mut self) -> FiniStatus { FiniStatus { dma_closed: true, pending_hbm_baseline: 0 } }
        fn abandon_dma_pci(&mut self) -> bool { panic!("unexpected DMA quarantine") }
    }
    struct FiniStatus { dma_closed: bool, pending_hbm_baseline: u32 }
    @ALLOC_STATE@
    @BOOT_FAILURE@
    @BOOT_ENTRY@

    #[test]
    fn ga100_inherited_wpr2_refuses_attach_before_shared_dma() {
        let mut dev = Device { wpr2_hi: 0x10, ..Device::default() };
        let failure = boot(alloc_state().unwrap(), (&raw mut dev).cast(), 0).err().unwrap();
        assert_eq!(dev.dma_opens, 0);
        assert!(dev.bus_master.is_empty());
        assert!(dev.flush_writes.is_empty());
        assert_eq!(failure.error, EBUSY);
        assert!(!failure.dma_leaked && !failure.launch_reached && failure.retained.is_none());
        assert_eq!(failure.pending_hbm, 0);

        dev.wpr2_hi = 0xf;
        assert!(boot(alloc_state().unwrap(), (&raw mut dev).cast(), 0).is_ok());
        assert_eq!(dev.dma_opens, 1);
        assert_eq!(dev.bus_master, [true]);
        assert_eq!(dev.flush_writes, [(0x10_0c40, 0x12), (0x10_0c10, 0x3456_7890)]);
    }

    #[test]
    fn ga100_refuses_flush_programming_when_bus_master_enable_is_revoked() {
        let mut dev = Device { bus_master_status: EACCES, ..Device::default() };
        let failure = boot(alloc_state().unwrap(), (&raw mut dev).cast(), 0).err().unwrap();
        assert_eq!(failure.error, EACCES);
        assert!(!failure.launch_reached);
        assert_eq!(dev.bus_master, [true]);
        assert!(dev.flush_writes.is_empty());
    }

    #[test]
    fn turing_validates_the_flush_page_before_enabling_bus_master() {
        for (addr, alloc_error, enable_error, result, enabled) in [
            (0x1234_5678_9000, ENOMEM, 0, Err(ENOMEM), false),
            (0x1234_5678_9000, 0, 0, Err(EINVAL), false),
            (0x34_5678_9000, 0, EACCES, Err(EACCES), true),
            (0x34_5678_9000, 0, 0, Ok(()), true),
        ] {
            let mut dev = Device {
                flush_addr: addr, flush_error: alloc_error, bus_master_status: enable_error,
                ..Device::default()
            };
            let mut h = alloc_state().unwrap();
            let g = h.get();
            g.pci = (&raw mut dev).cast();
            g.dma = unsafe { LinuxDma::from_owned_pci(g.pci, 32).ok().unwrap() };
            g.fw_family = GspFirmwareChipFamily::Tu10x;
            assert_eq!(g.setup_sysmem_flush(), result);
            assert_eq!(dev.bus_master.as_slice(), if enabled { &[true][..] } else { &[] });
            assert_eq!(g.sysmem_flush_programmed, result.is_ok());
            if result.is_ok() {
                assert_eq!(dev.flush_writes, [(0x10_0c10, 0x3456_7890)]);
            } else {
                assert!(dev.flush_writes.is_empty());
            }
            if enable_error != 0 {
                assert_eq!(g.sysmem_flush.addr(), 0);
            }
        }
    }
}

#[test]
fn primary_success_uses_one_request_and_existing_booters() {
    for (release, path) in [(Release::V580_178_04, P178), (Release::V580_196_07, P196)] {
        for auto in [false, true] {
            reset(auto, vec![found(1)]);
            let mut gpu = Ga10xGsp::new(release, Family::Ga10x);
            assert_eq!(gpu.gsprm_load(), Ok(()));
            assert_eq!(events(), vec![Event::Request(path.into()), Event::Copy(release, b"selected-firmware".to_vec()), Event::Release(1)]);
            STATE.with(|cell| assert_eq!(cell.borrow().observations, [1]));
            assert_eq!(gpu.release, release);
            assert!(gpu.booter_load.patched && gpu.booter_unload.patched);
        }
    }
}

#[test]
fn auto_missing_firmware_selects_other_r580_with_matching_booters() {
    for (first, other, first_path, other_path) in [
        (Release::V580_178_04, Release::V580_196_07, P178, P196),
        (Release::V580_196_07, Release::V580_178_04, P196, P178),
    ] {
        reset(true, vec![failed(-2, 1), found(2)]);
        let mut gpu = Ga10xGsp::new(first, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Ok(()));
        assert_eq!(gpu.release, other);
        STATE.with(|cell| assert_eq!(cell.borrow().observations, [2]));
        assert_eq!(events(), vec![
            Event::Request(first_path.into()), Event::Release(1),
            Event::Request(other_path.into()),
            Event::BuildBooter(0, other), Event::BuildBooter(1, other),
            Event::FreeBooter(0), Event::FreeBooter(1),
            Event::Copy(other, b"selected-firmware".to_vec()), Event::Release(2),
        ]);
    }
}

#[test]
fn explicitly_requested_release_never_falls_back() {
    for (release, path) in [(Release::V580_178_04, P178), (Release::V580_196_07, P196)] {
        reset(false, vec![failed(-2, 1), found(2)]);
        let mut gpu = Ga10xGsp::new(release, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(-2));
        assert_eq!(events(), vec![Event::Request(path.into()), Event::Release(1)]);
        assert_eq!(gpu.release, release);
    }
}

#[test]
fn only_enoent_permits_auto_fallback() {
    for release in [Release::V580_178_04, Release::V580_196_07] {
        for error in [-13, -5, -12, -110, -22] {
            reset(true, vec![failed(error, 1), found(2)]);
            let mut gpu = Ga10xGsp::new(release, Family::Ga10x);
            assert_eq!(gpu.gsprm_load(), Err(error));
            assert_eq!(request_paths().len(), 1);
            assert_eq!(events().last(), Some(&Event::Release(1)));
            assert_eq!(gpu.release, release);
        }
    }
}

#[test]
fn second_request_error_is_preserved_and_both_handles_are_released() {
    for error in [-2, -13, -5, -12] {
        reset(true, vec![failed(-2, 1), failed(error, 2)]);
        let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(error));
        assert_eq!(events(), vec![Event::Request(P178.into()), Event::Release(1), Event::Request(P196.into()), Event::Release(2)]);
        assert_eq!(gpu.release, Release::V580_178_04);
    }
}

#[test]
fn missing_data_or_handle_is_eio_without_fallback() {
    for reply in [
        Reply { rc: 0, data: None, handle: 1 },
        Reply { rc: 0, data: Some(b"payload"), handle: 0 },
        Reply { rc: 0, data: None, handle: 0 },
    ] {
        reset(true, vec![reply, found(2)]);
        let mut gpu = Ga10xGsp::new(Release::V580_196_07, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(-5));
        assert_eq!(request_paths(), vec![P196]);
        assert!(events().iter().all(|event| !matches!(event, Event::Copy(..) | Event::BuildBooter(..))));
    }
}

#[test]
fn invalid_second_success_returns_eio_instead_of_first_enoent() {
    reset(true, vec![failed(-2, 0), Reply { rc: 0, data: None, handle: 2 }]);
    let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Ga10x);
    assert_eq!(gpu.gsprm_load(), Err(-5));
    assert_eq!(events(), vec![Event::Request(P178.into()), Event::Request(P196.into()), Event::Release(2)]);
}

#[test]
fn copy_errors_do_not_trigger_a_new_firmware_request() {
    for fallback in [false, true] {
        reset(true, if fallback { vec![failed(-2, 0), found(2)] } else { vec![found(1)] });
        STATE.with(|cell| cell.borrow_mut().copy_result = Err(-22));
        let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(-22));
        STATE.with(|cell| assert!(cell.borrow().observations.is_empty()));
        assert_eq!(request_paths().len(), if fallback { 2 } else { 1 });
        assert_eq!(events().last(), Some(&Event::Release(if fallback { 2 } else { 1 })));
    }
}

#[test]
fn failed_booter_rebuild_releases_selected_firmware() {
    for which in [0, 1] {
        reset(true, vec![failed(-2, 0), found(2)]);
        STATE.with(|cell| cell.borrow_mut().booter_failure = Some((which, -12)));
        let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Ga10x);
        let old = (gpu.booter_load, gpu.booter_unload);
        assert_eq!(gpu.gsprm_load(), Err(-12));
        assert_eq!(gpu.release, Release::V580_178_04);
        assert_eq!((gpu.booter_load, gpu.booter_unload), old);
        let seen = events();
        assert!(!seen.iter().any(|event| matches!(event, Event::Copy(..))));
        assert_eq!(seen.last(), Some(&Event::Release(2)));
        let built: Vec<_> = seen.iter().filter_map(|event| {
            if let Event::BuildBooter(index, release) = event { Some((*index, *release)) } else { None }
        }).collect();
        assert_eq!(built, if which == 0 { vec![(0, Release::V580_196_07)] } else { vec![(0, Release::V580_196_07), (1, Release::V580_196_07)] });
    }
}

#[test]
fn ga100_auto_fallback_skips_release_without_booters() {
    reset(true, vec![failed(-2, 1), found(2)]);
    let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Ga100);
    assert_eq!(gpu.gsprm_load(), Err(-2));
    assert_eq!(gpu.release, Release::V580_178_04);
    assert_eq!(events(), vec![
        Event::Request("nvidia/580.178.04/gsp_tu10x.bin".into()), Event::Release(1),
    ]);
}

#[test]
fn non_ga10x_families_keep_their_firmware_paths_and_no_dma_rebuild() {
    for (family, file) in [(Family::Tu10x, "gsp_tu10x.bin"), (Family::Tu11x, "gsp_tu10x.bin"), (Family::Ad10x, "gsp_ga10x.bin")] {
        reset(true, vec![failed(-2, 0), found(2)]);
        let mut gpu = Ga10xGsp::new(Release::V580_178_04, family);
        assert_eq!(gpu.gsprm_load(), Ok(()));
        assert_eq!(gpu.release, Release::V580_196_07);
        assert_eq!(request_paths(), vec![format!("nvidia/580.178.04/{file}"), format!("nvidia/580.196.07/{file}")]);
        assert!(!events().iter().any(|event| matches!(event, Event::FreeBooter(..) | Event::BuildBooter(..))));
    }
}

#[test]
fn r620_releases_never_cross_into_r580_fallback() {
    for (release, version) in [(Release::V620_70_06, "620.70.06"), (Release::V620_73_04, "620.73.04")] {
        reset(true, vec![failed(-2, 0), found(2)]);
        let mut gpu = Ga10xGsp::new(release, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(-2));
        assert_eq!(request_paths(), vec![format!("nvidia/{version}/gsp_ga10x.bin")]);
    }
}

#[test]
fn unsupported_family_does_not_request_firmware() {
    reset(true, vec![]);
    let mut gpu = Ga10xGsp::new(Release::V580_178_04, Family::Null);
    assert_eq!(gpu.gsprm_load(), Err(-95));
    assert!(events().is_empty());
}

#[test]
fn staging_failure_preserves_complete_old_pair_and_usable_signature_source() {
    #[derive(Clone, Copy, Debug)]
    enum Fault { Heap, Missing, Parse(u8), Allocate(u8), Map(u8), Write(u8) }
    for original in [Release::V580_178_04, Release::V580_196_07] {
        for patched in [false, true] {
            for fault in [Fault::Heap, Fault::Missing, Fault::Parse(0), Fault::Parse(1),
                          Fault::Allocate(0), Fault::Allocate(1), Fault::Map(0), Fault::Map(1),
                          Fault::Write(0), Fault::Write(1)] {
                reset(true, vec![failed(-2, 0), found(2)]);
                let mut gpu = Ga10xGsp::new(original, Family::Ga10x);
                gpu.booter_load.patched = patched;
                gpu.booter_unload.patched = patched;
                let old = (gpu.booter_load, gpu.booter_unload);
                let error = STATE.with(|cell| {
                    let mut state = cell.borrow_mut();
                    match fault {
                        Fault::Heap => { state.heap_failure = true; -12 }
                        Fault::Missing => { state.missing_booters = true; -95 }
                        Fault::Parse(which) => { state.bad_booter = Some(which); -22 }
                        Fault::Allocate(which) => { state.booter_failure = Some((which, -12)); -12 }
                        Fault::Map(which) => { state.map_failure = Some((which, -5)); -5 }
                        Fault::Write(which) => { state.write_failure = Some((which, -5)); -5 }
                    }
                });
                assert_eq!(gpu.gsprm_load(), Err(error), "{fault:?}");
                assert_eq!(gpu.release, original, "{fault:?}: wrong release for cleanup");
                assert_eq!((gpu.booter_load, gpu.booter_unload), old, "{fault:?}: old owner changed");
                assert!(!events().iter().any(|event| matches!(event, Event::Copy(..))));
                assert_eq!(events().last(), Some(&Event::Release(2)));
                STATE.with(|cell| {
                    let mut state = cell.borrow_mut();
                    let live: HashSet<_> = state.buffers.keys().copied().collect();
                    assert_eq!(live, HashSet::from([10, 11]), "{fault:?}: leaked or freed DMA owner");
                    assert!(state.freed.iter().all(|id| *id >= 100), "old cleanup buffer was freed");
                    assert_eq!(state.freed.len(), state.freed.iter().copied().collect::<HashSet<_>>().len());
                    state.missing_booters = false;
                    state.bad_booter = None;
                });
                // The actual hs_patch must still select this old image's signature.
                assert_eq!(gpu.hs_patch(1), Ok(()), "{fault:?}: unload cannot be patched");
                assert!(gpu.booter_unload.patched);
                if !patched {
                    let image = blob_for(original, 1);
                    let u = old.1.ucode;
                    let at = old.1.sigs_off as usize + u.signature_index(0).unwrap() as usize * u.sig_size as usize;
                    let expected = &image[at..at + u.sig_size as usize];
                    STATE.with(|cell| {
                        let state = cell.borrow();
                        let data = &state.buffers[&11];
                        assert_eq!(&data[u.sig_base_img as usize..u.sig_base_img as usize + expected.len()], expected);
                    });
                }
            }
        }
    }
}

#[test]
fn committed_new_pair_remains_owned_when_firmware_copy_fails() {
    for (original, selected) in [(Release::V580_178_04, Release::V580_196_07),
                                 (Release::V580_196_07, Release::V580_178_04)] {
        reset(true, vec![failed(-2, 0), found(2)]);
        STATE.with(|cell| cell.borrow_mut().copy_result = Err(-22));
        let mut gpu = Ga10xGsp::new(original, Family::Ga10x);
        assert_eq!(gpu.gsprm_load(), Err(-22));
        assert_eq!(gpu.release, selected);
        for (which, h) in [(0, gpu.booter_load), (1, gpu.booter_unload)] {
            let parsed = fw::parse_booter(blob_for(selected, which)).unwrap();
            assert!(h.buf.live && !h.patched);
            assert_eq!(h.ucode, parsed.ucode);
            assert_eq!(h.sigs_off, parsed.sigs_off);
            assert_eq!(h.sig_src, if which == 0 { 2 } else { 3 });
            assert_eq!(h.buf.backing.id, 100 + u64::from(which));
        }
        STATE.with(|cell| {
            let state = cell.borrow();
            assert_eq!(state.freed, vec![10, 11]);
            assert_eq!(state.buffers.keys().copied().collect::<HashSet<_>>(), HashSet::from([100, 101]));
        });
        assert_eq!(gpu.hs_patch(1), Ok(()));
        assert!(gpu.booter_unload.patched);
        let _ = events();
    }
}
'''


def make_harness(source: str, image: str, core: str, pci: str, le: str, firmware: str) -> str:
    method = extract_item(source, r"^[ \t]*fn gsprm_load\(")
    release = extract_item(image, r"^pub enum GspFwRelease\b")
    path = extract_item(image, r"^pub const fn firmware_filename_cstr_for_release\(")
    # The shared path can use the original path table or the independent
    # container descriptor proposed in #1107. Always extract real production
    # declarations; never substitute a fake filename/probe implementation.
    containers = []
    if re.search(r"^pub enum FirmwareContainer\b", image, re.MULTILINE):
        for pattern in (r"^pub enum FirmwareContainer\b", r"^impl FirmwareContainer\b",
                        r"^pub struct FirmwareFiles\b", r"^macro_rules! files\b",
                        r"^impl FirmwareFiles\b"):
            containers.append(extract_item(image, pattern))
    alias = re.search(
        r"^pub\(crate\) use nv_rs_core::gpu::gsp_image::FirmwareRequestError as RequestError;",
        firmware, re.MULTILINE)
    if alias is None:
        raise ValueError("missing shared production RequestError alias")
    methods = ["booter_build", "booter_build_from_blob"]
    methods += [name for name in ("booter_build_image", "booter_rebuild_for_release")
                if re.search(rf"fn {name}\(", source)]
    replacements = {
        "@ALLOC_STATE@": extract_item(source, r"^pub\(crate\) fn alloc_state\("),
        "@BOOT_FAILURE@": extract_item(source, r"^pub\(crate\) struct BootFailure\b"),
        "@BOOT_ENTRY@": extract_item(source, r"^pub\(crate\) fn boot\("),
        "@PCI_STATUS@": extract_item(pci, r"^fn status\("),
        "@BOOT_BUS_MASTER_IMPL@": extract_item(pci, r"^impl BootBusMaster\b"),
        "@NEW_INTO@": extract_item(source, r"^[ \t]*fn new_into\("),
        "@READ_REG@": extract_item(source, r"^[ \t]*fn rd\(&self, a:"),
        "@SETUP_SYSMEM_FLUSH@": extract_item(source, r"^[ \t]*fn setup_sysmem_flush\("),
        "@IS_TURING@": extract_item(core, r"^pub const fn is_turing\("),
        "@USES_TU_FALCONS@": extract_item(core, r"^pub const fn uses_tu_falcons\("),
        "@RELEASE_ENUM@": release, "@PATH_FUNCTION@": path, "@LOAD_METHOD@": method,
        "@BOOTER_METHODS@": "\n".join(extract_item(source, rf"^[ \t]*fn {name}\(") for name in methods),
        "@FW_ERROR@": extract_item(core, r"^pub enum Error\b"),
        "@HS_UCODE@": extract_item(core, r"^pub struct HsUcode\b"),
        "@HS_UCODE_IMPL@": extract_item(core, r"^impl HsUcode\b"),
        "@BOOTER_STRUCT@": extract_item(core, r"^pub struct Booter\b"),
        "@PARSE_BOOTER@": extract_item(core, r"^pub fn parse_booter\("),
        "@FW_RD32@": extract_item(core, r"^pub fn rd32\("),
        "@FW_SPAN@": extract_item(core, r"^pub fn span\("),
        "@ALIGN_UP@": extract_item(core, r"^pub const fn align_up\("),
        "@FW_ERRNO@": extract_item(source, r"^fn fw_errno\("),
        "@LE_GET@": extract_item(le, r"^pub\(crate\) mod get\b"),
        "@REQUESTED@": extract_item(firmware, r"^pub\(crate\) struct Requested\b"),
        "@REQUEST_ALIAS@": alias.group().replace("use nv_rs_core::", "use crate::nv_rs_core::", 1),
        "@CONTAINER_DECLARATIONS@": "\n".join(containers),
        "@REQUEST_ERROR@": extract_item(image, r"^pub enum FirmwareRequestError\b"),
        "@REQUEST_ERROR_IMPL@": extract_item(image, r"^impl FirmwareRequestError\b"),
        "@PROBE_ERROR@": extract_item(image, r"^pub enum FirmwareProbeError\b"),
        "@PROBE_POLICY@": extract_item(image, r"^pub enum FirmwareRetryPolicy\b"),
        "@PROBE_FUNCTION@": extract_item(image, r"^pub fn probe_firmware\b"),
        "@REQUEST_CSTR@": extract_item(firmware, r"^pub\(crate\) unsafe fn request_cstr\("),
        "@DMA_BUF@": extract_item(source, r"^pub\(crate\) struct DmaBuf\b"),
        "@DMA_ALLOC@": extract_item(source, r"^[ \t]*pub fn alloc_into\("),
        "@DMA_FREE@": extract_item(source, r"^[ \t]*pub fn free\(&mut self, dma:"),
        "@DMA_WRITE@": extract_item(source, r"^[ \t]*pub fn write\(&self, dma:"),
        "@HS_STRUCT@": extract_item(source, r"^struct Hs\b"),
        "@HS_PATCH@": extract_item(source, r"^[ \t]*fn hs_patch\("),
        "@HS_SELECT@": extract_item(source, r"^[ \t]*fn hs\("),
        "@HS_AND_DMA@": extract_item(source, r"^[ \t]*fn hs_and_dma\("),
    }
    harness = FIXTURE
    for marker, content in replacements.items():
        harness = harness.replace(marker, content)
    return harness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="src/nvidia/kernel/ga10x_gsp.rs")
    parser.add_argument("image", type=Path, help="src/nvidia/src/gpu/gsp_image.rs")
    parser.add_argument("--core", type=Path, help="src/nvidia/src/gpu/ga10x_gsp.rs (defaults beside image)")
    parser.add_argument("--rustc", default="rustc")
    parser.add_argument("--emit-only", type=Path)
    args = parser.parse_args()
    try:
        core = args.core or args.image.with_name("ga10x_gsp.rs")
        harness = make_harness(
            args.source.read_text(), args.image.read_text(), core.read_text(),
            args.source.with_name("pci.rs").read_text(),
            core.parent.parent.joinpath("le.rs").read_text(),
            args.source.with_name("firmware_pack.rs").read_text(),
        )
        if args.emit_only:
            args.emit_only.write_text(harness)
            print(f"Generated {args.emit_only}; Rust tests were not run.")
            return 0
        with tempfile.TemporaryDirectory(prefix="ga10x-firmware-request-") as directory:
            source = Path(directory) / "firmware_request.rs"
            binary = Path(directory) / "firmware-request-tests"
            source.write_text(harness)
            compiled = subprocess.run([args.rustc, "--edition=2021", "--test", "-Dwarnings", str(source), "-o", str(binary)], timeout=60, check=False)
            if compiled.returncode:
                return compiled.returncode
            return subprocess.run([str(binary), "--test-threads=1"], timeout=10, check=False).returncode
    except (OSError, ValueError, UnicodeError, subprocess.TimeoutExpired) as error:
        print(f"production Rust firmware-request tests could not run: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
