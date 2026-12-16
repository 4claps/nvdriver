//! Execute the actual native LibOS builder against dirty, faultable CPU backing.
extern crate nv_rs_core;
use nv_rs_core::dma::BackendError as Errno;
use nv_rs_core::gpu::{ga10x_gsp as fw, gsp_gmc};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ptr;
use std::rc::Rc;

const GSP_PAGE: u64 = fw::GSP_PAGE;
const QUEUE_BYTES: u64 = 3 * GSP_PAGE;

fn fw_errno(_: fw::Error) -> i32 { -22 }

#[derive(Default)]
struct State {
    calls: usize,
    fail: usize,
    pages: BTreeMap<u64, Vec<u8>>,
    flushed: Vec<u64>,
    published: bool,
}
struct LinuxDma(Rc<RefCell<State>>);
impl LinuxDma {
    fn step(&self) -> Result<(), i32> {
        let mut s = self.0.borrow_mut();
        s.calls += 1;
        if s.calls == s.fail { Err(-5) } else { Ok(()) }
    }
    // Also compile the unmodified baseline, which has no OOM initialization fence.
    #[allow(dead_code)]
    fn flush_backing(&self, backing: &u64) -> Result<(), Errno> {
        self.step().map_err(Errno)?;
        self.0.borrow_mut().flushed.push(*backing);
        Ok(())
    }
    unsafe fn shared_cpu_ptr(&self, _: &u64, _: &u64) -> Result<(*mut u8, usize), Errno> {
        // Exercise the builder's supported uncached-CPU-pointer path; no MMIO.
        Err(Errno(-5))
    }
}
#[derive(Clone, Copy, Default)]
struct DmaBuf { backing: u64, mapping: u64 }
impl DmaBuf {
    fn alloc_into(&mut self, dma: &mut LinuxDma, bytes: u64) -> Result<(), i32> {
        assert_eq!(self.backing, 0);
        dma.step()?;
        let mut s = dma.0.borrow_mut();
        self.backing = 0x1000_0000 + s.pages.len() as u64 * 0x100_0000;
        self.mapping = self.backing;
        assert!(s.pages.insert(self.backing, vec![0xa5; bytes as usize]).is_none());
        Ok(())
    }
    fn addr(&self) -> u64 { self.mapping }
    fn write(&self, dma: &mut LinuxDma, offset: u64, bytes: &[u8]) -> Result<(), i32> {
        dma.step()?;
        let mut s = dma.0.borrow_mut();
        for e in bytes.chunks_exact(fw::LIBOS_ARG_BYTES) {
            if fw::rd64(e, 0).unwrap() == fw::libos_id8(b"OOMRPT") {
                let pa = fw::rd64(e, 8).unwrap();
                assert_eq!(fw::rd64(e, 16).unwrap(), 16 * 1024);
                assert_eq!(&e[24..], &[1, 1, 0, 0, 0, 0, 0, 0]);
                assert_eq!(s.pages[&pa], vec![0; 16 * 1024]);
                assert!(s.flushed.contains(&pa), "publication before checked initialization fence");
                s.published = true;
            }
        }
        let page = s.pages.get_mut(&self.backing).unwrap();
        page[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}
struct Ga10xGsp {
    dma: LinuxDma,
    libos: DmaBuf,
    logs: [DmaBuf; 8],
    shm: DmaBuf,
    rmargs: DmaBuf,
    oom_report: DmaBuf,
    elem: *mut u8,
    shm_cpu: *mut u8,
    shm_bytes: usize,
    queues: fw::Queues,
    gmc: bool,
    turing: bool,
}
impl Ga10xGsp {
    fn tu_falcons(&self) -> bool { self.turing }
    fn queues_init_gmc(&mut self) -> Result<(), i32> { self.dma.step() }
    fn note(&self, _: &[u8], _: u64, _: u64, _: u64, _: u64) {}
}
include!("libos_oom_production.inc");

fn run(profile: Option<usize>, turing: bool, fail: usize) -> usize {
    nv_rs_core::profile::select(profile);
    let state = Rc::new(RefCell::new(State { fail, ..Default::default() }));
    let mut scratch = vec![0x5a; fw::MAX_ELEMENT_BYTES];
    let mut g = Ga10xGsp {
        dma: LinuxDma(state.clone()), libos: DmaBuf::default(), logs: [DmaBuf::default(); 8],
        shm: DmaBuf::default(), rmargs: DmaBuf::default(), oom_report: DmaBuf::default(),
        elem: scratch.as_mut_ptr(), shm_cpu: ptr::null_mut(), shm_bytes: 0,
        queues: fw::Queues::new(QUEUE_BYTES), gmc: profile.is_some(), turing,
    };
    let result = g.libos_init();
    let s = state.borrow();
    if fail != 0 {
        assert_eq!(result, Err(-5), "profile={profile:?} failure={fail}");
        assert_eq!(s.calls, fail, "continued after failure");
    } else {
        assert_eq!(result, Ok(()));
        let args = &s.pages[&g.libos.addr()];
        let logs = if profile.is_some() { LOGS_GMC.len() } else if turing { 2 } else { 3 };
        let rmarg = &args[logs * 32..(logs + 1) * 32];
        assert_eq!(fw::rd64(rmarg, 0).unwrap(), fw::libos_id8(b"RMARGS"));
        assert_eq!(fw::rd64(rmarg, 8).unwrap(), g.rmargs.addr());
        let entry = &args[(logs + 1) * 32..(logs + 2) * 32];
        if profile == Some(1) {
            assert_eq!(fw::rd64(entry, 0).unwrap(), fw::libos_id8(b"OOMRPT"), "R620 missing OOMRPT");
            assert_eq!(fw::rd64(entry, 8).unwrap(), g.oom_report.addr());
            assert_ne!(g.oom_report.addr(), 0);
            assert!(s.published);
            assert!(args[(logs + 2) * 32..].iter().all(|&b| b == 0));
        } else {
            assert_eq!(g.oom_report.addr(), 0);
            assert!(!s.published);
            assert!(args[(logs + 1) * 32..].iter().all(|&b| b == 0));
        }
    }
    // The actual owner holds partial backing through an error. This fixture
    // never pretends to prove GPU quiescence or executes the native destructor.
    if g.oom_report.addr() != 0 { assert!(s.pages.contains_key(&g.oom_report.addr())); }
    s.calls
}
fn main() {
    let mut runs = 0;
    for profile in [None, Some(0), Some(1), Some(2)] {
        for turing in [false, true] {
            let calls = run(profile, turing, 0);
            runs += 1;
            for fail in 1..=calls { run(profile, turing, fail); runs += 1; }
        }
    }
    nv_rs_core::profile::select(None);
    println!("actual LibOS/OOM builder: {runs} success/failure cases passed; CPU backing only");
}
