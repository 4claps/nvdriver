#[path = "../../src/nvidia/kernel/dma.rs"]
mod linux_dma;
use linux_dma as dma;
#[path = "../../src/nvidia/kernel/page_tables.rs"]
mod page_tables;
use core::ffi::c_void;
static OS_MOCK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
use nv_rs_core::dma::{Backend, Constraints, Error, Manager, PinKind};
unsafe extern "C" {
    fn fixture_pci_create() -> *mut c_void;
    fn fixture_pci_close(p: *mut c_void) -> i32;
    fn fixture_live_dma() -> u32;
    fn fixture_volta_sys_pde(address: u64, depth: u32, ats: u32) -> u64;
    fn fixture_volta_small_sys_pde(address: u64) -> u64;
    fn fixture_volta_video_pte(address: u64) -> u64;
}
#[test]
fn actual_rust_backend_links_actual_c_adapter() {
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let pci = unsafe { fixture_pci_create() };
    assert!(!pci.is_null());
    let backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let mut manager = Manager::<_, 4>::new(
        backend,
        Constraints {
            dma_bits: 40,
            max_segment_bytes: 65536,
            segment_boundary_mask: 65535,
        },
    )
    .unwrap();
    let handle = manager.allocate(4096, 4096).unwrap();
    assert!(manager.info(handle).unwrap().backing.coherent);
    manager.sync_for_device(handle, 0, 4096).unwrap();
    manager.sync_for_cpu(handle, 0, 4096).unwrap();
    manager.write_cpu(handle, 4092, &[1, 2, 3, 4]).unwrap();
    let mut bytes = [0u8; 4];
    manager.read_cpu(handle, 4092, &mut bytes).unwrap();
    assert_eq!(bytes, [1, 2, 3, 4]);
    assert_eq!(
        manager.write_cpu(handle, 4093, &[1, 2, 3, 4]),
        Err(Error::InvalidRequest)
    );
    let pin = manager.pin(handle, PinKind::InFlight).unwrap();
    assert_eq!(manager.write_cpu(handle, 0, &[9]), Err(Error::Busy));
    assert_eq!(manager.read_cpu(handle, 0, &mut bytes), Err(Error::Busy));

    let flush_before = unsafe { fixture_full_barriers() };
    assert_eq!(manager.flush_system_memory(handle), Err(Error::Busy));
    assert_eq!(unsafe { fixture_full_barriers() }, flush_before);
    assert_eq!(manager.free(handle), Err(Error::Busy));
    manager.unpin(pin).unwrap();
    manager.free(handle).unwrap();
    assert_eq!(unsafe { fixture_live_dma() }, 0);
    let backend = match manager.shutdown() {
        Ok(b) => b,
        Err(_) => panic!("shutdown failed"),
    };
    if let Err(f) = backend.close() {
        panic!("context close failed: {:?}", f.error);
    }
    let mut backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let backing = backend.allocate(4096, 4096).unwrap();
    unsafe {
        backend
            .write_backing(&backing, 4092, &[10, 20, 30, 40])
            .unwrap();
    }
    let mut copied = [0u8; 4];
    unsafe {
        backend.read_backing(&backing, 4092, &mut copied).unwrap();
    }
    assert_eq!(copied, [10, 20, 30, 40]);
    assert!(unsafe { backend.read_backing(&backing, 4093, &mut copied) }.is_err());

    let failure = match backend.close() {
        Ok(()) => panic!("live allocation must keep context"),
        Err(f) => f,
    };
    assert_eq!(failure.error.0, -16);
    let mut backend = failure.backend;
    backend.release(&backing).unwrap();
    assert!(backend.close().is_ok());
    let backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let manager = Manager::<_, 16>::new(
        backend,
        Constraints {
            dma_bits: 40,
            max_segment_bytes: 65536,
            segment_boundary_mask: 65535,
        },
    )
    .unwrap();
    let mut root = match page_tables::UnpublishedRoot::build(
        manager,
        nv_rs_core::mmu::Architecture::Volta,
        true,
    ) {
        Ok(r) => r,
        Err(_) => panic!("root creation failed"),
    };
    let address = root.dma_address().unwrap();
    let pte = nv_rs_core::mmu::Pte {
        address: 0x800000,
        aperture: nv_rs_core::mmu::Aperture::Video,
        protection: nv_rs_core::mmu::Protection::ReadWriteAtomic,
        cached: true,
        access_counters_disabled: false,
    };
    root.map_4k(0x12345000, pte).unwrap();
    assert_eq!(root.table_count(), 5);
    let words = root.inspect_4k(0x12345000).unwrap();
    let addresses = root.inspect_addresses_4k(0x12345000).unwrap();
    assert_eq!(addresses[0], address);
    for level in 0..3 {
        assert_eq!(words[level], unsafe {
            fixture_volta_sys_pde(addresses[level + 1], level as u32, 1)
        });
    }
    assert_eq!(words[3], unsafe {
        fixture_volta_small_sys_pde(addresses[4])
    });
    assert_eq!(words[4], unsafe { fixture_volta_video_pte(pte.address) });
    let pins = match root.freeze() {
        Ok(p) => p,
        Err(_) => panic!("freeze"),
    };
    assert!(root.map_4k(0x12346000, pte).is_err());
    let failure = match root.close() {
        Ok(_) => panic!("frozen root must retain ownership"),
        Err(f) => f,
    };
    assert_eq!(failure.error, nv_rs_core::mmu::table_store::Error::Busy);
    let mut root = failure.root;
    assert!(unsafe { root.thaw_after_gpu_quiescence(pins) }.is_ok());
    root.unmap_4k(0x12345000).unwrap();
    assert_eq!(root.inspect_4k(0x12345000).unwrap()[4], 0);
    root.recover().unwrap();
    let backend = match root.close() {
        Ok(b) => b,
        Err(_) => panic!("root close"),
    };
    assert!(backend.close().is_ok());
    assert_eq!(unsafe { fixture_live_dma() }, 0);
    let backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let manager = Manager::<_, 16>::new(
        backend,
        Constraints {
            dma_bits: 40,
            max_segment_bytes: 65536,
            segment_boundary_mask: 65535,
        },
    )
    .unwrap();
    let failure = match page_tables::UnpublishedRoot::build(
        manager,
        nv_rs_core::mmu::Architecture::Hopper,
        false,
    ) {
        Ok(_) => panic!("unsupported57-bit root"),
        Err(f) => f,
    };
    assert_eq!(
        failure.error,
        nv_rs_core::mmu::table_store::Error::UnsupportedArchitecture
    );
    let backend = match failure.root.close() {
        Ok(b) => b,
        Err(_) => panic!("failed build cleanup"),
    };
    assert!(backend.close().is_ok());
    assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
}

#[path = "../../src/nvidia/kernel/gpu.rs"]
#[allow(dead_code)]
mod kernel_gpu;
struct GpuTestOwner {
    gpu: *mut core::mem::MaybeUninit<kernel_gpu::KernelGpu>,
    pci: *mut c_void,
    destroyed: *const core::sync::atomic::AtomicU32,
    retries: *const core::sync::atomic::AtomicU32,
    close_result: *const core::sync::atomic::AtomicI32,
}
unsafe extern "C" fn destroy_gpu_owner(owner: *mut c_void) {
    unsafe {
        use core::sync::atomic::Ordering;
        let owner = Box::from_raw(owner.cast::<GpuTestOwner>());
        (*owner.close_result).store(fixture_pci_close(owner.pci), Ordering::Release);
        (*owner.destroyed).fetch_add(1, Ordering::AcqRel);
        drop(Box::from_raw(owner.gpu)); // MaybeUninit: Rust already destroyed the GPU.
    }
}
static PENDING_RETRY_GPU: core::sync::atomic::AtomicPtr<kernel_gpu::KernelGpu> =
    core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());
unsafe extern "C" fn retry_gpu_owner(owner: *mut c_void) {
    unsafe {
        let owner = &*owner.cast::<GpuTestOwner>();
        PENDING_RETRY_GPU.store(owner.gpu.cast(), core::sync::atomic::Ordering::Release);
        (*owner.retries).fetch_add(1, core::sync::atomic::Ordering::AcqRel);
    }
}
unsafe fn prepare_pinned_gpu(
    destroyed: &core::sync::atomic::AtomicU32,
    retries: &core::sync::atomic::AtomicU32,
    close_result: &core::sync::atomic::AtomicI32,
) -> (*mut kernel_gpu::KernelGpu, *mut c_void) {
    unsafe {
        let pci = fixture_pci_create();
        assert!(!pci.is_null());
        let gpu = Box::into_raw(Box::new(
            core::mem::MaybeUninit::<kernel_gpu::KernelGpu>::uninit(),
        ));
        let info = kernel_gpu::ProbeInfo {
            vendor: 0x10de,
            device: 0x1db5,
            subvendor: 0x10de,
            subdevice: 0,
            boot0: 0x140000a1,
            boot1: 0,
            boot42: 0x14000000,
        };
        assert_eq!(kernel_gpu::nv_rs_gpu_prepare(pci, &info, gpu.cast()), 0);
        let owner = Box::into_raw(Box::new(GpuTestOwner {
            gpu,
            pci,
            destroyed,
            retries,
            close_result,
        }));
        assert_eq!(
            kernel_gpu::nv_rs_gpu_set_cleanup(
                gpu.cast(),
                owner.cast(),
                Some(destroy_gpu_owner),
                Some(retry_gpu_owner)
            ),
            0
        );
        (gpu.cast(), pci)
    }
}
unsafe extern "C" {
    fn fixture_fail_context_closes(count: u32);
    fn fixture_pci_remove(pci: *mut c_void);
    fn fixture_module_pins() -> u32;
    fn fixture_fail_module_gets(count: u32);
}
#[test]
fn gpu_storage_leases_block_unique_close_and_retry_removed_cleanup() {
    use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let destroyed = AtomicU32::new(0);
    let retries = AtomicU32::new(0);
    let close_result = AtomicI32::new(-999);
    unsafe {
        let (gpu, pci) = prepare_pinned_gpu(&destroyed, &retries, &close_result);
        let first = kernel_gpu::GpuLease::acquire_pinned(gpu).unwrap();
        assert!(first.matches_pci(pci));
        assert!(!first.matches_pci(core::ptr::null_mut()));
        let second = first.try_clone().unwrap();
        assert_eq!(fixture_module_pins(), 2);
        assert!(!first.hardware_ready());
        assert_eq!(kernel_gpu::nv_rs_gpu_close(gpu), -16);
        drop(first);
        kernel_gpu::nv_rs_gpu_mark_removed(gpu);
        fixture_pci_remove(pci);
        assert!(matches!(second.try_clone(), Err(-19)));
        kernel_gpu::nv_rs_gpu_release_driver(gpu);
        assert_eq!(destroyed.load(Ordering::Acquire), 0);
        fixture_fail_context_closes(1);
        drop(second);
        assert_eq!(fixture_module_pins(), 0);
        assert_eq!(retries.load(Ordering::Acquire), 1);
        assert_eq!(destroyed.load(Ordering::Acquire), 0);
        let retry_gpu = PENDING_RETRY_GPU.swap(core::ptr::null_mut(), Ordering::AcqRel);
        assert!(!retry_gpu.is_null());
        assert!(matches!(
            kernel_gpu::GpuLease::acquire_pinned(retry_gpu),
            Err(-19)
        ));
        kernel_gpu::nv_rs_gpu_retry_cleanup(retry_gpu);
        assert_eq!(destroyed.load(Ordering::Acquire), 1);
        assert_eq!(close_result.load(Ordering::Acquire), 0);
    }
}
#[test]
fn final_gpu_lease_can_handoff_cleanup_from_another_thread() {
    use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    use std::sync::Barrier;
    struct SendLease(kernel_gpu::GpuLease);
    // This fixture transfers only atomic lease operations; no MMIO/GPU state
    // mutation crosses threads. Production callers still use their OS locks.
    unsafe impl Send for SendLease {}
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let destroyed = AtomicU32::new(0);
    let retries = AtomicU32::new(0);
    let close_result = AtomicI32::new(-999);
    let (gpu, pci) = unsafe { prepare_pinned_gpu(&destroyed, &retries, &close_result) };
    let lease = SendLease(unsafe { kernel_gpu::GpuLease::acquire_pinned(gpu).unwrap() });
    let entered = Barrier::new(2);
    let removed = Barrier::new(2);
    std::thread::scope(|scope| {
        let send = lease;
        let entered_ref = &entered;
        let removed_ref = &removed;
        scope.spawn(move || {
            let lease = send;
            for _ in 0..1000 {
                drop(lease.0.try_clone().unwrap());
            }
            entered_ref.wait();
            removed_ref.wait();
            assert!(matches!(lease.0.try_clone(), Err(-19)));
            assert!(!lease.0.hardware_ready());
            drop(lease);
        });
        entered.wait();
        unsafe {
            assert_eq!(kernel_gpu::nv_rs_gpu_close(gpu), -16);
            kernel_gpu::nv_rs_gpu_mark_removed(gpu);
            fixture_pci_remove(pci);
            kernel_gpu::nv_rs_gpu_release_driver(gpu);
        }
        assert_eq!(destroyed.load(Ordering::Acquire), 0);
        removed.wait();
    });
    assert_eq!(destroyed.load(Ordering::Acquire), 1);
    assert_eq!(retries.load(Ordering::Acquire), 0);
    assert_eq!(close_result.load(Ordering::Acquire), 0);
}
#[test]
fn driver_reference_alone_destroys_removed_gpu_without_retry() {
    use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let destroyed = AtomicU32::new(0);
    let retries = AtomicU32::new(0);
    let result = AtomicI32::new(-999);
    unsafe {
        let (gpu, pci) = prepare_pinned_gpu(&destroyed, &retries, &result);
        assert_eq!(kernel_gpu::nv_rs_gpu_close(gpu), -16);
        fixture_fail_module_gets(1);
        assert!(matches!(
            kernel_gpu::GpuLease::acquire_pinned(gpu),
            Err(-19)
        ));
        assert_eq!(fixture_module_pins(), 0);
        kernel_gpu::nv_rs_gpu_mark_removed(gpu);
        fixture_pci_remove(pci);
        assert!(matches!(
            kernel_gpu::GpuLease::acquire_pinned(gpu),
            Err(-19)
        ));
        kernel_gpu::nv_rs_gpu_release_driver(gpu);
    }
    assert_eq!(destroyed.load(Ordering::Acquire), 1);
    assert_eq!(retries.load(Ordering::Acquire), 0);
    assert_eq!(result.load(Ordering::Acquire), 0);
}
#[test]
fn probe_preparation_retains_and_releases_actual_adapter_lease() {
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    // Deliberately synthetic chip identity atop the mock OS device. This tests
    // the production preparation lifecycle, not real GV100 admission or boot.
    let pci = unsafe { fixture_pci_create() };
    assert!(!pci.is_null());
    let info = kernel_gpu::ProbeInfo {
        vendor: 0x10de,
        device: 0x1db5,
        subvendor: 0x10de,
        subdevice: 0,
        boot0: 0x140000a1,
        boot1: 0,
        boot42: 0x14000000,
    };
    let mut bad = info;
    bad.vendor = 0x1234;
    assert!(unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) }.is_err());
    bad = info;
    bad.boot0 = u32::MAX;
    bad.boot42 = u32::MAX;
    assert!(unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) }.is_err());
    bad = info;
    bad.boot0 = 0xbadf_5040;
    assert!(matches!(
        unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) },
        Err(-19)
    ));
    bad = info;
    bad.boot0 = u32::MAX;
    assert!(matches!(
        unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) },
        Err(-19)
    ));
    bad = info;
    bad.boot42 = 0xbadf_5040;
    assert!(matches!(
        unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) },
        Err(-19)
    ));
    bad = info;
    bad.boot0 = 0;
    bad.boot42 = 1;
    // Zero architecture placeholders in the recovered table are not chips.
    assert!(matches!(
        unsafe { kernel_gpu::KernelGpu::prepare(pci, bad) },
        Err(-95)
    ));
    let mut gpu = unsafe { kernel_gpu::KernelGpu::prepare(pci, info) }.unwrap();
    assert!(!gpu.hardware_ready());
    assert_eq!(gpu.device(), 0x1db5);
    assert_eq!(gpu.architecture(), (0x14, 0));
    assert_eq!(gpu.boot().boot42, 0x14000000);
    assert_eq!(unsafe { fixture_pci_close(pci) }, -16);
    gpu.close().unwrap();
    assert!(gpu.close().is_err());
    assert_eq!(unsafe { fixture_live_dma() }, 0);
    assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
}

#[path = "../../src/nvidia/kernel/instance.rs"]
mod instance;
unsafe extern "C" {
    fn fixture_full_barriers() -> u32;
    fn fixture_ramin_base_low(address: u64) -> u64;
    fn fixture_ramin_base_high(address: u64) -> u64;
}
#[test]
fn actual_linux_instance_backing_commits_root_words_and_flushes_sysmem() {
    use nv_rs_core::mmu::{
        instance::{Update, VaLimit},
        ramin::{self, Aperture, BaseFeatures, RootDescriptor, Target},
        Architecture,
    };
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let pci = unsafe { fixture_pci_create() };
    assert!(!pci.is_null());
    let constraints = Constraints {
        dma_bits: 40,
        max_segment_bytes: 65536,
        segment_boundary_mask: u64::MAX,
    };
    let backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let manager = Manager::<_, 8>::new(backend, constraints).unwrap();
    let mut root = page_tables::UnpublishedRoot::uninitialized(manager, Architecture::Volta, false);
    root.initialize().unwrap();
    let root_address = root.dma_address().unwrap();
    let backend = unsafe { linux_dma::LinuxDma::from_owned_pci(pci, 40) }.unwrap();
    let manager = Manager::<_, 1>::new(backend, constraints).unwrap();
    let mut instance = instance::LinuxInstance::new(manager);
    instance.initialize().unwrap();
    let mut zero = [0x99; 16];
    instance.read_unpublished(512, &mut zero).unwrap();
    assert_eq!(zero, [0; 16]);
    assert!(instance.dma_address().is_err());
    let pdb = ramin::encode_pdb(
        Some(RootDescriptor {
            dma_address: root_address,
            aperture: Aperture::SystemCoherent,
            volatile: false,
        }),
        Target::Base,
        true,
        BaseFeatures {
            version2: true,
            big_page_64k: true,
        },
    )
    .unwrap();
    instance
        .commit(Update {
            pdb,
            va_limit: Some(VaLimit {
                offset: 520,
                value: 0x1fffffffffff,
            }),
            ats: ramin::encode_ats(true, Some(7)).unwrap(),
            magic: None,
        })
        .unwrap();
    assert!(instance.freeze().is_err());
    assert!(instance.dma_address().is_err());
    let mut actual = [0; 4];
    instance.read_unpublished(512, &mut actual).unwrap();
    assert_eq!(
        u32::from_le_bytes(actual),
        unsafe { fixture_ramin_base_low(root_address) } as u32
    );
    instance.read_unpublished(516, &mut actual).unwrap();
    assert_eq!(
        u32::from_le_bytes(actual),
        unsafe { fixture_ramin_base_high(root_address) } as u32
    );
    instance.read_unpublished(540, &mut actual).unwrap();
    assert_eq!(u32::from_le_bytes(actual), 0x80000007);
    let before = unsafe { fixture_full_barriers() };
    instance.flush_system_memory().unwrap();
    assert_eq!(unsafe { fixture_full_barriers() }, before + 1);
    assert_ne!(instance.dma_address().unwrap(), root_address);
    let root_pins = match root.freeze() {
        Ok(p) => p,
        Err(_) => panic!("root pin failed"),
    };
    let pin = instance.freeze().unwrap();
    assert!(instance.close().is_err());
    assert!(instance.read_unpublished(512, &mut actual).is_err());
    assert_eq!(unsafe { fixture_pci_close(pci) }, -16);
    // Neither block was installed in hardware; all GPU references are absent.
    unsafe { instance.thaw_after_gpu_quiescence(pin) }.unwrap();
    instance.close().unwrap();
    assert!(instance.initialize().is_err());
    assert_eq!(unsafe { fixture_live_dma() }, 1);
    assert!(instance.recover().is_err());
    if unsafe { root.thaw_after_gpu_quiescence(root_pins) }.is_err() {
        panic!("root thaw failed");
    }
    root.drain_and_close().unwrap();
    assert_eq!(unsafe { fixture_live_dma() }, 0);
    assert_eq!(unsafe { fixture_pci_close(pci) }, 0);
}

unsafe extern "C" {
    fn fixture_register_reset();
    fn fixture_register_accesses() -> u32;
}
#[test]
fn register_owner_retains_gpu_module_and_pci_and_blocks_removed_access() {
    use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    let destroyed = AtomicU32::new(0);
    let retries = AtomicU32::new(0);
    let closed = AtomicI32::new(-999);
    unsafe {
        let (gpu, pci) = prepare_pinned_gpu(&destroyed, &retries, &closed);
        fixture_register_reset();
        let lease = kernel_gpu::GpuLease::acquire_pinned(gpu).unwrap();
        assert_eq!(lease.identity(), Ok((0x14, 0)));
        assert!(matches!(lease.lock_register_io(), Err(-95)));
        fixture_fail_module_gets(1);
        assert!(matches!(lease.register_io(), Err(-19)));
        assert_eq!(fixture_module_pins(), 1);
        let mut registers = lease.register_io().unwrap();
        assert_eq!(fixture_module_pins(), 2);
        drop(lease);
        assert_eq!(fixture_module_pins(), 1);
        assert_eq!(registers.write(0x50, 0x12345678), Ok(()));
        assert_eq!(registers.read(0x50), Ok(0x12345678));
        assert_eq!(registers.read(3), Err(-22));
        let calls = fixture_register_accesses();
        kernel_gpu::nv_rs_gpu_mark_removed(gpu);
        // GPU removal alone denies entry before the separate PCI mark step.
        assert_eq!(registers.read(0x50), Err(-19));
        assert_eq!(registers.write(0x50, 0), Err(-19));
        assert_eq!(fixture_register_accesses(), calls);
        fixture_pci_remove(pci);
        kernel_gpu::nv_rs_gpu_release_driver(gpu);
        assert_eq!(destroyed.load(Ordering::Acquire), 0);
        assert_eq!(fixture_module_pins(), 1);
        drop(registers);
        assert_eq!(destroyed.load(Ordering::Acquire), 1);
        assert_eq!(closed.load(Ordering::Acquire), 0);
        assert_eq!(fixture_module_pins(), 0);
        assert_eq!(retries.load(Ordering::Acquire), 0);
    }
}

#[test]
fn locked_register_owner_unlocks_before_cleanup_and_rechecks_removed_after_lock() {
    use core::{
        mem::MaybeUninit,
        sync::atomic::{AtomicBool, AtomicI32, Ordering},
    };
    use std::sync::Mutex;
    struct Owner {
        gpu: *mut MaybeUninit<kernel_gpu::KernelGpu>,
        pci: *mut c_void,
        held: AtomicBool,
        status: AtomicI32,
        remove: bool,
        events: *const Mutex<Vec<u8>>,
    }
    unsafe extern "C" fn lock(opaque: *mut c_void) -> i32 {
        unsafe {
            let p = opaque.cast::<Owner>();
            (*(*p).events).lock().unwrap().push(1);
            let status = (*p).status.load(Ordering::Acquire);
            if status != 0 {
                return status;
            }
            assert!(!(*p).held.swap(true, Ordering::AcqRel));
            if (*p).remove {
                kernel_gpu::nv_rs_gpu_mark_removed((*p).gpu.cast());
            }
            0
        }
    }
    unsafe extern "C" fn unlock(opaque: *mut c_void) {
        unsafe {
            let p = opaque.cast::<Owner>();
            assert!((*p).held.swap(false, Ordering::AcqRel));
            (*(*p).events).lock().unwrap().push(2);
        }
    }
    unsafe extern "C" fn destroy(opaque: *mut c_void) {
        unsafe {
            let owner = Box::from_raw(opaque.cast::<Owner>());
            assert!(!owner.held.load(Ordering::Acquire));
            (*owner.events).lock().unwrap().push(3);
            assert_eq!(fixture_pci_close(owner.pci), 0);
            drop(Box::from_raw(owner.gpu));
        }
    }
    unsafe extern "C" fn retry(_: *mut c_void) {
        panic!("unexpected retry");
    }
    let _guard = OS_MOCK_LOCK.lock().unwrap();
    for (status, remove) in [(0, false), (-11, false), (0, true)] {
        let events = Mutex::new(Vec::new());
        unsafe {
            let pci = fixture_pci_create();
            let storage = Box::into_raw(Box::new(MaybeUninit::<kernel_gpu::KernelGpu>::uninit()));
            let owner = Box::into_raw(Box::new(Owner {
                gpu: storage,
                pci,
                held: AtomicBool::new(false),
                status: AtomicI32::new(status),
                remove,
                events: &events,
            }));
            let info = kernel_gpu::ProbeInfo {
                vendor: 0x10de,
                device: 0x1db5,
                subvendor: 0x10de,
                subdevice: 0,
                boot0: 0x140000a1,
                boot1: 0,
                boot42: 0x14000000,
            };
            // Half a lock contract is rejected before constructing DMA state.
            assert_eq!(
                kernel_gpu::nv_rs_gpu_prepare_owned(
                    pci,
                    &info,
                    storage.cast(),
                    owner.cast(),
                    Some(destroy),
                    Some(retry),
                    Some(lock),
                    None
                ),
                -22
            );
            assert_eq!(fixture_live_dma(), 0);
            assert_eq!(
                kernel_gpu::nv_rs_gpu_prepare_owned(
                    pci,
                    &info,
                    storage.cast(),
                    owner.cast(),
                    Some(destroy),
                    Some(retry),
                    Some(lock),
                    Some(unlock)
                ),
                0
            );
            let gpu = storage.cast();
            let lease = kernel_gpu::GpuLease::acquire_pinned(gpu).unwrap();
            let result = lease.lock_register_io();
            if status != 0 {
                assert!(matches!(result, Err(-11)));
            } else if remove {
                assert!(matches!(result, Err(-19)));
            } else {
                let mut registers = result.unwrap();
                assert_eq!(registers.write(0x50, 42), Ok(()));
                assert_eq!(registers.read(0x50), Ok(42));
                drop(lease);
                kernel_gpu::nv_rs_gpu_mark_removed(gpu);
                fixture_pci_remove(pci);
                kernel_gpu::nv_rs_gpu_release_driver(gpu);
                assert_eq!(*events.lock().unwrap(), [1]);
                drop(registers);
                assert_eq!(*events.lock().unwrap(), [1, 2, 3]);
                assert_eq!(fixture_module_pins(), 0);
                continue;
            }
            drop(lease);
            kernel_gpu::nv_rs_gpu_mark_removed(gpu);
            fixture_pci_remove(pci);
            kernel_gpu::nv_rs_gpu_release_driver(gpu);
            assert_eq!(
                *events.lock().unwrap(),
                if remove { vec![1, 2, 3] } else { vec![1, 3] }
            );
            assert_eq!(fixture_module_pins(), 0);
        }
    }
}

#[path = "../../src/nvidia/kernel/fault_ring.rs"]
mod fault_ring;
#[path = "fault_ring_ffi.rs"]
mod fault_ring_ffi;

use kernel_gpu as gpu;
#[path = "../../src/nvidia/kernel/fault_owner.rs"]
mod fault_owner;
#[path = "fault_owner_ffi.rs"]
mod fault_owner_ffi;

#[path = "../../src/nvidia/kernel/fault_bar2.rs"]
mod fault_bar2;
#[path = "fault_bar2_ffi.rs"]
mod fault_bar2_ffi;

#[path = "../../src/nvidia/kernel/native_program.rs"]
mod native_program;
#[path = "../../src/nvidia/kernel/small_vm.rs"]
mod small_vm;
#[path = "small_vm_ffi.rs"]
mod small_vm_ffi;

#[allow(dead_code)]
#[path = "../../src/nvidia/kernel/bar2_tables.rs"]
mod bar2_tables;
#[path = "bar2_tables_ffi.rs"]
mod bar2_tables_ffi;
#[allow(dead_code)]
#[path = "../../src/nvidia/kernel/vram.rs"]
mod vram;
#[path = "vram_ffi.rs"]
mod vram_ffi;

#[allow(dead_code)]
#[path = "../../src/nvidia/kernel/fifo_methods.rs"]
mod fifo_methods;
#[allow(dead_code)]
#[path = "../../src/nvidia/kernel/shared_bar2.rs"]
mod shared_bar2;

#[path = "shared_bar2_ffi.rs"]
mod shared_bar2_ffi;

#[path = "../../src/nvidia/kernel/nano_timer.rs"]
#[allow(dead_code)]
mod nano_timer;
#[path = "../../src/nvidia/kernel/timer_event.rs"]
#[allow(dead_code)]
mod timer_event;
#[path = "timer_event_ffi.rs"]
mod timer_event_ffi;
