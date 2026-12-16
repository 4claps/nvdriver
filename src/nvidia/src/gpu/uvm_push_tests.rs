use super::*;
extern crate std;
use std::vec;
use std::vec::Vec;

/// The stock functions' output (`tools/gen_uvm_push_vectors.py`): tuples of the inputs and the dwords, as the oracle
/// prints them.
#[allow(clippy::type_complexity)]
mod stock {
    include!("uvm_push_vectors.rs");
}

/// A push over a buffer of the stock push size filled with the oracle's fill word, with `flags` set.
fn run(flags: u8, f: impl FnOnce(&mut Push<&mut [u32]>) -> Result<()>) -> (Vec<u32>, u8) {
    let mut buf = vec![stock::FILL; stock::MAX_PUSH_DWORDS];
    let mut push = Push::new(buf.as_mut_slice(), MAX_PUSH_DWORDS);
    push.set_flag(flags);
    f(&mut push).unwrap();
    let (n, after) = (push.dwords() as usize, push.flags());
    (buf[..n].to_vec(), after)
}

fn address(kind: u8, a: u64) -> Address {
    match kind {
        0 => Address::Virtual(a),
        1 => Address::Physical(Aperture::Vid, a),
        2 => Address::Physical(Aperture::Sys, a),
        _ => unreachable!(),
    }
}

fn phys(kind: u8, a: u64) -> Phys {
    Phys {
        address: a,
        aperture: match kind {
            1 => Aperture::Vid,
            2 => Aperture::Sys,
            _ => unreachable!(),
        },
    }
}

fn membar(m: u8) -> Membar {
    match m {
        0 => Membar::None,
        1 => Membar::Gpu,
        2 => Membar::Sys,
        _ => unreachable!(),
    }
}

#[test]
fn constants_match_the_stock_build() {
    assert_eq!(stock::MAX_PUSH_DWORDS, MAX_PUSH_DWORDS as usize);
    assert_eq!(stock::CE_CLASS, 0xc7b5);
    assert_eq!(stock::SEMAPHORE_MAX_JUMP, SEMAPHORE_MAX_JUMP);
    assert_eq!(stock::GPFIFO_NOOP, GPFIFO_NOOP);
}

/// SET_OBJECT of the CE class on subchannel 0, and GP100_UVM_SW's on the SW subchannel 5.
#[test]
fn init_methods_match_stock() {
    assert_eq!(
        run(0, |p| p.ce_init(stock::CE_CLASS)),
        (stock::CE_INIT.to_vec(), 0)
    );
    assert_eq!(run(0, |p| p.host_init()), (stock::HOST_INIT.to_vec(), 0));
}

/// The CE semaphore release, its flush from the push membar (NONE before GPU before SYS), DISABLE_PLC; the flags it
/// leaves.
#[test]
fn ce_semaphore_release_matches_stock() {
    for &(va, payload, flags, after, words) in stock::CE_SEMAPHORE_RELEASE {
        let got = run(flags, |p| p.ce_semaphore_release(va, payload));
        assert_eq!(
            got,
            (words.to_vec(), after),
            "{va:#x} {payload:#x} {flags:#x}"
        );
    }
}

#[test]
fn ce_offsets_match_stock() {
    for &(out, words) in stock::OFFSET_OUT {
        assert_eq!(run(0, |p| p.ce_offset_out(out)).0, words, "{out:#x}");
    }
    for &(i, o, words) in stock::OFFSET_IN_OUT {
        assert_eq!(
            run(0, |p| p.ce_offset_in_out(i, o)).0,
            words,
            "{i:#x} {o:#x}"
        );
    }
}

/// Every source and destination kind (virtual, VID, SYS), sizes from 0 to past 8 GiB (several LAUNCH_DMAs), every
/// flag combination.
#[test]
fn memcopy_matches_stock() {
    assert!(stock::MEMCOPY.len() > 300);
    for &((dk, d), (sk, s), size, flags, after, words) in stock::MEMCOPY {
        let got = run(flags, |p| p.memcopy(address(dk, d), address(sk, s), size));
        assert_eq!(
            got,
            (words.to_vec(), after),
            "{dk} {d:#x} {sk} {s:#x} {size:#x} {flags:#x}"
        );
    }
}

/// memset_1 / memset_4 / memset_8 on every destination kind, sizes past 2^32 elements, the flag combinations.
#[test]
fn memset_matches_stock() {
    for width in [1u8, 4, 8] {
        assert!(stock::MEMSET.iter().any(|c| c.0 == width));
    }
    for &(width, (dk, d), value, size, flags, after, words) in stock::MEMSET {
        let dst = address(dk, d);
        let got = run(flags, |p| match width {
            1 => p.memset_1(dst, value as u8, size),
            4 => p.memset_4(dst, value as u32, size),
            _ => p.memset_8(dst, value, size),
        });
        assert_eq!(
            got,
            (words.to_vec(), after),
            "memset_{width} {dk} {d:#x} {value:#x} {size:#x} {flags:#x}"
        );
    }
}

#[test]
fn host_wfi_membars_and_noops_match_stock() {
    assert_eq!(run(0, |p| p.wait_for_idle()).0, stock::WAIT_FOR_IDLE);
    assert_eq!(run(0, |p| p.membar_sys()).0, stock::MEMBAR_SYS);
    assert_eq!(run(0, |p| p.membar_gpu()).0, stock::MEMBAR_GPU);
    for &(bytes, dwords, written) in stock::NOOP {
        let (got, _) = run(0, |p| p.noop(bytes));
        assert_eq!(got.len(), dwords as usize, "{bytes:#x}");
        let mut expected = vec![stock::FILL; dwords as usize];
        for &(i, w) in written {
            expected[i as usize] = w;
        }
        assert_eq!(got, expected, "{bytes:#x}");
    }
}

/// The host semaphore release: WFI, the push membar as a MEMBAR method, then the release; the acquire.
#[test]
fn host_semaphores_match_stock() {
    for &(va, payload, flags, after, words) in stock::HOST_SEMAPHORE_RELEASE {
        let got = run(flags, |p| p.host_semaphore_release(va, payload));
        assert_eq!(
            got,
            (words.to_vec(), after),
            "{va:#x} {payload:#x} {flags:#x}"
        );
    }
    for &(va, payload, words) in stock::HOST_SEMAPHORE_ACQUIRE {
        assert_eq!(
            run(0, |p| p.host_semaphore_acquire(va, payload)).0,
            words,
            "{va:#x}"
        );
    }
}

/// MEM_OP TLB invalidates: every aperture, depth and membar; ranges from one page to 2^63 and the 2^64 range that
/// becomes a full invalidate.
#[test]
fn tlb_invalidates_match_stock() {
    for &(pdb, ap, depth, m, words) in stock::TLB_INVALIDATE_ALL {
        let got = run(0, |p| p.tlb_invalidate_all(phys(ap, pdb), depth, membar(m)));
        assert_eq!(got.0, words, "{pdb:#x} {ap} {depth} {m}");
    }
    let mut full = 0;
    for &(pdb, ap, depth, base, size, page, m, words) in stock::TLB_INVALIDATE_VA {
        let got = run(0, |p| {
            p.tlb_invalidate_va(phys(ap, pdb), depth, base, size, page, membar(m))
        });
        assert_eq!(
            got.0, words,
            "{pdb:#x} {ap} {depth} {base:#x} {size:#x} {page:#x} {m}"
        );
        // MMU_TLB_INVALIDATE (not TARGETED) in MEM_OP_D: the 2^64 range
        if words[4] >> 27 == 9 {
            full += 1;
        }
    }
    assert!(full > 0, "the 2^64 range case is covered");
}

#[test]
fn replay_and_cancels_match_stock() {
    for &(t, words) in stock::REPLAY {
        let replay = if t == 0 {
            Replay::Start
        } else {
            Replay::StartAckAll
        };
        assert_eq!(run(0, |p| p.replay_faults(replay)).0, words, "{t}");
    }
    for &(inst, ap, words) in stock::CANCEL_GLOBAL {
        assert_eq!(
            run(0, |p| p.cancel_faults_global(phys(ap, inst))).0,
            words,
            "{inst:#x} {ap}"
        );
    }
    for &(pdb, ap, addr, engine, mode, words) in stock::CANCEL_VA {
        let mode = if mode == 0 {
            CancelVaMode::All
        } else {
            CancelVaMode::WriteAndAtomic
        };
        let got = run(0, |p| p.cancel_faults_va(phys(ap, pdb), addr, engine, mode));
        assert_eq!(got.0, words, "{pdb:#x} {ap} {addr:#x} {engine:#x} {mode:?}");
    }
}

#[test]
fn gpfifo_entries_match_stock() {
    for &(va, len, sync, entry) in stock::GPFIFO_ENTRY {
        let sync = if sync == 0 {
            GpfifoSync::Proceed
        } else {
            GpfifoSync::Wait
        };
        assert_eq!(
            gpfifo_entry(va, len, sync),
            Some(entry),
            "{va:#x} {len:#x} {sync:?}"
        );
    }
    // what stock only asserts on is refused
    assert_eq!(gpfifo_entry(0x1002, 4, GpfifoSync::Proceed), None);
    assert_eq!(gpfifo_entry(0x1000, 6, GpfifoSync::Proceed), None);
    assert_eq!(gpfifo_entry(0x100_0000_0000, 4, GpfifoSync::Proceed), None);
    assert_eq!(gpfifo_entry(0, 0x80_0000, GpfifoSync::Proceed), None);
}

/// The tracking semaphore's 64-bit completed value from its 32-bit payload, wraps included; the GPFIFO ring's free
/// entries.
#[test]
fn ring_and_payload_math_match_stock() {
    for &(old, sem, new) in stock::TRACKING {
        assert_eq!(tracking_completed(old, sem), Some(new), "{old:#x} {sem:#x}");
    }
    for &(entries, ongoing, put, get, available) in stock::AVAILABLE_GPFIFO {
        assert_eq!(
            available_gpfifo_entries(entries, ongoing, put, get),
            Some(available),
            "{entries} {ongoing} {put} {get}"
        );
    }
}

/// Wrapping instead of trapping at the edges (overflow checks are on in the kernel object), and stock's release
/// assertions answered with None.
#[test]
fn ring_and_payload_math_wraps_without_trapping() {
    assert_eq!(next_payload(u64::MAX), 0);
    assert_eq!(next_payload(41), 42);
    assert_eq!(next_put(1023, 1024), Some(0));
    assert_eq!(next_put(u32::MAX, 7), Some(0));
    assert_eq!(next_put(0, 0), None);
    assert_eq!(pending_gpfifo_entries(5, 10, 1024), 1019);
    assert_eq!(pending_gpfifo_entries(10, 5, 1024), 5);
    assert_eq!(pending_gpfifo_entries(0, u32::MAX, u32::MAX), 0);
    // a full ring has no entry left; counts past the ring or out-of-range cursors are refused, never wrapped
    assert_eq!(available_gpfifo_entries(1024, 0, 1023, 0), Some(0));
    assert_eq!(available_gpfifo_entries(1024, 1, 1023, 0), None);
    assert_eq!(available_gpfifo_entries(32, u32::MAX, 1, 0), None);
    assert_eq!(available_gpfifo_entries(32, 0, 32, 0), None);
    assert_eq!(available_gpfifo_entries(32, 0, 0, 32), None);
    assert_eq!(available_gpfifo_entries(0, 0, 0, 0), None);
    // the completed value: unchanged, advanced, wrapped past 2^32 and past 2^64, a jump too large
    assert_eq!(tracking_completed(7, 7), Some(7));
    assert_eq!(tracking_completed(0xffff_fff0, 0x10), Some(0x1_0000_0010));
    assert_eq!(tracking_completed(u64::MAX - 0xf, 0x10), Some(0x10));
    assert_eq!(tracking_completed(0, 0x20_0001), None);
    assert_eq!(tracking_completed(0, 0x20_0000), Some(0x20_0000));
    // an older payload than the last seen reads as a wrap: a jump of almost 2^32
    assert_eq!(tracking_completed(0x10, 0x8), None);
}

/// What stock only asserts on pushes nothing; a push without room pushes nothing and keeps its flags.
#[test]
fn refusals_leave_the_push_unchanged() {
    let mut buf = [0u32; 64];
    let mut p = Push::new(&mut buf[..], 64);
    p.set_flag(flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_GPU);
    let vid = |a| Phys {
        address: a,
        aperture: Aperture::Vid,
    };
    for r in [
        p.ce_semaphore_release(1 << 49, 0),
        p.ce_offset_out(1 << 49),
        p.memcopy(Address::Virtual((1 << 49) - 4), Address::Virtual(0), 8),
        p.memset_4(Address::Virtual(0), 0, 6),
        p.memset_8(Address::Virtual(0), 0, 12),
        p.noop(6),
        p.host_semaphore_release(0x1002, 0),
        p.host_semaphore_release(1 << 40, 0),
        p.host_semaphore_acquire(0x1001, 0),
        p.tlb_invalidate_all(vid(0x1800), 0, Membar::Sys),
        p.tlb_invalidate_all(vid(0x1000), 5, Membar::Sys),
        p.tlb_invalidate_all(vid(1 << 59), 0, Membar::Sys),
        p.tlb_invalidate_va(vid(0x1000), 0, 0x1000, 0, 0x1000, Membar::Sys),
        p.tlb_invalidate_va(vid(0x1000), 0, 0x1800, 0x1000, 0x1000, Membar::Sys),
        p.tlb_invalidate_va(vid(0x1000), 0, 0, 0x1000, 0x800, Membar::Sys),
        p.tlb_invalidate_va(vid(0x1000), 0, 0, 0x1000, 0, Membar::Sys),
        p.tlb_invalidate_va(vid(0x1000), 0, 0x1000, 0x3000, 0x3000, Membar::Sys),
        p.cancel_faults_global(vid(0x1004)),
        p.cancel_faults_va(vid(0x1000), 0x1001, 0, CancelVaMode::All),
        p.cancel_faults_va(vid(0x1000), 0x1000, 0x80, CancelVaMode::All),
    ] {
        assert_eq!(r, Err(PushError::Invalid));
    }
    assert_eq!(p.dwords(), 0);
    assert_eq!(p.flags(), flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_GPU);
    // a memcopy that does not fit: nothing pushed, the flags it would have taken still set
    let mut small = [0u32; 8];
    let mut p = Push::new(&mut small[..], 8);
    p.set_flag(flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_GPU);
    assert_eq!(
        p.memcopy(
            Address::Physical(Aperture::Sys, 0x1000),
            Address::Virtual(0x2000),
            0x1000
        ),
        Err(PushError::Full)
    );
    assert_eq!(p.dwords(), 0);
    assert_eq!(p.flags(), flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_GPU);
    // a NOP run past the push's end
    let mut p = Push::new(&mut small[..], 8);
    assert_eq!(p.noop(36), Err(PushError::Full));
    assert_eq!(p.dwords(), 0);
    // a sink shorter than the push's limit fails the write, and the push stays empty
    let mut tiny = [0u32; 1];
    let mut p = Push::new(&mut tiny[..], 64);
    assert_eq!(p.wait_for_idle(), Err(PushError::Full));
    assert_eq!(p.dwords(), 0);
}

/// The end of a push always releases with a SYS flush (uvm_channel.c:1053-1063): the GPU and NONE membar flags are
/// dropped first, the pipelined flag stays.
#[test]
fn end_of_push_release_uses_a_sys_membar() {
    let va = 0x1_2000_0010;
    let sys = run(0, |p| p.ce_semaphore_release(va, 9)).0;
    for flags in [
        0,
        flag::NEXT_MEMBAR_NONE,
        flag::NEXT_MEMBAR_GPU,
        flag::NEXT_MEMBAR_NONE | flag::NEXT_MEMBAR_GPU,
        flag::CE_NEXT_PIPELINED | flag::NEXT_MEMBAR_GPU,
    ] {
        let (words, after) = run(flags, |p| p.end_semaphore_release(va, 9));
        assert_eq!(words, sys, "{flags:#x}");
        assert_eq!(after, flags & flag::CE_NEXT_PIPELINED);
    }
    assert_eq!(
        sys[5] & ce::LAUNCH_DMA_FLUSH_ENABLE,
        ce::LAUNCH_DMA_FLUSH_ENABLE
    );
    assert_eq!(sys[5] & ce::LAUNCH_DMA_FLUSH_TYPE_GL, 0);
}
