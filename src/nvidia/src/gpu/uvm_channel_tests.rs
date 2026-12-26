use super::*;
extern crate std;
use crate::gpu::kchan::{self, OS04_FLAGS_CHANNEL_SKIP_SCRUBBER};
use std::vec::Vec;

/// An AD102 as GSP-RM would describe its CEs (test values: the hardware answer is the S2 run's): CE0 and CE1 GRCEs,
/// CE2 and CE3 async with system memory and P2P, CE4 hidden (never queried, so not supported).
fn ad102_caps() -> [CeCaps; COPY_ENGINE_COUNT_MAX] {
    let mut caps = [CeCaps::default(); COPY_ENGINE_COUNT_MAX];
    let async_ce = [0x20 | 0x40, 0];
    let grce = [0x01 | 0x20 | 0x40, 0];
    caps[0] = CeCaps::from_rm(grce, 0x1);
    caps[1] = CeCaps::from_rm(grce, 0x2);
    caps[2] = CeCaps::from_rm(async_ce, 0x4);
    caps[3] = CeCaps::from_rm(async_ce, 0x8);
    caps
}

#[test]
fn spec_is_stock_uvms_channel_in_its_own_handle_block() {
    let h = SPEC.handles;
    assert_eq!(h.client, crate::gpu::gsp_objects::kernel_client::UVM);
    assert_eq!(SPEC.request_flags, 0);
    assert_eq!(SPEC.request_flags & OS04_FLAGS_CHANNEL_SKIP_SCRUBBER, 0);
    const { assert!(SPEC.uvm_owned) };
    let extra = SPEC.extra.unwrap();
    assert_eq!((extra.handle, extra.class), (handle::UVM_SW, 0xc076));
    let g = SPEC.geometry;
    assert_eq!(g.gpfifo_entries, 1024);
    assert_eq!(g.gpfifo_offset, 1 << 20);
    assert_eq!(g.notifier_size, 0x30);
    assert_eq!(g.channel_cache, kchan::MEMORY_CACHED);
    assert_eq!(g.zero_word, None);
    assert_eq!(g.userd_page, Some(259));
    assert!(SPEC.geometry.userd_page.is_some());
    // a USERD page past the buffer, or on the GPFIFO, does not fit
    assert!(!Geometry {
        userd_page: Some(260),
        ..g
    }
    .fits());
    assert!(!Geometry {
        userd_page: Some(256),
        ..g
    }
    .fits());
    assert!(Geometry {
        userd_page: Some(258),
        ..g
    }
    .fits());
    assert_eq!(CHANNEL_SIZE, (1 << 20) + 0x2000 + 0x2000);
    assert_eq!(CHANNEL_PAGES, 260);
    assert!(g.fits());
    // the object block is its own: none of the scrubber's (0xcaf0_001x / 0xbaba_005x) or golden context's handles
    let s = (
        crate::gpu::gsp_objects::kernel_client::SCRUB,
        0xcaf0_0010u32,
        0xcaf0_0011u32,
        0xcaf0_0012u32,
        0xbaba_0050u32,
        0xbaba_0051u32,
        0xbaba_0052u32,
        0xbaba_0053u32,
        0xbaba_0054u32,
    );
    let ours = [
        h.client,
        h.device,
        h.subdevice,
        h.group,
        h.vaspace,
        h.channel,
        h.copy,
        h.error_notifier,
        h.userd,
        handle::UVM_SW,
    ];
    let theirs = [s.0, s.1, s.2, s.3, s.4, s.5, s.6, s.7, s.8, 0xc1e0_f001];
    for (i, x) in ours.iter().enumerate() {
        assert!(!theirs.contains(x), "{x:#x}");
        assert!(!ours[i + 1..].contains(x), "{x:#x} twice");
    }
    assert!(ours[1..]
        .iter()
        .all(|&x| x >> 8 == 0x00ca_f000 || x >> 8 == 0x00ba_ba00));
    assert!(ours[1..4].iter().all(|&x| x & !0xf == 0xcaf0_0020));
    assert!(ours[4..].iter().all(|&x| x & !0xf == 0xbaba_0060));
}

#[test]
fn modes_and_userd_placement() {
    assert_eq!(
        (kchan_mode(0), kchan_mode(1), kchan_mode(2), kchan_mode(3)),
        (0, 1, 2, 0)
    );
    assert_eq!(kchan_mode(u32::MAX), 0);
    assert!(userd_sys_ok(0x1000));
    assert!(userd_sys_ok((1 << 40) - 0x1000));
    assert!(!userd_sys_ok(1 << 40), "past the 40-bit host reach");
    assert!(!userd_sys_ok(0x1004), "not a page");
    assert_eq!(ChState::default(), ChState::Off);
    assert_eq!(USERD_GP_PUT, crate::gpu::ce_utils::USERD_GP_PUT);
}

#[test]
fn caps_decode_set_ce_caps() {
    let all = CeCaps::from_rm([0x7f, 0x44], 0xf0);
    assert!(all.supported && all.grce && all.shared && all.sysmem_read && all.sysmem_write);
    assert!(all.nvlink_p2p && all.sysmem && all.p2p && all.secure && all.scrub);
    assert_eq!(all.pce_mask, 0xf0);
    assert_eq!(all.note(), 0x1_447f);
    let none = CeCaps::from_rm([0, 0], 0);
    assert!(
        none.supported,
        "a queried CE is supported (nv_gpu_ops.c:8833)"
    );
    assert!(!none.grce && !none.sysmem && !none.p2p && !none.scrub);
    assert_eq!(none.note(), 1 << 16);
    // the unrelated bits (BL_SIZE_GT_64K, the pipelined modes, decomp, CC work submit) are not caps UVM reads
    let other = CeCaps::from_rm([0x80, 0x3b], 0);
    assert_eq!(other, none);
}

#[test]
fn usable_and_validate_follow_stock() {
    let caps = ad102_caps();
    assert!(!ce_is_usable(&caps[0]) && !ce_is_usable(&caps[1]), "GRCEs");
    assert!(ce_is_usable(&caps[2]) && ce_is_usable(&caps[3]));
    assert!(!ce_is_usable(&caps[4]), "never queried");
    assert!(ces_validate(&caps));
    // a usable CE without system memory or P2P fails the whole set (NV_ERR_NOT_SUPPORTED)
    let mut no_sysmem = caps;
    no_sysmem[3] = CeCaps::from_rm([0x40, 0], 0x8);
    assert!(!ces_validate(&no_sysmem));
    let mut no_p2p = caps;
    no_p2p[2] = CeCaps::from_rm([0x20, 0], 0x4);
    assert!(!ces_validate(&no_p2p));
    // GRCEs only: nothing usable
    let mut grce_only = [CeCaps::default(); COPY_ENGINE_COUNT_MAX];
    grce_only[0] = caps[0];
    assert!(!ces_validate(&grce_only));
    assert!(!ces_validate(&[CeCaps::default(); COPY_ENGINE_COUNT_MAX]));
}

#[test]
fn pick_ces_spreads_the_types_as_stock_does() {
    let caps = ad102_caps();
    let p = pick_ces(&caps);
    // CPU_TO_GPU: no sysmemRead preference, usage 0/0, not shared: the lower index; GPU_TO_CPU: CE2 is used once;
    // GPU_INTERNAL: no scrub CE, equal PCEs, usage 1/1: CE2; GPU_TO_GPU: equal PCEs, usage 2/1: CE3;
    // MEMOPS: usage 2/2: CE2
    assert_eq!(p[ChannelType::CpuToGpu as usize], 2);
    assert_eq!(p[ChannelType::GpuToCpu as usize], 3);
    assert_eq!(p[ChannelType::GpuInternal as usize], 2);
    assert_eq!(p[ChannelType::GpuToGpu as usize], 3);
    assert_eq!(p[ChannelType::MemOps as usize], 2);
    // without the scrubber's CE to avoid, the UVM channel takes stock's MEMOPS CE
    assert_eq!(uvm_channel_ce(&caps, &p, None), Some(2));
    assert_eq!(uvm_channel_ce(&caps, &p, Some(3)), Some(2));
    // the scrubber is on CE2: the best other CE for MEMOPS
    assert_eq!(uvm_channel_ce(&caps, &p, Some(2)), Some(3));
    // the scrubber's CE is the only usable one: shared
    let mut one = caps;
    one[3] = CeCaps::default();
    let p1 = pick_ces(&one);
    assert_eq!(p1, [2; CE_TYPES]);
    assert_eq!(uvm_channel_ce(&one, &p1, Some(2)), Some(2));
    // no usable CE
    let none = [CeCaps::default(); COPY_ENGINE_COUNT_MAX];
    assert_eq!(pick_ces(&none), [CE_UNSET; CE_TYPES]);
    assert_eq!(uvm_channel_ce(&none, &pick_ces(&none), Some(2)), None);
}

#[test]
fn pick_ces_reads_every_preference() {
    // CE3 reads and CE4 writes system memory fast, CE5 scrubs, CE6 has the most PCEs and NVLink P2P
    let mut caps = [CeCaps::default(); COPY_ENGINE_COUNT_MAX];
    caps[2] = CeCaps::from_rm([0x60, 0], 0x1);
    caps[3] = CeCaps::from_rm([0x64, 0], 0x1);
    caps[4] = CeCaps::from_rm([0x68, 0], 0x1);
    caps[5] = CeCaps::from_rm([0x60, 0x40], 0x1);
    caps[6] = CeCaps::from_rm([0x70, 0], 0xf);
    let p = pick_ces(&caps);
    assert_eq!(p[ChannelType::CpuToGpu as usize], 3);
    assert_eq!(p[ChannelType::GpuToCpu as usize], 4);
    assert_eq!(p[ChannelType::GpuInternal as usize], 5);
    assert_eq!(p[ChannelType::GpuToGpu as usize], 6);
    // MEMOPS: the least used, CE2 (unused, lowest index among the unused)
    assert_eq!(p[ChannelType::MemOps as usize], 2);
    assert_eq!(
        uvm_channel_ce(&caps, &p, Some(2)),
        Some(3),
        "usage 1, lowest"
    );
    // usage decides before sharing; among unused CEs an unshared one comes before a shared one
    let mut shared = caps;
    shared[2] = CeCaps::from_rm([0x62, 0], 0x1);
    assert_eq!(pick_ces(&shared)[ChannelType::MemOps as usize], 2);
    shared[7] = CeCaps::from_rm([0x60, 0], 0x1);
    let ps = pick_ces(&shared);
    assert_eq!(ps[ChannelType::MemOps as usize], 7);
    assert_eq!(&ps[..3], &p[..3]);
}

#[test]
fn compare_is_antisymmetric_and_total() {
    let caps = ad102_caps();
    let preferred = [CE_UNSET; CE_TYPES];
    for ty in [
        ChannelType::CpuToGpu,
        ChannelType::GpuToCpu,
        ChannelType::GpuInternal,
        ChannelType::MemOps,
        ChannelType::GpuToGpu,
    ] {
        for a in 0..5u32 {
            for b in 0..5u32 {
                if a == b {
                    continue;
                }
                let ab = compare_ce_for_channel_type(&caps, ty, a, b, &preferred);
                let ba = compare_ce_for_channel_type(&caps, ty, b, a, &preferred);
                assert_ne!(ab, 0, "{ty:?} {a} {b}");
                assert_eq!(ab.signum(), -ba.signum(), "{ty:?} {a} {b}");
            }
        }
    }
    assert_eq!(ce_usage_count(2, &[2, 3, 2, CE_UNSET, 3]), 2);
    assert_eq!(ce_usage_count(CE_UNSET - 1, &[CE_UNSET; CE_TYPES]), 0);
}

#[test]
fn a_fresh_ring_starts_at_zero_and_counts_payloads() {
    let mut r = Ring::default();
    assert!(r.idle());
    assert_eq!(r.reserve(), Ok(0));
    let (slot, payload, put) = r.commit(0, 24);
    assert_eq!((slot, payload, put), (0, 1, 1));
    assert!(!r.idle());
    assert_eq!(r.reserve(), Ok(24));
    assert_eq!(Ring::gp_entry_offset(slot), GPFIFO_OFFSET);
    assert_eq!(Ring::gp_entry_offset(1023), GPFIFO_OFFSET + 1023 * 8);
    // the semaphore has not moved: nothing completes
    assert_eq!(r.progress(0), Some(0));
    assert!(!r.completed(1));
    assert_eq!(r.progress(1), Some(1));
    assert!(r.completed(1) && r.idle());
    // past the last payload: refused, nothing changes
    let before = r;
    assert_eq!(r.progress(2), None);
    assert_eq!(r, before);
    // idle: the next push goes where the last ended
    assert_eq!(r.reserve(), Ok(24));
}

/// A restarted ring behaves as a fresh one whatever its entries still hold.
#[test]
fn restart_is_a_fresh_ring() {
    let mut r = Ring::default();
    for _ in 0..300 {
        let at = r.reserve().unwrap();
        r.commit(at, 4096);
        r.progress(r.queued as u32);
    }
    let at = r.reserve().unwrap();
    r.commit(at, 64);
    r.restart();
    assert!(r.idle());
    assert_eq!(
        (r.cpu_put, r.gpu_get, r.queued, r.completed, r.pb_head),
        (0, 0, 0, 0, 0)
    );
    assert_eq!(r.reserve(), Ok(0));
    assert_eq!(r.commit(0, 24), (0, 1, 1));
    assert_eq!(r.progress(1), Some(1));
    assert!(r.idle());
}

#[test]
fn the_gpfifo_keeps_its_sentinel_entry_and_wraps() {
    let mut r = Ring::default();
    let mut off = 0;
    for i in 0..GPFIFO_ENTRIES - 1 {
        let at = r.reserve().unwrap_or_else(|e| panic!("{i}: {e:?}"));
        assert_eq!(at, off);
        r.commit(at, 64);
        off = (off + 64) % PUSHBUFFER_BYTES;
    }
    assert_eq!(
        r.reserve(),
        Err(Busy::Gpfifo),
        "1023 pending: the ring is full"
    );
    assert_eq!(r.oldest_if_full(), Some(1));
    assert_eq!(r.cpu_put, GPFIFO_ENTRIES - 1);
    assert_eq!(r.progress(1), Some(1));
    assert_eq!(r.gpu_get, 1);
    assert_eq!(r.oldest_if_full(), None);
    let at = r.reserve().unwrap();
    let (slot, payload, put) = r.commit(at, 64);
    assert_eq!((slot, payload, put), (1023, 1024, 0), "put wraps to 0");
    assert_eq!(r.progress(1024), Some(1024));
    assert!(r.idle() && r.gpu_get == 0);
}

#[test]
fn the_pushbuffer_never_hands_out_what_a_pending_push_holds() {
    let mut r = Ring::default();
    // eight full pushes fill the chunk
    for i in 0..7u32 {
        let at = r.reserve().unwrap();
        assert_eq!(at, i * MAX_PUSH_BYTES);
        r.commit(at, MAX_PUSH_BYTES);
    }
    // the eighth would end exactly where the oldest starts (0): only room at the end, which is exactly a push
    assert_eq!(r.reserve(), Ok(7 * MAX_PUSH_BYTES));
    r.commit(7 * MAX_PUSH_BYTES, 16);
    // head 7 * MAX + 16 >= tail 0, the end is short and the start is pending
    assert_eq!(r.reserve(), Err(Busy::Pushbuffer));
    assert_eq!(r.oldest_if_full(), Some(1));
    // the first push completes: [0, MAX) is free, but a new push must not end where the second one starts
    assert_eq!(r.progress(1), Some(1));
    assert_eq!(
        r.reserve(),
        Err(Busy::Pushbuffer),
        "tail == MAX is not > MAX"
    );
    assert_eq!(
        r.oldest_if_full(),
        Some(2),
        "the next one is waited for too"
    );
    assert_eq!(r.progress(2), Some(2));
    assert_eq!(r.reserve(), Ok(0), "wraps to the start");
    r.commit(0, 100);
    // wrapped: free is [100, 2 * MAX)
    assert_eq!(r.reserve(), Ok(100));
    r.commit(100, MAX_PUSH_BYTES - 100);
    assert_eq!(r.reserve(), Err(Busy::Pushbuffer));
    assert_eq!(r.progress(10), Some(10));
    assert!(r.idle());
    assert_eq!(r.reserve(), Ok(MAX_PUSH_BYTES));
}

/// A model of the pending pushes checks every reservation against them, with random sizes and completions, past the
/// GPFIFO and pushbuffer wraps and the 2^32 payload wrap.
#[test]
fn fuzz_ring_against_a_model() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut r = Ring::default();
    // start just below a 32-bit wrap of the tracking value, as a long session would
    r.queued = (1 << 32) - 300;
    r.completed = r.queued;
    let mut pending: Vec<(u64, u32, u32)> = Vec::new();
    let mut submitted = 0u32;
    for _ in 0..200_000 {
        if next() % 3 != 0 {
            match r.reserve() {
                Ok(at) => {
                    let end = at + MAX_PUSH_BYTES;
                    assert!(end <= PUSHBUFFER_BYTES);
                    for &(_, o, b) in &pending {
                        assert!(at >= o + b || end <= o, "{at:#x} overlaps {o:#x}+{b:#x}");
                    }
                    let bytes = 4 * (1 + (next() % u64::from(MAX_PUSH_BYTES / 4)) as u32);
                    let (_, payload, _) = r.commit(at, bytes);
                    pending.push((payload, at, bytes));
                    submitted += 1;
                }
                Err(Busy::Gpfifo) => assert_eq!(pending.len(), GPFIFO_ENTRIES as usize - 1),
                Err(Busy::Pushbuffer) => assert!(!pending.is_empty()),
            }
        } else if !pending.is_empty() {
            // the GPU completes some prefix of the pending pushes
            let k = (next() % pending.len() as u64) as usize;
            let done = pending[k].0;
            assert_eq!(r.progress(done as u32), Some(done));
            pending.drain(..=k);
            assert_eq!(r.idle(), pending.is_empty());
            if let Some(&(p, o, _)) = pending.first() {
                assert_eq!(r.entries[r.gpu_get as usize].payload, p);
                assert_eq!(r.entries[r.gpu_get as usize].pb_offset, o);
            }
        }
    }
    assert!(submitted > 50_000);
    assert!(
        r.queued > 1 << 32,
        "the tracking value went past a 32-bit wrap"
    );
    // a semaphore that jumps far beyond the work is refused
    let before = r;
    assert_eq!(r.progress((r.completed as u32).wrapping_sub(1)), None);
    assert_eq!(r, before);
}

#[test]
fn the_end_fits_its_reserve() {
    let mut words = [0u32; 16];
    let mut p = uvm_push::Push::new(&mut words[..], 16);
    p.end_semaphore_release(PB_VA + u64::from(SEMAPHORE_OFFSET), 7)
        .unwrap();
    assert_eq!(p.dwords(), END_DWORDS);
    assert_eq!(BODY_DWORDS + END_DWORDS, MAX_PUSH_BYTES / 4);
    // set_limit raises the room an end may use
    let mut small = [0u32; 16];
    let mut q = uvm_push::Push::new(&mut small[..], 4);
    assert!(q.end_semaphore_release(PB_VA, 1).is_err());
    q.set_limit(16);
    assert!(q.end_semaphore_release(PB_VA, 1).is_ok());
}

#[test]
fn self_test_helpers() {
    // patterns differ per seed and per word
    assert_ne!(pattern(1, 0), pattern(2, 0));
    assert_ne!(pattern(1, 0), pattern(1, 1));
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..4096 {
        seen.insert(pattern(0x1000, i));
    }
    assert!(seen.len() > 4090);
    // the checksum sees every word and its place
    let sum = |w: &[u32]| {
        let mut c = Checksum::new();
        w.iter().for_each(|&x| c.add(x));
        c.value()
    };
    assert_eq!(sum(&[]), 0xcbf2_9ce4_8422_2325);
    // FNV-1a 64 of the bytes 61 00 00 00
    let mut c = Checksum::new();
    c.add(0x61);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in [0x61u8, 0, 0, 0] {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    assert_eq!(c.value(), h);
    assert_ne!(sum(&[1, 2]), sum(&[2, 1]));
    assert_ne!(sum(&[0]), sum(&[]));
    // MB/s, integers only
    assert_eq!(mb_per_s(2 << 20, 100_000), 20_971);
    assert_eq!(mb_per_s(1, 0), 0);
    assert_eq!(mb_per_s(u64::MAX, 1), u64::MAX);
    assert_eq!(SELF_TEST_SIZES[0], 0x1000);
    assert_eq!(*SELF_TEST_SIZES.last().unwrap(), SELF_TEST_BYTES);
    assert!(SELF_TEST_SIZES.windows(2).all(|w| w[1] == 2 * w[0]));
}

/// The stock HAL's recorded output (`tools/gen_uvm_push_vectors.py`), for the pushed invalidates of step C.
#[allow(clippy::type_complexity, dead_code)]
mod stock {
    include!("uvm_push_vectors.rs");
}

use crate::gpu::gsp_client::PteUpdate;

#[test]
fn invalidates_are_pushed_only_in_mode_2_on_the_r620_gpu() {
    for param in 0..8u32 {
        for r620 in [false, true] {
            let want = if param == KCHAN_MODE_INVALIDATES && r620 {
                InvalidateRoute::Push
            } else {
                InvalidateRoute::Worker
            };
            assert_eq!(invalidate_route(param, r620), want, "{param} {r620}");
        }
    }
    // values past 2 count as 0 (`kchan_mode`), whatever their low bits
    assert_eq!(invalidate_route(0x102, true), InvalidateRoute::Worker);
    assert_eq!(invalidate_route(u32::MAX, true), InvalidateRoute::Worker);
}

/// The fallback: only a completed push is done; anything else, and every route but `Push`, runs the worker, which
/// learns what the push came to.
#[test]
fn route_invalidate_falls_back_on_anything_but_a_completed_push() {
    use core::cell::Cell;
    let outcomes = [
        Pushed::Completed,
        Pushed::NotSubmitted,
        Pushed::Failed(-110),
        Pushed::Failed(-5),
    ];
    for route in [InvalidateRoute::Push, InvalidateRoute::Worker] {
        for &outcome in &outcomes {
            let (pushes, workers) = (Cell::new(0), Cell::new(0));
            let seen = Cell::new(None);
            let r = route_invalidate(
                route,
                "pushed",
                || {
                    pushes.set(pushes.get() + 1);
                    outcome
                },
                |p| {
                    workers.set(workers.get() + 1);
                    seen.set(Some(p));
                    "worker"
                },
            );
            match route {
                InvalidateRoute::Worker => {
                    assert_eq!((pushes.get(), workers.get(), r), (0, 1, "worker"));
                    assert_eq!(seen.get(), Some(None));
                }
                InvalidateRoute::Push if outcome == Pushed::Completed => {
                    assert_eq!((pushes.get(), workers.get(), r), (1, 0, "pushed"));
                }
                InvalidateRoute::Push => {
                    assert_eq!((pushes.get(), workers.get(), r), (1, 1, "worker"));
                    assert_eq!(seen.get(), Some(Some(outcome)));
                }
            }
        }
    }
}

/// What the managed path frees after a downgrade: with every route, push outcome and worker outcome, the pages go
/// only when a push completed or the worker's invalidate did (the worker's failure keeps `R620_TLB_STALE`'s policy).
#[test]
fn a_downgrade_is_never_taken_as_done_without_a_completed_invalidate() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Flush {
        Done,
        Deferred,
        Failed,
    }
    for route in [InvalidateRoute::Push, InvalidateRoute::Worker] {
        for push in [
            Pushed::Completed,
            Pushed::NotSubmitted,
            Pushed::Failed(-110),
        ] {
            for worker in [Flush::Done, Flush::Deferred, Flush::Failed] {
                let r = route_invalidate(route, Flush::Done, || push, |_| worker);
                let pushed_done = route == InvalidateRoute::Push && push == Pushed::Completed;
                assert_eq!(
                    r == Flush::Done,
                    pushed_done || worker == Flush::Done,
                    "{route:?} {push:?} {worker:?}"
                );
                if !pushed_done {
                    assert_eq!(r, worker);
                }
            }
        }
    }
}

/// Stock's membars for a block's PTE changes: none for a map, SYS for revoking system memory.
#[test]
fn the_membar_follows_stocks_map_and_revoke() {
    use uvm_push::Membar;
    assert_eq!(invalidate_membar(PteUpdate::Upgrade), Membar::None);
    assert_eq!(invalidate_membar(PteUpdate::Downgrade), Membar::Sys);
    assert_eq!(INVALIDATE_DEPTH, 0);
}

#[test]
fn the_pdb_names_vid_and_sys_roots_with_exact_aperture_bits() {
    use uvm_push::{host, Aperture, Phys};
    for ap in [Aperture::Vid, Aperture::Sys] {
        assert_eq!(invalidate_pdb(0, ap), None);
        assert_eq!(invalidate_pdb(0x1001, ap), None);
        assert_eq!(invalidate_pdb(0x1800, ap), None);
        assert_eq!(invalidate_pdb(1 << 59, ap), None);
        assert_eq!(invalidate_pdb(!0xfff, ap), None);
    }
    assert_eq!(pdb_aperture(true), Aperture::Vid);
    assert_eq!(pdb_aperture(false), Aperture::Sys);
    for (root_vid, expected_ap, expected_bits) in [
        (true, Aperture::Vid, 0u32),
        (
            false,
            Aperture::Sys,
            host::MEM_OP_C_PDB_APERTURE_SYS_MEM_COHERENT,
        ),
    ] {
        for root in [
            0x1000u64,
            0x1234_5000,
            0x5_e9dc_9000,
            (1 << 40) - 0x1000,
            (1 << 59) - 0x1000,
        ] {
            let ap = pdb_aperture(root_vid);
            assert_eq!(ap, expected_ap);
            assert_eq!(
                invalidate_pdb(root, ap),
                Some(Phys {
                    address: root,
                    aperture: expected_ap,
                }),
                "{root:#x} vid={root_vid}"
            );
            // every PDB it names, the stock encoder takes, with exact MEM_OP_C PDB_APERTURE bits (11:10)
            let mut words = [0u32; 16];
            let mut p = uvm_push::Push::new(&mut words[..], 16);
            p.tlb_invalidate_all(
                invalidate_pdb(root, ap).unwrap(),
                INVALIDATE_DEPTH,
                uvm_push::Membar::Sys,
            )
            .unwrap();
            assert_eq!(p.dwords(), 5);
            assert_eq!(
                words[3] & (0x3 << 10),
                expected_bits,
                "MEM_OP_C PDB_APERTURE bits mismatch for root={root:#x} vid={root_vid}"
            );
        }
    }
}

/// The pushed invalidate, dword for dword the stock HAL's `tlb_invalidate_all` for BOTH video-memory
/// (`ap == 1`, `VID_MEM`) and system-memory (`ap == 2`, `SYS_MEM_COHERENT`) PDBs, depth 0 and the
/// membar of a map (NONE) or a revocation (SYS); the push's end then fits its reserve.
#[test]
fn the_pushed_invalidate_is_stocks_tlb_invalidate_all() {
    let mut matched = [[0usize; 2]; 2];
    for &(pdb, ap, depth, m, words) in stock::TLB_INVALIDATE_ALL {
        // ap 1: UVM_APERTURE_VID, ap 2: UVM_APERTURE_SYS; m 0 NONE, 2 SYS
        if (ap != 1 && ap != 2) || depth != INVALIDATE_DEPTH || m == 1 {
            continue;
        }
        let root_vid = ap == 1;
        let update = if m == 0 {
            PteUpdate::Upgrade
        } else {
            PteUpdate::Downgrade
        };
        let Some(phys) = invalidate_pdb(pdb, pdb_aperture(root_vid)) else {
            continue;
        };
        let mut buf = [0u32; 64];
        let mut p = uvm_push::Push::new(&mut buf[..], BODY_DWORDS);
        p.tlb_invalidate_all(phys, INVALIDATE_DEPTH, invalidate_membar(update))
            .unwrap();
        let n = p.dwords() as usize;
        p.set_limit(MAX_PUSH_BYTES / 4);
        p.end_semaphore_release(PB_VA + u64::from(SEMAPHORE_OFFSET), 1)
            .unwrap();
        assert_eq!(p.dwords() as usize, n + END_DWORDS as usize);
        assert_eq!(&buf[..n], words, "{pdb:#x} ap={ap} m={m}");
        // MEM_OP_A SYSMEMBAR (bit 11) and MEM_OP_C ACK_TYPE GLOBALLY (bit 5) only for a downgrade,
        // and MEM_OP_C PDB_APERTURE (11:10) = 0 for VID_MEM vs 2 for SYS_MEM_COHERENT.
        let down = update == PteUpdate::Downgrade;
        assert_eq!(buf[1] & (1 << 11) != 0, down);
        assert_eq!(buf[3] & (1 << 5) != 0, down);
        assert_eq!(
            (buf[3] >> 10) & 0x3,
            if root_vid { 0 } else { 2 },
            "MEM_OP_C PDB_APERTURE for {pdb:#x} ap={ap}"
        );
        matched[usize::from(root_vid)][usize::from(down)] += 1;
    }
    for (root_vid, counts) in matched.iter().enumerate() {
        assert!(
            counts[0] > 0 && counts[1] > 0,
            "the vectors hold PDBs (root_vid={root_vid}) at depth 0 for both membars: {matched:?}"
        );
    }
}

/// Whole VA spaces first, then single 2 MiB windows, dword for dword the stock HAL's, all at every level. A window of a
/// VA space that goes whole is left out, and an index past the list is refused.
#[test]
fn an_upgrade_invalidates_single_windows_as_stock_does() {
    const AT: u64 = 0x2_0000_0000;
    let root = |address| uvm_push::Phys {
        address,
        aperture: uvm_push::Aperture::Vid,
    };
    let pdbs = [root(0x1000), root(0x5_ff20_0000)];
    let push = |whole, windows: &[u64]| {
        let mut buf = [0u32; 64];
        let mut p = uvm_push::Push::new(&mut buf[..], 64);
        let inval = UpgradeInval {
            pdbs: &pdbs,
            whole,
            windows,
        };
        let r = inval.encode(&mut p);
        let n = p.dwords() as usize;
        r.map(|()| buf[..n].to_vec())
    };
    let all = |pdb| {
        let mut calls = stock::TLB_INVALIDATE_ALL.iter();
        let call = calls.find(|v| (v.0, v.1, v.2, v.3) == (pdb, 1, INVALIDATE_DEPTH, 0));
        call.unwrap().4
    };
    // pdb, VID, depth, base, size, no membar
    let wanted = (pdbs[1].address, 1, INVALIDATE_DEPTH, AT, 2 << 20, 0);
    let mut calls = stock::TLB_INVALIDATE_VA.iter();
    let call = calls.find(|v| (v.0, v.1, v.2, v.3, v.4, v.6) == wanted);
    let window = call.unwrap().7;

    let both = [all(0x1000), all(0x5_ff20_0000)].concat();
    assert_eq!(push(0b11, &[]).unwrap(), both);
    assert_eq!(push(0, &[AT | 1]).unwrap(), window);
    let mixed = [all(0x1000), window].concat();
    assert_eq!(push(0b01, &[AT, AT | 1]).unwrap(), mixed);
    assert_eq!(push(0b10, &[AT | 1]).unwrap(), all(0x5_ff20_0000));
    assert_eq!(push(0, &[AT | 2]), Err(uvm_push::PushError::Invalid));
    assert_eq!(push(0, &[]).unwrap(), []);
}

#[test]
fn vidmem_pdb_flushes_bar1_wc_to_fb_strictly_before_pushed_invalidate() {
    use uvm_push::{Aperture, Phys};
    let vid_pdb = invalidate_pdb(0x5_e9dc_9000, pdb_aperture(true)).unwrap();
    let sys_pdb = invalidate_pdb(0x1_2345_0000, pdb_aperture(false)).unwrap();
    assert!(needs_vid_pt_fb_flush(&[vid_pdb]));
    assert!(needs_vid_pt_fb_flush(&[sys_pdb, vid_pdb]));
    assert!(!needs_vid_pt_fb_flush(&[sys_pdb]));
    assert!(!needs_vid_pt_fb_flush(&[]));

    // 1. VIDMEM PDB (`root_vid == true`): BAR1 FB flush runs strictly BEFORE push.
    let mut seq = std::vec::Vec::new();
    let res: Result<u32, i32> = push_after_vid_fb_flush(
        &mut seq,
        &[vid_pdb],
        false,
        |s| {
            s.push("fb_flush");
            Ok(())
        },
        |s| {
            s.push("push_inval");
            Ok(42)
        },
    );
    assert_eq!(res, Ok(42));
    assert_eq!(seq, ["fb_flush", "push_inval"]);

    // 2. Pure SYSMEM PDB without forced WC pool flush: skips FB flush and pushes directly.
    seq.clear();
    let res: Result<u32, i32> = push_after_vid_fb_flush(
        &mut seq,
        &[sys_pdb],
        false,
        |s| {
            s.push("fb_flush");
            Ok(())
        },
        |s| {
            s.push("push_inval");
            Ok(7)
        },
    );
    assert_eq!(res, Ok(7));
    assert_eq!(seq, ["push_inval"]);

    // 3. SYSMEM root with active BAR1 WC PT pool (`force_fb_flush == true`): still flushes first.
    seq.clear();
    let res: Result<u32, i32> = push_after_vid_fb_flush(
        &mut seq,
        &[sys_pdb],
        true,
        |s| {
            s.push("fb_flush");
            Ok(())
        },
        |s| {
            s.push("push_inval");
            Ok(9)
        },
    );
    assert_eq!(res, Ok(9));
    assert_eq!(seq, ["fb_flush", "push_inval"]);

    // 4. Failed BAR1 FB flush aborts before pushing TLB invalidate.
    seq.clear();
    let res: Result<u32, i32> = push_after_vid_fb_flush(
        &mut seq,
        &[vid_pdb],
        false,
        |s| {
            s.push("fb_flush_fail");
            Err(-110)
        },
        |s| {
            s.push("push_inval");
            Ok(1)
        },
    );
    assert_eq!(res, Err(-110));
    assert_eq!(seq, ["fb_flush_fail"]);
    assert_eq!(Phys::ZERO.aperture, Aperture::Vid);
}

#[test]
fn the_fb_flush_runs_only_after_a_store_and_again_after_it_failed() {
    let mut flushed = 0;
    let mut flush = |stores: u64, res: Result<(), i32>| {
        let mut ran = false;
        let got = flush_new_stores(&mut flushed, stores, || {
            ran = true;
            res
        });
        (ran, got)
    };
    // nothing was ever stored
    assert_eq!(flush(0, Err(-110)), (false, Ok(())));
    assert_eq!(flush(3, Ok(())), (true, Ok(())));
    assert_eq!(flush(3, Err(-110)), (false, Ok(())));
    // a failed flush is made up for by the next one, also without a store in between
    assert_eq!(flush(4, Err(-110)), (true, Err(-110)));
    assert_eq!(flush(4, Ok(())), (true, Ok(())));
    assert_eq!(flush(4, Ok(())), (false, Ok(())));
}

/// The injected hang's acquire: stock's encoding (the encoder is checked against the HAL's vectors in
/// `uvm_push_tests`), on a word of the tracking semaphore's page that is not the tracking semaphore and is never
/// released, for a payload a 0 word never reaches in circular order.
#[test]
fn the_injected_hang_is_an_acquire_nothing_satisfies() {
    let va = PB_VA + u64::from(HANG_SEMAPHORE_OFFSET);
    assert_eq!(HANG_SEMAPHORE_OFFSET / 0x1000, SEMAPHORE_OFFSET / 0x1000);
    assert_ne!(HANG_SEMAPHORE_OFFSET, SEMAPHORE_OFFSET);
    // ACQ_CIRC_GEQ: satisfied when (word - payload) as i32 >= 0
    assert!((0u32.wrapping_sub(HANG_PAYLOAD) as i32) < 0);
    let mut words = [0u32; 16];
    let mut p = uvm_push::Push::new(&mut words[..], BODY_DWORDS);
    p.host_semaphore_acquire(va, HANG_PAYLOAD).unwrap();
    assert_eq!(p.dwords(), 6);
    assert_eq!(&words[1..3], &[va as u32, (va >> 32) as u32]);
    assert_eq!(words[3], HANG_PAYLOAD);
    // SEM_EXECUTE: ACQ_CIRC_GEQ (3), ACQUIRE_SWITCH_TSG EN (bit 12)
    assert_eq!(words[5], 3 | 1 << 12);
    for &(sva, payload, stock_words) in stock::HOST_SEMAPHORE_ACQUIRE {
        let mut buf = [0u32; 16];
        let mut q = uvm_push::Push::new(&mut buf[..], BODY_DWORDS);
        q.host_semaphore_acquire(sva, payload).unwrap();
        let n = q.dwords() as usize;
        assert_eq!(&buf[..n], stock_words, "{sva:#x}");
    }
}

#[test]
fn a_registration_counts_only_in_its_session() {
    assert!(registration_counts(3, 3));
    assert!(!registration_counts(2, 3));
    assert!(!registration_counts(3, 2));
    assert!(!registration_counts(0, 0));
    assert!(!registration_counts(0, 1));
    assert!(registration_counts(u64::MAX, u64::MAX));
}

#[test]
fn self_test_chunk_ladder_matches_stock_uvm_cpu_chunk_sizes() {
    // stock UVM_CPU_CHUNK_SIZES = 2 MiB | 64 KiB | 4 KiB (uvm_pmm_sysmem.h:40), largest first
    assert_eq!(SELF_TEST_CHUNK_ORDERS, [9, 4, 0]);
    assert_eq!(self_test_chunk_bytes(9), Some(0x20_0000));
    assert_eq!(self_test_chunk_bytes(4), Some(0x1_0000));
    assert_eq!(self_test_chunk_bytes(0), Some(0x1000));
    assert_eq!(self_test_chunk_bytes(10), None);
    assert_eq!(self_test_chunk_bytes(u32::MAX), None);

    // VRAM stays at least SCATTER_PAGES * 4 KiB (256 KiB) for scatter_test even when chunks fall back
    let scatter_bytes = SCATTER_PAGES * 0x1000;
    assert_eq!(scatter_bytes, 0x4_0000);
    assert_eq!(self_test_vram_bytes(0x20_0000), 0x20_0000);
    assert_eq!(self_test_vram_bytes(0x1_0000), scatter_bytes);
    assert_eq!(self_test_vram_bytes(0x1000), scatter_bytes);
    assert_eq!(self_test_vram_bytes(0), scatter_bytes);

    // Copy-size prefixes match the available contiguous chunk size
    assert_eq!(self_test_sizes(0x20_0000), &SELF_TEST_SIZES[..]);
    assert_eq!(self_test_sizes(0x20_0000).len(), 10);
    assert_eq!(
        self_test_sizes(0x1_0000),
        &[0x1000, 0x2000, 0x4000, 0x8000, 0x1_0000]
    );
    assert_eq!(self_test_sizes(0x1000), &[0x1000]);
    assert_eq!(self_test_sizes(0x3000), &[0x1000, 0x2000]);
    assert_eq!(self_test_sizes(0), &[]);

    // alloc_chunk_with_fallback respects any max_order cap along the ladder
    for (cap, want) in [
        (10u32, &[9u32, 4, 0][..]),
        (9, &[9, 4, 0]),
        (8, &[4, 0]),
        (4, &[4, 0]),
        (3, &[0]),
        (0, &[0]),
    ] {
        let mut seen = Vec::new();
        let err = alloc_chunk_with_fallback::<()>(cap, |o, b| {
            assert_eq!(b, 0x1000u32 << o);
            seen.push(o);
            Err(ChunkTryErr::NoMemory)
        })
        .unwrap_err();
        assert_eq!(err, ChunkTryErr::NoMemory);
        assert_eq!(seen.as_slice(), want, "cap={cap}");
    }
}

#[test]
fn self_test_chunk_fallback_happy_path_uses_order_9() {
    let mut tried = Vec::new();
    let mut freed = Vec::new();
    let mut next_id = 1u32;
    let res = alloc_self_test_pair(
        |order, bytes| {
            tried.push((order, bytes));
            let id = next_id;
            next_id += 1;
            Ok(id)
        },
        |id| freed.push(id),
    )
    .unwrap();
    assert_eq!(tried, [(9, 0x20_0000), (9, 0x20_0000)]);
    assert!(freed.is_empty());
    assert_eq!(res.src, 1);
    assert_eq!(res.dst, 2);
    assert_eq!((res.src_order, res.dst_order), (9, 9));
    assert_eq!(res.copy_bytes, SELF_TEST_BYTES);
    assert_eq!(res.vram_bytes, SELF_TEST_BYTES);
    assert!(!res.fell_back);
    assert_eq!(self_test_sizes(res.copy_bytes).len(), 10);
}

#[test]
fn self_test_chunk_fallback_order9_enomem_falls_back_to_order4_and_order0() {
    // 1. Run 055 fragmentation: order-9 unavailable, order-4 (64 KiB) available.
    //    dst starts capped at src_order (4), skipping a redundant order-9 attempt.
    let mut tried = Vec::new();
    let mut freed = Vec::new();
    let mut next_id = 10u32;
    let res = alloc_self_test_pair(
        |order, bytes| {
            tried.push((order, bytes));
            if order >= 9 {
                return Err(ChunkTryErr::NoMemory);
            }
            let id = next_id;
            next_id += 1;
            Ok((id, order))
        },
        |v| freed.push(v),
    )
    .unwrap();
    assert_eq!(tried, [(9, 0x20_0000), (4, 0x1_0000), (4, 0x1_0000)]);
    assert!(freed.is_empty());
    assert_eq!((res.src_order, res.dst_order), (4, 4));
    assert_eq!(res.copy_bytes, 0x1_0000);
    assert_eq!(res.vram_bytes, SCATTER_PAGES * 0x1000);
    assert!(res.fell_back);
    assert_eq!(self_test_sizes(res.copy_bytes).len(), 5);

    // 2. Severe fragmentation: order 9 and order 4 both fail, order 0 (4 KiB) succeeds.
    tried.clear();
    let res = alloc_self_test_pair(
        |order, bytes| {
            tried.push((order, bytes));
            if order > 0 {
                return Err(ChunkTryErr::NoMemory);
            }
            let id = next_id;
            next_id += 1;
            Ok((id, order))
        },
        |v| freed.push(v),
    )
    .unwrap();
    assert_eq!(
        tried,
        [(9, 0x20_0000), (4, 0x1_0000), (0, 0x1000), (0, 0x1000)]
    );
    assert!(freed.is_empty());
    assert_eq!((res.src_order, res.dst_order), (0, 0));
    assert_eq!(res.copy_bytes, 0x1000);
    assert_eq!(res.vram_bytes, SCATTER_PAGES * 0x1000);
    assert!(res.fell_back);
    assert_eq!(self_test_sizes(res.copy_bytes), &[0x1000]);

    // 3. Asymmetric: src consumes the last order-9 chunk, dst falls back to order 4 (or order 0).
    for dst_ok_order in [4u32, 0u32] {
        tried.clear();
        let mut order9_left = 1u32;
        let res = alloc_self_test_pair(
            |order, bytes| {
                tried.push((order, bytes));
                if order == 9 {
                    if order9_left == 0 {
                        return Err(ChunkTryErr::NoMemory);
                    }
                    order9_left -= 1;
                    return Ok(order);
                }
                if order > dst_ok_order {
                    return Err(ChunkTryErr::NoMemory);
                }
                Ok(order)
            },
            |_| panic!("free must not be called on success"),
        )
        .unwrap();
        assert_eq!((res.src_order, res.dst_order), (9, dst_ok_order));
        assert_eq!(res.copy_bytes, 0x1000 << dst_ok_order);
        assert_eq!(res.vram_bytes, SCATTER_PAGES * 0x1000);
        assert!(res.fell_back);
        if dst_ok_order == 4 {
            assert_eq!(tried, [(9, 0x20_0000), (9, 0x20_0000), (4, 0x1_0000)]);
        } else {
            assert_eq!(
                tried,
                [(9, 0x20_0000), (9, 0x20_0000), (4, 0x1_0000), (0, 0x1000)]
            );
        }
    }
}

#[test]
fn self_test_chunk_fallback_complete_oom_and_fatal_errors_clean_up_src() {
    // 1. Complete OOM on src: all three orders tried, free never called.
    let mut tried = Vec::new();
    let mut freed = Vec::new();
    let err = alloc_self_test_pair::<u32>(
        |order, bytes| {
            tried.push((order, bytes));
            Err(ChunkTryErr::NoMemory)
        },
        |id| freed.push(id),
    )
    .unwrap_err();
    assert_eq!(err, ChunkTryErr::NoMemory);
    assert_eq!(tried, [(9, 0x20_0000), (4, 0x1_0000), (0, 0x1000)]);
    assert!(freed.is_empty());

    // 2. src succeeds (even after fallback to order 4), dst hits complete OOM: src is freed (no leak).
    tried.clear();
    let mut granted = 0u32;
    let err = alloc_self_test_pair(
        |order, bytes| {
            tried.push((order, bytes));
            if granted == 0 && order == 4 {
                granted = 1;
                return Ok(77u32);
            }
            Err(ChunkTryErr::NoMemory)
        },
        |id| freed.push(id),
    )
    .unwrap_err();
    assert_eq!(err, ChunkTryErr::NoMemory);
    assert_eq!(
        tried,
        [(9, 0x20_0000), (4, 0x1_0000), (4, 0x1_0000), (0, 0x1000)]
    );
    assert_eq!(freed, [77]);

    // 3. Fatal (non-ENOMEM) error on src aborts immediately without trying smaller orders.
    tried.clear();
    freed.clear();
    let err = alloc_self_test_pair::<u32>(
        |order, bytes| {
            tried.push((order, bytes));
            Err(ChunkTryErr::Fatal(-22))
        },
        |id| freed.push(id),
    )
    .unwrap_err();
    assert_eq!(err, ChunkTryErr::Fatal(-22));
    assert_eq!(tried, [(9, 0x20_0000)]);
    assert!(freed.is_empty());

    // 4. src succeeds at order 9, dst fails order 9 with ENOMEM and order 4 with Fatal(-22):
    //    stops before order 0 and frees src.
    tried.clear();
    let mut first = true;
    let err = alloc_self_test_pair(
        |order, bytes| {
            tried.push((order, bytes));
            if first {
                first = false;
                return Ok(99u32);
            }
            if order == 9 {
                Err(ChunkTryErr::NoMemory)
            } else {
                Err(ChunkTryErr::Fatal(-22))
            }
        },
        |id| freed.push(id),
    )
    .unwrap_err();
    assert_eq!(err, ChunkTryErr::Fatal(-22));
    assert_eq!(tried, [(9, 0x20_0000), (9, 0x20_0000), (4, 0x1_0000)]);
    assert_eq!(freed, [99]);
}

#[test]
fn a_wait_looks_often_first_and_sleeps_last() {
    let us = 1000;
    assert_eq!(wait_pause(0, WAIT_SPIN_US), WaitPause::Relax);
    assert_eq!(
        wait_pause(WAIT_RELAX_US * us - 1, WAIT_SPIN_US),
        WaitPause::Relax
    );
    assert_eq!(
        wait_pause(WAIT_RELAX_US * us, WAIT_SPIN_US),
        WaitPause::Step
    );
    assert_eq!(
        wait_pause(WAIT_SPIN_US * us - 1, WAIT_SPIN_US),
        WaitPause::Step
    );
    assert_eq!(
        wait_pause(WAIT_SPIN_US * us, WAIT_SPIN_US),
        WaitPause::Sleep
    );
    // a wait that may not spin sleeps at once, and one that may spin less than the first stage sleeps after that
    assert_eq!(wait_pause(0, 0), WaitPause::Sleep);
    assert_eq!(wait_pause(10 * us - 1, 10), WaitPause::Relax);
    assert_eq!(wait_pause(10 * us, 10), WaitPause::Sleep);
    assert_eq!(wait_pause(u64::MAX, u64::MAX), WaitPause::Sleep);
}
