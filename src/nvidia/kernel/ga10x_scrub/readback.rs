//! PRIVATE hardware diagnostic for nvdriver/nvdriver#2165, not for merging: does a scrub push's semaphore cover every
//! pipelined launch before it?
//!
//! Off unless `ce_readback_test=1`. Runs once per module load, on the first free client heap gap that is large enough,
//! from `boot_zero_heap` just before that gap's own zero is queued: nothing can own these frames yet, and they are
//! about to be zeroed anyway. One iteration fills the range with a pattern (non-pipelined launches), proves the fill
//! by reading it back, zeroes it through the unmodified production path (`submit_range`), spins on the semaphore and
//! reads the tail and head of every launch at once.
//!
//! Reads go through the BAR0 window (PRAMIN): each is an uncached 32-bit MMIO read (`readl` on the `pci_iomap` BAR0
//! mapping) that the GPU serves from the L2, the memory-side cache every engine's video memory access passes, or from
//! the FB behind it. No CPU cache and no private copy sits in between, so a read returns what the copy engine has made
//! visible by then. The run checks that instead of assuming it: the same words are read as pattern before the push, a
//! guard word past the range must still read as pattern after the semaphore, and both controls must read pattern.
//!
//! PASS needs more than zeros: in every production scenario each launch must have been the first one read in at least
//! one iteration whose first sample ended at most `MAX_GAP_NS` after a poll that still found the semaphore unreleased.
//!
//! The caller holds the RM API node's mutex and may sleep. Nothing here disables preemption or interrupts; a spin
//! lasts at most `SCRUB_TIMEOUT_US`, and every iteration ends in a sleep.
//!
//! The module's note helper prints all numbers in hex.

use core::sync::atomic::{AtomicBool, Ordering};

use super::{
    ce, drain_for, encode_scrub_push, ga10x_gsp, is_active, read_sem, retire, submit_push,
    submit_range, wait_seq, zero_vram, Ga10xGpu, EINVAL, EIO, ETIMEDOUT, SCRUB_PB_WORDS,
    SCRUB_SEM_VA, SCRUB_TIMEOUT_US,
};

unsafe extern "C" {
    fn nv_rs_ce_readback_test() -> bool;
}

const ALIGN: u64 = 2 << 20;
/// The largest scenario plus the pattern kept behind it as a guard (`fill_bytes`).
const REGION: u64 = 0xa000_0000 + 0x2_0000;
/// Words read at each end of a launch, `STRIDE` bytes apart: other 4 KiB pages and other 64-byte lines.
const PER_END: u64 = 4;
const STRIDE: u64 = 0x1040;
const WIDE_WORDS: u64 = 0x4000;
const MAX_LAUNCHES: usize = 8;
/// No iteration starts later than this after the test began. Open callers wait for it, so it stays far below the
/// 120 s of the hung-task check.
const BUDGET_NS: u64 = 30_000_000_000;

/// Longest time from the last poll that found the semaphore unreleased to the end of the first sample for which that
/// sample still counts as read immediately. A sample costs two MMIO reads; a preempted iteration does not count.
const MAX_GAP_NS: u64 = 20_000;

const FAIL: u32 = 1;
const INCONCLUSIVE: u32 = 2;
/// Comes with `FAIL`: a non-zero word was not this iteration's pattern, so it is not a word the push had yet to clear.
const OTHER_VALUE: u32 = 4;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The PR's push, read once the semaphore is seen.
    Production,
    /// Control (a): the PR's push, read right after the doorbell.
    NoWait,
    /// Control (b): the PR's push changed to release the semaphore on its first launch.
    EarlyRelease,
}

struct Scenario {
    name: &'static [u8],
    /// From the 2 MiB aligned start of the region.
    off: u64,
    bytes: u64,
    /// Planned iterations = laps * 2 * launches: one lap reads every launch first at least once. Up to as many again
    /// follow while a launch still lacks an iteration that counts.
    laps: u32,
    mode: Mode,
}

/// The controls come first: without them a run proves nothing, so the time budget must not cut them off.
static SCENARIOS: [Scenario; 8] = [
    Scenario {
        name: b"CE readback 0: CONTROL read without waiting, must be non-zero (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x4000_0000,
        laps: 1,
        mode: Mode::NoWait,
    },
    Scenario {
        name: b"CE readback 1: CONTROL release on the first launch, must be non-zero (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x4000_0000,
        laps: 1,
        mode: Mode::EarlyRelease,
    },
    Scenario {
        name: b"CE readback 2: 1 GiB, 2 launches (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x4000_0000,
        laps: 4,
        mode: Mode::Production,
    },
    Scenario {
        name: b"CE readback 3: 1 GiB from an 8-byte offset, 4 launches (iterations, samples, non-zero, first bad offset)\0",
        off: 8,
        bytes: 0x4000_0000,
        laps: 2,
        mode: Mode::Production,
    },
    Scenario {
        name: b"CE readback 4: 1 GiB - 1, bulk + 15-byte tail (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x3fff_ffff,
        laps: 2,
        mode: Mode::Production,
    },
    Scenario {
        name: b"CE readback 5: 1 GiB - 3 from an 8-byte offset, bulk + 5-byte tail (iterations, samples, non-zero, first bad offset)\0",
        off: 8,
        bytes: 0x3fff_fffd,
        laps: 1,
        mode: Mode::Production,
    },
    Scenario {
        name: b"CE readback 6: 16 MiB + 5, bulk + 5-byte tail (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x100_0005,
        laps: 16,
        mode: Mode::Production,
    },
    Scenario {
        name: b"CE readback 7: 2.5 GiB - 3, three pushes, last semaphore only (iterations, samples, non-zero, first bad offset)\0",
        off: 0,
        bytes: 0x9fff_fffd,
        laps: 1,
        mode: Mode::Production,
    },
];

/// The launches of a range, in push order and without gaps: launch `i` is `[at[i], at[i + 1])`.
struct Launches {
    n: usize,
    at: [u64; MAX_LAUNCHES + 1],
}

/// Words read and compared.
struct Seen {
    samples: u64,
    miss: u64,
    /// Those of `miss` that are not the word the push had to clear either.
    other: u64,
    first_off: u64,
    first_val: u32,
}

impl Seen {
    const fn new() -> Self {
        Self {
            samples: 0,
            miss: 0,
            other: 0,
            first_off: u64::MAX,
            first_val: 0,
        }
    }

    /// `stale` is what the word held before the push.
    fn check(&mut self, off: u64, value: u32, want: u32, stale: u32) {
        self.samples += 1;
        if value != want {
            if self.miss == 0 {
                self.first_off = off;
                self.first_val = value;
            }
            self.miss += 1;
            if value != stale {
                self.other += 1;
            }
        }
    }
}

struct Tally {
    iterations: u32,
    prefill: Seen,
    timed: Seen,
    wide: Seen,
    guard_miss: u64,
    /// Iterations whose first sampled word still held the pattern after the doorbell.
    early: u64,
    /// Iterations that saw the release happen and finished the first sample within `MAX_GAP_NS`.
    valid: u64,
    /// Bit `i`: launch `i` was read first in a valid iteration.
    led: u32,
    /// Iterations with a non-zero timed sample.
    caught: u64,
    /// The last iteration's fill.
    pattern: u32,
    min_ns: u64,
    max_ns: u64,
}

/// One round of reads over `map`: `lead` first, then the others from the last launch down.
struct Round<'a> {
    map: &'a Launches,
    phys: u64,
    lead: usize,
    head_first: bool,
    /// Moves the samples away from the launch's ends, by another distance in every iteration.
    shift: u64,
    /// The first sample at each end moves too. Otherwise it stays on the launch's first or last byte.
    shift_first: bool,
}

impl Round<'_> {
    /// Sample `j` at the head or tail of launch `idx`. `None`: the launch is too short for it. The first sample of a
    /// launch always exists.
    fn sample(&self, idx: usize, head: bool, j: u64) -> Option<(u64, u32)> {
        let (base, end) = (self.map.at[idx], self.map.at[idx + 1]);
        let shift = if j == 0 && !self.shift_first {
            0
        } else {
            self.shift
        };
        sample_at(base, end, head, j * STRIDE + shift).or_else(|| {
            if j == 0 {
                sample_at(base, end, head, 0)
            } else {
                None
            }
        })
    }
}

/// The production rule of `zero_vram` and `submit_range`, which have it inline and stay untouched here.
fn next_seq(g: &Ga10xGpu) -> u32 {
    g.scrub.last_submit.wrapping_add(1).max(1)
}

/// Passes every method of the push in `SCRUB_PB_WORDS` with its data words to `f`.
fn walk_push(dwords: usize, f: &mut dyn FnMut(u32, &mut [u32])) {
    // SAFETY: Every caller holds `&mut Ga10xGpu` under the RM API lock, which serializes `SCRUB_PB_WORDS`, and has no
    // other reference to it alive.
    let words = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS) };
    let dwords = dwords.min(words.len());
    let mut i = 0;
    while i < dwords {
        let count = ((words[i] >> 16) & 0x1fff) as usize;
        let method = (words[i] & 0xfff) << 2;
        let end = (i + 1 + count).min(dwords);
        f(method, &mut words[i + 1..end]);
        i = end;
    }
}

/// The launches `submit_range` makes of `[phys, phys + bytes)`, read from the production encoder's own words.
/// Submits nothing.
#[inline(never)]
fn plan(g: &mut Ga10xGpu, phys: u64, bytes: u64, map: &mut Launches) -> Result<(), i32> {
    let mut cur = phys;
    let mut rem = bytes;
    while rem > 0 {
        let (dwords, covered) = encode_scrub_push(g, cur, rem, 1).ok_or(EINVAL)?;
        if covered == 0 || covered > rem {
            return Err(EINVAL);
        }
        let mut fits = true;
        walk_push(dwords, &mut |method, data| {
            if method == ce::METHOD_OFFSET_OUT_UPPER
                && let [hi, lo] = data
            {
                if map.n < MAX_LAUNCHES {
                    map.at[map.n] = (u64::from(*hi) << 32) | u64::from(*lo);
                    map.n += 1;
                } else {
                    fits = false;
                }
            }
        });
        if !fits {
            return Err(EINVAL);
        }
        cur += covered;
        rem -= covered;
    }
    map.at[map.n] = cur;
    if map.n == 0 {
        Err(EINVAL)
    } else {
        Ok(())
    }
}

/// Fills `[base, base + bytes)` (16-byte aligned) with `value` and waits: the encoder's older non-pipelined push,
/// whose launches wait for all earlier work and whose semaphore is a release of its own, with the fill constants
/// changed. `value` 0 is the zero the test leaves behind.
#[inline(never)]
fn fill_range(g: &mut Ga10xGpu, base: u64, bytes: u64, value: u32) -> Result<(), i32> {
    if !is_active(g) {
        return Err(EIO);
    }
    let mut cur = base;
    let mut rem = bytes;
    while rem > 0 {
        let seq = next_seq(g);
        let encoded = {
            // SAFETY: `&mut Ga10xGpu` under the RM API lock serializes `SCRUB_PB_WORDS`; the reference ends here.
            let words = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS) };
            ce::encode_phys_memset_zero_push(cur, rem, SCRUB_SEM_VA, seq, true, true, words)
        };
        let (dwords, covered) = encoded.ok_or(EINVAL)?;
        if covered == 0 || covered > rem {
            return Err(EINVAL);
        }
        walk_push(dwords, &mut |method, data| {
            if method == ce::METHOD_SET_REMAP_CONST_A
                && let [a, b, _components] = data
            {
                *a = value;
                *b = value;
            }
        });
        drain_for(g, 1)?;
        submit_push(g, dwords, seq)?;
        cur += covered;
        rem -= covered;
    }
    wait_seq(g, g.scrub.last_submit, SCRUB_TIMEOUT_US)
}

/// Control (b): turns the production push in `SCRUB_PB_WORDS` into one whose first launch flushes and releases the
/// semaphore, and whose last one does neither. False: the push does not have the expected form.
fn release_on_first_launch(dwords: usize) -> bool {
    // The push starts with `SET_DST_PHYS_MODE` (2 words) and ends with the semaphore setup (4) and the launch (2).
    let Some(setup) = dwords.checked_sub(6).filter(|&at| at > 2) else {
        return false;
    };
    let release = {
        // SAFETY: The caller holds `&mut Ga10xGpu` under the RM API lock, which serializes `SCRUB_PB_WORDS`; the
        // reference ends before `walk_push` takes its own.
        let words = unsafe { &mut *core::ptr::addr_of_mut!(SCRUB_PB_WORDS) };
        if dwords > words.len()
            || words[setup] != ce::method_inc(ce::SUBCH_CE, ce::METHOD_SET_SEMAPHORE_A, 3)
        {
            return false;
        }
        let saved = [
            words[setup],
            words[setup + 1],
            words[setup + 2],
            words[setup + 3],
        ];
        // Everything between moves up by the four words. `black_box` keeps this from becoming a `memmove` call.
        let mut i = setup;
        while i > 2 {
            i -= 1;
            words[i + 4] = core::hint::black_box(words[i]);
        }
        words[2] = saved[0];
        words[3] = saved[1];
        words[4] = saved[2];
        words[5] = saved[3];
        words[dwords - 1]
    };
    let mut first = true;
    walk_push(dwords, &mut |method, data| {
        if method == ce::METHOD_LAUNCH_DMA
            && let [launch] = data
        {
            *launch = if first {
                release
            } else {
                release & !(ce::LAUNCH_DMA_FLUSH_ENABLE | ce::LAUNCH_DMA_SEMAPHORE_ONE_WORD)
            };
            first = false;
        }
    });
    true
}

#[inline(never)]
fn submit_early_release(g: &mut Ga10xGpu, phys: u64, bytes: u64) -> Result<(), i32> {
    if !is_active(g) {
        return Err(EIO);
    }
    let seq = next_seq(g);
    let (dwords, covered) = encode_scrub_push(g, phys, bytes, seq).ok_or(EINVAL)?;
    if covered != bytes || !release_on_first_launch(dwords) {
        return Err(EINVAL);
    }
    drain_for(g, 1)?;
    submit_push(g, dwords, seq)
}

/// Waits like `wait_seq`, but never sleeps between two polls, so the first sample follows the release as closely as
/// the CPU can see it. Returns the time just before the last poll that found it unreleased: the release came after
/// it. `None`: it was there at the first poll, so nobody knows for how long.
fn spin_seq(g: &Ga10xGpu, seq: u32) -> Result<Option<u64>, i32> {
    let mut now = ga10x_gsp::now_ns();
    let end = now + SCRUB_TIMEOUT_US * 1000;
    let mut unreleased = None;
    loop {
        if read_sem(g).is_some_and(|done| ce::scrub_seq_reached(done, seq)) {
            return Ok(unreleased);
        }
        unreleased = Some(now);
        if now > end {
            return Err(ETIMEDOUT);
        }
        now = ga10x_gsp::now_ns();
        core::hint::spin_loop();
    }
}

/// One word of video memory. All ones is neither a pattern nor zero: the GPU has left the bus.
fn read_vram(g: &Ga10xGpu, at: u64) -> Result<u32, i32> {
    let value = g.mem.try_rd32(at)?;
    if value == u32::MAX {
        Err(EIO)
    } else {
        Ok(value)
    }
}

/// The aligned word that holds byte `off` from the head or tail of `[base, end)`, with the mask of its bytes that
/// belong to the launch. `None`: the launch is shorter than that.
fn sample_at(base: u64, end: u64, head: bool, off: u64) -> Option<(u64, u32)> {
    if off >= end - base {
        return None;
    }
    let byte = if head { base + off } else { end - 1 - off };
    let at = byte & !3;
    let below = (base.saturating_sub(at) * 8) as u32;
    let above = ((at + 4).saturating_sub(end) * 8) as u32;
    Some((at, (u32::MAX << below) & (u32::MAX >> above)))
}

/// Reads both ends of every launch and compares with `want`; `stale` as in `Seen::check`. Returns the time the first
/// read finished.
#[inline(never)]
fn sample_round(
    g: &Ga10xGpu,
    r: &Round,
    want: u32,
    stale: u32,
    seen: &mut Seen,
) -> Result<u64, i32> {
    let mut first_ns = 0;
    let mut i = 0;
    while i < r.map.n {
        let idx = if i == 0 {
            r.lead
        } else {
            let down = r.map.n - i;
            if down > r.lead {
                down
            } else {
                down - 1
            }
        };
        let mut side = 0;
        while side < 2 {
            let head = (side == 0) == r.head_first;
            let mut j = 0;
            while j < PER_END {
                let Some((at, mask)) = r.sample(idx, head, j) else {
                    break;
                };
                let value = read_vram(g, at)?;
                if first_ns == 0 {
                    first_ns = ga10x_gsp::now_ns();
                }
                seen.check(
                    at.saturating_sub(r.phys),
                    value & mask,
                    want & mask,
                    stale & mask,
                );
                j += 1;
            }
            side += 1;
        }
        i += 1;
    }
    Ok(first_ns)
}

/// `WIDE_WORDS` words spread over `[phys, phys + bytes)` must read zero; `stale` as in `Seen::check`.
#[inline(never)]
fn wide_check(g: &Ga10xGpu, phys: u64, bytes: u64, stale: u32, seen: &mut Seen) -> Result<(), i32> {
    // The extra word makes the offset inside a page and a line change from sample to sample.
    let step = (bytes / WIDE_WORDS + 4) & !3;
    let end = phys + bytes;
    let mut at = phys;
    while at + 4 <= end {
        seen.check(at - phys, read_vram(g, at)?, 0, stale);
        if seen.samples & 0x3ff == 0 {
            ga10x_gsp::sleep_us(20);
        }
        at += step;
    }
    Ok(())
}

/// Bytes from the region's start that get the pattern: past the scenario's end by 64 to 128 KiB.
fn fill_bytes(s: &Scenario) -> u64 {
    ((s.off + s.bytes + 0xffff) & !0xffff) + 0x1_0000
}

fn planned(s: &Scenario, map: &Launches) -> u32 {
    s.laps * 2 * map.n as u32
}

/// The reads of iteration `k`; `led` as in `Tally`. Even iterations read the last launch first, odd ones go through all
/// of them; the end read first changes after every lap. Extra iterations read a launch first that has no valid
/// iteration yet.
fn round_of<'a>(s: &Scenario, map: &'a Launches, phys: u64, k: u32, led: u32) -> Round<'a> {
    let n = map.n as u32;
    let lap = k / (2 * n);
    let lead = if k >= planned(s, map) {
        (!led).trailing_zeros().min(n - 1)
    } else if k % 2 == 0 {
        n - 1
    } else {
        (k / 2) % n
    };
    Round {
        map,
        phys,
        lead: lead as usize,
        head_first: lap % 2 == 1,
        shift: u64::from(k) * 0x340 % 0x1_0000,
        shift_first: lap / 2 % 2 == 1,
    }
}

#[inline(never)]
fn iterate(
    g: &mut Ga10xGpu,
    s: &Scenario,
    start: u64,
    map: &Launches,
    k: u32,
    t: &mut Tally,
) -> Result<(), i32> {
    let phys = start + s.off;
    let round = round_of(s, map, phys, k, t.led);
    // One byte value 0x01..=0xfe in all four bytes, so no byte is zero and no word is all ones.
    let pattern = (k % 0xfe + 1) * 0x0101_0101;
    t.pattern = pattern;

    fill_range(g, start, fill_bytes(s), pattern)?;
    sample_round(g, &round, pattern, pattern, &mut t.prefill)?;

    if s.mode == Mode::EarlyRelease {
        submit_early_release(g, phys, s.bytes)?;
    } else {
        submit_range(g, phys, s.bytes)?;
    }
    let seq = g.scrub.last_submit;
    let mut unreleased = None;
    if s.mode != Mode::NoWait {
        // Reading the first sample's word once before the wait points the BAR0 window at it, so the sample itself
        // costs two reads, and shows whether the word was still to be cleared.
        let (at, mask) = round
            .sample(round.lead, round.head_first, 0)
            .ok_or(EINVAL)?;
        if read_vram(g, at)? & mask == pattern & mask {
            t.early += 1;
        }
        unreleased = spin_seq(g, seq)?;
    }
    let before = t.timed.miss;
    let first_ns = sample_round(g, &round, 0, pattern, &mut t.timed)?;
    if let Some(since) = unreleased {
        let gap = first_ns.saturating_sub(since);
        t.min_ns = t.min_ns.min(gap);
        t.max_ns = t.max_ns.max(gap);
        if gap <= MAX_GAP_NS {
            t.valid += 1;
            t.led |= 1 << round.lead;
        }
    }
    if t.timed.miss != before {
        t.caught += 1;
    }
    // The first whole word past the range was filled and not zeroed.
    if read_vram(g, (phys + s.bytes + 3) & !3)? != pattern {
        t.guard_miss += 1;
    }
    // The production wait: drains the GSP queue, reports an RC and records the completed seq.
    wait_seq(g, seq, SCRUB_TIMEOUT_US)
}

/// Runs scenario `id` and logs it. Returns `FAIL` and `INCONCLUSIVE` bits.
#[inline(never)]
fn run_scenario(g: &mut Ga10xGpu, id: usize, start: u64, deadline: u64, totals: &mut Seen) -> u32 {
    let s = &SCENARIOS[id];
    // `black_box` here and below: a wholly constant struct of this size could become a `memcpy` from .rodata.
    let mut map = Launches {
        n: 0,
        at: [core::hint::black_box(0); MAX_LAUNCHES + 1],
    };
    let mut t = Tally {
        iterations: 0,
        prefill: Seen::new(),
        timed: Seen::new(),
        wide: Seen::new(),
        guard_miss: 0,
        early: 0,
        valid: 0,
        led: 0,
        caught: 0,
        pattern: 0,
        min_ns: core::hint::black_box(u64::MAX),
        max_ns: 0,
    };
    let mut result = plan(g, start + s.off, s.bytes, &mut map);
    let production = s.mode == Mode::Production;
    let wanted = planned(s, &map);
    let every = (1u32 << map.n) - 1;
    while result.is_ok()
        && (t.iterations < wanted || (production && t.led != every && t.iterations < 2 * wanted))
    {
        if ga10x_gsp::now_ns() > deadline {
            result = Err(ETIMEDOUT);
            break;
        }
        result = iterate(g, s, start, &map, t.iterations, &mut t);
        if result.is_ok() {
            t.iterations += 1;
        }
        ga10x_gsp::sleep_us(50);
    }
    if production && result.is_ok() {
        result = wide_check(g, start + s.off, s.bytes, t.pattern, &mut t.wide);
    }
    report(g, id, &t, every, wanted, result);

    let mut bits = 0;
    if result.is_err() || t.prefill.miss != 0 || t.guard_miss != 0 {
        bits |= INCONCLUSIVE;
    }
    if production {
        totals.samples += t.timed.samples + t.wide.samples;
        totals.miss += t.timed.miss + t.wide.miss;
        if t.timed.miss != 0 || t.wide.miss != 0 {
            bits |= FAIL;
        }
        if t.timed.other != 0 || t.wide.other != 0 {
            bits |= OTHER_VALUE;
        }
        // Some launch was never read immediately upon the release.
        if t.led != every {
            bits |= INCONCLUSIVE;
        }
    } else if t.caught == 0 {
        // A control that sees nothing: this test cannot fail, so it cannot pass either.
        bits |= INCONCLUSIVE;
    }
    bits
}

#[inline(never)]
fn report(g: &Ga10xGpu, id: usize, t: &Tally, every: u32, wanted: u32, result: Result<(), i32>) {
    ga10x_gsp::note(
        g.pci,
        SCENARIOS[id].name,
        u64::from(t.iterations),
        t.timed.samples,
        t.timed.miss,
        t.timed.first_off,
    );
    let id = id as u64;
    ga10x_gsp::note(
        g.pci,
        b"CE readback:  last unreleased poll to end of first sample (scenario, min ns, max ns, iterations within 0x4e20 ns)\0",
        id,
        t.min_ns,
        t.max_ns,
        t.valid,
    );
    ga10x_gsp::note(
        g.pci,
        b"CE readback:  launches read first in such an iteration (scenario, bit mask, all launches, iterations with pattern after the doorbell)\0",
        id,
        u64::from(t.led),
        u64::from(every),
        t.early,
    );
    ga10x_gsp::note(
        g.pci,
        b"CE readback:  sanity (scenario, prefill misses, first such value, guard misses)\0",
        id,
        t.prefill.miss,
        u64::from(t.prefill.first_val),
        t.guard_miss,
    );
    ga10x_gsp::note(
        g.pci,
        b"CE readback:  non-zero (scenario, iterations with any, first value, words that are not the pattern)\0",
        id,
        t.caught,
        u64::from(t.timed.first_val),
        t.timed.other + t.wide.other,
    );
    ga10x_gsp::note(
        g.pci,
        b"CE readback:  wide check (scenario, words, non-zero, first bad offset)\0",
        id,
        t.wide.samples,
        t.wide.miss,
        t.wide.first_off,
    );
    if let Err(e) = result {
        ga10x_gsp::error(
            g.pci,
            b"CE readback:  scenario not completed (scenario, errno, iterations done, wanted)\0",
            id,
            u64::from(e.unsigned_abs()),
            u64::from(t.iterations),
            u64::from(wanted),
        );
    }
}

/// Zeroes the region with the non-pipelined push and reads it back. If the engine cannot, the channel is retired and
/// the CPU zeroes it; the caller's heap zero then fails as after any scrubber fault and every alloc of this load is
/// zeroed on its own. False: the engine could not.
#[inline(never)]
fn clean_up(g: &mut Ga10xGpu, start: u64) -> bool {
    let mut left = Seen::new();
    let zeroed =
        fill_range(g, start, REGION, 0).and_then(|()| wide_check(g, start, REGION, 0, &mut left));
    if zeroed.is_ok() && left.miss == 0 {
        return true;
    }
    let _ = retire(g);
    let mut done = 0;
    let mut status = Ok(());
    while done < REGION && status.is_ok() {
        let piece = (REGION - done).min(64 << 20);
        status = zero_vram(g, start + done, piece);
        if status.is_ok() {
            done += piece;
        }
        ga10x_gsp::sleep_us(50);
    }
    let what: &'static [u8] = if status.is_ok() {
        b"CE readback: scrubber retired, region zeroed by the CPU (engine errno, non-zero left, CPU errno, bytes zeroed)\0"
    } else {
        b"CE readback: scrubber retired, region NOT zeroed, the heap is held or zeroed per alloc (engine errno, non-zero left, CPU errno, bytes zeroed)\0"
    };
    ga10x_gsp::error(
        g.pci,
        what,
        u64::from(zeroed.err().unwrap_or(0).unsigned_abs()),
        left.miss,
        u64::from(status.err().unwrap_or(0).unsigned_abs()),
        done,
    );
    false
}

/// The test, on the free client heap gap `[base, base + bytes)` that the caller is about to zero. Leaves the region
/// zeroed. The channel goes on with the next seq, or is retired when it failed.
#[inline(never)]
pub(crate) fn run(g: &mut Ga10xGpu, base: u64, bytes: u64) {
    static RAN: AtomicBool = AtomicBool::new(false);
    // SAFETY: Reads a module parameter; no arguments, no state.
    if !unsafe { nv_rs_ce_readback_test() } || RAN.load(Ordering::Relaxed) || !is_active(g) {
        return;
    }
    if bytes < REGION + ALIGN {
        ga10x_gsp::note(
            g.pci,
            b"CE readback: heap gap too small, not tested here (base, bytes, needed)\0",
            base,
            bytes,
            REGION + ALIGN,
            0,
        );
        return;
    }
    RAN.store(true, Ordering::Relaxed);
    let start = (base + (ALIGN - 1)) & !(ALIGN - 1);
    let began = ga10x_gsp::now_ns();
    ga10x_gsp::note(
        g.pci,
        b"CE readback: start (phys, bytes, copy class, engine)\0",
        start,
        REGION,
        u64::from(g.scrub.copy_class),
        u64::from(g.scrub.engine),
    );
    let mut bits = 0;
    let mut totals = Seen::new();
    let mut id = 0;
    while id < SCENARIOS.len() {
        // After a retired channel each remaining scenario reports itself as not completed.
        bits |= run_scenario(g, id, start, began + BUDGET_NS, &mut totals);
        id += 1;
    }
    if !clean_up(g, start) {
        bits |= INCONCLUSIVE;
    }
    let verdict: &'static [u8] = if bits & FAIL != 0 {
        b"CE readback: RESULT FAIL (production samples, non-zero, ms, flags)\0"
    } else if bits != 0 {
        b"CE readback: RESULT INCONCLUSIVE (production samples, non-zero, ms, flags)\0"
    } else {
        b"CE readback: RESULT PASS (production samples, non-zero, ms, flags)\0"
    };
    ga10x_gsp::note(
        g.pci,
        verdict,
        totals.samples,
        totals.miss,
        (ga10x_gsp::now_ns() - began) / 1_000_000,
        u64::from(bits),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    const START: u64 = 0x1_0000_0000;

    fn with_gpu(f: impl FnOnce(&mut Ga10xGpu)) {
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(0x0007_00a2, gsp, || {
                f(crate::ga10x::get(0x0007_00a2).unwrap());
            });
        });
    }

    fn plan_of(g: &mut Ga10xGpu, s: &Scenario) -> Launches {
        let mut map = Launches {
            n: 0,
            at: [0; MAX_LAUNCHES + 1],
        };
        plan(g, START + s.off, s.bytes, &mut map).expect("plan");
        map
    }

    #[test]
    fn every_launch_leads_and_every_sample_lies_inside_its_launch() {
        with_gpu(|g| {
            for (s, launches) in SCENARIOS.iter().zip([2, 2, 2, 4, 3, 5, 2, 6]) {
                assert!(fill_bytes(s) <= REGION);
                assert!(fill_bytes(s) >= s.off + s.bytes + 8, "guard word");
                let map = plan_of(g, s);
                assert_eq!(map.n, launches);
                assert_eq!(map.at[0], START + s.off);
                assert_eq!(map.at[map.n], START + s.off + s.bytes);
                let every = (1u32 << map.n) - 1;
                let wanted = planned(s, &map);
                let mut led = 0;
                for k in 0..wanted {
                    let r = round_of(s, &map, START + s.off, k, 0);
                    led |= 1 << r.lead;
                    for idx in 0..map.n {
                        let (base, end) = (map.at[idx], map.at[idx + 1]);
                        assert!(base < end);
                        for (head, j) in (0..2 * PER_END).map(|i| (i < PER_END, i % PER_END)) {
                            let Some((at, mask)) = r.sample(idx, head, j) else {
                                assert_ne!(j, 0, "a launch without a first sample");
                                continue;
                            };
                            assert_eq!(at & 3, 0);
                            assert_ne!(mask, 0);
                            for byte in (0..4).filter(|b| (mask >> (8 * b)) & 0xff != 0) {
                                assert!((base..end).contains(&(at + byte)));
                            }
                        }
                    }
                }
                assert_eq!(led, every);
                // The extra iterations go for what is missing.
                for missing in 0..map.n {
                    let r = round_of(s, &map, START + s.off, wanted, every & !(1 << missing));
                    assert_eq!(r.lead, missing);
                }
            }
        });
    }

    #[test]
    fn early_release_control_only_moves_the_release() {
        fn launches(dwords: usize) -> Vec<(u32, Vec<u32>)> {
            let mut all = Vec::new();
            walk_push(dwords, &mut |method, data| {
                all.push((method, data.to_vec()))
            });
            all
        }
        with_gpu(|g| {
            let s = &SCENARIOS[1];
            assert!(s.mode == Mode::EarlyRelease);
            let (dwords, covered) = encode_scrub_push(g, START, s.bytes, 9).expect("encode");
            assert_eq!(covered, s.bytes);
            let before = launches(dwords);
            assert!(release_on_first_launch(dwords));
            let after = launches(dwords);
            assert_eq!(before.len(), after.len());

            let of = |list: &[(u32, Vec<u32>)], method: u32| -> Vec<Vec<u32>> {
                list.iter()
                    .filter(|(m, _)| *m == method)
                    .map(|(_, d)| d.clone())
                    .collect()
            };
            for same in [
                ce::METHOD_SET_DST_PHYS_MODE,
                ce::METHOD_SET_REMAP_CONST_A,
                ce::METHOD_OFFSET_OUT_UPPER,
                ce::METHOD_LINE_LENGTH_IN,
                ce::METHOD_SET_SEMAPHORE_A,
            ] {
                assert!(!of(&before, same).is_empty());
                assert_eq!(of(&before, same), of(&after, same));
            }
            let release = ce::LAUNCH_DMA_PHYS_MEMSET_PIPELINED_SEM_SYS | ce::LAUNCH_DMA_DISABLE_PLC;
            let plain = ce::LAUNCH_DMA_PHYS_MEMSET_PIPELINED | ce::LAUNCH_DMA_DISABLE_PLC;
            assert_eq!(
                of(&before, ce::METHOD_LAUNCH_DMA),
                [[plain].to_vec(), [release].to_vec()]
            );
            assert_eq!(
                of(&after, ce::METHOD_LAUNCH_DMA),
                [[release].to_vec(), [plain].to_vec()]
            );
            let first = |method: u32| after.iter().position(|(m, _)| *m == method).unwrap();
            assert!(first(ce::METHOD_SET_SEMAPHORE_A) < first(ce::METHOD_LAUNCH_DMA));
        });
    }

    #[test]
    fn check_separates_stale_words_from_other_values() {
        let mut seen = Seen::new();
        seen.check(0, 0, 0, 0x0101_0101);
        seen.check(4, 0x0101_0101, 0, 0x0101_0101);
        seen.check(8, 0xbad0_0200, 0, 0x0101_0101);
        assert_eq!(
            (seen.samples, seen.miss, seen.other, seen.first_off),
            (3, 2, 1, 4)
        );
        assert_eq!(seen.first_val, 0x0101_0101);
    }
}
