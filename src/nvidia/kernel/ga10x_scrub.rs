//! The R620 session's VRAM scrubber (VRAM scrub Stage 2, `nvdriver-work/notes/scrub-plan.json` S9-S13): a copy-engine
//! channel of the kernel side's own that zeroes freed client video memory, as stock's PMA scrubber does through its
//! CeUtils channel (mem_scrub.c, ce_utils.c, channel_utils.c). It is built only behind the module parameter
//! `r620_scrub_ce` (S10, default 0: never); until it is Ready, Stage 1's zero on allocation is the only scrub.
//!
//! S9 holds what the RC path needs: the scrubber's state, and the ChID and instance block GSP-RM names its channel by.
//! Everything here runs under the RM API node's lock.
use crate::ga10x::Ga10xGpu;
use crate::ga10x_gsp;
use nv_rs_core::gpu::gsp_objects::RcTriggered;

/// The scrubber's state. Valid all-zero (Off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ScrubState {
    /// Not built (`r620_scrub_ce=0`, the default), or torn down.
    #[allow(dead_code)] // the all-zero state of a new `Ga10xGpu` (`Heap::zeroed`); teardown sets it (scrub plan S13)
    Off = 0,
    /// Built and self-tested: frees may be scrubbed through it.
    #[allow(dead_code)] // set by the self-test (scrub plan S10)
    Ready = 1,
    /// Unusable for the rest of the session (a failed construction step, a timeout, an RC on its channel): Stage 1's
    /// zero on allocation stays in charge.
    Invalid = 2,
}

/// The R620 VRAM scrubber of one GPU (`Ga10xGpu::scrub`). Valid all-zero.
pub(crate) struct ScrubCe {
    pub state: ScrubState,
    /// Its channel's ChID (0: none; ChID 0 is GSP-RM's) and instance block in the kernel-side video memory (0: none),
    /// held from the channel's construction until GSP-RM confirmed its free.
    pub chid: u32,
    pub inst: u64,
}

/// GSP-RM reported an RC (`RC_TRIGGERED` of the PF): whether it names the scrubber's channel
/// (`RcTriggered::names`, by ChID or by instance block). If it does, the scrubber is Invalid from here on and the RC
/// is logged; the caller hands it to no client channel. Stock finds the scrubber's channel as one of its kernel
/// channels (`_kgspRpcRCTriggered`, kernel_gsp.c:847-866), writes that channel's own error notifier
/// (`krcErrorSetNotifier`) and notifies the subdevices (`krcErrorNotifyClients_KERNEL`, kernel_rc_notification.c:
/// 533-560); its scrubber then fails on its next wait's timeout. Deviation (fail-safe): this scrubber goes Invalid at
/// once, so no later free waits on a channel GSP-RM tore down, and its own notifier is not written (nothing reads it).
pub(crate) fn rc_triggered(g: &mut Ga10xGpu, rc: &RcTriggered) -> bool {
    let s = &mut g.scrub;
    if !rc.names(s.chid, s.inst) {
        return false;
    }
    let (before, chid) = (s.state, s.chid);
    s.state = ScrubState::Invalid;
    ga10x_gsp::error(
        g.pci,
        b"R620 scrubber channel RC: scrubber invalid (ChID, exception, engine, state before)\0",
        u64::from(chid),
        u64::from(rc.except_type),
        u64::from(rc.engine),
        before as u64,
    );
    true
}
