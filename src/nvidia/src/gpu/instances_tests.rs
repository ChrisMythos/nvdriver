extern crate std;
use super::*;
use std::vec::Vec;
include!("instances_vectors.rs");

#[test]
fn complete_original_instance_allocator_cases() {
    for &(live, instance, status) in VECTORS {
        assert_eq!(
            next_instance(live).unwrap(),
            Selection {
                instance,
                status: NvStatus(status)
            },
            "{live:?}"
        );
        // Exercise the actual owning allocator against the same native result,
        // including arbitrary holes after real allocations have been retired.
        let mut allocator = Instances::new().unwrap();
        let all: Vec<_> = (0..LIMIT)
            .map(|_| allocator.reserve().unwrap().commit())
            .collect();
        let mut retained = Vec::new();
        for handle in all {
            if live.contains(&handle.index()) {
                retained.push(handle);
            } else {
                assert!(allocator.release(handle).is_ok());
            }
        }
        match allocator.reserve() {
            Ok(reservation) => {
                assert_eq!(status, 0);
                assert_eq!(reservation.index(), instance);
            }
            Err(error) => {
                assert_eq!(error.0, status);
                assert_eq!(instance, 32);
            }
        }
        for handle in retained {
            assert!(allocator.release(handle).is_ok());
        }
        assert_eq!(allocator.live_count(), 0);
    }
    assert_eq!(next_instance(&[32]), Err(NvStatus(0x40)));
    assert_eq!(next_instance(&[0; 33]), Err(NvStatus(0x40)));
}

#[test]
fn failed_construction_releases_reservation_and_foreign_release_retains_owner() {
    let mut a = Instances::new().unwrap();
    {
        let reservation = a.reserve().unwrap();
        assert_eq!(reservation.index(), 0);
    }
    assert_eq!(a.live_count(), 0);
    let instance = a.reserve().unwrap().commit();
    assert_eq!(instance.index(), 0);
    let mut b = Instances::new().unwrap();
    let instance = b.release(instance).err().unwrap().instance;
    assert_eq!(a.live_count(), 1);
    assert_eq!(b.live_count(), 0);
    assert!(a.release(instance).is_ok());
    assert_eq!(a.live_count(), 0);
}
#[test]
fn capacity_and_hole_reuse_preserve_existing_instances() {
    let mut allocator = Instances::new().unwrap();
    let mut instances: Vec<_> = (0..LIMIT)
        .map(|i| {
            let reservation = allocator.reserve().unwrap();
            assert_eq!(reservation.index(), i as u32);
            reservation.commit()
        })
        .collect();
    assert!(matches!(
        allocator.reserve(),
        Err(NvStatus::INSUFFICIENT_RESOURCES)
    ));
    assert!(allocator.release(instances.remove(9)).is_ok());
    let replacement = allocator.reserve().unwrap().commit();
    assert_eq!(replacement.index(), 9);
    for instance in instances {
        assert!(allocator.release(instance).is_ok());
    }
    assert!(allocator.release(replacement).is_ok());
    assert_eq!(allocator.live_count(), 0);
}

#[test]
fn failed_partial_close_retains_slot_across_unrelated_construction_until_retry() {
    struct PartialGpu {
        allocation_live: bool,
        cleanup_failures: u8,
        slot: Option<PendingInstance>,
    }
    impl PartialGpu {
        fn close(&mut self, allocator: &mut Instances) -> Result<(), NvStatus> {
            if self.cleanup_failures != 0 {
                self.cleanup_failures -= 1;
                return Err(NvStatus(0x40));
            }
            self.allocation_live = false;
            if let Some(slot) = self.slot.take()
                && let Err(failure) = allocator.release_pending(slot)
            {
                self.slot = Some(failure.pending);
                return Err(failure.status);
            }
            Ok(())
        }
    }
    let mut allocator = Instances::new().unwrap();
    let slot = allocator.reserve().unwrap().retain_for_cleanup();
    assert_eq!(slot.index(), 0);
    let mut partial = PartialGpu {
        allocation_live: true,
        cleanup_failures: 2,
        slot: Some(slot),
    };
    for _ in 0..2 {
        assert_eq!(partial.close(&mut allocator), Err(NvStatus(0x40)));
        assert!(partial.allocation_live);
        assert_eq!(allocator.pending_count(), 1);
        let unrelated = allocator.reserve().unwrap().commit();
        assert_eq!(unrelated.index(), 1);
        assert!(allocator.release(unrelated).is_ok());
    }
    assert_eq!(partial.close(&mut allocator), Ok(()));
    assert_eq!(partial.close(&mut allocator), Ok(())); // parent teardown is idempotent
    assert!(!partial.allocation_live);
    assert_eq!(allocator.pending_count(), 0);
    let fresh = allocator.reserve().unwrap().commit();
    assert_eq!(fresh.index(), 0);
    assert!(allocator.release(fresh).is_ok());
}

#[test]
fn pending_foreign_allocator_returns_actual_credential_without_changing_either() {
    let mut actual = Instances::new().unwrap();
    let mut foreign = Instances::new().unwrap();
    let pending = actual.reserve().unwrap().retain_for_cleanup();
    let foreign_live = foreign.reserve().unwrap().commit();
    let failure = foreign.release_pending(pending).err().unwrap();
    assert_eq!(failure.status, NvStatus(0x40));
    assert_eq!(actual.pending_count(), 1);
    assert_eq!(foreign.pending_count(), 0);
    assert_eq!(actual.live_count(), 1);
    assert_eq!(foreign.live_count(), 1);
    assert!(actual.release_pending(failure.pending).is_ok());
    assert!(foreign.release(foreign_live).is_ok());
}

#[test]
fn stale_replayed_and_wrong_kind_credentials_cannot_release_reused_slot() {
    let mut allocator = Instances::new().unwrap();
    let pending = allocator.reserve().unwrap().retain_for_cleanup();
    // Adversarial copies are possible only inside this private test module.
    let stale = PendingInstance {
        owner: pending.owner,
        epoch: pending.epoch,
        index: pending.index,
    };
    let wrong_kind = Instance {
        owner: pending.owner,
        epoch: pending.epoch,
        index: pending.index,
    };
    assert!(allocator.release(wrong_kind).is_err());
    assert!(allocator.release_pending(pending).is_ok());
    let fresh = allocator.reserve().unwrap().retain_for_cleanup();
    assert_eq!(fresh.index(), stale.index());
    assert_ne!(fresh.epoch, stale.epoch);
    assert!(allocator.release_pending(stale).is_err());
    let replay = PendingInstance {
        owner: fresh.owner,
        epoch: fresh.epoch,
        index: fresh.index,
    };
    assert!(allocator.release_pending(fresh).is_ok());
    assert!(allocator.release_pending(replay).is_err());
    let live = allocator.reserve().unwrap().commit();
    let false_pending = PendingInstance {
        owner: live.owner,
        epoch: live.epoch,
        index: live.index,
    };
    assert!(allocator.release_pending(false_pending).is_err());
    assert_eq!(allocator.live_count(), 1);
    assert!(allocator.release(live).is_ok());
}

#[test]
fn pending_full_capacity_holes_and_epoch_exhaustion_are_fail_closed() {
    let mut allocator = Instances::new().unwrap();
    let mut pending: Vec<_> = (0..LIMIT)
        .map(|_| allocator.reserve().unwrap().retain_for_cleanup())
        .collect();
    assert_eq!(allocator.pending_count(), LIMIT);
    assert_eq!(allocator.live_count(), LIMIT);
    assert!(matches!(
        allocator.reserve(),
        Err(NvStatus::INSUFFICIENT_RESOURCES)
    ));
    assert!(allocator.release_pending(pending.remove(31)).is_ok());
    let last = allocator.reserve().unwrap().commit();
    assert_eq!(last.index(), 31);
    for slot in pending {
        assert!(allocator.release_pending(slot).is_ok());
    }
    assert!(allocator.release(last).is_ok());
    allocator.next_epoch = u64::MAX - 1;
    let retained = allocator.reserve().unwrap().retain_for_cleanup();
    assert_eq!(retained.epoch, u64::MAX - 1);
    assert!(matches!(
        allocator.reserve(),
        Err(NvStatus::INSUFFICIENT_RESOURCES)
    ));
    assert_eq!(allocator.live_count(), 1);
    assert!(allocator.release_pending(retained).is_ok());
    assert!(matches!(
        allocator.reserve(),
        Err(NvStatus::INSUFFICIENT_RESOURCES)
    ));
    assert_eq!(allocator.live_count(), 0);
}

#[test]
fn invalid_pending_index_never_truncates_or_shifts_out_of_range() {
    let mut allocator = Instances::new().unwrap();
    let slot = allocator.reserve().unwrap().retain_for_cleanup();
    for index in [32, 256, u32::MAX] {
        let invalid = PendingInstance {
            owner: slot.owner,
            epoch: slot.epoch,
            index,
        };
        let failure = allocator.release_pending(invalid).err().unwrap();
        assert_eq!(failure.pending.index(), index);
        assert_eq!(failure.status, NvStatus(0x40));
        assert_eq!(allocator.pending_count(), 1);
    }
    assert!(allocator.release_pending(slot).is_ok());
}
