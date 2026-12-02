//! Offline cross-check of the RM controls the stock 620.73.04 driver actually served
//! (captures/golden/controls.tsv, recorded by tools/ioctl_capture) against our tables.
//!
//! For every control that succeeded on the stock driver: the command must be a known
//! export and the parameter size the stock userspace sent must equal our table size.
//! Deviations are listed in captures/golden/known-gaps.tsv, so the test fails both on
//! a new deviation and on a listed one that no longer exists (shrink the list).
use nv_rs_core::rmapi::server::{control_info, control_size_matches};
use std::collections::BTreeSet;
use std::fs;

fn rows(name: &str) -> Vec<Vec<String>> {
    let path = format!(
        "{}/../../captures/golden/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split('\t').map(str::to_owned).collect())
        .collect()
}

fn hex(s: &str) -> u32 {
    u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

#[test]
fn stock_controls_are_known_with_matching_sizes() {
    let known: BTreeSet<String> = rows("known-gaps.tsv")
        .into_iter()
        .map(|r| r[0].clone())
        .collect();
    let mut found = BTreeSet::new();
    for r in rows("controls.tsv") {
        if hex(&r[2]) != 0 {
            continue;
        }
        let (cmd, size): (u32, u32) = (hex(&r[0]), r[1].parse().unwrap());
        let problem = if control_size_matches(cmd, size) {
            None
        } else {
            match control_info(cmd) {
                None => Some(format!("unknown control {cmd:#x}")),
                Some(m) => Some(format!(
                    "control {cmd:#x} stock size {size}, table size {}",
                    m.param_size
                )),
            }
        };
        if let Some(problem) = problem {
            found.insert(format!("{cmd:#x}"));
            eprintln!("{problem}");
        }
    }
    let new: Vec<_> = found.difference(&known).collect();
    let stale: Vec<_> = known.difference(&found).collect();
    assert!(
        new.is_empty(),
        "new deviations from the stock transcript: {new:?}"
    );
    assert!(
        stale.is_empty(),
        "known-gaps.tsv lists fixed entries, remove them: {stale:?}"
    );
}
