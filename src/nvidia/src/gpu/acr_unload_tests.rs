extern crate std;
use super::*;
use crate::gpu::{
    acr_load::tests::{firmware, model, numbers, status_of, Model},
    wpr_blob::tests::sha256,
};
use std::{boxed::Box, format, string::String, string::ToString, vec, vec::Vec};

impl Services for Model {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        let status = self.n("pg");
        self.trace.push(format!("pg:{status:x}"));
        Ok(NvStatus(status))
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        self.trace.push("is:0".to_string());
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        self.trace.push("mf".to_string());
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        self.trace.push("vb".to_string());
        Ok(())
    }
}

fn inputs_of(model: &Model) -> Inputs {
    let flag = |key: &str| model.n(key) != 0;
    Inputs {
        acr: AcrBytes {
            byte_37b: flag("a37b"),
            byte_37f: flag("a37f"),
            byte_390: flag("a390"),
            byte_391: flag("a391"),
            ..AcrBytes::GV100
        },
        gpu: GpuFlags {
            byte_915: flag("g915"),
            byte_917: flag("g917"),
            byte_918: flag("g918"),
            byte_919: false,
            byte_926: flag("g926"),
        },
        gpu_91d: flag("g91d"),
        gpu_69e4: model.n("g69e4"),
        gpu_22c0_1eb: flag("o1eb"),
        gpu_914: flag("g914"),
        gpu_252c: model.n("g252c"),
        gpu_97c: flag("g97c"),
        gpu_4de4: flag("g4de4"),
        gpu_e00: model.n("ge00") as u16,
        gpu_997: false,
        mc_present: flag("mc"),
        pmu_9a2: flag("p9a2"),
        pmu_state: model.n("ps"),
        gpu_1e70_108: flag("k108"),
        lpwr_234: flag("lp234"),
        memory_8ccf: flag("m8ccf"),
        vbios_2d8: flag("v2d8"),
        // The harness has a GPU+22c8 object without the +11d8 child.
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        // What the emulated stack held in the three reserved words and in
        // the two argument words of the boot descriptor.
        stale: [0, 0, 0x800, 0, 0],
        max_imem_words: 0x1_0000,
    }
}

/// The gate on the readings of transcript lines 37715 to 37722 (OBJACR
/// PreInitLocked reaches it at first open) and on those the traced Load left.
#[test]
fn gate_reads_region_1_as_the_transcript_shows() {
    let mut empty = model("g6=0 fail=", "100cd4=fffe02,3,8000000,8000001", "", &[]);
    assert!(!region_set(&mut empty, AcrBytes::GV100).unwrap());
    assert_eq!(
        empty.trace.join(" "),
        "g6:0 w:100cd4:2 r:100cd4:fffe02 w:100cd4:3 r:100cd4:3 w:100cd4:0 r:100cd4:8000000 \
         w:100cd4:1 r:100cd4:8000001"
    );
    let mut set = model(
        "g6=0 fail=",
        "100cd4=7fde802,7fdf403,80000c0,80000c1",
        "",
        &[],
    );
    assert!(region_set(&mut set, AcrBytes::GV100).unwrap());
    // OBJACR+37b set: no register access.
    let mut disabled = model("g6=0 fail=", "", "", &[]);
    let acr = AcrBytes {
        byte_37b: true,
        ..AcrBytes::GV100
    };
    assert!(!region_set(&mut disabled, acr).unwrap());
    assert!(disabled.trace.is_empty());
    assert_eq!(pmu().base, 0x10_a000);
    assert_eq!(DMA_WORDS + DMA_INDEX * 4, 0x10_ae10);
}

#[test]
#[ignore = "requires the original-instruction oracle and the GV100 firmware container"]
fn compare_original_acr_unload() {
    let oracle = std::fs::read_to_string(
        std::env::var_os("NV_RS_ACR_UNLOAD_ORACLE").expect("run the oracle harness first"),
    )
    .unwrap();
    let expected_image =
        std::fs::read(std::env::var_os("NV_RS_ACR_UNLOAD_IMAGE").expect("run the harness"))
            .unwrap();
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    assert!(records_present(&pack));
    let mut workspace = Box::new(Workspace::new());
    let mut scratch = vec![0u8; scratch_bytes(&pack).unwrap()];
    let (mut rows, mut images) = (0, 0);
    for (number, line) in oracle.lines().enumerate() {
        let fields: Vec<&str> = line.split('|').collect();
        let context = format!("row {} {}", number + 1, fields[1]);
        assert_eq!(fields[0], "U", "{context}");
        // The constructor's read of the fuse word is not part of the row.
        let dma = numbers(
            fields[1]
                .split_whitespace()
                .find_map(|item| item.strip_prefix("dma="))
                .unwrap(),
            ',',
        );
        let mut model = model(fields[1], fields[2], fields[3], &dma);
        let fuse = model.n("fuse");
        model.reads.entry(0x10_ac08).or_insert_with(|| vec![fuse]);
        let inputs = inputs_of(&model);
        let (mut image, rest) = prepare(&mut model, &pack, &mut workspace, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(model.trace, [format!("r:10ac08:{fuse:x}")], "{context}");
        model.trace.clear();
        assert_eq!(image.upload_bytes(), 0x1800);
        let mut falcon = PmuFalcon {
            byte_3a7: model.n("f3a7") != 0,
            // What the PMU configuration leaves in the harness state.
            byte_3aa: true,
            byte_3af: model.n("f3af") != 0,
            byte_3bb: model.n("f3bb") != 0,
            ..PmuFalcon::default()
        };
        let mut pmu_state = PmuState::default();
        let mut acr_37d = false;
        let result = unload(
            &mut model,
            &pack,
            &mut workspace,
            &mut image,
            rest,
            &mut falcon,
            &mut pmu_state,
            &mut acr_37d,
            &inputs,
        );
        assert_eq!(model.trace.join(" "), fields[7], "{context}");
        assert_eq!(status_of(result), fields[4], "{context}");
        let uploaded = model
            .allocations
            .iter()
            .find(|allocation| allocation.address.is_some());
        let state: String = format!(
            "a37d={:x} a37f={:x} pf60={:x} p42f={:x} pf34={:x} pf38={:x} pf40=0 f3a7={:x} \
             f3aa={:x} f28c4=0 img={}",
            u8::from(acr_37d),
            u8::from(inputs.acr.byte_37f),
            pmu_state.word_f60,
            u8::from(pmu_state.byte_42f),
            u8::from(pmu_state.saved_mailbox.is_some()),
            pmu_state.saved_mailbox.unwrap_or(0),
            u8::from(falcon.byte_3a7),
            u8::from(falcon.byte_3aa),
            uploaded.map_or("-".to_string(), |allocation| sha256(&allocation.data))
        );
        assert_eq!(state, fields[5], "{context}");
        if let Some(allocation) = uploaded
            && fuse == 0
            && model.trace.iter().any(|token| token.starts_with("s:"))
        {
            assert_eq!(allocation.data, expected_image, "{context}");
            images += 1;
        }
        rows += 1;
    }
    assert!(rows >= 171 && images >= 100, "{rows} rows, {images} images");
}
