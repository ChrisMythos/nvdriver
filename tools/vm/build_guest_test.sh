#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm-module"
mkdir -p "$OUT"
for source in pci_adapter dma_adapter irq_adapter clock_adapter nano_timer_adapter event_work_adapter rom_buffer scheduling_adapter thread_adapter thread_state_adapter rom_fw_adapter gpu_owner memory_copy clock_store_adapter registry_adapter software_manager_adapter; do
 cp "$ROOT/kernel-open/nvidia/$source.c" "$ROOT/kernel-open/nvidia/$source.h" "$OUT/"
done
cp "$ROOT/kernel-open/nvidia/gpu_bridge.h" "$ROOT/kernel-open/nvidia/system_memory_bridge.h" "$ROOT/tests/vm/gpu_close_fault.c" "$OUT/"
# RM API control node: the production adapter, driven from guest userspace.
cp "$ROOT/kernel-open/nvidia/rmapi_node.c" "$ROOT/kernel-open/nvidia/rmapi_node.h" "$ROOT/kernel-open/nvidia/uvm_node.h" "$ROOT/kernel-open/nvidia/dmabuf_p2p.c" "$ROOT/kernel-open/nvidia/dmabuf_p2p.h" "$ROOT/kernel-open/nvidia/ioctl_policy.h" "$OUT/"
gcc -O1 -Wall -Wextra -Werror -static -o "$OUT/rmapi_user_test" "$ROOT/tests/vm/rmapi_user_test.c"
# Integrated UVM node (/dev/nvidia-rs-uvm): the production adapter and uvm_node.rs (no GPU: uvm_guest_rmapi.rs),
# driven from guest userspace by the managed-memory VMA test.
cp "$ROOT/kernel-open/nvidia/uvm_node.c" "$OUT/"
gcc -O1 -Wall -Wextra -Werror -static -o "$OUT/uvm_managed_test" "$ROOT/tests/vm/uvm_managed_test.c"
cp "$ROOT/tests/vm/edu_adapter_test.c" "$ROOT/tests/vm/rom_fw_test.c" "$ROOT/tests/vm/rom_fw_test.h" "$OUT/"
cp "$ROOT/tests/vm/rom_cpu_test.c" "$ROOT/tests/vm/fault_word_test.c" "$ROOT/tests/vm/fault_word_test.h" "$OUT/"
cp "$ROOT/tests/dma-mock/page_table_oracle.c" "$ROOT/abi/mmu/volta_dev_mmu.h" "$ROOT/abi/mmu/gp100_dev_ram.h" "$ROOT/abi/mmu/gv100_dev_ram.h" "$OUT/"
cd "$ROOT"
# The target kernel tree, resolved as utils.mk resolves it for the production build
# (KERNEL_UNAME, KERNEL_SOURCES/KDIR/SYSSRC, KERNEL_OUTPUT/SYSOUT; default: the running
# kernel). Its .config selects the Rust flags below, and make builds against it.
KERNEL_UNAME=${KERNEL_UNAME:-$(uname -r)}
KERNEL_SOURCES=${KERNEL_SOURCES:-${KDIR:-${SYSSRC:-/lib/modules/$KERNEL_UNAME/build}}}
KERNEL_BUILD=${KERNEL_OUTPUT:-${SYSOUT:-$KERNEL_SOURCES}}
KERNEL_RELEASE=$(cat "$KERNEL_BUILD/include/config/kernel.release" 2>/dev/null || echo "$KERNEL_UNAME")
# IBT as in utils.mk: auto-detected from the target .config, overridable with NV_RS_KERNEL_IBT=0/1.
if [ -z "${NV_RS_KERNEL_IBT:-}" ]; then
    NV_RS_KERNEL_IBT=0
    if grep -qx 'CONFIG_X86_KERNEL_IBT=y' "$KERNEL_BUILD/.config" 2>/dev/null; then NV_RS_KERNEL_IBT=1; fi
fi
# The repository toolchain (rust-toolchain.toml), as for the production build; RUSTC overrides.
if [ -z "${RUSTC:-}" ]; then
    if command -v rustup >/dev/null 2>&1; then
        RUSTC=$(rustup which rustc)
    else
        RUSTC=$(command -v rustc || echo "$HOME/.cargo/bin/rustc")
    fi
fi
RUSTFLAGS="--cfg=nv_rs_build_product_resolved --cfg=nv_rs_edu_guest --edition=2024 --target=x86_64-unknown-none -C opt-level=2 -C panic=abort -C relocation-model=static -C code-model=kernel -C llvm-args=--max-store-memcpy=4096 -C llvm-args=--max-store-memset=4096 -C no-redzone=yes -C force-frame-pointers=yes -C overflow-checks=yes -C embed-bitcode=yes"
if [ -n "${NV_RS_ADA_SCRUBBER_ARCHIVE:-}" ]; then
    NV_RS_ADA_SCRUBBER_DIR="$OUT/ada-sec2-scrubber"
    export NV_RS_ADA_SCRUBBER_DIR
    mkdir -p "$NV_RS_ADA_SCRUBBER_DIR"
    for suffix in bin desc sig; do
        record="gsp_ad102_sec2_scrub.$suffix"
        tar --zstd -xOf "$NV_RS_ADA_SCRUBBER_ARCHIVE" "$record" > "$NV_RS_ADA_SCRUBBER_DIR/$record"
    done
    RUSTFLAGS="$RUSTFLAGS --cfg=nv_rs_edu_scrubber_asset"
fi
if [ -n "${NV_RS_R620_TEST_IMAGE:-}" ]; then
    NV_RS_R620_TEST_IMAGE=$(realpath -e -- "$NV_RS_R620_TEST_IMAGE")
    export NV_RS_R620_TEST_IMAGE
    RUSTFLAGS="$RUSTFLAGS --cfg=nv_rs_edu_r620_image"
fi
if [ -n "${NV_RS_R620_TEST_BINDATA:-}" ]; then
    NV_RS_R620_TEST_BINDATA=$(realpath -e -- "$NV_RS_R620_TEST_BINDATA")
    export NV_RS_R620_TEST_BINDATA
    RUSTFLAGS="$RUSTFLAGS --cfg=nv_rs_edu_r620_bindata"
fi
if [ "$NV_RS_KERNEL_IBT" = 1 ]; then
    RUSTFLAGS="$RUSTFLAGS -Z cf-protection=branch -C jump-tables=no"
    # As utils.mk does: the stable toolchain accepts -Z cf-protection with RUSTC_BOOTSTRAP=1,
    # so no nightly is needed.
    RUSTC_BOOTSTRAP=1
    export RUSTC_BOOTSTRAP
fi
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$OUT/libnv_rs_abi.rlib"
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" -o "$OUT/libnv_rs_core.rlib"
"$RUSTC" $RUSTFLAGS --crate-name vm_rust_backing --crate-type=staticlib -C lto=fat tests/vm/rust_backing.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$OUT/libnv_rs_core.rlib" -L dependency="$OUT" -o "$OUT/libvm_rust_backing.a"
python3 "$ROOT/tools/prepare_kernel_archive.py" "$OUT/libvm_rust_backing.a" "$OUT/libvm_rust_backing.kernel.a"
ld -r --gc-sections --whole-archive "$OUT/libvm_rust_backing.kernel.a" --no-whole-archive -u vm_rust_backing -u vm_rust_backing_size -u vm_rust_backing_align -u vm_gpu_lease_size -u vm_gpu_lease_acquire -u vm_gpu_lease_ready -u vm_gpu_lease_drop -u vm_gpu_registers_size -u vm_gpu_registers_acquire -u vm_gpu_registers_read -u vm_gpu_registers_write -u vm_gpu_registers_drop -u vm_gpu_locked_size -u vm_gpu_locked_acquire -u vm_cold_msi_config -u vm_gpu_locked_read -u vm_gpu_locked_write -u vm_gpu_locked_drop -u vm_gpu_waited_acquire -u vm_native_memory -u vm_r620_queue_dma -u vm_r620_publish_identity -u vm_gpu_registry_probe -u vm_gpu_registry_removed -u vm_nano_timer -u vm_os_event -u vm_device_software -u vm_first_open_cpu_state -u vm_software_manager_init -u vm_software_manager_shutdown -u vm_nano_size -u vm_nano_hold -u vm_nano_removed -u vm_host_services -u vm_host_irq_services -u vm_thread_state -u nv_rs_gpu_state_size -u nv_rs_gpu_state_align -u nv_rs_gpu_prepare_owned -u nv_rs_gpu_set_probe_identity -u nv_rs_gpu_first_open -u nv_rs_gpu_registry_publish -u nv_rs_gpu_registry_retire -u nv_rs_gpu_mark_removed -u nv_rs_gpu_release_driver -u nv_rs_gpu_retry_cleanup -u nv_rs_gpu_close -u nv_rs_sysmem_state_size -u nv_rs_sysmem_state_align -u nv_rs_sysmem_prepare -u nv_rs_sysmem_allocate -u nv_rs_sysmem_close -u nv_rs_rmapi_state_size -u nv_rs_rmapi_state_align -u nv_rs_rmapi_init -u nv_rs_rmapi_gpu_add -u nv_rs_rmapi_gpu_remove -u nv_rs_rmapi_gpu_minor -u nv_rs_rmapi_gpu_open -u nv_rs_rmapi_attach_register_count -u nv_rs_rmapi_attach_register -u nv_rs_rmapi_gpu_needs_registers -u nv_rs_rmapi_gpu_attach_registers -u nv_rs_rmapi_set_host_bridge -u nv_rs_rmapi_set_force_p2p -u nv_rs_rmapi_set_gsp_abi -u nv_rs_rmapi_set_driver_version -u nv_rs_rmapi_gpu_release -u nv_rs_rmapi_register_fd -u nv_rs_rmapi_prepare -u nv_rs_rmapi_nested_plan -u nv_rs_rmapi_execute -u nv_rs_rmapi_copy_fault -u nv_rs_rmapi_close -u nv_rs_rmapi_rc_recover_fault -u nv_rs_alloc_reg_can_admit -u nv_rs_alloc_reg_insert -u nv_rs_alloc_reg_find -u nv_rs_alloc_reg_retain -u nv_rs_alloc_reg_mark_freed_and_put -u nv_rs_alloc_reg_put_ptr -u nv_rs_alloc_reg_for_each -u nv_rs_alloc_reg_total_pages -u nv_rs_alloc_reg_pop_any -u nv_rs_alloc_reg_release_storage -u nv_rs_dma_reg_find -u nv_rs_dma_reg_insert -u nv_rs_dma_reg_pop_for_alloc -u nv_rs_dma_reg_pop_for_dev -u nv_rs_file_map_insert_alloc -u nv_rs_file_map_insert_io -u nv_rs_file_map_get -u nv_rs_file_map_remove -u nv_rs_gpu_slot_activate -u nv_rs_gpu_slot_deactivate -u nv_rs_gpu_slot_is_live_gen -u nv_rs_gpu_slot_set_numa -u nv_rs_gpu_slot_validate_bar0 -u nv_rs_gpu_slot_validate_bar1 -u nv_rs_modeset_register_gpu -u nv_rs_modeset_unregister_gpu -u nv_rs_uvm_file_size -u nv_rs_uvm_file_align -u nv_rs_uvm_file_init -u nv_rs_uvm_route_size -u nv_rs_uvm_route_status_offset -u nv_rs_uvm_file_ioctl -u nv_rs_uvm_file_mmap -u nv_rs_uvm_file_vma_closed -u nv_rs_uvm_file_teardown_stop -u nv_rs_uvm_file_vma_split -u nv_rs_uvm_file_cpu_fault -u nv_rs_uvm_set_managed_mode -u nv_rs_uvm_managed_counters -u nv_rs_uvm_file_release -u nv_rs_uvm_service_replayable_faults -u nv_rs_uvm_r620_fault_service -u nv_rs_uvm_r620_fault_guest_passes -u nv_rs_uvm_r620_nr_peek_pending -u nv_rs_uvm_r620_nr_service -u nv_rs_uvm_r620_nr_guest_set_pending -u nv_rs_uvm_r620_nr_guest_services -u nv_rs_uvm_r620_nr_guest_peeks -u nv_rs_uvm_cpu_fault_lock_free -u nv_rs_uvm_r620_resolve_mode -u nv_rs_uvm_r620_kill_pending -u nv_rs_uvm_r620_vram_refill_run -u nv_rs_uvm_r620_vram_refill_guest_runs -u nv_rs_uvm_node_cleanup -u nv_rs_uvm_set_client_abi -o "$OUT/rust_backing.o_binary"
# --strip-debug: with -C lto=fat the object carries core's DWARF, which pahole cannot encode
# when the kernel builds module BTF (same failure #42 fixed for the production module).
objcopy --strip-debug --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table "$OUT/rust_backing.o_binary"
cat > "$OUT/Makefile" <<'MAKEFILE'
include $(src)/../../kernel-open/compat_probes.mk
obj-m += nv_rs_edu_test.o
nv_rs_edu_test-y := edu_adapter_test.o pci_adapter.o dma_adapter.o irq_adapter.o clock_adapter.o nano_timer_adapter.o event_work_adapter.o rom_buffer.o rom_cpu_test.o scheduling_adapter.o thread_adapter.o thread_state_adapter.o rom_fw_adapter.o rom_fw_test.o fault_word_test.o gpu_owner.o gpu_close_fault.o memory_copy.o clock_store_adapter.o registry_adapter.o software_manager_adapter.o dmabuf_p2p.o rmapi_node.o uvm_node.o rust_backing.o page_table_oracle.o
ccflags-y += -DNV_RS_PCI_TEST_EDU -DNV_RS_ROM_FW_VM_FIXTURE -Dnv_rs_dma_context_close=nv_rs_dma_context_close_inner -DNV_RS_GUEST_UVM_NODE
quiet_cmd_rustcopy = RUSTOBJ $@
      cmd_rustcopy = cp $< $@
targets += rust_backing.o
$(obj)/rust_backing.o: $(src)/rust_backing.o_binary FORCE
	$(call if_changed,rustcopy)
MAKEFILE
# clang-built kernels need LLVM=1 for external modules (see utils.mk).
if [ -z "${LLVM+x}" ] && grep -q '^CONFIG_CC_IS_CLANG=y$' "$KERNEL_BUILD/.config" 2>/dev/null; then export LLVM=1; fi
# Arch's packaged pahole cannot encode the linked guest Rust DWARF.
case "$KERNEL_RELEASE" in
    *-arch*) set -- CONFIG_DEBUG_INFO_BTF_MODULES= ;;
    *) set -- ;;
esac
make -C "$KERNEL_BUILD" M="$OUT" "$@" modules
python3 "$ROOT/tools/vm/verify_rust_guest.py" "$RUSTC" "$RUSTFLAGS"
