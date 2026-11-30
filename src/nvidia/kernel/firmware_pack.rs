//! Owner of the packed firmware container loaded through the Linux firmware
//! loader. The container replaces the read-only data the original driver
//! carries: tools/extract_gv100_firmware.py copies the stored descriptor bytes
//! out of the user's own 580.178.04 driver. Loading proves only that the file
//! is present and well formed; the payloads remain packed and untrusted.
use core::{ffi::c_void, ptr::NonNull};
use nv_rs_core::gpu::firmware_pack::{self, Pack};

/// Path below the firmware search directories, NUL terminated.
const GV100: &[u8] = b"nvidia-rs/580.178.04/gv100.fw\0";

unsafe extern "C" {
    fn nv_rs_firmware_request(
        pci: *mut c_void,
        name: *const u8,
        data: *mut *const u8,
        size: *mut usize,
        handle: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_firmware_release(handle: *mut c_void);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The Linux firmware loader's errno; -2 when the file is not installed.
    Request(i32),
    Format(firmware_pack::Error),
}

pub struct LoadedPack {
    handle: NonNull<c_void>,
    data: NonNull<u8>,
    size: usize,
}

impl LoadedPack {
    /// Load and validate the GV100 container for this PCI function.
    /// # Safety
    /// `pci` is the live adapter token of the calling owner and the caller is
    /// in sleepable process context without spinlocks held.
    pub unsafe fn request_gv100(pci: *mut c_void) -> Result<Self, Error> {
        unsafe {
            let mut data = core::ptr::null();
            let mut size = 0;
            let mut handle = core::ptr::null_mut();
            let error =
                nv_rs_firmware_request(pci, GV100.as_ptr(), &mut data, &mut size, &mut handle);
            if error != 0 {
                return Err(Error::Request(error));
            }
            let (Some(handle), Some(data)) = (NonNull::new(handle), NonNull::new(data.cast_mut()))
            else {
                if !handle.is_null() {
                    nv_rs_firmware_release(handle);
                }
                return Err(Error::Request(-5));
            };
            let loaded = Self { handle, data, size };
            // Validate once here; `pack` relies on it.
            Pack::parse(loaded.bytes()).map_err(Error::Format)?;
            Ok(loaded)
        }
    }

    fn bytes(&self) -> &[u8] {
        // The loader keeps the buffer alive and unchanged until release.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr(), self.size) }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn pack(&self) -> Result<Pack<'_>, Error> {
        Pack::parse(self.bytes()).map_err(Error::Format)
    }
}

impl Drop for LoadedPack {
    fn drop(&mut self) {
        unsafe { nv_rs_firmware_release(self.handle.as_ptr()) };
    }
}
