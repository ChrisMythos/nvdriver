/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_ROM_ACPI_ADAPTER_H
#define NV_RS_ROM_ACPI_ADAPTER_H
#include "pci_adapter.h"
/* Caller holds the same GPU's operation/lifetime guard. Borrowed PCI/destination
 * never escape. Linux ownership failures are separate from original NVstatus.
 * No ACPI evaluation is permitted on devices bound to the original driver. */
int nv_rs_rom_acpi_read(struct nv_rs_pci *, u32 offset, u32 bytes,
                       void *destination, u32 *nv_status);
#endif
