/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_ROM_BUFFER_H
#define NV_RS_ROM_BUFFER_H
#ifdef NV_RS_ROM_HOST_FIXTURE
#include <stddef.h>
#else
#include <linux/types.h>
#endif
/* CPU-owned u32-sized source/cache storage; never a DMA allocation. */
void *nv_rs_rom_buffer_alloc(size_t bytes);
void nv_rs_rom_buffer_free(void *buffer);
#endif
