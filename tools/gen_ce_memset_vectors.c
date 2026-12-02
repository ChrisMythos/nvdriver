/*
 * C oracle for src/nvidia/src/gpu/ce_utils.rs: the CeUtils copy-engine memset stream stock's PMA
 * scrubber pushes (scrub-on-free), computed by the stock functions themselves.
 *
 * Run it through tools/gen_ce_memset_vectors.py, never by hand. That driver extracts, verbatim
 * from open-gpu-kernel-modules 620.73.04, the NV_PUSH macros and CHANNEL_PB_INFO of
 * channel_utils.h, channelSetupChannelBufferSizes / channelPushSecureCopyProperties /
 * channelAddHostSema / channelFillCePb / channelPushMemoryProperties / channelPushMethod and the
 * GPFIFO entry statements of channelFillGpFifo (channel_utils.c), ceutilsMemset_IMPL and
 * ceutilsUpdateProgress_IMPL (ce_utils.c), _scrubCombinePages and scrubCheckAndWaitForSize
 * (mem_scrub.c) and the definitions they need from mem_scrub.h and the generated headers, into
 * ce_stock_extract.h, and compiles this file against it and the SDK class headers (cl906f.h,
 * clb0b5.h, clc0b5.h, clc1b5.h, clc3b5.h, clc5b5.h, clc7b5.h, clc8b5.h, clc56f.h, clc361.h,
 * ctrla06fgpfifo.h, ce_utils_sizes.h) with nvmisc.h's DRF macros.
 *
 * Everything below the stubs only sets up inputs and prints what the stock code produced; no
 * encoding logic lives here. The stubs replace the RM objects those functions touch (OBJCHANNEL,
 * CeUtils, MEMORY_DESCRIPTOR, OBJMEMSCRUB) with the fields they read, and the calls out of the
 * extracted code (submission, waiting, allocation) with recorders. NV_ASSERT aborts, so the
 * contiguity checks of NV_PUSH_INC_nU and the block-size assertions are live.
 *
 * Output: Rust source for src/nvidia/src/gpu/ce_memset_vectors.rs on stdout.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>

#include "nvtypes.h"
#include "nvmisc.h"
#include "nvstatus.h"
#include "nvgputypes.h"
#include "nvos.h"
#include "class/cl906f.h"
#include "class/clb0b5.h"
#include "class/clc0b5.h"
#include "class/clc1b5.h"
#include "class/clc3b5.h"
#include "class/clc5b5.h"
#include "class/clc7b5.h"
#include "class/clc8b5.h"
#include "class/clc56f.h"
#include "class/clc361.h"
#include "ctrl/ctrl0050.h"
#include "ctrl/ctrla06f/ctrla06fgpfifo.h"
#include "kernel/gpu/mem_mgr/ce_utils_sizes.h"

/* ---- stubs for the RM environment of the extracted functions ---- */

#define LEVEL_INFO 0
#define LEVEL_NOTICE 1
#define LEVEL_ERROR 2
#define NV_PRINTF(level, ...) do { (void)(level); } while (0)
#define NV_ASSERT(c) do { if (!(c)) { fprintf(stderr, "assert %s:%d\n", __FILE__, __LINE__); abort(); } } while (0)
#define NV_ASSERT_OR_RETURN(c, r) do { if (!(c)) return (r); } while (0)
#define NV_ASSERT_OR_RETURN_VOID(c) do { if (!(c)) return; } while (0)
#define NV_ASSERT_OK_OR_RETURN(e) do { NV_STATUS s_ = (e); if (s_ != NV_OK) return s_; } while (0)
#define NV_CHECK_OK_OR_GOTO(st, level, e, label) do { (void)(level); (st) = (e); if ((st) != NV_OK) goto label; } while (0)
#define MEM_WR32(a, d) (*(a) = (d))

typedef enum { ADDR_UNKNOWN, ADDR_SYSMEM, ADDR_FBMEM } NV_ADDRESS_SPACE;
#define NV_MEMORY_UNCACHED 0
#define NV_MEMORY_CACHED 1
#define NV_MEMORY_WRITECOMBINED 2

typedef struct OBJGPU { int unused; } OBJGPU;
typedef struct CCSL_CONTEXT CCSL_CONTEXT;
typedef enum { AT_GPU, AT_PA } ADDRESS_TRANSLATION;

typedef struct MEMORY_DESCRIPTOR
{
    OBJGPU *pGpu;
    NvU64 base;
    NvU64 size;
    NvU64 pageArrayGranularity;
    NvU32 _cpuCacheAttrib;
} MEMORY_DESCRIPTOR;

static NvU64 memdescGetSize(MEMORY_DESCRIPTOR *p) { return p->size; }
static NV_ADDRESS_SPACE memdescGetAddressSpace(MEMORY_DESCRIPTOR *p) { (void)p; return ADDR_FBMEM; }
static NvBool memdescGetContiguity(MEMORY_DESCRIPTOR *p, ADDRESS_TRANSLATION t) { (void)p; (void)t; return NV_TRUE; }
static NvU64 memdescGetPhysAddr(MEMORY_DESCRIPTOR *p, ADDRESS_TRANSLATION t, NvU64 o) { (void)t; return p->base + o; }
static NvU64 memdescGetPtePhysAddr(MEMORY_DESCRIPTOR *p, ADDRESS_TRANSLATION t, NvU64 o) { (void)t; return p->base + o; }

static NvBool gpuIsCCFeatureEnabled(OBJGPU *pGpu) { (void)pGpu; return NV_FALSE; }

#define portMemAllocNonPaged(n) malloc(n)
#define portMemFree(p) free(p)
#define portSyncMutexAcquire(m) ((void)(m))
#define portSyncMutexRelease(m) ((void)(m))

/* The extracted macros and types (push macros, CHANNEL_PB_INFO, CHANNEL_KIND, CEUTILS_MEMSET_PARAMS,
 * SCRUB_NODE, ...): ce_stock_types.h, written by the driver. */
#include "ce_stock_types.h"

typedef struct OBJCHANNEL
{
    OBJGPU *pGpu;
    CHANNEL_KIND type;
    NvU32 classEngineID;
    NvU32 hTdCopyClass;
    NvBool bSecure;
    NvBool bUseVasForCeCopy;
    NvU64 fbAliasVA;
    NvU64 startFbOffset;
    NvU64 pbGpuVA;
    NvU8 *pbCpuVA;
    void *pFinishPayloadSemaMemDesc;
    NvU64 finishPayloadSemaGpuVA;
    NvU32 methodSizePerBlock;
    NvU32 channelNotifierSize;
    NvU32 channelNumGpFifioEntries;
    NvU32 channelPbSize;
    NvU32 channelSize;
    NvU32 semaOffset;
    NvU32 finishPayloadOffset;
    NvU32 authTagBufSemaOffset;
    NvU32 lastSubmittedEntry;
} OBJCHANNEL;

typedef struct CeUtils
{
    OBJCHANNEL *pChannel;
    NvU64 lastSubmittedPayload;
    NvU64 lastCompletedPayload;
} CeUtils;

typedef struct OBJMEMSCRUB
{
    void *pScrubberMutex;
    NvU64 lastSeenIdByClient;
    NvLength scrubListSize;
    PSCRUB_NODE pScrubList;
} OBJMEMSCRUB;

/* The hardware's finish semaphore, as READ_CHANNEL_PAYLOAD_SEMA returns it. */
static NvU32 g_hwPayload;
#define READ_CHANNEL_PAYLOAD_SEMA(channel) ((void)(channel), g_hwPayload)

static NvBool ceutilsIsSubmissionPaused(CeUtils *p) { (void)p; return NV_FALSE; }
static NV_STATUS channelWaitForFinishPayload(OBJCHANNEL *p, NvU64 payload) { (void)p; (void)payload; return NV_OK; }

/* _ceutilsSubmitPushBuffer, recorded: the blocks ceutilsMemset_IMPL submits. */
typedef struct { NvU64 dst; NvU32 size; NvBool pipelined; NvBool finish; NvU32 payload; } CHUNK;
static CHUNK g_chunks[16];
static unsigned g_numChunks;
static NV_STATUS _ceutilsSubmitPushBuffer(CeUtils *pCeUtils, NvBool bPipelined, NvBool bInsertFinishPayload,
                                          CHANNEL_PB_INFO *pInfo)
{
    (void)pCeUtils;
    if (g_numChunks >= 16)
        abort();
    g_chunks[g_numChunks].dst = pInfo->dstAddr;
    g_chunks[g_numChunks].size = pInfo->size;
    g_chunks[g_numChunks].pipelined = bPipelined;
    g_chunks[g_numChunks].finish = bInsertFinishPayload;
    g_chunks[g_numChunks].payload = pInfo->payload;
    g_numChunks++;
    return NV_OK;
}

/* _scrubWaitAndSave, recorded: it waits for lastSeenIdByClient + itemsToSave (mem_scrub.c:875). */
static NvU64 g_waitTarget;
static NV_STATUS _scrubWaitAndSave(OBJMEMSCRUB *pScrubber, PSCRUB_NODE pList, NvLength itemsToSave)
{
    (void)pList;
    g_waitTarget = pScrubber->lastSeenIdByClient + itemsToSave;
    return NV_OK;
}

/* Forward declarations of the static helpers channelFillCePb calls before their definitions
 * (channel_utils.c:44-47). */
static NvU32 channelPushMemoryProperties(OBJCHANNEL *pChannel, CHANNEL_PB_INFO *pChannelPbInfo, NvU32 **ppPtr);
static void channelPushMethod(OBJCHANNEL *pChannel, CHANNEL_PB_INFO *pChannelPbInfo,
                              NvBool bPipelined, NvBool bInsertFinishPayload,
                              NvU32 launchType, NvU32 semaValue, NvU32 copyType, NvU32 **ppPtr);
void channelSetupChannelBufferSizes(OBJCHANNEL *pChannel);
NvU32 channelFillCePb(OBJCHANNEL *pChannel, NvU32 putIndex, NvBool bPipelined,
                      NvBool bInsertFinishPayload, CHANNEL_PB_INFO *pChannelPbInfo);
NV_STATUS ceutilsMemset_IMPL(CeUtils *pCeUtils, CEUTILS_MEMSET_PARAMS *pParams);
NvU64 ceutilsUpdateProgress_IMPL(CeUtils *pCeUtils);
NV_STATUS scrubCheckAndWaitForSize(OBJMEMSCRUB *pScrubber, NvU64 numPages, NvU64 pageSize,
                                   PSCRUB_NODE *ppList, NvU64 *pSize);

#include "ce_stock_extract.h"

/* ---- the cases ---- */

static OBJGPU g_gpu;

static void channelInit(OBJCHANNEL *ch, NvU32 copyClass, NvU64 pbGpuVA)
{
    memset(ch, 0, sizeof(*ch));
    ch->pGpu = &g_gpu;
    ch->type = CE_SCRUBBER_CHANNEL;
    channelSetupChannelBufferSizes(ch);
    /* kchannelGetClassEngineID_GM107 (kernel_channel_gm107.c:82) */
    ch->classEngineID = DRF_NUM(906F, _SET_OBJECT, _NVCLASS, copyClass);
    ch->hTdCopyClass = copyClass;
    ch->pbGpuVA = pbGpuVA;
    ch->pbCpuVA = calloc(1, ch->channelSize);
    if (ch->pbCpuVA == NULL)
        abort();
}

static void printConstants(void)
{
    OBJCHANNEL ch;
    channelInit(&ch, AMPERE_DMA_COPY_B, 0);
    printf("#[rustfmt::skip]\nconst STOCK_CONSTANTS: &[(&str, u64)] = &[\n");
    printf("    (\"methodSizePerBlock\", 0x%x),\n", ch.methodSizePerBlock);
    printf("    (\"channelNumGpFifioEntries\", 0x%x),\n", ch.channelNumGpFifioEntries);
    printf("    (\"channelPbSize\", 0x%x),\n", ch.channelPbSize);
    printf("    (\"GPFIFO_SIZE\", 0x%x),\n", (NvU32)(GPFIFO_SIZE));
    printf("    (\"semaOffset\", 0x%x),\n", ch.semaOffset);
    printf("    (\"finishPayloadOffset\", 0x%x),\n", ch.finishPayloadOffset);
    printf("    (\"channelSize\", 0x%x),\n", ch.channelSize);
    printf("    (\"channelNotifierSize\", 0x%x),\n", ch.channelNotifierSize);
    printf("    (\"NV906F_GP_ENTRY__SIZE\", 0x%x),\n", NV906F_GP_ENTRY__SIZE);
    printf("    (\"WORK_SUBMIT_TOKEN.info32\", 0x%zx),\n",
           NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN * sizeof(NvNotification) +
               offsetof(NvNotification, info32));
    printf("    (\"Nvc56fControl.GPGet\", 0x%zx),\n", offsetof(Nvc56fControl, GPGet));
    printf("    (\"Nvc56fControl.GPPut\", 0x%zx),\n", offsetof(Nvc56fControl, GPPut));
    printf("    (\"NVC361_NOTIFY_CHANNEL_PENDING\", 0x%x),\n", NVC361_NOTIFY_CHANNEL_PENDING);
    printf("    (\"CE_MAX_BYTES_PER_LINE\", 0x%llx),\n", (unsigned long long)CE_MAX_BYTES_PER_LINE);
    printf("    (\"MAX_SCRUB_ITEMS\", 0x%x),\n", MAX_SCRUB_ITEMS);
    printf("    (\"SCRUB_MAX_BYTES_PER_LINE\", 0x%llx),\n", (unsigned long long)SCRUB_MAX_BYTES_PER_LINE);
    printf("    (\"MEMSET_PATTERN\", 0x%x),\n", MEMSET_PATTERN);
    printf("    (\"AMPERE_DMA_COPY_B\", 0x%x),\n", AMPERE_DMA_COPY_B);
    printf("    (\"NVA06F_CTRL_CMD_GPFIFO_SCHEDULE\", 0x%x),\n", NVA06F_CTRL_CMD_GPFIFO_SCHEDULE);
    printf("    (\"sizeof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS)\", 0x%zx),\n", sizeof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS));
    printf("    (\"offsetof(bEnable)\", 0x%zx),\n", offsetof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS, bEnable));
    printf("    (\"offsetof(bSkipSubmit)\", 0x%zx),\n", offsetof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS, bSkipSubmit));
    printf("    (\"offsetof(bSkipEnable)\", 0x%zx),\n", offsetof(NVA06F_CTRL_GPFIFO_SCHEDULE_PARAMS, bSkipEnable));
    printf("];\n\n");
    free(ch.pbCpuVA);
}

typedef struct
{
    NvU32 copyClass;
    NvU64 pbGpuVA;
    NvU32 put;
    NvU64 dst;
    NvU32 size;
    NvU32 pattern;
    NvBool pipelined;
    NvBool finish;
    NvU32 payload;
} BLOCK_CASE;

static void printBlock(const BLOCK_CASE *c)
{
    OBJCHANNEL ch;
    CHANNEL_PB_INFO info;
    NvU32 n, i, *pWords;

    channelInit(&ch, c->copyClass, c->pbGpuVA);
    memset(&info, 0, sizeof(info));
    /* ceutilsMemset_IMPL (ce_utils.c:702-743) and _scrubMemory (mem_scrub.c:1059-1062) */
    info.bCeMemcopy = NV_FALSE;
    info.payload = c->payload;
    info.pattern = c->pattern;
    info.dstAddressSpace = ADDR_FBMEM;
    info.dstCpuCacheAttrib = NV_MEMORY_WRITECOMBINED;
    info.dstAddr = c->dst;
    info.size = c->size;

    n = channelFillCePb(&ch, c->put, c->pipelined, c->finish, &info);
    if (n == 0 || n % 4 != 0)
        abort();
    pWords = (NvU32 *)(ch.pbCpuVA + c->put * ch.methodSizePerBlock);
    printf("    MemsetVector { class: 0x%x, pb_va: 0x%llx, put: %u, dst: 0x%llx, len: 0x%x, pattern: 0x%x, "
           "pipelined: %s, finish: %s, payload: 0x%x, words: &[",
           c->copyClass, (unsigned long long)c->pbGpuVA, c->put, (unsigned long long)c->dst, c->size,
           c->pattern, c->pipelined ? "true" : "false", c->finish ? "true" : "false", c->payload);
    for (i = 0; i < n / 4; i++)
        printf("%s0x%08x", i ? ", " : "", pWords[i]);
    printf("] },\n");
    free(ch.pbCpuVA);
}

static void printBlocks(void)
{
    static const NvU32 classes[] = { AMPERE_DMA_COPY_B, TURING_DMA_COPY_A, VOLTA_DMA_COPY_A,
                                     PASCAL_DMA_COPY_B, PASCAL_DMA_COPY_A, MAXWELL_DMA_COPY_A,
                                     HOPPER_DMA_COPY_A };
    static const NvU64 pbVAs[] = { 0x120000000ULL, 0x0ULL, 0xFFF94000ULL, 0x7FFFFF0000ULL };
    static const NvU32 puts[] = { 0, 1, 2048, 4095 };
    static const NvU64 dsts[] = { 0x0ULL, 0x2a0000ULL, 0xFFFFF000ULL, 0x100000000ULL, 0x5efe00000ULL,
                                  0xFFFFFFFFFFFFF000ULL };
    static const NvU32 sizes[] = { 0x1000, 0x10000, 0x200000, 0xFFFF0000, 0xFFFFFFFF, 0x1 };
    static const NvU32 payloads[] = { 1, 2, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0 };
    unsigned i;
    BLOCK_CASE c;

    printf("#[rustfmt::skip]\nconst MEMSET_BLOCKS: &[MemsetVector] = &[\n");
    /* every combination of pipelined and finish, on the AD102 class and the scrubber's shape */
    for (i = 0; i < 4; i++)
    {
        c = (BLOCK_CASE){ AMPERE_DMA_COPY_B, 0x120000000ULL, 1, 0x2a0000ULL, 0x200000, 0,
                          (i & 1) != 0, (i & 2) != 0, 1 };
        printBlock(&c);
    }
    /* the DISABLE_PLC switch over the copy classes */
    for (i = 0; i < sizeof(classes) / sizeof(classes[0]); i++)
    {
        c = (BLOCK_CASE){ classes[i], 0x120000000ULL, 7, 0x100000000ULL, 0x10000, 0, NV_TRUE, NV_TRUE, 9 };
        printBlock(&c);
        c.finish = NV_FALSE;
        c.pipelined = NV_FALSE;
        printBlock(&c);
    }
    /* pushbuffer VAs (semaphores crossing 4 GiB), put indexes, destinations, lengths, payloads */
    for (i = 0; i < 24; i++)
    {
        c = (BLOCK_CASE){ AMPERE_DMA_COPY_B,
                          pbVAs[i % 4],
                          puts[(i / 4) % 4],
                          dsts[i % 6],
                          sizes[(i / 2) % 6],
                          (i % 5 == 0) ? 0xA5u : 0u,
                          (i % 3) != 0,
                          (i % 4) != 3,
                          payloads[i % 6] };
        printBlock(&c);
    }
    printf("];\n\n");
}

static void printGpEntries(void)
{
    static const NvU64 pbVAs[] = { 0x120000000ULL, 0xFFFFF000ULL, 0xFF00000000ULL, 0x1FF12345000ULL,
                                   0xFFFFFFFFULL, 0x3ULL };
    static const NvU32 puts[] = { 0, 1, 2048, 4095 };
    static const NvU32 lens[] = { 0x60, 0x50, 0x64, 0x4 };
    unsigned i;

    printf("#[rustfmt::skip]\n/// (pb_va, put, last_submitted, methods_len, entry0, entry1, entry byte offset)\n");
    printf("const GP_ENTRIES: &[(u64, u32, u32, u32, u32, u32, u32)] = &[\n");
    for (i = 0; i < 24; i++)
    {
        OBJCHANNEL ch;
        NvU32 e0, e1, put = puts[i % 4];
        size_t slot;
        channelInit(&ch, AMPERE_DMA_COPY_B, pbVAs[i % 6]);
        ch.lastSubmittedEntry = (put + 4095) % 4096;
        oracleGpEntry(&ch, put, lens[(i / 6) % 4], &e0, &e1, &slot);
        printf("    (0x%llx, %u, %u, 0x%x, 0x%08x, 0x%08x, 0x%zx),\n", (unsigned long long)pbVAs[i % 6], put,
               ch.lastSubmittedEntry, lens[(i / 6) % 4], e0, e1, slot);
        free(ch.pbCpuVA);
    }
    printf("];\n\n");
}

static void printProgress(void)
{
    /* (previous lastCompletedPayload, hardware value) */
    static const NvU64 last[] = { 0, 0, 5, 0xFFFFFFFFULL, 0xFFFFFFFEULL, 0x100000003ULL, 0x500000003ULL,
                                  0x500000003ULL, 0x5FFFFFFFFULL, 0x80000000ULL, 0xFFFFFFFF00000001ULL };
    static const NvU32 hw[] = { 0, 1, 5, 0, 0xFFFFFFFF, 0x10, 2, 3, 1, 0x7FFFFFFF, 0 };
    /* a run of hardware values across several wraps, fed to the same CeUtils */
    static const NvU32 run[] = { 1, 0x40000000, 0x80000000, 0xC0000000, 0xFFFFFFFF, 2, 0x90000000,
                                 0x10, 0x10, 0xFFFFFFF0, 0x5 };
    OBJCHANNEL ch;
    CeUtils ce;
    unsigned i;

    memset(&ch, 0, sizeof(ch));
    memset(&ce, 0, sizeof(ce));
    ce.pChannel = &ch;
    printf("#[rustfmt::skip]\n/// (last completed, hardware payload, new last completed)\n");
    printf("const PROGRESS: &[(u64, u32, u64)] = &[\n");
    for (i = 0; i < sizeof(hw) / sizeof(hw[0]); i++)
    {
        NvU64 r;
        ce.lastCompletedPayload = last[i];
        g_hwPayload = hw[i];
        r = ceutilsUpdateProgress_IMPL(&ce);
        printf("    (0x%llx, 0x%x, 0x%llx),\n", (unsigned long long)last[i], hw[i], (unsigned long long)r);
    }
    printf("];\n\n#[rustfmt::skip]\n/// hardware payloads read in turn from lastCompletedPayload 0, and the 64-bit results\n");
    printf("const PROGRESS_RUN: &[(u32, u64)] = &[\n");
    ce.lastCompletedPayload = 0;
    for (i = 0; i < sizeof(run) / sizeof(run[0]); i++)
    {
        NvU64 r;
        g_hwPayload = run[i];
        r = ceutilsUpdateProgress_IMPL(&ce);
        printf("    (0x%x, 0x%llx),\n", run[i], (unsigned long long)r);
    }
    printf("];\n\n");
}

static void printChunks(void)
{
    static const struct { NvU64 dst; NvU64 len; NvU64 flags; NvU64 lastPayload; } cases[] = {
        { 0x2a0000ULL, 0x1000, NV0050_CTRL_MEMSET_FLAGS_ASYNC | NV0050_CTRL_MEMSET_FLAGS_PIPELINED, 0 },
        { 0x2a0000ULL, 0xFFFFFFFFULL, NV0050_CTRL_MEMSET_FLAGS_ASYNC | NV0050_CTRL_MEMSET_FLAGS_PIPELINED, 41 },
        { 0x100000000ULL, 0x100000000ULL, NV0050_CTRL_MEMSET_FLAGS_ASYNC | NV0050_CTRL_MEMSET_FLAGS_PIPELINED, 7 },
        { 0x100000000ULL, 0x100000000ULL, NV0050_CTRL_MEMSET_FLAGS_ASYNC, 7 },
        { 0x40000000ULL, 0x200000005ULL, NV0050_CTRL_MEMSET_FLAGS_ASYNC, 0xFFFFFFFFULL },
        { 0x40000000ULL, 0x1FFFFFFFEULL, NV0050_CTRL_MEMSET_FLAGS_ASYNC | NV0050_CTRL_MEMSET_FLAGS_PIPELINED, 0x1FFFFFFFFULL },
        { 0x5efe00000ULL, 0x200000ULL, 0, 3 },
        { 0x1000ULL, 0, NV0050_CTRL_MEMSET_FLAGS_ASYNC | NV0050_CTRL_MEMSET_FLAGS_PIPELINED, 3 },
    };
    unsigned i, k;

    printf("#[rustfmt::skip]\nconst MEMSET_CHUNKS: &[ChunkVector] = &[\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        OBJCHANNEL ch;
        CeUtils ce;
        MEMORY_DESCRIPTOR md;
        CEUTILS_MEMSET_PARAMS params;
        NV_STATUS status;

        channelInit(&ch, AMPERE_DMA_COPY_B, 0x120000000ULL);
        memset(&ce, 0, sizeof(ce));
        ce.pChannel = &ch;
        ce.lastSubmittedPayload = cases[i].lastPayload;
        memset(&md, 0, sizeof(md));
        md.pGpu = &g_gpu;
        md.base = cases[i].dst;
        md.size = cases[i].len ? cases[i].len : 0x1000;
        md.pageArrayGranularity = 0x1000;
        md._cpuCacheAttrib = NV_MEMORY_WRITECOMBINED;
        memset(&params, 0, sizeof(params));
        params.pMemDesc = &md;
        params.length = cases[i].len;
        params.pattern = MEMSET_PATTERN;
        params.flags = cases[i].flags;
        g_numChunks = 0;
        status = ceutilsMemset_IMPL(&ce, &params);
        printf("    ChunkVector { dst: 0x%llx, len: 0x%llx, pipelined: %s, last_payload: 0x%llx, ok: %s, "
               "submitted: 0x%llx, chunks: &[",
               (unsigned long long)cases[i].dst, (unsigned long long)cases[i].len,
               (cases[i].flags & NV0050_CTRL_MEMSET_FLAGS_PIPELINED) ? "true" : "false",
               (unsigned long long)cases[i].lastPayload, status == NV_OK ? "true" : "false",
               (unsigned long long)ce.lastSubmittedPayload);
        for (k = 0; k < g_numChunks; k++)
            printf("%s(0x%llx, 0x%x, %s, %s, 0x%x)", k ? ", " : "", (unsigned long long)g_chunks[k].dst,
                   g_chunks[k].size, g_chunks[k].pipelined ? "true" : "false",
                   g_chunks[k].finish ? "true" : "false", g_chunks[k].payload);
        printf("] },\n");
        free(ch.pbCpuVA);
    }
    printf("];\n\n");
}

static void printRuns(void)
{
    static const struct { NvU64 base; NvU64 size; NvU64 page; } cases[] = {
        { 0x2a0000ULL, 0x1000, 0x1000 },
        { 0x2a0000ULL, 0x4000000, 0x1000 },
        { 0x0ULL, 0xFFFFF000ULL, 0x1000 },
        { 0x0ULL, 0x100000000ULL, 0x1000 },
        { 0x100000000ULL, 0x200000000ULL, 0x1000 },
        { 0x40000000ULL, 0x100000000ULL, 0x10000 },
        { 0x40000000ULL, 0x40000000ULL, 0x10000 },
        { 0x100000000ULL, 0x300000000ULL, 0x200000 },
        { 0x5e0000000ULL, 0x200000ULL, 0x200000 },
        { 0x0ULL, 0xFFE00000ULL, 0x200000 },
        { 0x200000000ULL, 0x300000000ULL, 0x100000000ULL },
        { 0x200000000ULL, 0x300000000ULL, 0x180000000ULL },
    };
    unsigned i;

    printf("#[rustfmt::skip]\nconst SCRUB_RUNS: &[RunVector] = &[\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        NvU64 n = cases[i].size / cases[i].page, k, count = 0;
        NvU64 *pages = malloc(sizeof(NvU64) * n);
        PSCRUB_NODE pList = NULL;
        if (pages == NULL)
            abort();
        for (k = 0; k < n; k++)
            pages[k] = cases[i].base + k * cases[i].page;
        if (_scrubCombinePages(pages, cases[i].page, n, &pList, &count) != NV_OK)
            abort();
        printf("    RunVector { base: 0x%llx, size: 0x%llx, page: 0x%llx, runs: &[", (unsigned long long)cases[i].base,
               (unsigned long long)cases[i].size, (unsigned long long)cases[i].page);
        for (k = 0; k < count; k++)
            printf("%s(0x%llx, 0x%llx)", k ? ", " : "", (unsigned long long)pList[k].base,
                   (unsigned long long)pList[k].size);
        printf("] },\n");
        free(pList);
        free(pages);
    }
    printf("];\n\n");
}

static void printWaitTargets(void)
{
    static const struct { NvU64 lastSeen; NvU64 numPages; NvU64 pageSize; NvU64 sizes[6]; unsigned n; } cases[] = {
        /* sum reaches numPages exactly after two items: the <= takes a third */
        { 0, 32, 0x10000, { 0x100000, 0x100000, 0x100000, 0x100000 }, 4 },
        { 0, 31, 0x10000, { 0x100000, 0x100000, 0x100000, 0x100000 }, 4 },
        { 0, 33, 0x10000, { 0x100000, 0x100000, 0x100000, 0x100000 }, 4 },
        /* numPages 0 still takes the oldest item */
        { 10, 0, 0x1000, { 0x1000, 0x1000 }, 2 },
        /* nothing pending: NO_MEMORY */
        { 10, 4, 0x1000, { 0 }, 0 },
        /* items smaller than a page count 0 pages: every item is taken */
        { 3, 1, 0x200000, { 0x10000, 0x10000, 0x1f0000 }, 3 },
        /* more needed than pending: all items */
        { 7, 1000, 0x1000, { 0x2000, 0x3000 }, 2 },
        /* the ring wraps: ids 4095.. sit at indexes 4094, 4095, 0, 1 */
        { 4094, 2, 0x200000, { 0x200000, 0x200000, 0x200000, 0x400000 }, 4 },
        /* large items above 4 GiB and 2 MiB pages */
        { 100, 1024, 0x200000, { 0xFFE00000, 0xFFE00000, 0x200000 }, 3 },
        { 100, 2046, 0x200000, { 0xFFE00000, 0xFFE00000, 0x200000 }, 3 },
        { 100, 2047, 0x200000, { 0xFFE00000, 0xFFE00000, 0x200000 }, 3 },
    };
    unsigned i, k;

    printf("#[rustfmt::skip]\nconst WAIT_TARGETS: &[WaitVector] = &[\n");
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        OBJMEMSCRUB scrub;
        PSCRUB_NODE pList = NULL;
        NvU64 count = 0;
        NV_STATUS status;

        memset(&scrub, 0, sizeof(scrub));
        scrub.pScrubList = calloc(MAX_SCRUB_ITEMS, sizeof(SCRUB_NODE));
        if (scrub.pScrubList == NULL)
            abort();
        scrub.lastSeenIdByClient = cases[i].lastSeen;
        scrub.scrubListSize = cases[i].n;
        /* _scrubAddWorkToList (mem_scrub.c:972-985): id k sits at index (k - 1) % MAX_SCRUB_ITEMS */
        for (k = 0; k < cases[i].n; k++)
        {
            NvU64 id = cases[i].lastSeen + 1 + k;
            scrub.pScrubList[(id - 1) % MAX_SCRUB_ITEMS].id = id;
            scrub.pScrubList[(id - 1) % MAX_SCRUB_ITEMS].base = 0x1000000ULL * (k + 1);
            scrub.pScrubList[(id - 1) % MAX_SCRUB_ITEMS].size = cases[i].sizes[k];
        }
        g_waitTarget = 0;
        status = scrubCheckAndWaitForSize(&scrub, cases[i].numPages, cases[i].pageSize, &pList, &count);
        printf("    WaitVector { last_seen: %llu, num_pages: %llu, page: 0x%llx, sizes: &[",
               (unsigned long long)cases[i].lastSeen, (unsigned long long)cases[i].numPages,
               (unsigned long long)cases[i].pageSize);
        for (k = 0; k < cases[i].n; k++)
            printf("%s0x%llx", k ? ", " : "", (unsigned long long)cases[i].sizes[k]);
        if (status == NV_OK)
            printf("], target: Some(%llu) },\n", (unsigned long long)g_waitTarget);
        else if (status == NV_ERR_NO_MEMORY)
            printf("], target: None },\n");
        else
            abort();
        free(pList);
        free(scrub.pScrubList);
    }
    printf("];\n");
}

int main(void)
{
    printConstants();
    printBlocks();
    printGpEntries();
    printProgress();
    printChunks();
    printRuns();
    printWaitTargets();
    return 0;
}
