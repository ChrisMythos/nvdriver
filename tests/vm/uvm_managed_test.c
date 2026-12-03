/* Guest userspace test of /dev/nvidia-rs-uvm managed mappings (managed plan S1), run by tools/vm/build_initramfs.sh
 * after loading the guest module with uvm_managed=<mode>. No GPU: the CPU side of a managed range (mmap, CPU faults,
 * VMA splits, partial munmap, mprotect, mremap, MADV_DOFORK fork, exit, two processes at one VA) on a real kernel.
 *
 *   uvm_managed_test 0|1
 *
 * Mode 0 (eager, every page inserted at mmap) runs the cases both modes share; mode 1 adds the stock vm_ops cases
 * (uvm.c:345-576): a moved copy faults SIGBUS and the original keeps working, and one process's disable path
 * (unmap_mapping_range) leaves another process's mapping of the same VA alone (the per-file address_space). A fork
 * cannot inherit a managed range on this kernel: MADV_DOFORK is refused on VM_SPECIAL VMAs (mm/madvise.c, v7.3), and
 * UVM sets VM_MIXEDMAP | VM_DONTEXPAND as stock does (uvm.c:849). Prints
 * NV_RS_VM_UVM_PASS {"mode":M,"checks":N} on success, NV_RS_VM_UVM_FAIL <what> on the first failure.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#define UVM_INITIALIZE 0x30000001u
#define MIB (1ul << 20)
#define BASE 0x6f0000000000ul /* 2 MiB-aligned; offset == VA */

static unsigned checks;
static int mode;

#define CHECK(cond, ...)                                                                                              \
    do {                                                                                                              \
        if (!(cond)) {                                                                                                \
            printf("NV_RS_VM_UVM_FAIL mode %d line %d: ", mode, __LINE__);                                            \
            printf(__VA_ARGS__);                                                                                      \
            printf("\n");                                                                                             \
            fflush(stdout);                                                                                           \
            exit(1);                                                                                                  \
        }                                                                                                             \
        checks++;                                                                                                     \
    } while (0)

static sigjmp_buf jump;
static volatile sig_atomic_t caught;

static void on_signal(int sig)
{
    caught = sig;
    siglongjmp(jump, 1);
}

/* The signal one access raises, 0 for none. */
static int probe(volatile uint32_t *p, int write)
{
    struct sigaction sa, bus, segv;

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGBUS, &sa, &bus);
    sigaction(SIGSEGV, &sa, &segv);
    caught = 0;
    if (!sigsetjmp(jump, 1)) {
        if (write)
            *p = 0x5a5a5a5au;
        else
            (void)*p;
    }
    sigaction(SIGBUS, &bus, NULL);
    sigaction(SIGSEGV, &segv, NULL);
    return caught;
}

static int uvm_open(void)
{
    struct {
        uint64_t flags;
        uint32_t rm_status;
        uint32_t pad;
    } init = { 0, 0xdeadbeef, 0 };
    int fd = open("/dev/nvidia-rs-uvm", O_RDWR | O_CLOEXEC);

    CHECK(fd >= 0, "open /dev/nvidia-rs-uvm: %s", strerror(errno));
    CHECK(ioctl(fd, UVM_INITIALIZE, &init) == 0 && init.rm_status == 0, "UVM_INITIALIZE rmStatus 0x%x",
          init.rm_status);
    return fd;
}

static volatile uint32_t *managed_mmap(int fd, uintptr_t va, size_t len)
{
    void *p = mmap((void *)va, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, fd, (off_t)va);

    CHECK(p == (void *)va, "mmap [0x%lx, +0x%zx): %s", (unsigned long)va, len, strerror(errno));
    return p;
}

static void fill(volatile uint32_t *p, size_t len, uint32_t seed)
{
    for (size_t i = 0; i < len / 4; i++)
        p[i] = seed ^ (uint32_t)i;
}

static size_t mismatches(volatile uint32_t *p, size_t len, uint32_t seed)
{
    size_t bad = 0;
    for (size_t i = 0; i < len / 4; i++)
        bad += p[i] != (seed ^ (uint32_t)i);
    return bad;
}

static size_t nonzero(volatile uint32_t *p, size_t len)
{
    size_t bad = 0;
    for (size_t i = 0; i < len / 4; i++)
        bad += p[i] != 0;
    return bad;
}

static long mem_free_kib(void)
{
    char line[128];
    long v = -1;
    FILE *f;
    int dc = open("/proc/sys/vm/drop_caches", O_WRONLY);

    if (dc >= 0) {
        if (write(dc, "3", 1) != 1) {
        }
        close(dc);
    }
    f = fopen("/proc/meminfo", "r");

    if (!f)
        return -1;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "MemFree: %ld kB", &v) == 1)
            break;
    fclose(f);
    return v;
}

/* A: a range with a partial last block: zero on first touch, then the CPU's own data. */
static void case_zero_and_data(int fd)
{
    size_t len = 8 * MIB + 3 * 4096;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);

    CHECK(nonzero(p, len) == 0, "a new managed range is not zero");
    fill(p, len, 0x11111111u);
    CHECK(mismatches(p, len, 0x11111111u) == 0, "data written does not read back");
    CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
}

/* B: a hole munmapped from the middle, crossing a block boundary: the pieces keep their data. */
static void case_partial_munmap(int fd)
{
    size_t len = 8 * MIB;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);
    uintptr_t hole = BASE + 3 * MIB + 4096, hole_end = BASE + 5 * MIB;

    fill(p, len, 0x22222222u);
    CHECK(munmap((void *)hole, hole_end - hole) == 0, "munmap hole: %s", strerror(errno));
    CHECK(probe((volatile uint32_t *)hole, 0) == SIGSEGV, "the hole is still mapped");
    CHECK(mismatches(p, hole - BASE, 0x22222222u) == 0, "low piece lost its data");
    {
        volatile uint32_t *q = (volatile uint32_t *)hole_end;
        size_t off = (hole_end - BASE) / 4, bad = 0;
        for (size_t i = 0; i < (BASE + len - hole_end) / 4; i++)
            bad += q[i] != (0x22222222u ^ (uint32_t)(off + i));
        CHECK(bad == 0, "high piece lost its data");
    }
    /* a new mapping in the hole, of another range of the same file */
    {
        volatile uint32_t *h = managed_mmap(fd, hole, hole_end - hole);
        CHECK(nonzero(h, hole_end - hole) == 0, "a range mapped into the hole is not zero");
        CHECK(munmap((void *)h, hole_end - hole) == 0, "munmap: %s", strerror(errno));
    }
    CHECK(munmap((void *)p, len) == 0, "munmap rest: %s", strerror(errno));
}

/* C: mprotect splits the VMA; the read-only piece faults on write; writable again, a write goes through. */
static void case_mprotect(int fd)
{
    size_t len = 4 * MIB;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);

    fill(p, len, 0x33333333u);
    CHECK(mprotect((void *)(BASE + MIB), MIB, PROT_READ) == 0, "mprotect RO: %s", strerror(errno));
    CHECK(probe((volatile uint32_t *)(BASE + MIB), 1) == SIGSEGV, "write to the read-only piece did not fault");
    CHECK(mprotect((void *)(BASE + MIB), MIB, PROT_READ | PROT_WRITE) == 0, "mprotect RW: %s", strerror(errno));
    fill(p, len, 0x34343434u);
    CHECK(mismatches(p, len, 0x34343434u) == 0, "data written after mprotect RW does not read back");
    CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
}

/* D (mode 1): mremap moves 1 MiB away: the moved copy faults SIGBUS, the rest of the range keeps its data. */
static void case_mremap(int fd)
{
    size_t len = 8 * MIB;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);
    void *dst = mmap(NULL, MIB, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *moved;

    CHECK(dst != MAP_FAILED, "reserve: %s", strerror(errno));
    fill(p, len, 0x44444444u);
    moved = mremap((void *)(BASE + 6 * MIB), MIB, MIB, MREMAP_MAYMOVE | MREMAP_FIXED, dst);
    CHECK(moved == dst, "mremap: %s", strerror(errno));
    CHECK(probe(moved, 0) == SIGBUS, "the moved copy did not fault SIGBUS");
    CHECK(mismatches(p, 6 * MIB, 0x44444444u) == 0, "the range below the move lost its data");
    CHECK(munmap(moved, MIB) == 0, "munmap moved: %s", strerror(errno));
    CHECK(munmap((void *)p, 6 * MIB) == 0 && munmap((void *)(BASE + 7 * MIB), MIB) == 0, "munmap rest");
}

/* E: fork. VM_DONTCOPY keeps the range out of the child (uvm.c:849): the child faults SIGSEGV there. MADV_DOFORK
 * is refused on this kernel (VM_SPECIAL); where a kernel accepts it, the inherited copy must fault SIGBUS
 * (uvm_disable_vma). Either way the child's exit leaves the parent's range alone. */
static void case_fork(int fd)
{
    size_t len = 4 * MIB;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);
    int st = 0, dofork;
    pid_t c;

    fill(p, len, 0x55555555u);
    dofork = madvise((void *)p, len, MADV_DOFORK);
    CHECK(dofork == 0 || errno == EINVAL, "madvise(MADV_DOFORK): %s", strerror(errno));
    c = fork();
    if (c == 0)
        _exit(probe(p, 0));
    CHECK(c > 0 && waitpid(c, &st, 0) == c, "fork/wait");
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == (dofork == 0 ? SIGBUS : SIGSEGV),
          "the child's view of the range: status 0x%x (MADV_DOFORK %s)", st, dofork == 0 ? "taken" : "refused");
    CHECK(mismatches(p, len, 0x55555555u) == 0, "the parent lost its data");
    fill(p, len, 0x56565656u);
    CHECK(mismatches(p, len, 0x56565656u) == 0, "the parent cannot write its range any more");
    CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
}

/* F: blocks clipped at both ends (the range starts and ends inside 2 MiB windows). */
static void case_edges(int fd)
{
    uintptr_t va = BASE + 32 * MIB + 5 * 4096;
    size_t len = 3 * MIB + 7 * 4096;
    volatile uint32_t *p = managed_mmap(fd, va, len);

    CHECK(nonzero(p, len) == 0, "edge range is not zero");
    fill(p, len, 0x66666666u);
    CHECK(mismatches(p, len, 0x66666666u) == 0, "edge range data");
    CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
}

static void churn(int fd, int rounds)
{
    for (int r = 0; r < rounds; r++) {
        volatile uint32_t *p = managed_mmap(fd, BASE, 64 * MIB);
        for (size_t i = 0; i < 64 * MIB / 4; i += 1024)
            p[i] = (uint32_t)r;
        CHECK(munmap((void *)p, 64 * MIB) == 0, "munmap: %s", strerror(errno));
    }
}

/* G: 40 more rounds of 64 MiB mapped, touched and unmapped after 5 warm-up rounds give their memory back: a leaked
 * order-9 chunk per round would be 80 MiB, the tolerance is 12 MiB (per-CPU page lists, slab). */
static void case_no_leak(int fd)
{
    long before, after;

    churn(fd, 5);
    before = mem_free_kib();
    CHECK(before > 0, "MemFree");
    churn(fd, 40);
    after = mem_free_kib();
    CHECK(after > before - 12 * 1024, "MemFree %ld kB before, %ld kB after 40 x 64 MiB", before, after);
}

/* H: the file is closed while a mapping lives; the mapping keeps working and goes at munmap. */
static void case_close_first(void)
{
    int fd = uvm_open();
    volatile uint32_t *p = managed_mmap(fd, BASE, 2 * MIB);

    fill(p, 2 * MIB, 0x77777777u);
    CHECK(close(fd) == 0, "close");
    CHECK(mismatches(p, 2 * MIB, 0x77777777u) == 0, "a mapping lost its data when its file closed");
    CHECK(munmap((void *)p, 2 * MIB) == 0, "munmap: %s", strerror(errno));
}

static long minor_faults(void)
{
    struct rusage ru;

    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_minflt;
}

/* I: two processes, two files, the same VA. Mode 1: process 0 mremaps a piece away, whose .open zaps its own file's
 * mapping at those offsets (unmap_mapping_range); process 1's PTEs at the same VA must survive it, so re-reading its
 * range afterwards takes no fault (with one address_space per inode it would re-fault the zapped block). */
static void case_two_processes(void)
{
    int to1[2], to0[2], st[2] = { 0, 0 };
    pid_t kids[2];

    CHECK(pipe(to1) == 0 && pipe(to0) == 0, "pipe");
    for (int k = 0; k < 2; k++) {
        kids[k] = fork();
        if (kids[k] == 0) {
            int fd = uvm_open();
            volatile uint32_t *p = managed_mmap(fd, BASE, 4 * MIB);
            uint32_t seed = 0x80000000u + (uint32_t)k;
            char b = 1;

            fill(p, 4 * MIB, seed);
            if (k == 1) {
                long before;
                if (mismatches(p, 4 * MIB, seed))
                    _exit(4);
                if (write(to0[1], &b, 1) != 1 || read(to1[0], &b, 1) != 1)
                    _exit(3);
                /* only the re-read is measured: the handshake itself can fault (stack, libc) */
                before = minor_faults();
                if (mismatches(p, 4 * MIB, seed))
                    _exit(5);
                _exit(minor_faults() == before ? 0 : 6);
            }
            if (read(to0[0], &b, 1) != 1)
                _exit(3);
            if (mode == 1) {
                void *dst = mmap(NULL, MIB, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (dst == MAP_FAILED ||
                    mremap((void *)(BASE + MIB), MIB, MIB, MREMAP_MAYMOVE | MREMAP_FIXED, dst) != dst)
                    _exit(7);
            }
            if (write(to1[1], &b, 1) != 1)
                _exit(3);
            if (mismatches(p, MIB, seed))
                _exit(4);
            _exit(0); /* exits with the mapping and the file still open */
        }
        CHECK(kids[k] > 0, "fork");
    }
    for (int k = 0; k < 2; k++) {
        CHECK(waitpid(kids[k], &st[k], 0) == kids[k], "wait");
        CHECK(WIFEXITED(st[k]) && WEXITSTATUS(st[k]) == 0, "process %d status 0x%x", k, st[k]);
    }
}

int main(int argc, char **argv)
{
    int fd;

    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc != 2 || (argv[1][0] != '0' && argv[1][0] != '1')) {
        printf("NV_RS_VM_UVM_FAIL usage\n");
        return 2;
    }
    mode = argv[1][0] - '0';
    fd = uvm_open();
    case_zero_and_data(fd);
    case_partial_munmap(fd);
    case_mprotect(fd);
    case_edges(fd);
    case_no_leak(fd);
    if (mode == 1)
        case_mremap(fd);
    case_fork(fd);
    case_close_first();
    case_two_processes();
    CHECK(close(fd) == 0, "close");
    printf("NV_RS_VM_UVM_PASS {\"mode\":%d,\"checks\":%u}\n", mode, checks);
    return 0;
}
