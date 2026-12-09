/* Guest userspace test of /dev/nvidia-rs-uvm managed mappings (managed plan S1, S4b), run by tools/vm/build_initramfs.sh
 * after loading the guest module with uvm_managed=<mode>. No GPU: the CPU side of a managed range (mmap, CPU faults,
 * VMA splits, partial munmap, mprotect, mremap, MADV_DOFORK fork, exit, two processes at one VA) on a real kernel.
 *
 *   uvm_managed_test 0|1|2
 *
 * Mode 0 (eager, every page inserted at mmap) runs the cases every mode shares; modes 1 and 2 add the stock vm_ops
 * cases (uvm.c:345-576): a moved copy faults SIGBUS and the original keeps working, and one process's disable path
 * (unmap_mapping_range) leaves another process's mapping of the same VA alone (the per-file address_space). A fork
 * cannot inherit a managed range on this kernel: MADV_DOFORK is refused on VM_SPECIAL VMAs (mm/madvise.c, v7.3), and
 * UVM sets VM_MIXEDMAP | VM_DONTEXPAND as stock does (uvm.c:849). Modes 0 and 1 back a range at mmap and refuse one
 * over 256 MiB; mode 2 (stage S4b, lazy: the guest has no GPU, so every range is lazy) backs only what the CPU
 * touches, a block at a time, zeroed, and takes 1 GiB and 8 GiB ranges in a 1 GiB guest. Prints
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
#define UVM_SET_PREFERRED_LOCATION 0x2au
#define UVM_MIGRATE 0x33u
#define MIB (1ul << 20)
#define BASE 0x6f0000000000ul /* 2 MiB-aligned; offset == VA */

static const uint8_t cpu_uuid[16] = {
    0xa6, 0x5e, 0x0f, 0x4e, 0xd7, 0xd4, 0x7b, 0xa2,
    0x50, 0x47, 0x41, 0x2c, 0x14, 0x2a, 0x77, 0x73,
};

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

/* The mmap bound: modes 0 and 1 allocate at mmap and refuse a range over 256 MiB (NV_ERR_NO_MEMORY, ENOMEM); mode 2
 * maps the block table only (stock's uvm_va_range_create_mmap, uvm_va_range.c:237-270) and takes 1 GiB and 8 GiB,
 * more than the guest's memory, with next to nothing allocated until a page is touched. */
static void case_bound(int fd)
{
    if (mode < 2) {
        void *p = mmap((void *)BASE, 512 * MIB, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, fd, (off_t)BASE);

        CHECK(p == MAP_FAILED && errno == ENOMEM, "a 512 MiB range was not refused with ENOMEM: %p %s", p,
              strerror(errno));
        return;
    }
    for (int k = 0; k < 2; k++) {
        size_t len = (k == 0 ? 1024 : 8192) * MIB;
        long before = mem_free_kib(), after;
        volatile uint32_t *p = managed_mmap(fd, BASE, len);

        after = mem_free_kib();
        CHECK(after > before - 8 * 1024, "a %zu MiB lazy mmap took memory: MemFree %ld -> %ld kB", len / MIB, before,
              after);
        /* one page in the first, a middle and the last block: zero, written, read back */
        for (size_t off = 0; off < len; off += len / 2 - 2 * MIB) {
            volatile uint32_t *q = (volatile uint32_t *)((uintptr_t)p + off);
            CHECK(q[0] == 0 && q[1023] == 0, "a lazily populated page at +0x%zx is not zero", off);
            q[7] = 0xabcd0000u + (uint32_t)k;
            CHECK(q[7] == 0xabcd0000u + (uint32_t)k, "a lazily populated page at +0x%zx lost a write", off);
        }
        after = mem_free_kib();
        CHECK(after > before - 24 * 1024, "three touched blocks of a %zu MiB range took %ld kB", len / MIB,
              before - after);
        CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
    }
}

/* Mode 2: the first CPU touch of a block populates that block only (2 MiB, zeroed), not its neighbours; a munmap of a
 * part never touched leaves the rest working; the pieces around it populate on their own touch and give their memory
 * back when they go. MemFree bounds only from above (freed order-9 chunks may sit on the per-CPU lists, which MemFree
 * does not count); the leak check is the churn's: 3 warm-up rounds, then 10 more must not lose 16 MiB (a leak of the
 * touched blocks would be over 400 MiB). */
static void lazy_round(int fd, int detail)
{
    size_t len = 64 * MIB;
    uintptr_t hole = BASE + 20 * MIB + 3 * 4096, hole_end = BASE + 41 * MIB;
    long before = detail ? mem_free_kib() : 0, mid;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);

    /* a hole cut before anything was touched */
    CHECK(munmap((void *)hole, hole_end - hole) == 0, "munmap of an untouched hole: %s", strerror(errno));
    if (detail)
        CHECK(probe((volatile uint32_t *)hole, 0) == SIGSEGV, "the hole is still mapped");
    /* one byte in block 5 */
    ((volatile uint8_t *)p)[5 * 2 * MIB + 123] = 0x5a;
    if (detail) {
        mid = mem_free_kib();
        CHECK(before > 0 && before - mid < 8 * 1024, "one touched block took %ld kB", before - mid);
        CHECK(nonzero((volatile uint32_t *)((uintptr_t)p + 5 * 2 * MIB + 4096), 2 * MIB - 4096) == 0,
              "the rest of a touched block is not zero");
    }
    /* everything around the hole: zero on first touch, then the CPU's own data */
    CHECK(nonzero(p, hole - BASE) == 1 && ((volatile uint8_t *)p)[5 * 2 * MIB + 123] == 0x5a,
          "the low piece is not zero but for the byte written");
    fill(p, hole - BASE, 0x99999999u);
    CHECK(mismatches(p, hole - BASE, 0x99999999u) == 0, "the low piece lost its data");
    {
        volatile uint32_t *q = (volatile uint32_t *)hole_end;
        size_t n = BASE + len - hole_end;
        CHECK(nonzero(q, n) == 0, "the high piece is not zero");
        fill(q, n, 0x77777777u);
        CHECK(mismatches(q, n, 0x77777777u) == 0, "the high piece lost its data");
    }
    if (detail) {
        mid = mem_free_kib();
        CHECK(before - mid < 56 * 1024, "43 MiB touched around a 21 MiB hole took %ld kB", before - mid);
    }
    CHECK(munmap((void *)p, hole - BASE) == 0 && munmap((void *)hole_end, BASE + len - hole_end) == 0, "munmap");
}

static void case_lazy_blocks(int fd)
{
    long before, after;

    lazy_round(fd, 1);
    lazy_round(fd, 0);
    lazy_round(fd, 0);
    before = mem_free_kib();
    CHECK(before > 0, "MemFree");
    for (int r = 0; r < 10; r++)
        lazy_round(fd, 0);
    after = mem_free_kib();
    CHECK(after > before - 16 * 1024, "MemFree %ld kB before, %ld kB after 10 lazy rounds", before, after);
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

    memset(&ru, 0, sizeof(ru));
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_minflt;
}

/* I: two processes, two files, the same VA. Mode 1: process 0 mremaps a piece away, whose .open zaps its own file's
 * mapping at those offsets (unmap_mapping_range); process 1's PTEs at the same VA must survive it, so re-reading its
 * range afterwards takes no fault (with one address_space per inode it would re-fault the zapped block). */
static __attribute__((noinline)) void case_two_processes(void)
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
            if (mode >= 1) {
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

/* J (mode 3, stage S5): UVM_SET_PREFERRED_LOCATION(CPU) mirrors policy into S5Block, and UVM_MIGRATE(CPU)
 * takes mmap_read_lock between RmapiNode and Uvm to populate + vm_insert_page (MAKE_RESIDENT_AND_MAP) so
 * reading the range afterwards takes zero minor faults. */
static __attribute__((noinline)) void case_s5_cpu_ops(int fd)
{
    size_t len = 4 * MIB;
    volatile uint32_t *p = managed_mmap(fd, BASE, len);
    struct {
        uint64_t base;
        uint64_t length;
        uint8_t preferred_location[16];
        int32_t preferred_cpu_nid;
        uint32_t rm_status;
    } pref;
    struct {
        uint64_t base;
        uint64_t length;
        uint8_t destination_uuid[16];
        uint32_t flags;
        uint32_t pad0;
        uint64_t semaphore_address;
        uint32_t semaphore_payload;
        int32_t cpu_numa_node;
        uint64_t user_space_start;
        uint64_t user_space_length;
        uint32_t rm_status;
        uint32_t pad1;
    } mig;
    long before;

    memset(&pref, 0, sizeof(pref));
    pref.base = BASE;
    pref.length = len;
    memcpy(pref.preferred_location, cpu_uuid, sizeof(cpu_uuid));
    pref.preferred_cpu_nid = -1;
    pref.rm_status = 0xdeadbeefu;
    CHECK(ioctl(fd, UVM_SET_PREFERRED_LOCATION, &pref) == 0 && pref.rm_status == 0,
          "UVM_SET_PREFERRED_LOCATION(CPU) rmStatus 0x%x", pref.rm_status);

    memset(&mig, 0, sizeof(mig));
    mig.base = BASE;
    mig.length = len;
    memcpy(mig.destination_uuid, cpu_uuid, sizeof(cpu_uuid));
    mig.cpu_numa_node = -1;
    mig.rm_status = 0xdeadbeefu;
    CHECK(ioctl(fd, UVM_MIGRATE, &mig) == 0 && mig.rm_status == 0,
          "UVM_MIGRATE(CPU) rmStatus 0x%x", mig.rm_status);

    before = minor_faults();
    CHECK(nonzero(p, len) == 0, "S5 UVM_MIGRATE(CPU) pages are not zero");
    CHECK(minor_faults() == before, "S5 UVM_MIGRATE(CPU) did not map CPU pages (%ld -> %ld faults)",
          before, minor_faults());
    fill(p, len, 0x55aa1234u);
    CHECK(mismatches(p, len, 0x55aa1234u) == 0, "S5 UVM_MIGRATE(CPU) pages lost written data");
    CHECK(munmap((void *)p, len) == 0, "munmap: %s", strerror(errno));
}

int main(int argc, char **argv)
{
    int fd;

    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc != 2 || argv[1][0] < '0' || argv[1][0] > '3') {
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
    case_bound(fd);
    if (mode >= 2)
        case_lazy_blocks(fd);
    if (mode == 3)
        case_s5_cpu_ops(fd);
    if (mode >= 1)
        case_mremap(fd);
    case_fork(fd);
    case_close_first();
    case_two_processes();
    CHECK(close(fd) == 0, "close");
    printf("NV_RS_VM_UVM_PASS {\"mode\":%d,\"checks\":%u}\n", mode, checks);
    return 0;
}
