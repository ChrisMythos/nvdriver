// LD_PRELOAD shim: records every ioctl a userspace process sends to /dev/nvidia* as JSON lines.
// It only reads the caller's memory (before and after the real ioctl); it changes nothing.
//
//   gcc -shared -fPIC -O1 -o nv_ioctl_capture.so nv_ioctl_capture.c -ldl
//   NV_CAPTURE_OUT=/path/capture.jsonl LD_PRELOAD=./nv_ioctl_capture.so <workload>
//
// Per record: seq, tid, dev, request, nr, rc, errno, "in" (top-level struct before), "out" (after),
// and for RM_CONTROL (0x2a) / RM_ALLOC (0x2b) the nested parameter buffer "pin"/"pout".
// Nested pointers inside a parameter buffer are not followed. UVM requests carry no size in the
// request number, so up to 512 readable bytes are dumped.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

static FILE *out;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned long seq;
static int (*real_ioctl)(int, unsigned long, ...);

static size_t safe_read(const void *p, void *dst, size_t n) {
    size_t done = 0;
    if (!p) return 0;
    while (done < n) {
        size_t step = 4096 - (((uintptr_t)p + done) & 4095);
        if (step > n - done) step = n - done;
        struct iovec l = {(char *)dst + done, step}, r = {(char *)p + done, step};
        if (process_vm_readv(getpid(), &l, 1, &r, 1, 0) != (ssize_t)step) break;
        done += step;
    }
    return done;
}

static void hex(const unsigned char *b, size_t n) {
    for (size_t i = 0; i < n; i++) fprintf(out, "%02x", b[i]);
}

int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl) real_ioctl = dlsym(RTLD_NEXT, "ioctl");

    char link[64], dev[128];
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t dn = readlink(link, dev, sizeof dev - 1);
    int nv = 0;
    if (dn > 0) {
        dev[dn] = 0;
        nv = strncmp(dev, "/dev/nvidia", 11) == 0;
    }
    if (!nv) return real_ioctl(fd, req, arg);

    if (!out) {
        const char *path = getenv("NV_CAPTURE_OUT");
        out = fopen(path ? path : "/dev/stderr", "a");
        if (out) setvbuf(out, NULL, _IOFBF, 1 << 16);
    }
    unsigned type = (req >> 8) & 0xff, nr = req & 0xff;
    size_t size = (req >> 16) & 0x3fff;
    int is_rm = type == 'F';
    size_t cap = is_rm ? size : 512;
    if (cap > 1024) cap = 1024;

    static __thread unsigned char top_in[1024], top_out[1024], pin[1 << 16], pout[1 << 16];
    size_t top_in_n = 0, plen = 0;
    uint64_t pptr = 0;
    if (out) {
        top_in_n = safe_read(arg, top_in, cap);
        if (is_rm && (nr == 0x2a || nr == 0x2b) && top_in_n >= 28) {
            uint32_t l = 0;
            memcpy(&pptr, top_in + 16, 8);
            if (nr == 0x2a) memcpy(&l, top_in + 24, 4);
            else if (size >= 48) memcpy(&l, top_in + 32, 4);
            else memcpy(&l, top_in + 24, 4);
            plen = l > sizeof pin ? sizeof pin : l;
        }
    }
    size_t pin_n = plen ? safe_read((void *)(uintptr_t)pptr, pin, plen) : 0;

    int rc = real_ioctl(fd, req, arg);
    int err = errno;

    if (out) {
        size_t top_out_n = safe_read(arg, top_out, cap);
        size_t pout_n = plen ? safe_read((void *)(uintptr_t)pptr, pout, plen) : 0;
        pthread_mutex_lock(&lock);
        fprintf(out, "{\"seq\":%lu,\"tid\":%ld,\"dev\":\"%s\",\"request\":\"0x%lx\",\"nr\":\"0x%x\",\"rc\":%d,\"errno\":%d,\"in\":\"",
                seq++, (long)syscall(SYS_gettid), dev, req, nr, rc, rc < 0 ? err : 0);
        hex(top_in, top_in_n);
        fprintf(out, "\",\"out\":\"");
        hex(top_out, top_out_n);
        fprintf(out, "\"");
        if (plen) {
            fprintf(out, ",\"pin\":\"");
            hex(pin, pin_n);
            fprintf(out, "\",\"pout\":\"");
            hex(pout, pout_n);
            fprintf(out, "\"");
        }
        fprintf(out, "}\n");
        fflush(out);
        pthread_mutex_unlock(&lock);
    }
    errno = err;
    return rc;
}
