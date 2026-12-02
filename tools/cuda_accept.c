// Smallest CUDA acceptance run: context, 4-byte allocation, host->device->host round trip.
// cc -O1 -o target/cuda_accept tools/cuda_accept.c -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef int R;
typedef int D;
typedef void *C;
typedef unsigned long long P;

int main(void)
{
    void *l = dlopen("libcuda.so.1", RTLD_NOW);
    if (!l)
        return 1;
    R (*init)(unsigned) = dlsym(l, "cuInit");
    R (*count)(int *) = dlsym(l, "cuDeviceGetCount");
    R (*get)(D *, int) = dlsym(l, "cuDeviceGet");
    R (*ctx)(C *, unsigned, D) = dlsym(l, "cuCtxCreate_v2");
    R (*alloc)(P *, unsigned long) = dlsym(l, "cuMemAlloc_v2");
    R (*h2d)(P, const void *, unsigned long) = dlsym(l, "cuMemcpyHtoD_v2");
    R (*d2h)(void *, P, unsigned long) = dlsym(l, "cuMemcpyDtoH_v2");
    R (*freep)(P) = dlsym(l, "cuMemFree_v2");
    R (*destroy)(C) = dlsym(l, "cuCtxDestroy_v2");
    int n = 0;
    D d = 0;
    C c = 0;
    P p = 0;
    uint32_t in = 0x12345678, out = 0;
    R r;

    r = init(0);
    printf("init=%d\n", r);
    if (r)
        return 2;
    r = count(&n);
    printf("count=%d n=%d\n", r, n);
    if (r || !n)
        return 2;
    r = get(&d, 0);
    printf("device=%d\n", r);
    if (r)
        return 2;
    r = ctx(&c, 0, d);
    printf("ctx=%d\n", r);
    if (r)
        return 2;
    r = alloc(&p, 4);
    printf("alloc=%d\n", r);
    if (r)
        return 2;
    r = h2d(p, &in, 4);
    printf("h2d=%d\n", r);
    if (r)
        return 2;
    r = d2h(&out, p, 4);
    printf("d2h=%d out=%08x match=%d\n", r, out, out == in);
    // Free before destroying the context that owns the allocation (separate statements:
    // printf's argument evaluation order is unspecified), and count both in the result.
    R f = freep(p);
    R x = destroy(c);
    printf("free=%d destroy=%d\n", f, x);
    return r || out != in || f || x ? 2 : 0;
}
