"""Exercise PRIME framebuffer registration and plane checks using the driver callbacks."""

from pathlib import Path
import subprocess
import tempfile
import unittest


DRIVER = Path(__file__).resolve().parents[2] / "kernel-open/nvidia-drm/nvidia_rs_drm.c"
MOCK = r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define NV_RS_HAVE_DRM_FB_CREATE_FORMAT_INFO 1
#define DRM_MODE_FB_MODIFIERS 2
#define DRM_FORMAT_MOD_INVALID UINT64_MAX
#define ARRAY_SIZE(array) (sizeof(array) / sizeof((array)[0]))
#define ERR_PTR(error) ((void *)(intptr_t)(error))
#define check_mul_overflow __builtin_mul_overflow
#define check_add_overflow __builtin_add_overflow
#define kzalloc(size, flags) calloc(1, size)
#define kfree free
#define DRM_PLANE_TYPE_PRIMARY 1
#define DRM_PLANE_TYPE_CURSOR 2
#define DRM_PLANE_NO_SCALING (1 << 16)
#define NV_RS_GEM_DMABUF 2
struct drm_format_info { unsigned int num_planes, hsub, vsub; };
struct drm_mode_fb_cmd2 { u32 width, height, flags, handles[4], pitches[4], offsets[4]; u64 modifier[4]; };
struct drm_gem_object { u64 size; int refs; };
struct drm_framebuffer { struct drm_gem_object *obj[4]; };
struct scatterlist { u64 len; };
struct sg_table { unsigned int nents; struct scatterlist *sgl; };
struct nv_rs_gem_object { struct drm_gem_object base; int kind; struct sg_table *import_sgt; };
struct nv_rs_drm_device { u64 modifiers[8]; };
struct drm_device { struct nv_rs_drm_device nv; };
struct drm_file { struct nv_rs_gem_object *objects[2]; };
struct drm_plane { int type; };
struct drm_crtc_state { int unused; };
struct drm_plane_state { void *crtc; struct drm_framebuffer *fb; unsigned int crtc_w, crtc_h; };
typedef struct { struct drm_plane_state plane; struct drm_crtc_state crtc; } nv_rs_drm_atomic_state_t;
#define to_nv_drm_dev(dev) (&(dev)->nv)
#define to_nv_gem(obj) ((struct nv_rs_gem_object *)(obj))
#define to_nv_fb(fb) ((struct nv_rs_drm_fb *)(fb))
#define sg_dma_len(sg) ((sg)->len)
#define drm_format_info_min_pitch(format, plane, width) (4U * (width))
#define drm_helper_mode_fill_fb_struct(dev, fb, fmt, cmd) ((void)0)
#define drm_framebuffer_init(dev, fb, funcs) 0
#define drm_atomic_get_new_plane_state(s, p) (&(s)->plane)
#define drm_atomic_get_new_crtc_state(s, c) (&(s)->crtc)
#define drm_atomic_helper_check_plane_state(...) 0
static struct drm_gem_object *drm_gem_object_lookup(struct drm_file *file, u32 id) {
    if (!id || id > ARRAY_SIZE(file->objects) || !file->objects[id - 1]) return NULL;
    struct drm_gem_object *obj = &file->objects[id - 1]->base;
    obj->refs++;
    return obj;
}
static void drm_gem_object_put(struct drm_gem_object *obj) { assert(obj->refs > 0); obj->refs--; }
'''
CASES = r'''
static void check(unsigned int planes, unsigned int segments, u64 first_len, u64 size,
                  bool imported, int register_error, int scanout_error) {
    struct drm_device dev = { .nv.modifiers = {0, DRM_FORMAT_MOD_INVALID} };
    struct drm_format_info format = { .num_planes = planes, .hsub = 1, .vsub = 1 };
    struct scatterlist sg = {.len = first_len};
    struct sg_table sgt = {.nents = segments, .sgl = &sg};
    struct nv_rs_gem_object native = {.base.size = 8192};
    struct nv_rs_gem_object buf = {.base.size = size, .kind = imported ? NV_RS_GEM_DMABUF : 0, .import_sgt = &sgt};
    struct drm_file file = { .objects = {&native, &buf} };
    struct drm_mode_fb_cmd2 cmd = {.width = 64, .height = 32, .flags = DRM_MODE_FB_MODIFIERS,
                                   .handles = {planes == 1 ? 2 : 1, 2}, .pitches = {256, 256}};
    struct drm_framebuffer *fb = nv_rs_fb_create(&dev, &file, &format, &cmd);
    if (register_error) {
        assert(fb == ERR_PTR(register_error));
    } else {
        assert((intptr_t)fb > 0);
        nv_rs_drm_atomic_state_t state = { .plane = {.crtc = &state.crtc, .fb = fb, .crtc_w = 64, .crtc_h = 32} };
        struct drm_plane plane = {.type = DRM_PLANE_TYPE_PRIMARY};
        assert(nv_rs_plane_atomic_check(&plane, &state) == scanout_error);
        plane.type = DRM_PLANE_TYPE_CURSOR;
        assert(nv_rs_plane_atomic_check(&plane, &state) == scanout_error);
        state.plane.fb = NULL;
        assert(nv_rs_plane_atomic_check(&plane, &state) == 0);
        for (unsigned int i = 0; i < planes; i++) drm_gem_object_put(fb->obj[i]);
        free(fb);
    }
    assert(!native.base.refs && !buf.base.refs);
}
int main(void) {
    check(1, 2, 4096, 8192, true, 0, -EINVAL);
    check(2, 2, 4096, 8192, true, 0, -EINVAL);
    check(1, 1, 4096, 8192, true, -EINVAL, 0);
    check(1, 0, 0, 8192, true, -EINVAL, 0);
    check(1, 1, 8192, 8192, true, 0, 0);
    check(1, 0, 0, 8192, false, 0, 0);
    check(2, 1, 4096, 4096, true, -EINVAL, 0);
}
'''


def definition(source, start, end):
    first = source.index(start)
    return source[first:source.index(end, first) + len(end)]


class ImportedFramebufferTest(unittest.TestCase):
    def test_registration_and_plane_eligibility(self):
        source = DRIVER.read_text()
        callbacks = [definition(source, "struct nv_rs_drm_fb {", "\n};"),
                     definition(source, "static struct drm_framebuffer *nv_rs_fb_create(", "\n}"),
                     definition(source, "static int nv_rs_plane_atomic_check(", "\n}")]
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "probe"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input="\n".join([MOCK, *callbacks, CASES]), text=True, check=True)
            subprocess.run([probe], cwd=directory, check=True)

    def test_crtc_retains_scanout_fb_on_disable_failure(self):
        source = DRIVER.read_text()
        extracted = [
            definition(source, "struct nv_rs_drm_fb {", "\n};"),
            definition(source, "struct nv_rs_drm_retiring_fb {", "\n};"),
            definition(source, "struct nv_rs_drm_crtc {", "\n};"),
            definition(source, "static struct drm_framebuffer *nv_rs_plane_old_fb(", "\n}"),
            definition(source, "static void nv_rs_crtc_retain_quiesce_fbs(", "\n}"),
            definition(source, "static void nv_rs_crtc_release_quiesce_fbs(", "\n}"),
            definition(source, "static void nv_rs_crtc_enqueue_retiring_fb_locked(", "\n}"),
            definition(source, "static void nv_rs_crtc_schedule_retire_quiesce_fbs(", "\n}"),
            definition(source, "static void nv_rs_crtc_arm_retiring_vblanks(", "\n}"),
            definition(source, "static void nv_rs_crtc_disarm_retiring_vblanks(", "\n}"),
            definition(source, "static void nv_rs_crtc_retire_work_fn(", "\n}"),
            definition(source, "static void nv_rs_crtc_vblank_notify_retire(", "\n}"),
            definition(source, "static void nv_rs_crtc_atomic_enable(", "\n}"),
            definition(source, "static int nv_rs_drm_commit_head_retry(", "\n}"),
            definition(source, "static void nv_rs_drm_transfer_fb_backing_to_kms(", "\n}"),
            definition(source, "static void nv_rs_drm_drain_pending_quiesce_fbs(", "\n}"),
            definition(source, "static void nv_rs_crtc_atomic_disable(", "\n}"),
            definition(source, "static void nv_rs_crtc_atomic_flush(", "\n}"),
            definition(source, "static void nv_rs_crtc_destroy(", "\n}"),
        ]
        harness = r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t s32;
typedef int64_t s64;
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define NV_RS_KMS_MAX_HEADS 4U
#define NV_RS_KMS_MAX_CONNECTORS 4U
#define NV_RS_GEM_DMABUF 1
#define DRM_FORMAT_MOD_INVALID UINT64_MAX
#define GFP_KERNEL 0
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define pr_warn_ratelimited(...) ((void)0)
#define usleep_range(a, b) ((void)(a), (void)(b))

static inline void *kzalloc(size_t sz, int gfp) { (void)gfp; return calloc(1, sz); }
static inline void kfree(void *p) { free(p); }

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD_INIT(name) { &(name), &(name) }
#define LIST_HEAD(name) struct list_head name = LIST_HEAD_INIT(name)
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline bool list_empty(const struct list_head *l) { return l->next == l; }
static inline void list_add_tail(struct list_head *n, struct list_head *head) {
    struct list_head *prev = head->prev;
    prev->next = n; n->prev = prev; n->next = head; head->prev = n;
}
static inline void list_del(struct list_head *e) {
    e->prev->next = e->next; e->next->prev = e->prev;
}
static inline void list_move_tail(struct list_head *e, struct list_head *head) {
    list_del(e); list_add_tail(e, head);
}
static inline void list_splice_init(struct list_head *list, struct list_head *head) {
    if (!list_empty(list)) {
        struct list_head *first = list->next, *last = list->prev, *at = head->next;
        first->prev = head; head->next = first;
        last->next = at; at->prev = last;
        INIT_LIST_HEAD(list);
    }
}
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*n), member))

struct mutex { int locked; int destroyed; };
typedef int spinlock_t;
struct work_struct { void (*fn)(struct work_struct *); bool pending; };
static int mock_wq_obj;
static int *nv_rs_fence_wq = &mock_wq_obj;
static inline void mutex_lock(struct mutex *m) { assert(!m->destroyed && !m->locked); m->locked = 1; }
static inline void mutex_unlock(struct mutex *m) { assert(!m->destroyed && m->locked); m->locked = 0; }
static inline void mutex_destroy(struct mutex *m) { assert(!m->destroyed && !m->locked); m->destroyed = 1; }
static inline bool queue_work(int *wq, struct work_struct *w) {
    (void)wq;
    if (w->pending) return false;
    w->pending = true;
    return true;
}

struct drm_format_info { u32 format; };
struct drm_gem_object { int refs; };
struct drm_framebuffer {
    int refs;
    u32 width, height;
    u32 pitches[4], offsets[4];
    u64 modifier;
    const struct drm_format_info *format;
    struct drm_gem_object *obj[4];
};
struct scatterlist { u64 dma_addr; };
struct sg_table { unsigned int nents; struct scatterlist *sgl; };
struct nv_rs_kms_memory { u64 handle_id; };
struct nv_rs_kms_prime_pin { int dummy; };
struct nv_rs_gem_object {
    struct drm_gem_object base;
    int kind;
    struct nv_rs_kms_memory *kms_mem;
    struct sg_table *import_sgt;
    struct nv_rs_kms_prime_pin *prime_pin;
};
#define sg_dma_address(sg) ((sg)->dma_addr)

struct drm_display_mode {
    int clock;
    u32 hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal;
    u32 flags;
};
struct drm_pending_vblank_event { int dummy; };
struct drm_crtc_state {
    bool active;
    bool async_flip;
    struct drm_display_mode adjusted_mode;
    struct drm_pending_vblank_event *event;
};
struct drm_plane_state {
    struct drm_framebuffer *fb;
    bool visible;
    s32 crtc_x, crtc_y;
    u32 crtc_w, crtc_h;
};
struct drm_plane {
    struct drm_plane_state *state;
};
struct drm_device;
struct drm_crtc {
    struct drm_device *dev;
    struct drm_plane *primary;
    struct drm_plane *cursor;
};
struct drm_connector_state { struct drm_crtc *crtc; };
struct drm_connector { struct drm_connector_state *state; };
struct nv_rs_kms_connector_info { u32 dpy_id, type, sor_index; };
struct nv_rs_drm_connector {
    struct drm_connector base;
    struct nv_rs_kms_connector_info info;
};
struct nv_rs_kms_mode_timings {
    u32 pixel_clock_khz, hdisplay, hsync_start, hsync_end, htotal;
    u32 vdisplay, vsync_start, vsync_end, vtotal, flags;
};
struct nv_rs_kms_head_commit {
    u32 head, enable, dpy_id, connector_type, sor_index;
    u32 fb_width, fb_height, fb_pitch, fb_format, fb_offset;
    u64 fb_modifier, primary_dma_addr;
    u8 tearing;
    struct nv_rs_kms_mode_timings mode;
    struct nv_rs_kms_memory *primary_mem, *cursor_mem;
    s32 cursor_x, cursor_y;
    u32 cursor_w, cursor_h;
};
struct nv_rs_kms_device { int dummy; };
typedef struct {
    struct drm_crtc_state *old_crtc_state;
    struct drm_crtc_state *new_crtc_state;
    struct drm_plane *primary_plane;
    struct drm_plane_state *old_primary_state;
    struct drm_plane *cursor_plane;
    struct drm_plane_state *old_cursor_state;
} nv_rs_drm_atomic_state_t;

struct nv_rs_drm_device;
struct drm_device {
    struct nv_rs_drm_device *nv;
    int event_lock;
    int refs;
};

static int vblank_on_calls = 0;
static int vblank_off_calls = 0;
static int vblank_refs = 0;
static bool mock_vblank_enabled = false;
static u64 mock_vblank_seq = 10ULL;
static int crtc_cleanup_calls = 0;
static int commit_calls = 0;
static u32 last_commit_enable = 0xffffffffU;
static int mock_commit_rc = 0;
static int retain_backing_calls = 0;
static struct nv_rs_kms_memory *last_retained_mem = NULL;
static struct nv_rs_kms_prime_pin *last_retained_prime = NULL;

static void drm_dev_get(struct drm_device *d) { assert(d && d->refs > 0); d->refs++; }
static void drm_dev_put(struct drm_device *d) { assert(d && d->refs > 0); d->refs--; }
static void drm_framebuffer_get(struct drm_framebuffer *fb) {
    assert(fb && fb->refs > 0);
    fb->refs++;
}
static void drm_framebuffer_put(struct drm_framebuffer *fb) {
    assert(fb && fb->refs > 0);
    fb->refs--;
}
static void drm_crtc_vblank_on(struct drm_crtc *crtc) {
    (void)crtc; mock_vblank_enabled = true; vblank_on_calls++;
}
static void drm_crtc_vblank_off(struct drm_crtc *crtc) {
    (void)crtc; mock_vblank_enabled = false; vblank_off_calls++;
}
static void drm_crtc_cleanup(struct drm_crtc *crtc) { (void)crtc; crtc_cleanup_calls++; }
static int drm_crtc_vblank_get(struct drm_crtc *crtc) {
    (void)crtc;
    if (!mock_vblank_enabled) return -EINVAL;
    vblank_refs++;
    return 0;
}
static void drm_crtc_vblank_put(struct drm_crtc *crtc) {
    (void)crtc;
    assert(vblank_refs > 0);
    vblank_refs--;
}
static u64 drm_crtc_vblank_count(struct drm_crtc *crtc) {
    (void)crtc;
    return mock_vblank_seq;
}
static void drm_crtc_arm_vblank_event(struct drm_crtc *crtc, struct drm_pending_vblank_event *e) {
    (void)crtc; (void)e;
}
static void drm_crtc_send_vblank_event(struct drm_crtc *crtc, struct drm_pending_vblank_event *e) {
    (void)crtc; (void)e;
}
#define spin_lock_irqsave(l, f) ((void)(l), (f) = 0UL)
#define spin_unlock_irqrestore(l, f) ((void)(l), (void)(f))

static struct drm_crtc_state *drm_atomic_get_old_crtc_state(nv_rs_drm_atomic_state_t *s, struct drm_crtc *c) {
    (void)c; return s ? s->old_crtc_state : NULL;
}
static struct drm_crtc_state *drm_atomic_get_new_crtc_state(nv_rs_drm_atomic_state_t *s, struct drm_crtc *c) {
    (void)c; return s ? s->new_crtc_state : NULL;
}
static struct drm_plane_state *drm_atomic_get_old_plane_state(nv_rs_drm_atomic_state_t *s, struct drm_plane *p) {
    if (!s || !p) return NULL;
    if (p == s->primary_plane) return s->old_primary_state;
    if (p == s->cursor_plane) return s->old_cursor_state;
    return NULL;
}

static int mock_commit_head(struct nv_rs_kms_device *dev, const struct nv_rs_kms_head_commit *c) {
    (void)dev;
    commit_calls++;
    last_commit_enable = c->enable;
    return mock_commit_rc;
}
static void mock_retain_scanout_backing(struct nv_rs_kms_device *dev,
                                        struct nv_rs_kms_memory *mem,
                                        struct nv_rs_kms_prime_pin *prime) {
    (void)dev;
    retain_backing_calls++;
    if (mem) last_retained_mem = mem;
    if (prime) last_retained_prime = prime;
}
static struct {
    int (*commit_head)(struct nv_rs_kms_device *, const struct nv_rs_kms_head_commit *);
    void (*retain_scanout_backing)(struct nv_rs_kms_device *, struct nv_rs_kms_memory *,
                                   struct nv_rs_kms_prime_pin *);
} nv_kms = {
    .commit_head = mock_commit_head,
    .retain_scanout_backing = mock_retain_scanout_backing,
};

''' + extracted[0] + "\n" + extracted[1] + "\n" + extracted[2] + r'''

struct nv_rs_drm_device {
    struct nv_rs_kms_device *kms_dev;
    u32 num_heads;
    u32 num_connectors;
    bool mode_config_inited;
    struct nv_rs_drm_crtc crtcs[NV_RS_KMS_MAX_HEADS];
    struct nv_rs_drm_connector connectors[NV_RS_KMS_MAX_CONNECTORS];
};

static inline struct nv_rs_drm_device *to_nv_drm_dev(struct drm_device *dev) { return dev->nv; }
static inline struct nv_rs_drm_crtc *to_nv_crtc(struct drm_crtc *crtc) {
    return (struct nv_rs_drm_crtc *)crtc;
}
static inline struct nv_rs_drm_fb *to_nv_fb(struct drm_framebuffer *fb) {
    return (struct nv_rs_drm_fb *)fb;
}
static inline struct nv_rs_gem_object *to_nv_gem(struct drm_gem_object *obj) {
    return container_of(obj, struct nv_rs_gem_object, base);
}

''' + "\n".join(extracted[3:]) + r'''

int main(void) {
    struct nv_rs_kms_device kms_dev = {0};
    struct nv_rs_drm_device nv_dev;
    struct drm_device dev = { .nv = &nv_dev, .refs = 1 };
    struct drm_format_info fmt = { .format = 0x34325258U };
    struct nv_rs_kms_memory mem1 = { .handle_id = 1ULL }, mem2 = { .handle_id = 2ULL };
    struct nv_rs_kms_prime_pin prime1 = { .dummy = 1 };
    struct nv_rs_gem_object gem1 = { .kms_mem = &mem1 }, gem2 = { .kms_mem = &mem2 };
    struct nv_rs_gem_object gem_prime = { .kind = NV_RS_GEM_DMABUF, .prime_pin = &prime1 };
    struct nv_rs_drm_fb fb1, fb2, fb_prime, cur_fb;
    struct drm_plane_state old_ps, new_ps, old_cs, new_cs;
    struct drm_plane primary = { .state = &new_ps }, cursor = { .state = &new_cs };
    struct drm_crtc_state old_crtc_st, new_crtc_st;
    nv_rs_drm_atomic_state_t st;

    memset(&nv_dev, 0, sizeof(nv_dev));
    nv_dev.kms_dev = &kms_dev;
    nv_dev.num_heads = 1U;
    nv_dev.mode_config_inited = true;
    nv_dev.crtcs[0].base.dev = &dev;
    nv_dev.crtcs[0].base.primary = &primary;
    nv_dev.crtcs[0].base.cursor = &cursor;
    nv_dev.crtcs[0].head = 0U;
    INIT_LIST_HEAD(&nv_dev.crtcs[0].retiring_fbs);
    nv_dev.crtcs[0].retire_work.fn = nv_rs_crtc_retire_work_fn;
    nv_dev.crtcs[0].pending_quiesce_lock_init = true;

    memset(&fb1, 0, sizeof(fb1));
    fb1.base.refs = 1; fb1.base.width = 1920; fb1.base.height = 1080; fb1.base.pitches[0] = 7680;
    fb1.base.format = &fmt; fb1.nv_gem = &gem1; fb1.base.obj[0] = &gem1.base;
    memset(&fb2, 0, sizeof(fb2));
    fb2.base.refs = 1; fb2.base.width = 1920; fb2.base.height = 1080; fb2.base.pitches[0] = 7680;
    fb2.base.format = &fmt; fb2.nv_gem = &gem2; fb2.base.obj[0] = &gem2.base;
    memset(&fb_prime, 0, sizeof(fb_prime));
    fb_prime.base.refs = 1; fb_prime.base.width = 1920; fb_prime.base.height = 1080; fb_prime.base.pitches[0] = 7680;
    fb_prime.base.format = &fmt; fb_prime.nv_gem = &gem_prime; fb_prime.base.obj[0] = &gem_prime.base;
    memset(&cur_fb, 0, sizeof(cur_fb));
    cur_fb.base.refs = 1; cur_fb.base.width = 64; cur_fb.base.height = 64; cur_fb.base.format = &fmt;

    /* 1. Disable fails with -EBUSY (3 retries): old primary & cursor FBs stay pinned! */
    memset(&old_ps, 0, sizeof(old_ps));
    memset(&new_ps, 0, sizeof(new_ps));
    memset(&old_cs, 0, sizeof(old_cs));
    memset(&new_cs, 0, sizeof(new_cs));
    old_ps.fb = &fb1.base;
    old_cs.fb = &cur_fb.base;
    memset(&st, 0, sizeof(st));
    st.primary_plane = &primary; st.old_primary_state = &old_ps;
    st.cursor_plane = &cursor;   st.old_cursor_state = &old_cs;
    mock_commit_rc = -EBUSY;
    commit_calls = 0;
    nv_rs_crtc_atomic_disable(&nv_dev.crtcs[0].base, &st);
    assert(commit_calls == 3 && last_commit_enable == 0U);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == &fb1.base);
    assert(nv_dev.crtcs[0].pending_quiesce_cursor_fb == &cur_fb.base);
    assert(fb1.base.refs == 2 && cur_fb.base.refs == 2);
    drm_framebuffer_put(&fb1.base);
    drm_framebuffer_put(&cur_fb.base);
    assert(fb1.base.refs == 1 && cur_fb.base.refs == 1);

    /* 2. Active flush with NO primary surface (!new_ps.fb) MUST NOT release retained fb1 (Finding 2)! */
    memset(&old_crtc_st, 0, sizeof(old_crtc_st));
    memset(&new_crtc_st, 0, sizeof(new_crtc_st));
    new_crtc_st.active = true;
    new_ps.fb = NULL;
    st.old_crtc_state = &old_crtc_st; st.new_crtc_state = &new_crtc_st;
    mock_commit_rc = 0;
    nv_rs_crtc_atomic_flush(&nv_dev.crtcs[0].base, &st);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == &fb1.base && fb1.base.refs == 1);

    /* 3. Subsequent failed enable/flush (-EIO) MUST NOT drop or overwrite fb1! */
    new_ps.fb = &fb2.base;
    mock_commit_rc = -EIO;
    nv_rs_crtc_atomic_flush(&nv_dev.crtcs[0].base, &st);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == &fb1.base);
    assert(fb1.base.refs == 1 && fb2.base.refs == 1);

    /* 4. Off->on recovery commit (rc == 0) defers releasing fb1 until vblank retirement (Finding 3)! */
    mock_commit_rc = 0;
    mock_vblank_enabled = false;
    nv_rs_crtc_atomic_flush(&nv_dev.crtcs[0].base, &st);
    /* Still pinned immediately after submission! */
    assert(nv_dev.crtcs[0].pending_quiesce_fb == NULL);
    assert(!list_empty(&nv_dev.crtcs[0].retiring_fbs));
    assert(fb1.base.refs == 1 && fb2.base.refs == 1);
    /* atomic_enable turns vblank on and arms retirement for mock_vblank_seq + 1. */
    nv_rs_crtc_atomic_enable(&nv_dev.crtcs[0].base, &st);
    assert(vblank_refs == 2); /* fb1 + cur_fb */
    /* Same vblank count does not retire yet. */
    nv_rs_crtc_vblank_notify_retire(&nv_dev.crtcs[0]);
    assert(!nv_dev.crtcs[0].retire_work.pending && fb1.base.refs == 1 && cur_fb.base.refs == 1);
    /* Next vblank retires fb1 & cur_fb cleanly via retire_work! */
    mock_vblank_seq++;
    nv_rs_crtc_vblank_notify_retire(&nv_dev.crtcs[0]);
    assert(nv_dev.crtcs[0].retire_work.pending);
    nv_dev.crtcs[0].retire_work.pending = false;
    nv_rs_crtc_retire_work_fn(&nv_dev.crtcs[0].retire_work);
    assert(list_empty(&nv_dev.crtcs[0].retiring_fbs));
    assert(fb1.base.refs == 0 && cur_fb.base.refs == 0 && vblank_refs == 0 && dev.refs == 1);

    /* 5. Same-mode active recovery flip (A->B failed, then B->C succeeds):
     * A remains pinned across flush submission and drops only after next vblank (Finding 3)! */
    fb1.base.refs = 1;
    old_crtc_st.active = true;
    old_ps.fb = &fb2.base;
    new_ps.fb = &fb1.base;
    old_cs.fb = NULL;
    new_cs.fb = NULL;
    mock_commit_rc = -EBUSY;
    nv_rs_crtc_atomic_flush(&nv_dev.crtcs[0].base, &st);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == &fb2.base && fb2.base.refs == 2);
    drm_framebuffer_put(&fb2.base);
    assert(fb2.base.refs == 1);
    /* Recovery flip to fb1 succeeds while vblank is active: fb2 stays pinned until vblank! */
    mock_commit_rc = 0;
    nv_rs_crtc_atomic_flush(&nv_dev.crtcs[0].base, &st);
    assert(fb2.base.refs == 1 && vblank_refs == 1 && !list_empty(&nv_dev.crtcs[0].retiring_fbs));
    /* Synchronous confirmed disable (rc == 0) releases retiring fb2 immediately! */
    nv_rs_crtc_atomic_disable(&nv_dev.crtcs[0].base, &st);
    assert(list_empty(&nv_dev.crtcs[0].retiring_fbs) && fb2.base.refs == 0 && vblank_refs == 0);

    /* 6. Device teardown drain:
     * (a) When disable retry succeeds (rc == 0), drops retained FB without transferring backing.
     * (b) When disable retry FAILS (rc == -EBUSY), transfers KMS & PRIME backing refs to KMS
     *     BEFORE releasing DRM FB wrappers (Finding 1)! */
    fb1.base.refs = 1;
    old_ps.fb = &fb1.base;
    new_ps.fb = NULL;
    mock_commit_rc = -EBUSY;
    nv_rs_crtc_atomic_disable(&nv_dev.crtcs[0].base, &st);
    drm_framebuffer_put(&fb1.base);
    assert(fb1.base.refs == 1 && nv_dev.crtcs[0].pending_quiesce_fb == &fb1.base);
    commit_calls = 0;
    retain_backing_calls = 0;
    mock_commit_rc = 0;
    nv_rs_drm_drain_pending_quiesce_fbs(&nv_dev);
    assert(commit_calls == 1 && last_commit_enable == 0U && retain_backing_calls == 0);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == NULL && fb1.base.refs == 0);

    /* (b) Unquiesced teardown with PRIME FB transfers prime_pin to KMS before FB put! */
    fb_prime.base.refs = 1;
    old_ps.fb = &fb_prime.base;
    mock_commit_rc = -EBUSY;
    nv_rs_crtc_atomic_disable(&nv_dev.crtcs[0].base, &st);
    drm_framebuffer_put(&fb_prime.base);
    assert(fb_prime.base.refs == 1 && nv_dev.crtcs[0].pending_quiesce_fb == &fb_prime.base);
    commit_calls = 0;
    retain_backing_calls = 0;
    last_retained_prime = NULL;
    nv_rs_drm_drain_pending_quiesce_fbs(&nv_dev);
    assert(commit_calls == 3 && retain_backing_calls == 1 && last_retained_prime == &prime1);
    assert(nv_dev.crtcs[0].pending_quiesce_fb == NULL && fb_prime.base.refs == 0);

    /* 7. Partially initialized CRTC (pending_quiesce_lock_init == false) skips private mutex
     * lock/destroy in nv_rs_crtc_destroy while still calling drm_crtc_cleanup (Finding 4)! */
    struct nv_rs_drm_crtc partial_crtc;
    memset(&partial_crtc, 0, sizeof(partial_crtc));
    partial_crtc.pending_quiesce_lock.destroyed = 1; /* Would assert if touched! */
    partial_crtc.pending_quiesce_lock_init = false;
    crtc_cleanup_calls = 0;
    nv_rs_crtc_destroy(&partial_crtc.base);
    assert(crtc_cleanup_calls == 1);

    /* Fully initialized CRTC destroy cleans up mutex and calls drm_crtc_cleanup cleanly. */
    nv_rs_crtc_destroy(&nv_dev.crtcs[0].base);
    assert(crtc_cleanup_calls == 2 && nv_dev.crtcs[0].pending_quiesce_lock.destroyed == 1 &&
           !nv_dev.crtcs[0].pending_quiesce_lock_init);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "crtc_fb_retain_probe"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Werror", "-x", "c", "-", "-o", probe],
                           input=harness, text=True, check=True)
            subprocess.run([probe], cwd=directory, check=True)
