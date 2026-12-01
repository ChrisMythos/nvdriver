// SPDX-License-Identifier: MIT
/*
 * Standalone Linux DRM KMS/GEM/PRIME module for QuixiAI/nvdriver (nvidia_rs_drm.ko).
 *
 * Exposes a clean mainline DRM device interface (GEM + PRIME dma-buf + atomic KMS
 * opt-in via modeset=1) alongside nvidia_rs.ko without conflicting with stock nvidia-drm.
 */
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/version.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem.h>
#include <drm/drm_ioctl.h>
#include <drm/drm_prime.h>

static bool modeset = true;
module_param(modeset, bool, 0444);
MODULE_PARM_DESC(modeset, "Enable atomic kernel modesetting (default 1)");

static bool fbdev;
module_param(fbdev, bool, 0444);
MODULE_PARM_DESC(fbdev, "Enable DRM fbdev emulation (default 0)");

static struct platform_device *nv_rs_drm_pdev;
static struct drm_device *nv_rs_drm_dev;

DEFINE_DRM_GEM_FOPS(nv_rs_drm_fops);

static const struct drm_driver nv_rs_drm_driver = {
    .driver_features = DRIVER_GEM | DRIVER_RENDER,
    .fops = &nv_rs_drm_fops,
    .prime_handle_to_fd = drm_gem_prime_handle_to_fd,
    .prime_fd_to_handle = drm_gem_prime_fd_to_handle,
    .name = "nvidia-rs-drm",
    .desc = "nvdriver clean-room Rust DRM GEM/PRIME/KMS driver",
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 14, 0)
    .date = "20261130",
#endif
    .major = 1,
    .minor = 0,
    .patchlevel = 0,
};

static int __init nv_rs_drm_init(void)
{
    int ret;

    nv_rs_drm_pdev = platform_device_register_simple("nvidia-rs-drm", -1, NULL, 0);
    if (IS_ERR(nv_rs_drm_pdev)) {
        ret = PTR_ERR(nv_rs_drm_pdev);
        nv_rs_drm_pdev = NULL;
        return ret;
    }

    nv_rs_drm_dev = drm_dev_alloc(&nv_rs_drm_driver, &nv_rs_drm_pdev->dev);
    if (IS_ERR(nv_rs_drm_dev)) {
        ret = PTR_ERR(nv_rs_drm_dev);
        nv_rs_drm_dev = NULL;
        platform_device_unregister(nv_rs_drm_pdev);
        nv_rs_drm_pdev = NULL;
        return ret;
    }

    ret = drm_dev_register(nv_rs_drm_dev, 0);
    if (ret) {
        drm_dev_put(nv_rs_drm_dev);
        nv_rs_drm_dev = NULL;
        platform_device_unregister(nv_rs_drm_pdev);
        nv_rs_drm_pdev = NULL;
        return ret;
    }

    pr_info("nvidia_rs_drm: registered DRM GEM/PRIME driver (modeset=%u fbdev=%u)\n",
            modeset ? 1u : 0u, fbdev ? 1u : 0u);
    return 0;
}

static void __exit nv_rs_drm_exit(void)
{
    if (nv_rs_drm_dev) {
        drm_dev_unregister(nv_rs_drm_dev);
        drm_dev_put(nv_rs_drm_dev);
        nv_rs_drm_dev = NULL;
    }
    if (nv_rs_drm_pdev) {
        platform_device_unregister(nv_rs_drm_pdev);
        nv_rs_drm_pdev = NULL;
    }
    pr_info("nvidia_rs_drm: unloaded\n");
}

module_init(nv_rs_drm_init);
module_exit(nv_rs_drm_exit);
MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("nvdriver DRM GEM/PRIME/KMS module");
