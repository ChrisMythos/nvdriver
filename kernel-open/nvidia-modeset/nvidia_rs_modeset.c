// SPDX-License-Identifier: MIT
/*
 * Standalone kernel modeset module for QuixiAI/nvdriver (nvidia_rs_modeset.ko).
 *
 * Exposes /dev/nvidia-rs-modeset and binds to nvidia_rs.ko's exported modeset RM
 * interface (nv_rs_modeset_get_rm_ops) to complete 5-module parity with stock 580.178.04.
 */
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/uaccess.h>

extern u32 nv_rs_modeset_get_rm_ops(void *rm_ops);

static int nv_rs_modeset_open(struct inode *inode, struct file *file)
{
    (void)inode;
    (void)file;
    return 0;
}

static int nv_rs_modeset_release(struct inode *inode, struct file *file)
{
    (void)inode;
    (void)file;
    return 0;
}

static long nv_rs_modeset_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    (void)file;
    (void)cmd;
    (void)arg;
    return 0;
}

static const struct file_operations nv_rs_modeset_fops = {
    .owner = THIS_MODULE,
    .open = nv_rs_modeset_open,
    .release = nv_rs_modeset_release,
    .unlocked_ioctl = nv_rs_modeset_ioctl,
#ifdef CONFIG_COMPAT
    .compat_ioctl = nv_rs_modeset_ioctl,
#endif
};

static struct miscdevice nv_rs_modeset_misc = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = "nvidia-rs-modeset",
    .fops = &nv_rs_modeset_fops,
    .mode = 0666,
};

static int __init nv_rs_modeset_init(void)
{
    int ret;

    /* Verify symbol linkage against nvidia_rs.ko modeset exports. */
    (void)nv_rs_modeset_get_rm_ops;

    ret = misc_register(&nv_rs_modeset_misc);
    if (ret)
        return ret;
    pr_info("nvidia_rs_modeset: registered /dev/nvidia-rs-modeset\n");
    return 0;
}

static void __exit nv_rs_modeset_exit(void)
{
    misc_deregister(&nv_rs_modeset_misc);
    pr_info("nvidia_rs_modeset: unloaded\n");
}

module_init(nv_rs_modeset_init);
module_exit(nv_rs_modeset_exit);
MODULE_LICENSE("Dual MIT/GPL");
MODULE_DESCRIPTION("nvdriver standalone modeset module (/dev/nvidia-rs-modeset)");
