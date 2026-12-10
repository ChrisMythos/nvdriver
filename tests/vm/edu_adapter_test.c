// SPDX-License-Identifier: MIT
/* Guest-only exercise of production Linux adapters, not an NVIDIA HAL. */
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/iommu.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/kthread.h>
#include <linux/fs.h>
#include <linux/interrupt.h>
#include "rmapi_node.h"
#include "pci_adapter.h"
#include "dma_adapter.h"
#include "irq_adapter.h"
#include "thread_adapter.h"
#include "gpu_owner.h"
#include "event_work_adapter.h"
#include "system_memory_bridge.h"
#include "rom_fw_test.h"
#include "fault_word_test.h"
#if __has_include(<linux/unaligned.h>)
#include <linux/unaligned.h>
#else
#include <asm/unaligned.h>
#endif
#include "uvm_node.h"
#ifndef NV_RS_GUEST_UVM_NODE
void *nv_rs_uvm_kvzalloc(size_t size) { return kvzalloc(size, GFP_KERNEL); }
void nv_rs_uvm_kvfree(void *ptr) { kvfree(ptr); }
#endif
extern size_t vm_rust_backing_size(void);
extern size_t vm_rust_backing_align(void);
extern int vm_r620_queue_dma(void *lease);
extern int vm_r620_publish_identity(struct nv_rs_pci *pci);
extern int vm_rust_backing(struct nv_rs_pci *, void *, size_t);
extern size_t vm_gpu_lease_size(void);
extern int vm_gpu_lease_acquire(void *, void *);
extern bool vm_gpu_lease_ready(void *);
extern void vm_gpu_lease_drop(void *);
extern size_t vm_gpu_registers_size(void);
extern int vm_gpu_registers_acquire(void *,void *);
extern int vm_gpu_registers_read(void *,u32,u32 *);
extern int vm_gpu_registers_write(void *,u32,u32);
extern void vm_gpu_registers_drop(void *);
extern size_t vm_gpu_locked_size(void);
extern int vm_gpu_locked_acquire(void *,void *);
extern int vm_cold_msi_config(void *,u32);
extern int vm_gpu_locked_read(void *,u32,u32 *);
extern int vm_gpu_locked_write(void *,u32,u32);
extern void vm_gpu_locked_drop(void *);
extern int vm_gpu_waited_acquire(void *);
extern int vm_host_services(void);
extern int vm_thread_state(void);
extern int vm_rom_cpu_test(void);
extern int vm_nano_timer(void *);
extern int vm_os_event(void *);
extern int vm_device_software(void *, struct nv_rs_pci *);
extern int vm_first_open_cpu_state(void *);
#ifndef NV_RS_GUEST_UVM_NODE
/* Without uvm_node.c the EDU function has no UVM mappings to drop. */
void nv_rs_uvm_unmap_gpu_dev(struct device *dev)
{
    (void)dev;
}
#endif
int vm_pci_power_usage(struct nv_rs_pci *pci)
{
#ifdef CONFIG_PM
    return atomic_read(&nv_rs_pci_device(pci)->power.usage_count);
#else
    return 0;
#endif
}
extern int vm_software_manager_init(void);
extern int vm_software_manager_shutdown(void);
extern size_t vm_nano_size(void);
extern int vm_nano_hold(void *,void *);
extern int vm_nano_removed(void *);
extern int vm_gpu_registry_probe(void *,struct nv_rs_gpu_key *,u32,u32,u32,u32,u64,u64);
extern int vm_gpu_registry_removed(const struct nv_rs_gpu_key *);
int vm_nano_call_irqoff(void *timer,int (*call)(void *))
{
 unsigned long flags;int result;
 local_irq_save(flags);result=call(timer);local_irq_restore(flags);
 return result;
}
extern int vm_host_irq_services(void);
extern void vm_gpu_fail_closes(unsigned int);
struct test_device {struct nv_rs_pci *pci;struct completion interrupt;bool producer_enabled;bool irq_thread_context_valid;};
extern int vm_native_memory(void *,struct nv_rs_pci *);
static unsigned int native_memory_checks,os_event_checks,device_software_checks;
static unsigned int checks;
static unsigned int gpu_cleanup_retries;
static unsigned int gpu_register_checks;
static unsigned int gpu_operation_checks;
static unsigned int dma_poll_reads;
static unsigned int host_os_checks,host_irq_checks,thread_state_checks,nano_timer_checks,rom_cpu_checks,gpu_registry_checks,gpu_registry_cleanup_retries;
static bool passed;
static unsigned int irq_allowed = NV_RS_IRQ_MSI;
module_param(irq_allowed, uint, 0400);
#define CHECK(x) do { if (!(x)) panic("NV_RS_VM_FAIL line %d",__LINE__); checks++; } while(0)
#define REGISTER_CHECK(x) do { CHECK(x); gpu_register_checks++; } while(0)
#define OPERATION_CHECK(x) do { CHECK(x); gpu_operation_checks++; } while(0)
struct removal_work {struct nv_rs_gpu_owner *owner;struct completion done;};
struct acquisition_work {void *state;struct completion done;int result;};
static int acquire_owner_thread(void *opaque)
{
 struct acquisition_work *work=opaque;
 work->result=vm_gpu_waited_acquire(work->state);
 complete(&work->done);
 return 0;
}
static int remove_owner_thread(void *opaque)
{
 struct removal_work *work=opaque;
 nv_rs_gpu_owner_remove(work->owner);
 complete(&work->done);
 return 0;
}
static int open_fixture_node(const char *name)
{
 struct file *file=filp_open(name,O_RDONLY,0);
 if (IS_ERR(file)) return PTR_ERR(file);
 filp_close(file,NULL);
 return 0;
}
int vm_verify_open_irq(struct nv_rs_pci *pci, u32 mode)
{
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 if (mode!=irq_allowed || !irq_has_action(pdev->irq)) return -EIO;
 if (pdev->msi_enabled!=(mode==NV_RS_IRQ_MSI)) return -EIO;
 return 0;
}
static void gpu_lifetime(struct nv_rs_pci *pci)
{
 struct nv_rs_gpu_owner *owner;void *state,*lease,*sysmem,*registers,*locked,*rejected,*nano;unsigned int retry_before;u32 value;int nano_result;
 struct removal_work removal;struct task_struct *remover;unsigned long deadline,flags;int error;
 struct acquisition_work acquisition;struct task_struct *acquirer;
 struct nv_rs_gpu_owner *duplicate=NULL;struct nv_rs_gpu_key registry_key;int registry_result;unsigned int probe_retry_before;
 u32 initialized=0,request[12]={1,2,3,0x3e};u8 params[128]={0};
 char node[64];
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 bool line_action;
 unsigned int irq_before;
 struct nv_rs_sysmem_config config={1,2,3,32,4096,U64_MAX,4096,4096,0,0,0,0};
 /* Synthetic identity tests Rust lifetime policy on EDU, not NVIDIA support.
  * This preparation does not issue GPU register writes or publish readiness. */
 struct nv_rs_probe_info info={0x10de,0x1db5,0x10de,0,0x140000a1,0,0x14000000};
 CHECK(!nv_rs_gpu_owner_queue_init());
 CHECK(nv_rs_pci_get(pci));
 CHECK(!nv_rs_gpu_owner_create(pci,&info,&owner));
 CHECK(nv_rs_gpu_owner_pending()==1);
 state=nv_rs_gpu_owner_state(owner);
 CHECK(vm_gpu_lease_size()>0&&vm_gpu_lease_size()<1024);
 lease=kzalloc(vm_gpu_lease_size(),GFP_KERNEL);CHECK(lease!=NULL);
 CHECK(!vm_gpu_lease_acquire(state,lease));
 CHECK(!vm_gpu_lease_ready(lease) && !vm_r620_queue_dma(lease));
 {
 struct pci_dev *pdev=to_pci_dev(nv_rs_pci_device(pci));
 registry_result=vm_gpu_registry_probe(lease,&registry_key,(u32)pci_domain_nr(pdev->bus),pdev->bus->number,PCI_SLOT(pdev->devfn),PCI_FUNC(pdev->devfn),pci_resource_start(pdev,0),pci_resource_len(pdev,0));CHECK(registry_result==14);gpu_registry_checks=registry_result;
 }
 native_memory_checks=vm_native_memory(lease,pci);CHECK(native_memory_checks==24);
 /* A failed duplicate probe must not consume the caller's existing PCI lease. */
 CHECK(nv_rs_pci_get(pci));
 probe_retry_before=nv_rs_gpu_owner_retries();vm_gpu_fail_closes(1);
 CHECK(nv_rs_gpu_owner_create(pci,&info,&duplicate)==-EEXIST);
 CHECK(duplicate==NULL);CHECK(nv_rs_gpu_owner_pending()==2);
 nv_rs_pci_put(pci); /* Failure returned our newly acquired caller reference. */
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_pending()!=1 && time_before(jiffies,deadline))msleep(1);
 CHECK(nv_rs_gpu_owner_pending()==1);
 gpu_registry_cleanup_retries=nv_rs_gpu_owner_retries()-probe_retry_before;
 nano_result=vm_nano_timer(lease);CHECK(nano_result==23);nano_timer_checks=nano_result;
 os_event_checks=vm_os_event(lease);CHECK(os_event_checks==32);
 CHECK(vm_first_open_cpu_state(lease)==0);
 CHECK(!nv_rs_gpu_owner_register_open(owner));
 snprintf(node,sizeof(node),"/dev/nvidia-rs-%s",dev_name(nv_rs_pci_device(pci)));
 error=vm_pci_power_usage(pci);
 irq_before=pdev->irq;
 line_action=irq_has_action(irq_before);
 CHECK(open_fixture_node(node)==-EOPNOTSUPP);
 CHECK(!pdev->msi_enabled && !pdev->msix_enabled && pdev->irq==irq_before &&
       irq_has_action(irq_before)==line_action);
 CHECK(vm_pci_power_usage(pci)==error);
 CHECK(vm_first_open_cpu_state(lease)==1);
 CHECK(open_fixture_node(node)==-EOPNOTSUPP);
 CHECK(!pdev->msi_enabled && !pdev->msix_enabled && pdev->irq==irq_before &&
       irq_has_action(irq_before)==line_action);
 CHECK(vm_pci_power_usage(pci)==error);
 device_software_checks=vm_device_software(lease,pci);CHECK(device_software_checks==16);
 CHECK(vm_nano_size()>0 && vm_nano_size()<1024);
 nano=kzalloc(vm_nano_size(),GFP_KERNEL);CHECK(nano!=NULL);
 CHECK(!vm_nano_hold(lease,nano));
 REGISTER_CHECK(vm_gpu_registers_size()>0&&vm_gpu_registers_size()<1024);
 registers=kzalloc(vm_gpu_registers_size(),GFP_KERNEL);REGISTER_CHECK(registers!=NULL);
 REGISTER_CHECK(!vm_gpu_registers_acquire(lease,registers));
 /* Only EDU's documented value-inversion test register, never NVIDIA MMIO. */
 REGISTER_CHECK(!vm_gpu_registers_write(registers,4,0x01020304));
 REGISTER_CHECK(!vm_gpu_registers_read(registers,4,&value));REGISTER_CHECK(value==~0x01020304U);
 OPERATION_CHECK(vm_gpu_locked_size()>0&&vm_gpu_locked_size()<1024);
 locked=kzalloc(vm_gpu_locked_size(),GFP_KERNEL);OPERATION_CHECK(locked!=NULL);
 rejected=kzalloc(vm_gpu_locked_size(),GFP_KERNEL);OPERATION_CHECK(rejected!=NULL);
 OPERATION_CHECK(!vm_gpu_locked_acquire(lease,locked));
 CHECK(!vm_cold_msi_config(locked,irq_allowed==NV_RS_IRQ_MSI));
 OPERATION_CHECK(!vm_gpu_locked_write(locked,4,0x11223344));
 OPERATION_CHECK(!vm_gpu_locked_read(locked,4,&value));OPERATION_CHECK(value==~0x11223344U);
 local_irq_save(flags);error=vm_gpu_locked_acquire(lease,rejected);local_irq_restore(flags);
 OPERATION_CHECK(error==-EWOULDBLOCK);
 CHECK(nv_rs_gpu_close(state)==-EBUSY);
 CHECK(nv_rs_sysmem_state_size()>0&&nv_rs_sysmem_state_size()<65536);
 sysmem=kzalloc(nv_rs_sysmem_state_size(),GFP_KERNEL);CHECK(sysmem!=NULL);
 CHECK(IS_ALIGNED((unsigned long)sysmem,nv_rs_sysmem_state_align()));
 CHECK(!nv_rs_sysmem_prepare(pci,state,&config,sysmem,&initialized));CHECK(initialized==1);
 /* NVOS64: params pointer16, rights pointer24, paramsSize32, status40. */
 put_unaligned_le64((u64)params,&request[4]);request[8]=128;
 CHECK(nv_rs_sysmem_allocate(sysmem,request,48,params,128)==0x40);CHECK(request[10]==0x40);
 acquisition.state=state;acquisition.result=999;init_completion(&acquisition.done);
 acquirer=kthread_create(acquire_owner_thread,&acquisition,"nv_rs_acquire_test");OPERATION_CHECK(!IS_ERR(acquirer));
 get_task_struct(acquirer);wake_up_process(acquirer);
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_waiters(owner)!=1&&time_before(jiffies,deadline))msleep(1);
 OPERATION_CHECK(nv_rs_gpu_owner_waiters(owner)==1);
 OPERATION_CHECK(!completion_done(&acquisition.done));
 removal.owner=owner;init_completion(&removal.done);
 remover=kthread_create(remove_owner_thread,&removal,"nv_rs_remove_test");OPERATION_CHECK(!IS_ERR(remover));
 get_task_struct(remover);wake_up_process(remover);
 deadline=jiffies+HZ;
 while(nv_rs_gpu_owner_waiters(owner)!=2&&time_before(jiffies,deadline))msleep(1);
 OPERATION_CHECK(nv_rs_gpu_owner_waiters(owner)==2);
 OPERATION_CHECK(!completion_done(&removal.done));
 OPERATION_CHECK(vm_gpu_locked_acquire(lease,rejected)==-ENODEV);
 OPERATION_CHECK(vm_gpu_locked_read(locked,4,&value)==-ENODEV);
 REGISTER_CHECK(vm_gpu_registers_read(registers,4,&value)==-ENODEV);
 REGISTER_CHECK(vm_gpu_registers_write(registers,4,0)==-ENODEV);
 /* Prove the Rust removed gate, before C PCI removal has blocked access. */
 REGISTER_CHECK(!nv_rs_pci_read32(pci,0,&value));
 vm_gpu_locked_drop(locked);kfree(locked);kfree(rejected);
 OPERATION_CHECK(wait_for_completion_timeout(&removal.done,HZ)!=0);
 OPERATION_CHECK(!kthread_stop(remover));put_task_struct(remover);
 OPERATION_CHECK(wait_for_completion_timeout(&acquisition.done,HZ)!=0);
 OPERATION_CHECK(acquisition.result==-ENODEV);
 OPERATION_CHECK(!kthread_stop(acquirer));put_task_struct(acquirer);
 OPERATION_CHECK(nv_rs_pci_read32(pci,0,&value)==-ENODEV);
 registry_result=vm_gpu_registry_removed(&registry_key);CHECK(registry_result==2);gpu_registry_checks+=registry_result;
 CHECK(open_fixture_node(node)==-ENOENT);
 CHECK(nv_rs_gpu_owner_pending()==1);CHECK(!vm_gpu_lease_ready(lease));
 CHECK(nv_rs_gpu_close(state)==-EBUSY);
 CHECK(nv_rs_sysmem_allocate(sysmem,request,48,params,128)==0x40);
 CHECK(!nv_rs_sysmem_close(sysmem));kfree(sysmem);
 retry_before=nv_rs_gpu_owner_retries();vm_gpu_fail_closes(1);
 vm_gpu_lease_drop(lease);kfree(lease); /* Register owner still retains state. */
 REGISTER_CHECK(nv_rs_gpu_owner_pending()==1);
 REGISTER_CHECK(nv_rs_gpu_owner_retries()==retry_before);
 vm_gpu_registers_drop(registers);kfree(registers); /* Nano owner still pins GPU storage. */
 CHECK(nv_rs_gpu_owner_pending()==1);
 CHECK(nv_rs_gpu_owner_retries()==retry_before);
 nano_result=vm_nano_removed(nano);CHECK(nano_result==6);nano_timer_checks+=nano_result;kfree(nano);
 CHECK(nv_rs_gpu_owner_retries()>retry_before);
 /* Deliberately destroy without polling the pending retry first. Shutdown
  * must wait for delayed-timer owners and then join their finishing worker. */
 nv_rs_gpu_owner_queue_destroy();
 CHECK(nv_rs_gpu_owner_pending()==0);
 gpu_cleanup_retries=nv_rs_gpu_owner_retries()-retry_before;
}
static int mask(void *opaque)
{
 struct test_device *t=opaque;u32 busy,pending;int e;
 e=nv_rs_pci_read32(t->pci,0x98,&busy);if(e)return e;
 if(busy&1)return -EBUSY; /* All EDU producers belong to this test thread. */
 WRITE_ONCE(t->producer_enabled,false);
 e=nv_rs_pci_read32(t->pci,0x24,&pending);if(e)return e;
 return nv_rs_pci_write32(t->pci,0x64,pending);
}
static int unmask(void *opaque){struct test_device *t=opaque;WRITE_ONCE(t->producer_enabled,true);return 0;}
static unsigned int top(void *opaque,unsigned int vector)
{
 struct test_device*t=opaque;u32 pending;struct nv_rs_thread_context context;
 if(vector||nv_rs_pci_read32_irq(t->pci,0x24,&pending)||!pending)return NV_RS_IRQ_NONE;
 if(nv_rs_pci_write32_irq(t->pci,0x64,pending))return NV_RS_IRQ_NONE;
 WRITE_ONCE(t->irq_thread_context_valid,
     !nv_rs_thread_current(&context) && context.thread_id==0 && context.in_interrupt==1);
 if(vm_host_irq_services()!=4)panic("NV_RS_VM_FAIL host OS IRQ services");
 host_irq_checks+=4;
 complete(&t->interrupt);return NV_RS_IRQ_HANDLED;
}
static void thread(void *opaque,unsigned int vector){(void)opaque;(void)vector;}
static void transfer(struct test_device*t,u64 source,u64 destination,u32 bytes,u32 command)
{
 unsigned long deadline=jiffies+3*HZ;u32 busy;int error;
 CHECK(READ_ONCE(t->producer_enabled));reinit_completion(&t->interrupt);
 CHECK(!nv_rs_pci_write32(t->pci,0x80,(u32)source));CHECK(!nv_rs_pci_write32(t->pci,0x84,(u32)(source>>32)));
 CHECK(!nv_rs_pci_write32(t->pci,0x88,(u32)destination));CHECK(!nv_rs_pci_write32(t->pci,0x8c,(u32)(destination>>32)));
 CHECK(!nv_rs_pci_write32(t->pci,0x90,bytes));CHECK(!nv_rs_pci_write32(t->pci,0x94,0));
 CHECK(!nv_rs_pci_write32(t->pci,0x98,command|4));
 /* Check every read, count the assertion once per transfer. Poll iterations
  * depend on scheduling and are separate evidence rather than test coverage. */
 do {error=nv_rs_pci_read32(t->pci,0x98,&busy);if(error)panic("NV_RS_VM_FAIL DMA status read");dma_poll_reads++;if(!(busy&1))break;msleep(5);}while(time_before(jiffies,deadline));
 CHECK(!error);
 CHECK(!(busy&1));CHECK(wait_for_completion_timeout(&t->interrupt,HZ)!=0);
}
static int probe(struct pci_dev*pdev,const struct pci_device_id*id)
{
 struct test_device t;struct nv_rs_dma_context*dma;struct nv_rs_dma_backing b;struct nv_rs_dma_mapping m;struct nv_rs_irq*irq;
 void *rust_storage; size_t rust_size; int rust_checks;
 struct nv_rs_vm_fw_result fw;struct nv_rs_vm_fw_pending fw_pending;
 struct nv_rs_vm_fault_words fault_words;
 struct nv_rs_irq_ops ops={mask,unmask,top,thread};u8 data[64],result[64];u32 value;unsigned int i,mode;bool translated;struct iommu_domain *domain;(void)id;
 memset(&t,0,sizeof(t));init_completion(&t.interrupt);CHECK(!nv_rs_pci_open(pdev,&t.pci));
 CHECK(!nv_rs_pci_read32(t.pci,0,&value));CHECK((value&0xff)==0xed);
 CHECK(!nv_rs_pci_write32(t.pci,4,0x12345678));CHECK(!nv_rs_pci_read32(t.pci,4,&value));CHECK(value==~0x12345678U);
 host_os_checks=vm_host_services();CHECK(host_os_checks==9);
 thread_state_checks=vm_thread_state();CHECK(thread_state_checks==12);
 rom_cpu_checks=vm_rom_cpu_test();CHECK(rom_cpu_checks==5);
 CHECK(!vm_rom_fw_test(t.pci,&fw));
 CHECK(!vm_fault_words_test(t.pci,&fault_words));
 rust_size=vm_rust_backing_size();CHECK(rust_size>0&&rust_size<65536);
 rust_storage=kzalloc(rust_size,GFP_KERNEL);CHECK(rust_storage!=NULL);
 CHECK(IS_ALIGNED((unsigned long)rust_storage,vm_rust_backing_align()));
 rust_checks=vm_rust_backing(t.pci,rust_storage,rust_size);CHECK(rust_checks>=35);kfree(rust_storage);
 CHECK(!nv_rs_dma_context_create(t.pci,32,&dma));CHECK(!nv_rs_dma_allocate(dma,4096,4096,&b));CHECK(!nv_rs_dma_map(dma,&b,&m));
 domain=iommu_get_domain_for_dev(&pdev->dev);translated=domain&&(domain->type==IOMMU_DOMAIN_DMA||domain->type==IOMMU_DOMAIN_DMA_FQ);
 CHECK(!nv_rs_pci_bus_master(t.pci,true));
 CHECK(!nv_rs_irq_prepare_cold_pci(t.pci, irq_allowed == NV_RS_IRQ_MSI, 0,
                                  irq_allowed == NV_RS_IRQ_MSI, irq_allowed == NV_RS_IRQ_INTX,
                                  &ops, &t, &irq));CHECK(nv_rs_irq_vectors(irq)==1);mode=nv_rs_irq_mode(irq);CHECK(mode==irq_allowed);CHECK(!nv_rs_irq_arm(irq));
 for(i=0;i<sizeof data;i++)data[i]=(u8)(i^0x5a);
 CHECK(!nv_rs_dma_write(dma,&b,0,data,sizeof data));CHECK(!nv_rs_dma_sync_device(dma,&b,&m,0,sizeof data));
 transfer(&t,m.address,0x40000,sizeof data,1);
 transfer(&t,0x40000,m.address+128,sizeof data,3);
 CHECK(!nv_rs_dma_sync_cpu(dma,&b,&m,128,sizeof result));CHECK(!nv_rs_dma_read(dma,&b,128,result,sizeof result));CHECK(!memcmp(data,result,sizeof data));
 CHECK(!nv_rs_irq_close(irq));CHECK(READ_ONCE(t.irq_thread_context_valid));CHECK(!nv_rs_pci_bus_master(t.pci,false));CHECK(!nv_rs_dma_unmap(dma,&b,&m));CHECK(!nv_rs_dma_release(dma,&b));CHECK(!nv_rs_dma_context_close(dma));
 CHECK(!vm_rom_fw_hold(t.pci,&fw_pending,&fw));
 gpu_lifetime(t.pci);
 CHECK(!vm_rom_fw_removed(&fw_pending,&fw));
 CHECK(!vm_fault_words_removed(&fault_words));
 CHECK(host_irq_checks>=8);
 nv_rs_pci_mark_removed(t.pci);nv_rs_pci_put(t.pci);passed=true;
 pr_info("NV_RS_VM_PASS {\"checks\":%u,\"rust_backing_checks\":%d,\"gpu_cleanup_retries\":%u,\"gpu_register_checks\":%u,\"gpu_operation_checks\":%u,\"dma_poll_reads\":%u,\"host_os_checks\":%u,\"host_irq_checks\":%u,\"thread_state_checks\":%u,\"nano_timer_checks\":%u,\"os_event_checks\":%u,\"device_software_checks\":%u,\"gpu_registry_checks\":%u,\"native_memory_checks\":%u,\"gpu_registry_cleanup_retries\":%u,\"rom_cpu_checks\":%u,\"fault_word_checks\":%u,\"rom_fw_checks\":%u,\"rom_fw_uc_pages\":%u,\"rom_fw_cached_pages\":%u,\"rom_fw_wb_pages\":%u,\"rom_fw_wb_retries\":%u,\"rom_fw_dma_bytes\":%llu,\"rom_fw_removed\":%u,\"dma_roundtrip_bytes\":64,\"irq_mode\":%u,\"iommu_dma_domain\":%s,\"gpu_parity\":false}\n",checks,rust_checks,gpu_cleanup_retries,gpu_register_checks,gpu_operation_checks,dma_poll_reads,host_os_checks,host_irq_checks,thread_state_checks,nano_timer_checks,os_event_checks,device_software_checks,gpu_registry_checks,native_memory_checks,gpu_registry_cleanup_retries,rom_cpu_checks,fault_words.checks,fw.checks,fw.uc_pages,fw.cached_pages,fw.wb_pages,fw.wb_retries,(unsigned long long)fw.dma_bytes,fw.removed,mode,translated?"true":"false");return 0;
}
static void remove_device(struct pci_dev*p){(void)p;}
static const struct pci_device_id ids[]={{PCI_DEVICE(0x1234,0x11e8)},{0}};
static struct pci_driver driver={.name="nvidia_rs",.id_table=ids,.probe=probe,.remove=remove_device};
/* RM API control node for the guest userspace test (tests/vm/rmapi_user_test.c): the EDU
 * function stands for the one GPU the driver has bound. Registered after the adapter tests
 * have passed and removed before the driver goes away. */
static struct pci_dev *rmapi_gpu;
static struct nv_rs_gpu_owner *rmapi_ada_owner;
static bool nvml_ada_fixture;
module_param(nvml_ada_fixture, bool, 0400);
static const struct nv_rs_probe_info rmapi_ada_info = {
    .vendor = 0x10de, .device = 0x28a0, .subvendor = 0x10de,
    .boot0 = 0x197000a1, .boot42 = 0x19700000,
};
/* Fixture register reader: the EDU function has no GPU registers. It answers the two words
 * the first open of the device node reads with the values the physical transcript of a V100
 * shows (Jtag 0x1373a0 = 0xa, display fuse 0x21c04 = 1) and counts the reads. */
static unsigned int rmapi_register_reads;
static int rmapi_read32(void *cookie,u64 offset,u32 *value)
{
 (void)cookie;rmapi_register_reads++;
 if(offset==0x1373a0){*value=0xa;return 0;}
 if(offset==0x21c04){*value=1;return 0;}
 /* PCE-LCE words of the copy engines as the transcript shows them: PCE 0..7 on LCE 2, 3, 4,
  * 4, 5, 5, 6, 7, PCE 8 unassigned, both graphics copy engines shared. */
 if(offset>=0x104040&&offset<=0x104060&&!(offset&3)){static const u32 lce[9]={2,3,4,4,5,5,6,7,0xf};*value=lce[(offset-0x104040)/4];return 0;}
 if(offset==0x104034){*value=0x40000004;return 0;}
 if(offset==0x104038){*value=0x40000005;return 0;}
 /* GV100 GPC/TPC floorsweeping registers (PTOP + FUSE) matching V100-SXM2-32GB. */
 if(offset==0x22430){*value=6;return 0;}
 if(offset==0x22434){*value=7;return 0;}
 if(offset==0x21c1c){*value=0;return 0;}
 if(offset>=0x21c38&&offset<=0x21c4c&&!(offset&3)){static const u32 opt[6]={0,0,0,1,0,1};*value=opt[(offset-0x21c38)/4];return 0;}
 if(offset==0x9a050c){*value=0x111;return 0;}
 if(offset>=0xa10000&&offset<=0xa38000&&!((offset-0xa10000)&0x7fff)){*value=0;return 0;}
 if(offset==0x20400){*value=30<<8;return 0;}
 return -ERANGE;
}
static int rmapi_prepare_ada(struct nv_rs_pci **pci)
{
    int error = nv_rs_gpu_owner_queue_init();

    if (error)
        return error;
    error = nv_rs_pci_open(rmapi_gpu, pci);
    if (error)
        goto destroy_queue;
    error = nv_rs_gpu_owner_create(*pci, &rmapi_ada_info, &rmapi_ada_owner);
    if (error) {
        nv_rs_pci_put(*pci);
        goto destroy_queue;
    }
    error = vm_r620_publish_identity(*pci);
    if (!error)
        return 0;
    nv_rs_gpu_owner_remove(rmapi_ada_owner);
    rmapi_ada_owner = NULL;
destroy_queue:
    nv_rs_gpu_owner_queue_destroy();
    return error;
}

static void rmapi_retire_ada(void)
{
    if (rmapi_ada_owner) {
        nv_rs_gpu_owner_remove(rmapi_ada_owner);
        rmapi_ada_owner = NULL;
        nv_rs_gpu_owner_queue_destroy();
    }
}

#ifdef NV_RS_GUEST_UVM_NODE
/* The R620 replayable fault poller's work item (uvm_node.c, managed plan S3b, uvm_r620_faults=2) started and stopped
 * three times, as a registration and an unregistration start and stop it: while started the work must run through
 * each of its intervals (the guest's Rust pass is a stub that counts and answers at once, a short re-poll and a jiffy
 * in turn, r620_poll.rs), so at least two full rounds of three passes run in 30 ms only if the short re-poll's sleep
 * requeues the work; after the synchronous stop it must never run again, whichever interval it was in; the fault
 * service mutex is taken and dropped while the work may run, as a channel release takes it. No GPU, no fault buffer
 * and no lockdep in this guest. Reports NV_RS_VM_R620_POLL_PASS or _FAIL. */
void nv_rs_uvm_r620_fault_poll_start(void);
void nv_rs_uvm_r620_fault_poll_stop(void);
void nv_rs_uvm_r620_fault_lock(void);
void nv_rs_uvm_r620_fault_unlock(void);
u32 nv_rs_uvm_r620_fault_guest_passes(void);
u32 nv_rs_uvm_r620_fault_irq(void);
unsigned long nv_rs_uvm_r620_intr_lock_irqsave(void);
void nv_rs_uvm_r620_intr_unlock_irqrestore(unsigned long flags);
void nv_rs_uvm_r620_nr_work_start(void);
void nv_rs_uvm_r620_nr_kick(void);
void nv_rs_uvm_r620_nr_work_disarm(void);
void nv_rs_uvm_r620_nr_work_stop(void);
void nv_rs_uvm_r620_nr_guest_set_pending(u32 n);
u32 nv_rs_uvm_r620_nr_guest_services(void);
u32 nv_rs_uvm_r620_nr_guest_peeks(void);
u32 nv_rs_uvm_r620_vram_cap_mb(void);
void nv_rs_uvm_vram_pool_lock_acquire(void);
void nv_rs_uvm_vram_pool_lock_release(void);
void nv_rs_uvm_r620_vram_refill_arm_locked(void);
void nv_rs_uvm_r620_vram_refill_kick_locked(void);
void nv_rs_uvm_r620_vram_refill_disarm_locked(void);
void nv_rs_uvm_r620_vram_refill_stop(void);
u32 nv_rs_uvm_r620_vram_refill_guest_runs(void);
void nv_rs_rmapi_node_lock(void);
void nv_rs_rmapi_node_unlock(void);
void nv_rs_uvm_kchan_lock(void);
void nv_rs_uvm_kchan_unlock(void);
int nv_rs_uvm_block_trylock(u32 index);
void nv_rs_uvm_block_unlock(u32 index);

static void r620_fault_poll_cycles(void)
{
    u32 before, after, settled;
    int i;

    for (i = 0; i < 3; i++) {
        before = nv_rs_uvm_r620_fault_guest_passes();
        nv_rs_uvm_r620_fault_poll_start();
        msleep(30);
        nv_rs_uvm_r620_fault_lock();
        nv_rs_uvm_r620_fault_unlock();
        nv_rs_uvm_r620_fault_poll_stop();
        after = nv_rs_uvm_r620_fault_guest_passes();
        msleep(20);
        settled = nv_rs_uvm_r620_fault_guest_passes();
        if (after - before < 6 || settled != after) {
            pr_err("NV_RS_VM_R620_POLL_FAIL cycle %d passes %u %u %u\n", i, before, after, settled);
            return;
        }
    }
    pr_info("NV_RS_VM_R620_POLL_PASS {\"cycles\":3}\n");
}

/* Managed plan S7: exercise the R620 fault IRQ raw spinlock (FaultIntr, standalone and nested under
 * FaultService), uvm_r620_fault_irq default-1 parameter plumbing, and the dedicated nr_work start /
 * empty-peek / immediate kick / concurrent kick-vs-stop / disarm lifecycle. Reports
 * NV_RS_VM_R620_IRQ_PASS or _FAIL. */
static void r620_fault_irq_cycles(void)
{
    unsigned long flags;
    u32 peeks_before, peeks_after, peeks_settled;
    u32 svc_before, svc_after, svc_settled;
    int i, k;

    /* Default is 1 (direct hardware IRQ with automatic storm-breaker fallback to polling). */
    if (nv_rs_uvm_r620_fault_irq() != 1) {
        pr_err("NV_RS_VM_R620_IRQ_FAIL unexpected default param %u\n",
               nv_rs_uvm_r620_fault_irq());
        return;
    }

    /* Standalone FaultIntr + nested FaultService -> FaultIntr rank order. */
    flags = nv_rs_uvm_r620_intr_lock_irqsave();
    nv_rs_uvm_r620_intr_unlock_irqrestore(flags);
    nv_rs_uvm_r620_fault_lock();
    flags = nv_rs_uvm_r620_intr_lock_irqsave();
    nv_rs_uvm_r620_intr_unlock_irqrestore(flags);
    nv_rs_uvm_r620_fault_unlock();

    for (i = 0; i < 3; i++) {
        nv_rs_uvm_r620_nr_guest_set_pending(0);
        peeks_before = nv_rs_uvm_r620_nr_guest_peeks();
        svc_before = nv_rs_uvm_r620_nr_guest_services();
        nv_rs_uvm_r620_nr_work_start();
        msleep(15);
        /* Empty queue: peeks advance, zero FaultService runs. */
        if (nv_rs_uvm_r620_nr_guest_peeks() == peeks_before ||
            nv_rs_uvm_r620_nr_guest_services() != svc_before) {
            nv_rs_uvm_r620_nr_work_stop();
            pr_err("NV_RS_VM_R620_IRQ_FAIL cycle %d empty peek %u->%u svc %u->%u\n",
                   i, peeks_before, nv_rs_uvm_r620_nr_guest_peeks(),
                   svc_before, nv_rs_uvm_r620_nr_guest_services());
            return;
        }
        /* Queue 4 NR packets and kick immediately. */
        nv_rs_uvm_r620_nr_guest_set_pending(4);
        nv_rs_uvm_r620_nr_kick();
        msleep(20);
        if (nv_rs_uvm_r620_nr_guest_services() - svc_before < 4) {
            nv_rs_uvm_r620_nr_work_stop();
            pr_err("NV_RS_VM_R620_IRQ_FAIL cycle %d kick drain svc %u->%u\n",
                   i, svc_before, nv_rs_uvm_r620_nr_guest_services());
            return;
        }
        /* Rapid kicks right before synchronous stop: after stop returns, nothing runs again. */
        for (k = 0; k < 8; k++)
            nv_rs_uvm_r620_nr_kick();
        nv_rs_uvm_r620_nr_work_stop();
        /* Extra kick after stop must be a no-op (armed == false). */
        nv_rs_uvm_r620_nr_guest_set_pending(1);
        nv_rs_uvm_r620_nr_kick();
        peeks_after = nv_rs_uvm_r620_nr_guest_peeks();
        svc_after = nv_rs_uvm_r620_nr_guest_services();
        msleep(20);
        peeks_settled = nv_rs_uvm_r620_nr_guest_peeks();
        svc_settled = nv_rs_uvm_r620_nr_guest_services();
        if (peeks_settled != peeks_after || svc_settled != svc_after) {
            pr_err("NV_RS_VM_R620_IRQ_FAIL cycle %d post-stop peek %u/%u svc %u/%u\n",
                   i, peeks_after, peeks_settled, svc_after, svc_settled);
            return;
        }
    }

    /* Non-blocking disarm (storm-breaker fallback path) followed by kick + stop. */
    nv_rs_uvm_r620_nr_guest_set_pending(0);
    nv_rs_uvm_r620_nr_work_start();
    nv_rs_uvm_r620_nr_work_disarm();
    nv_rs_uvm_r620_nr_kick();
    nv_rs_uvm_r620_nr_work_stop();
    peeks_after = nv_rs_uvm_r620_nr_guest_peeks();
    msleep(15);
    if (nv_rs_uvm_r620_nr_guest_peeks() != peeks_after) {
        pr_err("NV_RS_VM_R620_IRQ_FAIL disarm leaked requeue %u/%u\n",
               peeks_after, nv_rs_uvm_r620_nr_guest_peeks());
        return;
    }

    pr_info("NV_RS_VM_R620_IRQ_PASS {\"cycles\":3}\n");
}

/* Managed plan S5: exercise uvm_r620_vram_cap_mb parameter plumbing, leaf VramPool spinlock
 * (standalone, nested under RmapiNode, and nested under Producer), and the dedicated
 * vram_refill_work arm / kick / disarm / stop lifecycle on NV_RS_SYSTEM_PERCPU_WQ. */
static void r620_vram_refill_cycles(void)
{
    u32 cap_mb = nv_rs_uvm_r620_vram_cap_mb();
    u32 before, after, settled;
    int i, k;

    if (cap_mb != 4096 && cap_mb != 256) {
        pr_err("NV_RS_VM_S5_FAIL unexpected vram_cap_mb %u\n", cap_mb);
        return;
    }

    /* Standalone VramPool, RmapiNode -> VramPool (refill work), and Producer -> VramPool (quarantine). */
    nv_rs_uvm_vram_pool_lock_acquire();
    nv_rs_uvm_vram_pool_lock_release();
    nv_rs_rmapi_node_lock();
    nv_rs_uvm_vram_pool_lock_acquire();
    nv_rs_uvm_vram_pool_lock_release();
    nv_rs_rmapi_node_unlock();
    nv_rs_uvm_kchan_lock();
    nv_rs_uvm_vram_pool_lock_acquire();
    nv_rs_uvm_vram_pool_lock_release();
    nv_rs_uvm_kchan_unlock();

    /* S6 non-blocking victim BlockGuard::try_lock + Block -> VramPool leaf order. */
    if (!nv_rs_uvm_block_trylock(7)) {
        pr_err("NV_RS_VM_S5_FAIL block_trylock uncontended failed\n");
        return;
    }
    if (nv_rs_uvm_block_trylock(7)) {
        nv_rs_uvm_block_unlock(7);
        nv_rs_uvm_block_unlock(7);
        pr_err("NV_RS_VM_S5_FAIL block_trylock succeeded while held\n");
        return;
    }
    nv_rs_uvm_vram_pool_lock_acquire();
    nv_rs_uvm_vram_pool_lock_release();
    nv_rs_uvm_block_unlock(7);
    if (!nv_rs_uvm_block_trylock(7)) {
        pr_err("NV_RS_VM_S5_FAIL block_trylock post-unlock failed\n");
        return;
    }
    nv_rs_uvm_block_unlock(7);

    for (i = 0; i < 3; i++) {
        before = nv_rs_uvm_r620_vram_refill_guest_runs();
        nv_rs_uvm_vram_pool_lock_acquire();
        nv_rs_uvm_r620_vram_refill_arm_locked();
        nv_rs_uvm_r620_vram_refill_kick_locked();
        nv_rs_uvm_vram_pool_lock_release();
        msleep(20);
        if (nv_rs_uvm_r620_vram_refill_guest_runs() == before) {
            nv_rs_uvm_r620_vram_refill_stop();
            pr_err("NV_RS_VM_S5_FAIL cycle %d refill did not run (%u)\n", i, before);
            return;
        }
        /* Rapid kicks right before synchronous stop. */
        nv_rs_uvm_vram_pool_lock_acquire();
        for (k = 0; k < 8; k++)
            nv_rs_uvm_r620_vram_refill_kick_locked();
        nv_rs_uvm_vram_pool_lock_release();
        nv_rs_uvm_r620_vram_refill_stop();
        /* Kick after stop must be a no-op (armed == false). */
        nv_rs_uvm_vram_pool_lock_acquire();
        nv_rs_uvm_r620_vram_refill_kick_locked();
        nv_rs_uvm_vram_pool_lock_release();
        after = nv_rs_uvm_r620_vram_refill_guest_runs();
        msleep(20);
        settled = nv_rs_uvm_r620_vram_refill_guest_runs();
        if (settled != after) {
            pr_err("NV_RS_VM_S5_FAIL cycle %d post-stop runs %u/%u\n", i, after, settled);
            return;
        }
    }

    /* Non-blocking disarm (session_stop / last_release path) followed by kick + stop. */
    nv_rs_uvm_vram_pool_lock_acquire();
    nv_rs_uvm_r620_vram_refill_arm_locked();
    nv_rs_uvm_r620_vram_refill_disarm_locked();
    nv_rs_uvm_r620_vram_refill_kick_locked();
    nv_rs_uvm_vram_pool_lock_release();
    nv_rs_uvm_r620_vram_refill_stop();
    after = nv_rs_uvm_r620_vram_refill_guest_runs();
    msleep(15);
    if (nv_rs_uvm_r620_vram_refill_guest_runs() != after) {
        pr_err("NV_RS_VM_S5_FAIL disarm leaked run %u/%u\n",
               after, nv_rs_uvm_r620_vram_refill_guest_runs());
        return;
    }

    pr_info("NV_RS_VM_S5_PASS {\"cycles\":3,\"cap_mb\":%u}\n", cap_mb);
}
#endif

static int rmapi_start(void)
{
    struct nv_rs_pci *pci = NULL;
    int error = nv_rs_rmapi_node_init();

    if (error)
        return error;
    rmapi_gpu = pci_get_device(0x1234, 0x11e8, NULL);
    if (!rmapi_gpu) {
        error = -ENODEV;
        goto exit_node;
    }
    if (nvml_ada_fixture) {
        error = rmapi_prepare_ada(&pci);
        if (error)
            goto put_device;
    }
    error = nv_rs_rmapi_node_gpu_add(rmapi_gpu,
                    nvml_ada_fixture ? rmapi_ada_info.boot0 : 0x140000a1);
    if (error < 0)
        goto retire_ada;
    if (error != 0) {
        error = -EINVAL;
        goto remove_node;
    }
    error = nv_rs_rmapi_node_gpu_reader(rmapi_gpu, rmapi_read32, NULL, pci);
#ifdef NV_RS_GUEST_UVM_NODE
    /* /dev/nvidia-rs-uvm after the RM API node, as diagnostic.c orders them */
    if (!error)
        error = nv_rs_uvm_node_init();
    /* the R620 fault poller's work item, started and stopped (managed plan S3b); its result is only reported */
    if (!error)
        r620_fault_poll_cycles();
    /* the R620 fault IRQ lock + dedicated nr_work lifecycle (managed plan S7) */
    if (!error)
        r620_fault_irq_cycles();
    /* the R620 VRAM pool lock + dedicated refill work lifecycle (managed plan S5) */
    if (!error)
        r620_vram_refill_cycles();
#endif
    if (!error)
        return 0;
remove_node:
    nv_rs_rmapi_node_gpu_remove(rmapi_gpu);
retire_ada:
    rmapi_retire_ada();
put_device:
    pci_dev_put(rmapi_gpu);
    rmapi_gpu = NULL;
exit_node:
    nv_rs_rmapi_node_exit();
    return error;
}

static void rmapi_stop(void)
{
    if (!rmapi_gpu)
        return;
#ifdef NV_RS_GUEST_UVM_NODE
    nv_rs_uvm_node_exit();
#endif
    nv_rs_rmapi_node_gpu_remove(rmapi_gpu);
    rmapi_retire_ada();
    pci_dev_put(rmapi_gpu);
    rmapi_gpu = NULL;
    nv_rs_rmapi_node_exit();
}
static int __init start(void){int e=nv_rs_event_workqueue_init();if(e)return e;e=vm_software_manager_init();if(e){WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}e=pci_register_driver(&driver);if(e){WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}if(!passed){pci_unregister_driver(&driver);WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return -ENODEV;}e=rmapi_start();if(e){pci_unregister_driver(&driver);WARN_ON(vm_software_manager_shutdown());nv_rs_event_workqueue_destroy();return e;}return 0;}
static void __exit stop(void){rmapi_stop();pci_unregister_driver(&driver);nv_rs_event_workqueue_destroy();WARN_ON(vm_software_manager_shutdown());}
module_init(start);module_exit(stop);MODULE_LICENSE("Dual MIT/GPL");MODULE_DESCRIPTION("Guest-only PCI/DMA/IRQ adapter validation on QEMU EDU");
