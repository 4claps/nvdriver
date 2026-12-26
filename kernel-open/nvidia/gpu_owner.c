// SPDX-License-Identifier: MIT
/* OS allocation/workqueue adapters for Rust's final-reference cleanup protocol. */
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/slab.h>
#include <linux/workqueue.h>
#include <linux/atomic.h>
#include <linux/completion.h>
#include <linux/kthread.h>
#include <linux/sched/task.h>
#include <linux/wait.h>
#include <linux/delay.h>
#include <linux/jiffies.h>
#include <linux/mutex.h>
#include <linux/interrupt.h>
#include <linux/preempt.h>
#include <linux/spinlock.h>
#include <linux/pci.h>
#include <linux/ratelimit.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/version.h>
#include <linux/firmware.h>
#include <linux/jiffies.h>
#include <linux/sched/debug.h>
#include <linux/sched/task.h>
#include "firmware_store.h"
#include "pci_adapter.h"
#include "gpu_owner.h"
extern bool nv_rs_gpu_pm_is_suspended(const void *storage);
extern bool nv_rs_gpu_pm_is_runtime_suspended(const void *storage);
extern bool nv_rs_gpu_pm_has_resume_failed(const void *storage);
extern bool nv_rs_gpu_pm_retry_dma_leases(u32 gpu_id);
struct nv_rs_gpu_owner {
    struct nv_rs_pci *pci;
    void *gpu;
    struct delayed_work retry;
    struct mutex operation;
    struct mutex diagnostic_open;
    wait_queue_head_t diagnostic_wait;
    bool retiring_dma;
    atomic_t operation_waiters;
    struct nv_rs_gpu_key key;
    struct miscdevice open_device;
    bool open_registered;
    bool open_removing;
    bool registered,owns_pci;
    struct mutex runtime_lock;
    struct mutex diagnostic_open_lock;
    struct completion runtime_ready;
    struct completion runtime_stop;
    struct completion runtime_stopped;
    struct completion runtime_gr_reset_done;
    struct completion runtime_hshub_done;
    struct mutex runtime_clock_lock;
    struct completion runtime_clock_done;
    bool runtime_clock_available;
    bool runtime_clock_pending;
    bool runtime_clock_busy;
    unsigned long runtime_clock_tick;
    u32 runtime_clock_args[5];
    u32 runtime_clock_status;
    /* Park wake period in ms (0: 1000) and when the next full (1 s) wake is due. */
    unsigned int runtime_park_ms;
    unsigned long runtime_park_due;
    /* The runtime thread answers GR reset and HSHUB requests with -EOPNOTSUPP without serving
     * them: the submitters answer themselves and never wait for it
     * (nv_rs_runtime_refuse_requests). */
    bool runtime_refuse_requests;
    wait_queue_head_t runtime_wq;
    atomic_t runtime_starting;
    struct task_struct *runtime_task;
    bool gp107;
    /* Tesla P100 (chip 0x130): its runtime stop ends with a VRAM restore of up to 16 MiB. */
    bool gp100;
    bool runtime_started;
    bool runtime_parked;
    bool runtime_stop_req;
    bool runtime_stopping;
    bool runtime_draining;
    bool runtime_lost;
    bool runtime_abandon;
    bool reboot_retained;
    bool aer_recovering;
    bool runtime_gr_reset_req;
    int runtime_gr_reset_rc;
    bool runtime_hshub_req;
    u32 runtime_hshub_cfg[4];
    int runtime_hshub_rc;
    int runtime_error;
};
static DEFINE_SPINLOCK(registry_lock);
static DEFINE_MUTEX(rm_api);
static DEFINE_MUTEX(gsp_sessions_lock);

static bool hardware_inventory;
module_param(hardware_inventory, bool, 0400);
MODULE_PARM_DESC(hardware_inventory, "Log a read-only register inventory at first open");
bool nv_rs_hardware_inventory(void) { return hardware_inventory; }
static bool open_trace;
module_param(open_trace, bool, 0644);
MODULE_PARM_DESC(open_trace, "Print first-open/remove path trace lines for bring-up diagnostics (default: 0)");
int nv_rs_open_trace_enabled(void) { return READ_ONCE(open_trace); }
static unsigned int bringup;
module_param(bringup, uint, 0400);
MODULE_PARM_DESC(bringup, "Faithful first-open stage bring-up bound (stage::pre_init -> stage::init -> stage::load): 0 software-only gate (no register writes), 1 MC engine enable, 2 adds timer init, 3 pre-stage engine reset first, 4 adds BAR2 setup, 5 adds NVDEC HS Falcon run + reset, 6 adds PFIFO host load + unload, 7 adds Graphics InitLocked/StateLoad/StateUnload with BAR2 bound, 8 adds OBJACR Load/Unload on SEC2/PMU, 9 adds LS PMU/SEC2/FECS/GPCCS + golden GR context + reverse-order unload");
u32 nv_rs_bringup_level(void) { return bringup; }
static bool bringup_bar1;
module_param(bringup_bar1, bool, 0400);
MODULE_PARM_DESC(bringup_bar1, "With bringup >= 4: during first-open stage::load while BAR2 is bound, run BAR1 KernelBus PostLoad setup, proof mapping, and unbind (notes 4231xxxx). Off: levels 1 to 9 make no BAR1 access");
bool nv_rs_bringup_bar1(void) { return bringup_bar1; }
#ifdef NV_RS_PCI_TEST_EDU
static bool runtime_engines = false;
#else
static bool runtime_engines = true;
#endif
module_param(runtime_engines, bool, 0400);
MODULE_PARM_DESC(runtime_engines, "Run faithful first-open stages through Level 9 + BAR1 and keep engines live across RM API / UVM sessions (default: 1); tears down on remove");
bool nv_rs_runtime_engines(void) { return runtime_engines; }

static bool gp107_pmu_runtime_clock_control = true;
module_param(gp107_pmu_runtime_clock_control, bool, 0400);
MODULE_PARM_DESC(gp107_pmu_runtime_clock_control, "Enable GP107 PMU clock control for CUDA boost");
bool nv_rs_gp107_pmu_runtime_clock_control(void) { return gp107_pmu_runtime_clock_control; }

static bool gp100_cold_post;
module_param(gp100_cold_post, bool, 0400);
MODULE_PARM_DESC(gp100_cold_post, "Opt-in: POST a never-started Tesla P100 (GP100) from its own VBIOS DEVINIT on the PMU before the runtime starts (Nouveau gm200_devinit_post order; refuses anything not exactly cold; one attempt per device per module load; default: 0)");
bool nv_rs_gp100_cold_post(void) { return gp100_cold_post; }
static unsigned int gp100_cold_fb = 7;
module_param(gp100_cold_fb, uint, 0400);
MODULE_PARM_DESC(gp100_cold_fb, "Tesla P100 (10de:15f8) only, and only right after gp100_cold_post POSTed the card in this load: set the memory-controller (FBPA) words NVIDIA's driver sets at every start and this driver otherwise never does (report 36). Bit mask: 1 = 0x9a0584 &= ~0x11000000 then 0x10ecc0 = ~0 (as nouveau gp100_ram_init), 2 = 0x9a0450 &= ~6, 4 = the 0x9a0388/0x9a0474..0x9a048c block, 0x80 = read and log only. No clock or voltage register. Every FBPA copy is read first and must hold a value NVIDIA's driver was seen to read; any doubt writes nothing. Measured on two cards: without group 2 a cold-started card runs its memory at 8/9 of the speed (477 against 537 GB/s). 0 = off (default: 7, all three groups, the state NVIDIA's driver sets)");
unsigned int nv_rs_gp100_cold_fb(void) { return gp100_cold_fb; }
static unsigned int gp100_gating;
module_param(gp100_gating, uint, 0400);
MODULE_PARM_DESC(gp100_gating, "Tesla P100 (10de:15f8) only: write the clock-gating words NVIDIA's driver writes at every start and this driver otherwise never does (second- and block-level gating as nvgpu's Pascal lists name them, NVIDIA's own values; report 40), once per start right after the graphics init. Bit mask: 1 = FB, HSHUB, L2 and crossbar (23 words), 2 = the two FBPA broadcast words (write only), 4 = bus, copy engines, FIFO, THERM, chiplet, PRI ring, perf (14 words), 8 = the graphics engine (105 words), 0x10 = turn the display engine off in PMC_ENABLE (bit 30) as NVIDIA does, 0x80 = read and log only. No clock source, divider, PLL or voltage register. Every readable word is checked first; one unexpected value skips its whole group (default: 0)");
unsigned int nv_rs_gp100_gating(void) { return gp100_gating; }
static unsigned int gp100_vram_reserve;
module_param(gp100_vram_reserve, uint, 0400);
MODULE_PARM_DESC(gp100_vram_reserve, "Tesla P100 (10de:15f8) signed runtime only: how much of the top of VRAM the driver keeps for itself (nvidia-smi Reserved; the rest is the CUDA heap). 0 = 512 MiB, the layout from before this parameter (internal arena 384 MiB at [fb - 512 MiB, fb - 128 MiB), WPR shadow at fb - 128 MiB); 1 = 192 MiB (arena 64 MiB right below the shadow at fb - 128 MiB); 2 = about 96 MiB (shadow at fb - 32 MiB, arena 64 MiB right below it); 3 = 114.75 MiB, as NVIDIA's driver (shadow as in 2, arena 82.75 MiB below it; cuDeviceTotalMem 17059545088 on a 16 GB card). Any other value is taken as 0 with one kernel warning. Other GPUs keep their layout (default: 0)");
unsigned int nv_rs_gp100_vram_reserve(void)
{
    if (gp100_vram_reserve > 3)
        pr_warn_once("nvidia_rs: gp100_vram_reserve=%u is not 0, 1, 2 or 3; using 0\n", gp100_vram_reserve);
    return gp100_vram_reserve;
}
static unsigned int gp100_events = 3;
module_param(gp100_events, uint, 0444);
MODULE_PARM_DESC(gp100_events, "Tesla P100 (GP100) runtime interrupts on an MSI vector of its own: bit 0 the engines' non-stall interrupts become the RM events libcuda waits on, bit 1 the PGRAPH stall interrupt is serviced from the IRQ thread (default: 3; 0 = no interrupts, as before)");
unsigned int nv_rs_gp100_events(void) { return gp100_events; }
static unsigned int gp100_cilp;
module_param(gp100_cilp, uint, 0400);
MODULE_PARM_DESC(gp100_cilp, "Tesla P100 (GP100) signed runtime only: 1 = give CUDA contexts the compute preemption mode they ask for, CILP (instruction level), instead of CTA (thread block). The context's MAIN image gets compute mode 2 and its save counters are zeroed (as nvgpu does for gp10b); no buffer is added (nvgpu allocates the preemption buffers for graphics preemption only). A MAIN that does not take the word runs CTA (note 43490012). Each of the first 32 contexts of a start logs its save counters at teardown (notes 43490010 cilp<<16|cta and 43490011 mode<<16|wfi); a FECS CILP-save-done interrupt is cleared and counted (note 43490014). Other GPUs and 0 = CTA, as before (default: 0)");
unsigned int nv_rs_gp100_cilp(void) { return gp100_cilp; }
/* gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub: the default is "auto" (not
 * given, UINT_MAX; nv_rs_core::gpu::gp100_plan_default). With none of the four given, a P100 whose
 * private file nvidia-rs/gp100-replay-<bus>.bin passes its checks runs the clock plan (as 4, 15, 1,
 * 1), any other keeps its boot clocks (as 0, 0, 0, 0); with one or more given, the others are 0, as
 * before "auto". */
#define NV_RS_GP100_PMU_AUTO UINT_MAX
static unsigned int gp100_pmu_rtos = NV_RS_GP100_PMU_AUTO;
module_param(gp100_pmu_rtos, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_rtos, "Tesla P100 (GP100) only: 1 = run NVIDIA's 580 ACR from nvidia-rs/580.178.04/gp100.fw on the PMU with a v1 WPR (580 GPCCS, FECS and PMU), start the 580 PMU RTOS and read its first message without sending any command; 2 = the same with GPCCS/FECS marked lazy, then the PMU RTOS is asked (WPR region, then FECS and GPCCS bootstrap; no clock, voltage or other command) to load them; 3 = mode 2, then read-only PMU queries once graphics is up (rail voltage reads, board-object group copy-outs with a surface scan; nothing set or loaded); 4 = mode 2, then the stage 3 step gp100_pmu_step once graphics is up (NVIDIA's own requests before its first operating point, in its order; no voltage or clock request; the guard is tightened to one step above the voltage at arm and also trips on a PMU halt); a PWM watchdog stops the PMU and restores the voltage PWM on any change; other values refuse the start. Default: auto, which on a plain load (none of gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub given) means 4, 15, 1, 1 on a card whose private per-card image nvidia-rs/gp100-replay-<bus>.bin is installed and passes its checks, and 0, 0, 0, 0 (boot clocks) on any other; once any of the four is given, every one not given is 0 (gp100_pmu_rtos=0 alone switches the plan off)");
unsigned int nv_rs_gp100_pmu_rtos(void) { return gp100_pmu_rtos; }
static unsigned int gp100_pmu_query;
module_param(gp100_pmu_query, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_query, "With gp100_pmu_rtos=3 only, which read-only PMU queries to send: 0 = the 13 board-object group copy-outs, then the VOLT rail 0 and rail 1 voltage reads; 1..13 = copy-out n alone (VOLT 0x13, 0x12, 0x14, CLK 1..6, PERF 0x19, 0x1a, THERM 0x22, 0x23); 14 = rail 0 alone; 15 = rail 1 alone; 16 = rail 0, rail 1, then the copy-outs; other values send none (default: 0)");
unsigned int nv_rs_gp100_pmu_query(void) { return gp100_pmu_query; }
static unsigned int gp100_pmu_step = NV_RS_GP100_PMU_AUTO;
module_param(gp100_pmu_step, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_step, "With gp100_pmu_rtos=4 only, the stage 3 step: 0 = nothing sent (baseline with the tightened guard); 1 = PERF, VOLT device, rail and policy SETs; 2 = step 1, VOLT_LOAD and both rail voltage reads; 3 = step 2, THERM, CLK SETs and loads (VIN, effective average), VFE on, the rail limits and the VF curve read back; 4..8 = step 2 plus one group of NVIDIA's requests before its VOLT_LOAD, in its place: 4 the PMGR GPIO pin table, 5 unit 0x0c (needs image v2), 6 unit 0x06 (PG loading, high-priority queue), 7 the perfmon INIT, 8 all four; 9 = step 3 with the PMGR GPIO pin table; 10..12 = step 9, then the first operating point (step 3.4): 10 the clock counters, both rails and the frequency controllers off, 11 also one point at today's voltages with NVIDIA's first-point clocks, 12 also one 6.25 mV step up on both rails and back (the PWM guard then allows one duty step; pass gp100_pmu_vid_floor = snapshot code - 1 for the GPIO-VID step, else the step up is refused unsent); 13 = step 11 with read-only clock-area snapshots and a 4 s clock counter watch after the point (step 3.5a); 14 = step 13, then NVIDIA's point with the graphics clock at 1037000 kHz at today's voltages, watched, and back to the first point, watched (step 3.5c; no voltage rise allowed); 15 = step 10, then the ladder (stage 3.6): one of NVIDIA's own recorded operating points of this card at a time, from its first point up to rung gp100_pmu_point, each at NVIDIA's highest voltage for it (at most one 6.25 mV step above), voltage before clocks going up and clocks before voltage going down, watched until the graphics clock arrives; then held until unbind, remove or gp100_pmu_hold_s, and walked back down rung by rung (the guard window is gp100_pmu_pwm_cap and gp100_pmu_vid_floor as given, not tightened, and never past the card's outer limit: 0a 800 mV, 09 850 mV; or the card's built-in plan with gp100_pmu_perf); add 16 to send the PMGR SETs too; add 32, 64, 128, 256 to any step 1..15 for the pin table, unit 0x0c, unit 0x06, perfmon groups; add 512 for NVIDIA's own PMU idle counter writes (15 PMU registers, the values its driver writes on these cards) right before the perfmon INIT and right after its answer (no request; only with the perfmon INIT sent). Steps 1..15 need the private per-card image nvidia-rs/gp100-replay-<bus>.bin and refuse without it; the first unexpected reply stops the step; other values send none. Default: auto, which on a plain load (none of gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub given) means 4, 15, 1, 1 on a card whose private per-card image nvidia-rs/gp100-replay-<bus>.bin is installed and passes its checks, and 0, 0, 0, 0 (boot clocks) on any other; once any of the four is given, every one not given is 0 (gp100_pmu_rtos=0 alone switches the plan off)");
unsigned int nv_rs_gp100_pmu_step(void) { return gp100_pmu_step; }

static unsigned int gp100_pmu_point;
module_param(gp100_pmu_point, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_point, "With gp100_pmu_step=15 only, the top rung of the ladder: 0 = NVIDIA's first point (graphics clock 810000 kHz), n = the n-th of this card's recorded points by graphics clock (card 0a: 0..49, card 09: 0..46; 1 = 1037000 kHz on both); a rung past the end, or one whose voltage is above the guard window, is refused before anything is sent (default: 0)");
unsigned int nv_rs_gp100_pmu_point(void) { return gp100_pmu_point; }

static unsigned int gp100_pmu_hold_s = 90;
module_param(gp100_pmu_hold_s, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_hold_s, "With gp100_pmu_step=15 only, seconds the card stays at rung gp100_pmu_point after the bring-up before the driver walks it back down to the first point on its own (unbind or remove walks down sooner); 0 = walk down at once; at most 3600 (default: 90)");
unsigned int nv_rs_gp100_pmu_hold_s(void) { return gp100_pmu_hold_s; }

static unsigned int gp100_pmu_idle_s;
module_param(gp100_pmu_idle_s, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_idle_s, "With the card's built-in plan held (gp100_pmu_perf) only, seconds without work on any engine (GR busy, or any FIFO engine busy or switching context; read only) before the driver moves the card to NVIDIA's own idle point (rung 0, 405 MHz) through the application clock limit's checked move, and back to the plan's point (or the application clock limit's, the lower) as soon as work is seen, looking every 100 ms; 0 = off; at most 3600 (default: 0)");
unsigned int nv_rs_gp100_pmu_idle_s(void) { return gp100_pmu_idle_s; }
static unsigned int gp100_idle_wake_alloc = 1;
module_param(gp100_idle_wake_alloc, uint, 0400);
MODULE_PARM_DESC(gp100_idle_wake_alloc, "With gp100_pmu_idle_s only: 1 = a compute client starting on the card (an allocation of a channel group or a GPFIFO channel on it, as every CUDA context creation makes; nvidia-smi makes none) counts as work, like an engine seen busy: the idle time starts again and a card at the idle point goes back up at the next look; 0 = only the engines count (default: 1)");
unsigned int nv_rs_gp100_idle_wake_alloc(void) { return gp100_idle_wake_alloc; }
static unsigned int gp100_pwr_sensor;
module_param(gp100_pwr_sensor, uint, 0400);
MODULE_PARM_DESC(gp100_pwr_sensor, "Tesla P100 PCIe 16 GB (10de:15f8) only: read the board power from the board's two INA3221 power monitors on the PMGR I2C port the VBIOS names (bit-banged by the host; the only bytes ever sent are a device address and the pointer of a read-only register, never a configuration or data byte). 0 = off; 1 = check the port is quiet, read the sensors' IDs, configuration and every input once and log them, then leave the bus alone; 2 = the same, then read the two board inputs once a second so nvidia-smi shows power.draw. Refused (logged) on any other board, when the VBIOS tables are not the recorded P100 layout, when the PMU plan sends PMGR requests (gp100_pmu_rtos=3, or gp100_pmu_step with 16 added), when the port is not quiet, or when a sensor's IDs or configuration do not fit; polling stops at the first sign of another bus user or after 3 failed reads in a row (default: 0)");
unsigned int nv_rs_gp100_pwr_sensor(void) { return gp100_pwr_sensor; }
static unsigned int gp100_pmgr;
module_param(gp100_pmgr, uint, 0400);
MODULE_PARM_DESC(gp100_pmgr, "Tesla P100 with the card's built-in clock plan only (gp100_pmu_rtos=4 gp100_pmu_step=15 gp100_pmu_perf, the default plan included): board power from NVIDIA's own PMU firmware. Bit 0 (1) = send NVIDIA's five PMGR SETs (power sensors, channels and policies, from the card's private replay image) at their stock place in the plan, PMGR_LOAD once the card check passed and the plan's first point is set, 250 ms at that point with nothing sent, then while the plan holds one power status request a second for nvidia-smi power.draw (N/A outside 0..300 W), and the PMGR unload after the last point. Any answer that is not status 0, or none, and any PMU halt or guard trip once a PMGR request went out, stops PMGR for the module's life (logged); the plan goes on, a failed bring-up's retry runs without PMGR. Bit 1 (2, only with bit 0, so 3) = also send NVIDIA's THERM function 2 with body 1 right after PMGR_LOAD and with body 0 before the PMGR unload, as NVIDIA's driver does. Bits 2..4 (bisect, only with bit 0): 4 leaves out the policy SET (class 0x29), 8 also the monitor and channel SET (0x28; no power.draw then), 16 also the power device SET (0x27); a class only together with every later one, so 5, 13 or 29 (add 2 for THERM); PMGR_LOAD follows the SETs sent. No power limit is ever written. Turns gp100_pwr_sensor off (default: 0)");
unsigned int nv_rs_gp100_pmgr(void) { return gp100_pmgr; }

static unsigned int gp100_pwr_cap;
module_param(gp100_pwr_cap, uint, 0400);
MODULE_PARM_DESC(gp100_pwr_cap, "Tesla P100 with the card's built-in clock plan and gp100_pmgr's power reading only: 1 = keep the power limit nvidia-smi -pl sets (when below the 250 W default) on the host, through the application clock limit's own checked moves: the mean of the last 5 one-second readings above the limit lowers the highest clock point one point at a time (at most once per 5 s after the card arrived), never below 797 MHz (held there with one warning if the limit cannot be met) and never above the point -ac or the plan allows; 10 W below the limit for 20 s (120 s back into the point last left for being over) raises it one point; no reading for 3 s holds the point (never raised, one warning); -pl back to 250 W releases it. No register, voltage or power limit is written for it. 0 = the limit is stored and reported only (default: 0)");
unsigned int nv_rs_gp100_pwr_cap(void) { return gp100_pwr_cap; }

static unsigned int gp100_util;
module_param(gp100_util, uint, 0400);
MODULE_PARM_DESC(gp100_util, "Tesla P100 with the card's built-in clock plan only, and not with the perfmon INIT (gp100_pmu_step bit 256): 1 = utilization.gpu from the PMU's hardware idle counters, read by the host once a second (GR and copy engine busy counts over NVIDIA's reference counter), after the 15 counter writes NVIDIA's driver makes at every start; also answers nvidia-smi's GPUMON utilization samples. utilization.memory is unchanged. 0 = as before (default: 0)");
unsigned int nv_rs_gp100_util(void) { return gp100_util; }

static unsigned int gp100_thermal_c;
module_param(gp100_thermal_c, uint, 0400);
MODULE_PARM_DESC(gp100_thermal_c, "Tesla P100 with the card's built-in clock plan held: the host's thermal ceiling is always on: 3 one-second readings in a row of the GPU temperature (the sensor nvidia-smi shows) at or above the threshold move the card to the lowest clock limit point (the highest point at or below 797 MHz: 784 MHz on the card at 0a, 759 MHz at 09; idle may still drop it lower) through the application clock limit's checked move, released after 30 s with every reading 5 C or more under the threshold. The threshold is NVIDIA's GPU Slowdown Temp for the P100, 82 C; this parameter can only lower it, for a test: 50..82 = that value in C, anything else = 82 (default: 0, i.e. 82)");
unsigned int nv_rs_gp100_thermal_c(void) { return gp100_thermal_c; }

static unsigned int gp100_park_lock = 1;
module_param(gp100_park_lock, uint, 0400);
MODULE_PARM_DESC(gp100_park_lock, "Tesla P100 with the card's built-in clock plan held: 1 = the runtime thread waits for the RM API lock once a second (and for every sample of a clock move's watch) instead of only trying it, so the clock plan's tick, the power reading and power cap, utilization and the thermal ceiling's clock drop keep running while a client makes ioctls back to back; that thread then serves no request an ioctl could wait for (GR reset and HSHUB requests are answered -EOPNOTSUPP at once, as that thread answered them). 0 = only try the lock, as before (default: 1)");
unsigned int nv_rs_gp100_park_lock(void) { return gp100_park_lock; }

static unsigned int gp100_pmu_margin;
module_param(gp100_pmu_margin, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_margin, "With gp100_pmu_step=15 only, steps of 6.25 mV added to both voltage targets of every rung (0..3, default 0; more is refused). The guard window (gp100_pmu_pwm_cap, gp100_pmu_vid_floor) still bounds every target.");
unsigned int nv_rs_gp100_pmu_margin(void) { return gp100_pmu_margin; }

static unsigned int gp100_pmu_perf = NV_RS_GP100_PMU_AUTO;
module_param(gp100_pmu_perf, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_perf, "With gp100_pmu_step=15 only, each card's built-in plan instead of gp100_pmu_point: rung 0, then NVIDIA's under-load point (graphics clock 2531000 kHz) in one move (and NVIDIA's top point after it, see gp100_pmu_plan_top), voltage first, at NVIDIA's highest voltage for it plus two 6.25 mV steps (card 0a 762.5 mV, card 09 806.25 mV), and back to rung 0 in one move, clocks first; the guard window is computed per card from the highest stage's targets and never passes the card's outer limit (0a 800 mV, 09 850 mV; gp100_pmu_pwm_cap and gp100_pmu_vid_floor can only tighten it); a top that does not arrive goes straight back to rung 0. 0 = off (the ladder); 1 = the plan, held until unbind, remove, suspend or shutdown; 2 = the plan, held for gp100_pmu_hold_s; other values are refused and nothing is sent; a card without a plan sends nothing. Default: auto, which on a plain load (none of gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub given) means 4, 15, 1, 1 on a card whose private per-card image nvidia-rs/gp100-replay-<bus>.bin is installed and passes its checks, and 0, 0, 0, 0 (boot clocks) on any other; once any of the four is given, every one not given is 0 (gp100_pmu_rtos=0 alone switches the plan off)");
unsigned int nv_rs_gp100_pmu_perf(void) { return gp100_pmu_perf; }

static unsigned int gp100_pmu_plan_top;
module_param(gp100_pmu_plan_top, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_plan_top, "With gp100_pmu_perf only, how high the plan goes: 0 = stage 1 (2531000 kHz), then stage 2, NVIDIA's top point (graphics clock 2657000 kHz) in one more move, each target NVIDIA's highest voltage for it plus two 6.25 mV steps but at most the card's outer limit (card 0a 800 mV, card 09 843.75 mV); a stage 2 that does not arrive goes back to stage 1 and holds it; the guard window comes from stage 2; 1 = stage 1 only (the plan as first built); other values are refused and nothing is sent (default: 0)");
unsigned int nv_rs_gp100_pmu_plan_top(void) { return gp100_pmu_plan_top; }
static unsigned int gp100_pmu_sample = 1;
module_param(gp100_pmu_sample, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_sample, "While gp100_pmu_step=15 holds a rung (the plan or the ladder), about every 2 s and only when the RM API lock is free, read the graphics clock counter and both rails' sensed voltage from the PMU (read-only requests, nothing set); count, lowest, highest and last are noted at the end of the hold, and the first sample more than 0.2 % under the held clock is noted; a failed sample is counted, not retried, and never ends the hold. 0 = off (default: 1)");
unsigned int nv_rs_gp100_pmu_sample(void) { return gp100_pmu_sample; }
static unsigned int gp100_pmu_ctrl;
module_param(gp100_pmu_ctrl, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_ctrl, "Test mode, with gp100_pmu_perf only: 1 = once the plan holds its top stage, switch on NVIDIA's frequency controllers with NVIDIA's own two requests (CLK_LOAD feature 3 action 2, then action 2 with the master bit), and switch them off with NVIDIA's (action 0, then action 0 with the master bit) before the way down, waiting up to 1 s for both regulators to be back at the held targets; the guard window is NVIDIA's maximum under load, 850 mV on both regulators of both cards (also the outer limit of card 0a in this mode only), and a regulator below the held target trips; the plan's targets are unchanged; 0 = off; other values are refused and the controllers stay off (default: 0)");
unsigned int nv_rs_gp100_pmu_ctrl(void) { return gp100_pmu_ctrl; }
static unsigned int gp100_pmu_hub = NV_RS_GP100_PMU_AUTO;
module_param(gp100_pmu_hub, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_hub, "With gp100_pmu_perf only: 1 = once the plan's first point has arrived, raise the host clock divider at 0x137270 from 0x87100006 (405 MHz) to 0x87100003 (648 MHz) as NVIDIA's driver does during a load, only if it reads exactly 0x87100006, and write 0x87100006 back on every way out (the way down, a guard trip, a failed climb, teardown) if it still reads 0x87100003; 0 = off; other values are refused and nothing is written. Default: auto, which on a plain load (none of gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub given) means 4, 15, 1, 1 on a card whose private per-card image nvidia-rs/gp100-replay-<bus>.bin is installed and passes its checks, and 0, 0, 0, 0 (boot clocks) on any other; once any of the four is given, every one not given is 0 (gp100_pmu_rtos=0 alone switches the plan off)");
unsigned int nv_rs_gp100_pmu_hub(void) { return gp100_pmu_hub; }
static unsigned int gp100_pmu_guard_test;
module_param(gp100_pmu_guard_test, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_guard_test, "With gp100_pmu_rtos only, the voltage guard trip test: N > 0 makes the always-on guard, N ms after the RTOS CPU start, treat the unchanged PWM duty as out of window (cap one below the duty), so the whole trip runs: PMU stopped, the same PWM value written back and verified, the device latched as failed (default: 0, off)");
unsigned int nv_rs_gp100_pmu_guard_test(void) { return gp100_pmu_guard_test; }
static unsigned int gp100_pmu_guard_test_rail;
module_param(gp100_pmu_guard_test_rail, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_guard_test_rail, "With gp100_pmu_guard_test, which regulator's window the trip test tightens: 0 = the PWM duty cap one below the duty, 1 = the GPIO-VID code floor one above the code; both regulators are restored either way (default: 0)");
unsigned int nv_rs_gp100_pmu_guard_test_rail(void) { return gp100_pmu_guard_test_rail; }
static unsigned int gp100_pmu_guard_idle_ms;
module_param(gp100_pmu_guard_idle_ms, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_guard_idle_ms, "With gp100_pmu_idle_s only, the voltage guard's period (ms) while the card sits at the plan's idle point after a verified idle move, with no request that can move a clock or a rail in flight, the guard clean and no trip test pending; the guard goes back to 1 ms and completes a pass at 1 ms before any such request is sent (or the request is not sent); hold sampling (gp100_pmu_sample) pauses while the guard is slow; 0 = off, the guard always runs every 1 ms; 2 to 100, anything else is off (default: 0)");
unsigned int nv_rs_gp100_pmu_guard_idle_ms(void)
{
    if (gp100_pmu_guard_idle_ms != 0 && (gp100_pmu_guard_idle_ms < 2 || gp100_pmu_guard_idle_ms > 100)) {
        pr_warn_once("nvidia_rs: gp100_pmu_guard_idle_ms=%u is outside 2..100; it is off, the guard runs every 1 ms\n",
                     gp100_pmu_guard_idle_ms);
        return 0;
    }
    return gp100_pmu_guard_idle_ms;
}
static unsigned int gp100_pmu_pwm_cap;
module_param(gp100_pmu_pwm_cap, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_pwm_cap, "With gp100_pmu_rtos only, the highest PWM duty (0x2034c) the guard allows: 0 = the per-card table (62 on 0a, 68 on 09); never above 112 (1.0 V) whatever the value (default: 0)");
unsigned int nv_rs_gp100_pmu_pwm_cap(void) { return gp100_pmu_pwm_cap; }
static unsigned int gp100_pmu_vid_floor;
module_param(gp100_pmu_vid_floor, uint, 0400);
MODULE_PARM_DESC(gp100_pmu_vid_floor, "With gp100_pmu_rtos only, the lowest GPIO-VID code (highest voltage, 1.2 V - 6.25 mV x code) the guard allows: 0 = the code at arm minus 3; never below 32 (1.0 V) whatever the value (default: 0)");
unsigned int nv_rs_gp100_pmu_vid_floor(void) { return gp100_pmu_vid_floor; }
static bool live_pci_irq = true;
module_param(live_pci_irq, bool, 0444);
MODULE_PARM_DESC(live_pci_irq, "Storm-guarded PCI IRQ arming in LiveEngine (default on; pass 0 to disable)");
bool nv_rs_live_pci_irq(void) { return live_pci_irq; }
static unsigned int v100_hbm_ndiv = 0;
static atomic_t v100_hbm_ndiv_gen = ATOMIC_INIT(0);
static int v100_hbm_ndiv_set(const char *val, const struct kernel_param *kp)
{
    int ret = param_set_uint(val, kp);
    if (ret == 0) {
        smp_wmb();
        atomic_inc(&v100_hbm_ndiv_gen);
    }
    return ret;
}
static const struct kernel_param_ops v100_hbm_ndiv_ops = {
    .set = v100_hbm_ndiv_set,
    .get = param_get_uint,
};
module_param_cb(v100_hbm_ndiv, &v100_hbm_ndiv_ops, &v100_hbm_ndiv, 0644);
MODULE_PARM_DESC(v100_hbm_ndiv, "Live GV100/V100 HBM2 PLL NDIV target (runtime-writable via sysfs; default 0=stock 877.5MHz safe across all silicon bins; opt-in 82=1107MHz V100S +26%, 80=1080MHz +23%, 78=1053MHz +20%, 67=905MHz)");
u32 nv_rs_v100_hbm_ndiv(void) { return READ_ONCE(v100_hbm_ndiv); }
u32 nv_rs_v100_hbm_ndiv_gen(void)
{
    u32 gen = (u32)atomic_read(&v100_hbm_ndiv_gen);
    smp_rmb();
    return gen;
}
static char v100_hbm_ndiv_map[256] = "";
static atomic_t v100_hbm_ndiv_map_gen = ATOMIC_INIT(0);
static int v100_hbm_ndiv_map_set(const char *val, const struct kernel_param *kp)
{
    int ret = param_set_copystring(val, kp);
    if (ret == 0) {
        smp_wmb();
        atomic_inc(&v100_hbm_ndiv_map_gen);
    }
    return ret;
}
static const struct kernel_param_ops v100_hbm_ndiv_map_ops = {
    .set = v100_hbm_ndiv_map_set,
    .get = param_get_string,
};
static struct kparam_string v100_hbm_ndiv_map_kps = {
    .maxlen = sizeof(v100_hbm_ndiv_map),
    .string = v100_hbm_ndiv_map,
};
module_param_cb(v100_hbm_ndiv_map, &v100_hbm_ndiv_map_ops, &v100_hbm_ndiv_map_kps, 0644);
MODULE_PARM_DESC(v100_hbm_ndiv_map, "Optional per-PCI-BDF GV100 HBM2 NDIV overrides, e.g. '0000:81:00.0=67,82:00.0=82' (runtime-writable via sysfs)");
u32 nv_rs_v100_hbm_ndiv_map_gen(void)
{
    u32 gen = (u32)atomic_read(&v100_hbm_ndiv_map_gen);
    smp_rmb();
    return gen;
}
size_t nv_rs_v100_hbm_ndiv_map_copy(u8 *out, size_t cap)
{
    size_t n;
    if (!out || !cap)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(v100_hbm_ndiv_map, sizeof(v100_hbm_ndiv_map));
    if (n > cap)
        n = cap;
    memcpy(out, v100_hbm_ndiv_map, n);
    kernel_param_unlock(THIS_MODULE);
    return n;
}
void nv_rs_hbm_clock_log(u32 from_khz, u32 to_khz, u32 from_ndiv, u32 to_ndiv, u32 lock_us)
{
    pr_info("nvidia_rs: GV100 HBM2 clock unlocked: %u.%u MHz -> %u.%u MHz (NDIV %u -> %u, locked in %u us)\n",
            from_khz / 1000, (from_khz % 1000) / 100,
            to_khz / 1000, (to_khz % 1000) / 100,
            from_ndiv, to_ndiv, lock_us);
}
static unsigned int p100_hbm_ndiv = 0;
module_param(p100_hbm_ndiv, uint, 0644);
MODULE_PARM_DESC(p100_hbm_ndiv, "Opt-in GP100 (Tesla P100 / CMP 100-100) HBM2 PLL NDIV target (default 0=stock 715.5MHz; range 45..66 at 13.5MHz/step; restored on teardown, #1 #170)");
u32 nv_rs_p100_hbm_ndiv(void) { return READ_ONCE(p100_hbm_ndiv); }
static char p100_hbm_ndiv_map[256] = "";
module_param_string(p100_hbm_ndiv_map, p100_hbm_ndiv_map, sizeof(p100_hbm_ndiv_map), 0644);
MODULE_PARM_DESC(p100_hbm_ndiv_map, "Optional per-PCI-BDF GP100 HBM2 NDIV overrides, e.g. '0000:01:00.0=58,02:00.0=0' (runtime-writable via sysfs, #1 #170)");
size_t nv_rs_p100_hbm_ndiv_map_copy(u8 *out, size_t cap)
{
    size_t n;
    size_t i;
    if (!out || !cap)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(p100_hbm_ndiv_map, sizeof(p100_hbm_ndiv_map));
    if (n > cap)
        n = cap;
    for (i = 0; i < n; i++) {
        WRITE_ONCE(out[i], (u8)p100_hbm_ndiv_map[i]);
        barrier();
    }
    kernel_param_unlock(THIS_MODULE);
    return n;
}
static unsigned int ga100_hbm_ndiv = 0;
module_param(ga100_hbm_ndiv, uint, 0644);
MODULE_PARM_DESC(ga100_hbm_ndiv, "Opt-in GA100 (A100 / CMP 170HX) HBM2e PLL NDIV target (default 0=leave the device clock unchanged; requires unlocked PLM WRITE_L0; range 30..80 at 27MHz/step; restored on teardown, #170)");
u32 nv_rs_ga100_hbm_ndiv(void) { return READ_ONCE(ga100_hbm_ndiv); }
static char ga100_hbm_ndiv_map[256] = "";
module_param_string(ga100_hbm_ndiv_map, ga100_hbm_ndiv_map, sizeof(ga100_hbm_ndiv_map), 0644);
MODULE_PARM_DESC(ga100_hbm_ndiv_map, "Optional per-PCI-BDF GA100 HBM2e NDIV overrides, e.g. '0000:01:00.0=70,02:00.0=0' (runtime-writable via sysfs, #170)");
size_t nv_rs_ga100_hbm_ndiv_map_copy(u8 *out, size_t cap)
{
    size_t n;
    size_t i;
    if (!out || !cap)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(ga100_hbm_ndiv_map, sizeof(ga100_hbm_ndiv_map));
    if (n > cap)
        n = cap;
    for (i = 0; i < n; i++) {
        WRITE_ONCE(out[i], (u8)ga100_hbm_ndiv_map[i]);
        barrier();
    }
    kernel_param_unlock(THIS_MODULE);
    return n;
}
void nv_rs_hbm_clock_arch_log(u32 arch_id, u32 from_khz, u32 to_khz, u32 from_ndiv, u32 to_ndiv, u32 lock_us)
{
    const char *name = (arch_id == 1) ? "GP100 HBM2" : (arch_id == 3) ? "GA100 HBM2e" : "GV100 HBM2";
    pr_info("nvidia_rs: %s clock tuned: %u.%u MHz -> %u.%u MHz (NDIV %u -> %u, locked in %u us)\n",
            name,
            from_khz / 1000, (from_khz % 1000) / 100,
            to_khz / 1000, (to_khz % 1000) / 100,
            from_ndiv, to_ndiv, lock_us);
}
/* One rate-limited line per fault class seen on the GP100 polled interrupt path, in a fixed
 * greppable format ("nvidia_rs: Xid-like <kind> <bdf> ..."). Each pr_warn_ratelimited call site
 * has its own rate-limit state, so one noisy class does not hide another. */
void nv_rs_xid_like_log(struct nv_rs_pci *pci, u32 kind, u32 a, u32 b, u32 c, u32 d, u32 e, u32 f)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    const char *bdf = device ? dev_name(device) : "?";

    switch (kind) {
    case 1:
        pr_warn_ratelimited("nvidia_rs: Xid-like pbdma %s unit=%u intr0=0x%08x intr1=0x%08x "
                            "chid=%u subc=%u mthd=0x%04x data=0x%08x\n",
                            bdf, a, b, c, d, (e >> 16) & 7, e & 0x3ffc, f);
        break;
    case 2:
        pr_warn_ratelimited("nvidia_rs: Xid-like mmu %s unit=%u inst=0x%08x va=0x%08x%08x "
                            "type=0x%08x\n",
                            bdf, a, b, c, d, e);
        break;
    case 3:
        pr_warn_ratelimited("nvidia_rs: Xid-like gr %s intr=0x%08x trap=0x%08x code=0x%08x "
                            "subc=%u mthd=0x%04x data=0x%08x inst=0x%08x\n",
                            bdf, a, b, c, (d >> 16) & 7, d & 0x3ffc, e, f);
        break;
    default: {
        /* One rate-limit state for both forms, as pr_warn_ratelimited had. With SCHED_ERROR
         * (intr bit 8): c = 0x254c (code in bits 7:0, 0x0a CTXSW_TIMEOUT), d = GR engine
         * status 0x2640, e = TSG_PREEMPT 0x2634, f = 0x262c. Field meanings: nouveau
         * gf100_fifo_intr_sched, gk104_engn_status, gf100_runl_preempt_pending. */
        static DEFINE_RATELIMIT_STATE(fifo_rs, DEFAULT_RATELIMIT_INTERVAL, DEFAULT_RATELIMIT_BURST);

        if (!__ratelimit(&fifo_rs))
            break;
        if (a & 0x100)
            pr_warn("nvidia_rs: Xid-like fifo %s intr=0x%08x all=0x%08x sched_error=0x%02x "
                    "gr_status=0x%08x (busy=%u chsw=%u save=%u load=%u id=%s%u next=%s%u) "
                    "preempt=0x%08x pending=%u sched_disable=0x%08x\n",
                    bdf, a, b, c & 0xff, d, !!(d & 0x80000000), !!(d & 0x8000),
                    !!(d & 0x4000), !!(d & 0x2000), (d & 0x1000) ? "tsg" : "ch", d & 0xfff,
                    (d & 0x10000000) ? "tsg" : "ch", (d >> 16) & 0xfff, e,
                    !!(e & 0x100000), f);
        else
            pr_warn("nvidia_rs: Xid-like fifo %s intr=0x%08x all=0x%08x\n", bdf, a, b);
        break;
    }
    }
}
void nv_rs_gp100_power_limit_log(u32 gpu_id, u32 limit_mw)
{
    if (gp100_pwr_cap)
        pr_info_ratelimited("nvidia_rs: GP100 gpu 0x%x power limit %u.%03u W stored; with the clock plan "
                            "and gp100_pmgr's reading the host keeps it through the clock points (gp100_pwr_cap)\n",
                            gpu_id, limit_mw / 1000, limit_mw % 1000);
    else
        pr_info_ratelimited("nvidia_rs: GP100 gpu 0x%x power limit %u.%03u W stored, not enforced "
                            "(no power control on GP100; gp100_pwr_cap=1 keeps it on the host)\n",
                            gpu_id, limit_mw / 1000, limit_mw % 1000);
}
/* GP100 board power sensor (gp100_power.rs, nv_rs_core::gpu::gp100_power_sensor). kind: 0 the
 * layout found, 1 a refusal (a = stage, b = code, c, d detail), 2 the port watch, 3 one sensor's
 * IDs, 4 one input's reading, 5 the board power at the probe, 6 polling started, 7 polling stopped. */
void nv_rs_gp100_pwr_log(struct nv_rs_pci *pci, u32 kind, u32 a, u32 b, u32 c, u32 d, u32 e, u32 f)
{
    static const char *const vbios[] = {
        "?", "a VBIOS byte could not be read", "no BIT P v2 token", "the DCB is not 4.1",
        "the CCB is not v4.1 or names no I2C port below 10", "the external device table is not v4.0",
        "the power sensor table is not v2.0", "not exactly two I2C power sensors",
        "a power sensor is not an INA3221", "the sensor addresses are not two of 0x40..0x43 on one bus",
        "the power topology table is not the recorded P100 shape",
        "a board input has no shunt or one outside 0.25..16 mOhm",
    };
    struct device *dev;
    if (!pci)
        return;
    dev = nv_rs_pci_device(pci);
    switch (kind) {
    case 0:
        dev_info(dev, "GP100 power sensor: the VBIOS places INA3221 power monitors at 0x%02x and 0x%02x on PMGR I2C port %u; board power = sensor 0x%02x input %u + sensor 0x%02x input %u + %u mA (NVIDIA's channel 0)\n",
                 b >> 8, b & 0xff, a, (c >> 24) & 0xff, ((c >> 16) & 0xff) + 1, (c >> 8) & 0xff,
                 (c & 0xff) + 1, d);
        break;
    case 1:
        switch (a) {
        case 1:
            dev_warn(dev, "GP100 power sensor off: gp100_pwr_sensor=%u is not 0, 1 or 2\n", b);
            break;
        case 2:
            dev_info(dev, "GP100 power sensor off: this board is %04x:%04x, not a Tesla P100 PCIe 16 GB (10de:15f8)\n",
                     b >> 16, b & 0xffff);
            break;
        case 3:
            dev_warn(dev, "GP100 power sensor off: the PMU plan sends PMGR requests (gp100_pmu_rtos=%u gp100_pmu_step=%u gp100_pmgr=%u), so NVIDIA's firmware may use the sensor's I2C port\n",
                     b, c, d);
            break;
        case 4:
            dev_warn(dev, "GP100 power sensor off: %s (VBIOS reason %u)\n",
                     b < ARRAY_SIZE(vbios) ? vbios[b] : "?", b);
            break;
        case 5:
            dev_warn(dev, "GP100 power sensor off: I2C port %u was not quiet before anything was written (override 0x%08x, CNTL 0x%08x; %u of %u samples showed activity, a low line or a busy controller; 0 samples = a register read failed)\n",
                     b, c, d, f, e);
            break;
        case 6:
            dev_warn(dev, "GP100 power sensor: no polling: %s (sensor 0x%02x, value 0x%04x); no configuration was written\n",
                     b >> 4 == 1 ? "the sensor did not answer with TI INA3221 IDs" :
                     b >> 4 == 2 ? "its configuration does not convert the board input continuously" :
                     "the board power read was not believable (not 12 V, or above 350 W)",
                     c, d);
            break;
        default:
            dev_warn(dev, "GP100 power sensor off: stage %u reason %u\n", a, b);
            break;
        }
        break;
    case 2:
        dev_info(dev, "GP100 power sensor: port %u quiet before the first write: override 0x%08x, CNTL 0x%08x, %u samples; 0x%x = 0x%08x (bit 4 clear: host writes likely blocked)\n",
                 a, b, c, d, 0xd7a0 + 4 * a, e);
        break;
    case 3:
        dev_info(dev, "GP100 power sensor: 0x%02x: manufacturer 0x%04x, die 0x%04x%s, configuration 0x%04x%s (bus error %u)\n",
                 a & 0xff, b >> 16, b & 0xffff,
                 b == 0x54493220 ? " (TI INA3221)" : " (not an INA3221: nothing more is read from it)", c,
                 (c & 7) == 7 ? " (continuous shunt and bus)" : " (NOT continuous shunt and bus)", d);
        if (d == 6)
            dev_warn(dev, "GP100 power sensor: 0x%02x: the port did not follow the override register: read back 0x%08x after writing 7 (enable, both lines released), 0x%08x after writing 5 (START: SDA low); bit 2 = enable taken, bit 5 = SDA in\n",
                     a & 0xff, e, f);
        break;
    case 4:
        dev_info(dev, "GP100 power sensor: 0x%02x input %u: bus %u.%03u V, shunt %d uV over %u.%03u mOhm = %u mA, %u.%03u W%s\n",
                 (a >> 8) & 0xff, (a & 0xff) + 1, c / 1000, c % 1000, (int)d, b / 256, (b % 256) * 1000 / 256,
                 e, f / 1000, f % 1000, (a & 0x10000) ? " (board input)" : "");
        break;
    case 5:
        if (a)
            dev_info(dev, "GP100 power sensor: board power %u.%03u W%s\n", a / 1000, a % 1000,
                     b == 1 ? "; gp100_pwr_sensor=1, so the bus is left alone from now on" : "");
        else
            dev_info(dev, "GP100 power sensor: board power not available from this probe\n");
        break;
    case 6:
        dev_info(dev, "GP100 power sensor: polling the two board inputs once a second (4 reads); nvidia-smi power.draw follows\n");
        break;
    case 7:
        dev_warn(dev, "GP100 power sensor: polling stopped (reason 0x%x after %u good and %u failed reads); power.draw is N/A from now on\n",
                 a, b, c);
        break;
    default:
        break;
    }
}
void nv_rs_hbm_clock_backoff_log(u32 from_khz, u32 to_khz, u32 from_ndiv, u32 to_ndiv,
                                 u32 lock_us, u32 reason_mask)
{
    char reasons[96];
    int pos = 0;

    reasons[0] = '\0';
    if (reason_mask & (1u << 1))
        pos += scnprintf(reasons + pos, sizeof(reasons) - pos, "%sFBPA DRAM ECC DBE",
                         pos ? ", " : "");
    if (reason_mask & (1u << 0))
        pos += scnprintf(reasons + pos, sizeof(reasons) - pos, "%sFBPA DRAM ECC SBE",
                         pos ? ", " : "");
    if (reason_mask & (1u << 2))
        pos += scnprintf(reasons + pos, sizeof(reasons) - pos, "%sCE scrub timeout",
                         pos ? ", " : "");
    if (reason_mask & (1u << 3))
        pos += scnprintf(reasons + pos, sizeof(reasons) - pos, "%sECC poison Xid",
                         pos ? ", " : "");
    if (pos == 0)
        scnprintf(reasons, sizeof(reasons), "unknown (0x%x)", reason_mask);

    pr_warn("nvidia_rs: GV100 HBM2 adaptive backoff: %u.%u MHz -> %u.%u MHz (NDIV %u -> %u, locked in %u us, reason: %s)\n",
            from_khz / 1000, (from_khz % 1000) / 100,
            to_khz / 1000, (to_khz % 1000) / 100,
            from_ndiv, to_ndiv, lock_us, reasons);
}
/*
 * Every GV100 HBM2 session outcome other than a verified unlock, which the two functions above
 * report. outcome is HbmOutcome and fault_kind is HbmSurveyFaultKind from hbm_clock.rs; the
 * fault triple is only meaningful for a failed survey. current_khz is 0 when the live clock is
 * unknown.
 */
void nv_rs_hbm_clock_outcome_log(u32 outcome, u32 requested_ndiv, u32 current_khz,
                                 u32 fault_kind, u32 fault_fbpa, u32 fault_value)
{
    char fault[80];
    u32 mhz = current_khz / 1000, mhz_tenth = (current_khz % 1000) / 100;

    switch (fault_kind) {
    case 1:
        scnprintf(fault, sizeof(fault), "PMC_BOOT_0 read 0x%08x, not GV100", fault_value);
        break;
    case 2:
        scnprintf(fault, sizeof(fault), "FBPA %u PLL config unreadable (0x%08x)",
                  fault_fbpa, fault_value);
        break;
    case 3:
        scnprintf(fault, sizeof(fault), "FBPA %u PLL coefficient unreadable (0x%08x)",
                  fault_fbpa, fault_value);
        break;
    case 4:
        scnprintf(fault, sizeof(fault), "FBPA %u PLL not locked (config 0x%08x)",
                  fault_fbpa, fault_value);
        break;
    case 5:
        scnprintf(fault, sizeof(fault), "FBPA %u PLL coefficient 0x%08x differs from the first enabled FBPA",
                  fault_fbpa, fault_value);
        break;
    case 6:
        scnprintf(fault, sizeof(fault), "FBPA count 0x2243c unusable (0x%08x)", fault_value);
        break;
    case 7:
        scnprintf(fault, sizeof(fault), "FBIO floorsweep fuse 0x21c14 unusable (0x%08x)",
                  fault_value);
        break;
    default:
        scnprintf(fault, sizeof(fault), "unknown fault %u", fault_kind);
        break;
    }

    switch (outcome) {
    case 0:
        pr_info("nvidia_rs: GV100 HBM2 clock: left at %u.%u MHz (v100_hbm_ndiv=0)\n",
                mhz, mhz_tenth);
        break;
    case 1:
        pr_warn("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u not applied, PLL is not at a stock coefficient; left at %u.%u MHz\n",
                requested_ndiv, mhz, mhz_tenth);
        break;
    case 2:
        pr_info("nvidia_rs: GV100 HBM2 clock: already at %u.%u MHz, v100_hbm_ndiv=%u needs no change\n",
                mhz, mhz_tenth, requested_ndiv);
        break;
    case 4:
        if (requested_ndiv)
            pr_warn("nvidia_rs: GV100 HBM2 clock: survey failed (%s); target coefficient not written, v100_hbm_ndiv=%u ignored until the next bring-up\n",
                    fault, requested_ndiv);
        else
            pr_info("nvidia_rs: GV100 HBM2 clock: survey failed (%s); target coefficient not written, v100_hbm_ndiv writes are ignored until the next bring-up\n",
                    fault);
        break;
    case 5:
        pr_warn("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u did not lock or read back; rolled back to %u.%u MHz, further changes ignored until the next bring-up\n",
                requested_ndiv, mhz, mhz_tenth);
        break;
    case 6:
        pr_err("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u failed and the rollback could not be verified; live HBM2 clock unknown, further changes ignored until the next bring-up\n",
               requested_ndiv);
        break;
    case 7:
        pr_warn("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u ignored, an earlier survey or lock failure disabled HBM2 clock changes until the next bring-up\n",
                requested_ndiv);
        break;
    case 8:
        pr_err("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u did not lock or read back and was rolled back, but the survey after the rollback failed (%s); live HBM2 clock unknown, further changes ignored until the next bring-up\n",
               requested_ndiv, fault);
        break;
    case 9:
        pr_warn("nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=%u not applied (%s); left at %u.%u MHz\n",
                requested_ndiv, fault, mhz, mhz_tenth);
        break;
    default:
        pr_warn("nvidia_rs: GV100 HBM2 clock: unexpected outcome %u (v100_hbm_ndiv=%u)\n",
                outcome, requested_ndiv);
        break;
    }
}
static unsigned int v100_p0_gpc_ndiv = 190;
module_param(v100_p0_gpc_ndiv, uint, 0644);
MODULE_PARM_DESC(v100_p0_gpc_ndiv, "Live GV100/V100 dynamic P0 NAFLL GPC NDIV target (runtime-writable via sysfs; default 190=1425MHz w/ PMU VOLT V/F scaling, auto-caps to 172=1290MHz if VOLT HS scaling unavailable; 204=1530MHz; 0=boot 555MHz)");
u32 nv_rs_v100_p0_gpc_ndiv(void) { return READ_ONCE(v100_p0_gpc_ndiv); }
static char v100_p0_gpc_ndiv_map[256] = "";
module_param_string(v100_p0_gpc_ndiv_map, v100_p0_gpc_ndiv_map, sizeof(v100_p0_gpc_ndiv_map), 0644);
MODULE_PARM_DESC(v100_p0_gpc_ndiv_map, "Optional per-PCI-BDF GV100 P0 GPC NDIV overrides, e.g. '0000:81:00.0=172,82:00.0=190' (runtime-writable via sysfs)");
size_t nv_rs_v100_p0_gpc_ndiv_map_copy(u8 *out, size_t cap)
{
    size_t n;
    if (!out || !cap)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(v100_p0_gpc_ndiv_map, sizeof(v100_p0_gpc_ndiv_map));
    if (n > cap)
        n = cap;
    memcpy(out, v100_p0_gpc_ndiv_map, n);
    kernel_param_unlock(THIS_MODULE);
    return n;
}
static unsigned int v100_p0_volt_uv = 0;
module_param(v100_p0_volt_uv, uint, 0444);
MODULE_PARM_DESC(v100_p0_volt_uv, "Live GV100/V100 PMU VOLT LOGIC rail target voltage in uV (0=auto V/F curve, clamped to [800000, 1050000] uV)");
u32 nv_rs_v100_p0_volt_uv(void) {
    if (v100_p0_volt_uv == 0)
        return 0;
    if (v100_p0_volt_uv < 800000u)
        return 800000u;
    if (v100_p0_volt_uv > 1050000u)
        return 1050000u;
    return v100_p0_volt_uv;
}
/* #136: live board power + `nvidia-smi -pl` on GV100 boards whose PMU PMGR groups are
 * otherwise never populated (seen on SXM2-to-PCIe adapter boards). Builds the nine
 * PERF/PMGR board-object groups from the card's own VBIOS, sends them to the PMU, then
 * reads power through the PWR_DEVICE status copy-out. Opt-in: the field mappings are
 * observed on one card, not yet REA-confirmed. */
static bool v100_pmu_power = false;
module_param(v100_pmu_power, bool, 0444);
MODULE_PARM_DESC(v100_pmu_power, "GV100: force PMU PERF/PMGR groups from VBIOS for live board power even when INA3221 is present (#136/#484; automatic fallback when INA3221 is absent)");
bool nv_rs_v100_pmu_power(void) { return v100_pmu_power; }
void nv_rs_pmu_power_log(u32 gpu_id, u32 stage, u32 a, u32 b, u32 c)
{
    pr_info("nvidia_rs: GV100 PMU power gpu=0x%08x stage=%u a=0x%x b=0x%x c=0x%x\n",
            gpu_id, stage, a, b, c);
}
static unsigned int force_pcie_gen = 0;
module_param(force_pcie_gen, uint, 0644);
MODULE_PARM_DESC(force_pcie_gen, "Opt-in PCIe link-speed override (0=untouched default, 2=Gen2 5GT/s, 3=Gen3 8GT/s, 4=Gen4 16GT/s for CMP/P10x/legacy hosts, #168)");
u32 nv_rs_force_pcie_gen(void) { return READ_ONCE(force_pcie_gen); }
static char force_pcie_gen_map[256] = "";
module_param_string(force_pcie_gen_map, force_pcie_gen_map, sizeof(force_pcie_gen_map), 0644);
MODULE_PARM_DESC(force_pcie_gen_map, "Optional per-PCI-BDF PCIe link-speed overrides, e.g. '0000:01:00.0=2,02:00.0=3' (0 disables on that BDF, #168)");
size_t nv_rs_force_pcie_gen_map_copy(u8 *out, size_t cap)
{
    size_t n, i;
    if (!out || cap == 0)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(force_pcie_gen_map, sizeof(force_pcie_gen_map));
    if (n > cap)
        n = cap;
    for (i = 0; i < n; i++)
        out[i] = (u8)force_pcie_gen_map[i];
    kernel_param_unlock(THIS_MODULE);
    return n;
}
u32 nv_rs_pci_upstream_max_gen(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev, *bridge;
    u32 lnkcap = 0;
    if (!device)
        return 0;
    pdev = to_pci_dev(device);
    bridge = pci_upstream_bridge(pdev);
    if (!bridge || !pci_is_pcie(bridge))
        return 0;
    if (pcie_capability_read_dword(bridge, PCI_EXP_LNKCAP, &lnkcap) != 0)
        return 0;
    return lnkcap & PCI_EXP_LNKCAP_SLS;
}
u32 nv_rs_pci_upstream_get_target_gen(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev, *bridge;
    u16 lnkctl2 = 0;
    if (!device)
        return 0;
    pdev = to_pci_dev(device);
    bridge = pci_upstream_bridge(pdev);
    if (!bridge || !pci_is_pcie(bridge))
        return 0;
    if (pcie_capability_read_word(bridge, PCI_EXP_LNKCTL2, &lnkctl2) != 0)
        return 0;
    return lnkctl2 & PCI_EXP_LNKCTL2_TLS;
}
int nv_rs_pci_upstream_set_target_gen(struct nv_rs_pci *pci, u32 target_gen)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev, *bridge;
    u32 lnkcap = 0, max_gen;
    u16 lnkctl2 = 0;
    if (!device || target_gen < 1 || target_gen > 5)
        return -EINVAL;
    pdev = to_pci_dev(device);
    bridge = pci_upstream_bridge(pdev);
    if (!bridge || !pci_is_pcie(bridge))
        return 0;
    if (pcie_capability_read_dword(bridge, PCI_EXP_LNKCAP, &lnkcap) != 0)
        return 0;
    max_gen = lnkcap & PCI_EXP_LNKCAP_SLS;
    if (max_gen == 0 || target_gen > max_gen)
        return -EINVAL;
    if (pcie_capability_read_word(bridge, PCI_EXP_LNKCTL2, &lnkctl2) != 0)
        return 0;
    lnkctl2 = (u16)((lnkctl2 & ~PCI_EXP_LNKCTL2_TLS) | (target_gen & PCI_EXP_LNKCTL2_TLS));
    return pcie_capability_write_word(bridge, PCI_EXP_LNKCTL2, lnkctl2);
}
/* Read-only PCIe link words for NV2080_CTRL_BUS_INFO (GP100 reporting): the GPU's Link
 * Capabilities and Link Control|Status dwords, and the same two of the root port above it
 * (the port on the root bus, as RM's gpuClData.rootPort). A word that cannot be read is 0,
 * which is what RM's kbifControlGetPCIEInfo answers on a failed config read. Returns 0 if
 * the GPU's own link words were read, -ENODEV otherwise. Nothing is written. */
int nv_rs_pci_link_words(struct nv_rs_pci *pci, u32 *gpu_cap, u32 *gpu_ctl_sta,
                         u32 *root_cap, u32 *root_ctl_sta)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev, *port;
    if (!gpu_cap || !gpu_ctl_sta || !root_cap || !root_ctl_sta)
        return -EINVAL;
    *gpu_cap = *gpu_ctl_sta = *root_cap = *root_ctl_sta = 0;
    if (!device || nv_rs_pci_is_removed(pci))
        return -ENODEV;
    pdev = to_pci_dev(device);
    if (!pci_is_pcie(pdev))
        return -ENODEV;
    if (pcie_capability_read_dword(pdev, PCI_EXP_LNKCAP, gpu_cap) != 0 ||
        pcie_capability_read_dword(pdev, PCI_EXP_LNKCTL, gpu_ctl_sta) != 0) {
        *gpu_cap = *gpu_ctl_sta = 0;
        return -ENODEV;
    }
    for (port = pci_upstream_bridge(pdev); port; port = pci_upstream_bridge(port)) {
        if (pci_is_pcie(port) && pci_pcie_type(port) == PCI_EXP_TYPE_ROOT_PORT) {
            if (pcie_capability_read_dword(port, PCI_EXP_LNKCAP, root_cap) != 0)
                *root_cap = 0;
            if (pcie_capability_read_dword(port, PCI_EXP_LNKCTL, root_ctl_sta) != 0)
                *root_ctl_sta = 0;
            break;
        }
    }
    return 0;
}
static unsigned int gm107_clocks = 1;
module_param(gm107_clocks, uint, 0644);
MODULE_PARM_DESC(gm107_clocks, "GM107 (Tesla M10): raise voltage and core/PLL clocks to the stock P0 values at bring-up (1=default, 0=leave boot clocks)");
u32 nv_rs_gm107_clocks(void) { return READ_ONCE(gm107_clocks); }
static unsigned int gm107_mclk = 1;
module_param(gm107_mclk, uint, 0644);
MODULE_PARM_DESC(gm107_mclk, "GM107 (Tesla M10): boot the PMU and switch the memory clock to stock P0 at bring-up (1=default, 0=leave the boot clock, about 1/6 of the bandwidth)");
u32 nv_rs_gm107_mclk(void) { return READ_ONCE(gm107_mclk); }
static unsigned int gm107_start_n = 37;
module_param(gm107_start_n, uint, 0644);
MODULE_PARM_DESC(gm107_start_n, "GM107 (Tesla M10): core clock multiplier at bring-up, MHz = N * 1032 / 37 (37=default, stock P0; range 20-47, clamped). There is no power cap on GM107: above 37, watch gm107_temp");
u32 nv_rs_gm107_start_n(void) { return clamp(READ_ONCE(gm107_start_n), 20U, 47U); }
static bool idle_pstate = false;
module_param(idle_pstate, bool, 0644);
MODULE_PARM_DESC(idle_pstate, "Opt-in built-in headless idle P-state power governor (default 0; 1 steps GPC to low-power idle after idle_pstate_delay_s, #169)");
bool nv_rs_idle_pstate(void) { return READ_ONCE(idle_pstate); }
static unsigned int idle_pstate_delay_s = 5;
module_param(idle_pstate_delay_s, uint, 0644);
MODULE_PARM_DESC(idle_pstate_delay_s, "Consecutive idle seconds before idle_pstate steps down clocks (default 5, #169)");
u32 nv_rs_idle_pstate_delay_s(void) { return READ_ONCE(idle_pstate_delay_s); }
static unsigned int idle_pstate_gpc_khz = 0;
module_param(idle_pstate_gpc_khz, uint, 0644);
MODULE_PARM_DESC(idle_pstate_gpc_khz, "Explicit idle GPC clock floor in kHz for idle_pstate=1 (0=safe 555 MHz arch default, #169)");
u32 nv_rs_idle_pstate_gpc_khz(void) { return READ_ONCE(idle_pstate_gpc_khz); }
static unsigned int pascal_tlb_ack = 1;
module_param(pascal_tlb_ack, uint, 0400);
MODULE_PARM_DESC(pascal_tlb_ack, "Pascal only, the GPU TLB invalidate of client address spaces (UVM channel registration and mappings, RM default mappings): 1 = wait for room in the MMU PRI FIFO before the invalidate and for PRI_FIFO_EMPTY set after it, as nouveau does, then the bus flush; 0 = the legacy wait for that bit clear, which an idle MMU never shows, so each invalidate waits out 10000 register reads and is reported failed (default: 1)");
u32 nv_rs_pascal_tlb_ack(void) { return READ_ONCE(pascal_tlb_ack); }
static unsigned int vram_limit_mb = 0;
module_param(vram_limit_mb, uint, 0444);
MODULE_PARM_DESC(vram_limit_mb, "Opt-in downward VRAM ceiling in MiB (0=full detected hardware VRAM; clamps unlocked CMP/bad-upper-HBM boards safely, #174)");
u32 nv_rs_vram_limit_mb(void) { return vram_limit_mb; }
static char vram_limit_mb_map[256] = "";
module_param_string(vram_limit_mb_map, vram_limit_mb_map, sizeof(vram_limit_mb_map), 0444);
MODULE_PARM_DESC(vram_limit_mb_map, "Optional per-PCI-BDF downward VRAM ceiling in MiB, e.g. '0000:41:00.0=40960,42:00.0=0' (0=full detected hardware VRAM, #174)");
size_t nv_rs_vram_limit_mb_map_copy(u8 *out, size_t cap)
{
    size_t n, i;
    if (!out || !cap)
        return 0;
    n = strnlen(vram_limit_mb_map, sizeof(vram_limit_mb_map));
    if (n > cap)
        n = cap;
    for (i = 0; i < n; i++)
        out[i] = (u8)vram_limit_mb_map[i];
    return n;
}
static unsigned int gddr5x_timing_profile = 0;
module_param(gddr5x_timing_profile, uint, 0644);
MODULE_PARM_DESC(gddr5x_timing_profile, "Opt-in Pascal GP102/GP104 GDDR5X runtime memory-timing profile (0=stock default, 1=mild t0=20/t1=5, 2=aggressive t0=16/t1=4; restored on teardown, #171)");
u32 nv_rs_gddr5x_timing_profile(void) { return READ_ONCE(gddr5x_timing_profile); }
static char gddr5x_timing_map[256] = "";
module_param_string(gddr5x_timing_map, gddr5x_timing_map, sizeof(gddr5x_timing_map), 0644);
MODULE_PARM_DESC(gddr5x_timing_map, "Optional per-PCI-BDF Pascal GDDR5X timing profile overrides, e.g. '0000:01:00.0=1,02:00.0=0' (runtime-writable via sysfs, #171)");
size_t nv_rs_gddr5x_timing_map_copy(u8 *out, size_t cap)
{
    size_t n;
    size_t i;
    if (!out || !cap)
        return 0;
    kernel_param_lock(THIS_MODULE);
    n = strnlen(gddr5x_timing_map, sizeof(gddr5x_timing_map));
    if (n > cap)
        n = cap;
    for (i = 0; i < n; i++) {
        WRITE_ONCE(out[i], (u8)gddr5x_timing_map[i]);
        barrier();
    }
    kernel_param_unlock(THIS_MODULE);
    return n;
}
void nv_rs_gddr5x_timing_log(u32 profile, u32 from_t0, u32 to_t0, u32 from_t1, u32 to_t1)
{
    pr_info("nvidia_rs: Pascal GDDR5X timings applied (profile=%u): t0 %u -> %u, t1 %u -> %u\n",
            profile, from_t0, to_t0, from_t1, to_t1);
}
void nv_rs_p0_boost_log(u32 gpc_from_khz, u32 gpc_to_khz, u32 xbar_to_khz)
{
    pr_info("nvidia_rs: GV100 P0 boost active: GPC %u.%u -> %u.%u MHz, XBAR %u.%u MHz\n",
            gpc_from_khz / 1000, (gpc_from_khz % 1000) / 100,
            gpc_to_khz / 1000, (gpc_to_khz % 1000) / 100,
            xbar_to_khz / 1000, (xbar_to_khz % 1000) / 100);
}
void nv_rs_p0_gpc_clamp_log(u32 gpu_id, u32 req_ndiv, u32 req_khz, u32 applied_ndiv, u32 applied_khz)
{
    pr_info("nvidia_rs: GV100 P0 GPC NDIV request capped gpu=0x%08x: requested %u (%u.%u MHz), applied %u (%u.%u MHz); boot-voltage cap active (LOGIC rail raise not confirmed)\n",
            gpu_id,
            req_ndiv, req_khz / 1000, (req_khz % 1000) / 100,
            applied_ndiv, applied_khz / 1000, (applied_khz % 1000) / 100);
}
void nv_rs_volt_scale_log(u32 gpu_id, u32 load_st, u32 get_st, u32 set_st,
                          u32 boot_uv, u32 target_uv, u32 pwm_before, u32 pwm_after)
{
    pr_info("nvidia_rs: GV100 PMU VOLT gpu=0x%08x load=0x%x get=0x%x set=0x%x uv=%u->%u vid0_pwm1=0x%08x->0x%08x\n",
            gpu_id, load_st, get_st, set_st, boot_uv, target_uv, pwm_before, pwm_after);
}
void nv_rs_pmgr_power_log(u32 gpu_id, u32 load_st, u32 poll_st, u32 ch0_mw, u32 ch7_mw)
{
    pr_info("nvidia_rs: GV100 PMU PMGR gpu=0x%08x load=0x%x poll=0x%x ch0=%u mW ch7=%u mW\n",
            gpu_id, load_st, poll_st, ch0_mw, ch7_mw);
}
static bool nvlink = true;
module_param(nvlink, bool, 0444);
MODULE_PARM_DESC(nvlink, "Automatically bring up GV100 NVLink 2.0 (MINION + AN0 discovery + ACTIVE + HSHUB) on all NVLink GPUs (default: 1)");
bool nv_rs_nvlink_enabled(void) { return nvlink; }
static bool unlock_ada_tensor;
module_param(unlock_ada_tensor, bool, 0444);
MODULE_PARM_DESC(unlock_ada_tensor, "Opt-in Turing/Ampere/Ada pre-GSP SM speed-select FP32-accumulate Tensor Core unlock (alias: unlock_tensor_fp32_acc; default: 0)");
module_param_named(unlock_tensor_fp32_acc, unlock_ada_tensor, bool, 0444);
MODULE_PARM_DESC(unlock_tensor_fp32_acc, "Opt-in Turing/Ampere/Ada pre-GSP SM speed-select FP32-accumulate Tensor Core unlock (SS0=0x88888888, SS1=0x8; default: 0)");
bool nv_rs_unlock_ada_tensor(void) { return unlock_ada_tensor; }
void nv_rs_ada_tensor_unlock_log(u32 gpu_id, u8 status, u32 plm, u32 ss0, u32 ss1)
{
    pr_info("nvidia_rs: Tensor FP32-acc speed-select gpu=0x%08x status=%u plm=0x%08x ss0=0x%08x ss1=0x%08x\n",
            gpu_id, status, plm, ss0, ss1);
}
static bool dyn_bar1_p2p = true;
module_param(dyn_bar1_p2p, bool, 0444);
MODULE_PARM_DESC(dyn_bar1_p2p, "Enable Dynamic BAR1 P2P (RMDynBar1P2PEnable=1 + RMDisableFeatureDisablement=1) in GSP-RM registry (default: 1)");
bool nv_rs_dyn_bar1_p2p(void) { return dyn_bar1_p2p; }
static bool disable_ecc;
module_param(disable_ecc, bool, 0444);
MODULE_PARM_DESC(disable_ecc, "Zero-reboot dynamic ECC disable toggle for RMAPI/UVM/GSP-RM without flashing InfoROM (default: 0)");
bool nv_rs_disable_ecc(void) { return disable_ecc; }
static bool unpriv_profiling = true;
module_param(unpriv_profiling, bool, 0444);
MODULE_PARM_DESC(unpriv_profiling, "Allow non-root userspace CUPTI/ncu/nsys hardware performance counters (RMRestrictProfilingToAdminUsers=0; default: 1)");
bool nv_rs_unpriv_profiling(void) { return unpriv_profiling; }
void nv_rs_nvlink_boot_log(u32 gpu_id, bool booted, u32 status, u32 dlcmd_mask, u32 safe_mask,
                           u32 cmd0_pll, u32 cmd0_phy)
{
    pr_info("nvidia_rs: GV100 NVLink MINION gpu=0x%08x booted=%u status=0x%08x dlcmd_mask=0x%02x safe_mask=0x%02x pll0=0x%08x phy0=0x%08x\n",
            gpu_id, booted ? 1u : 0u, status, dlcmd_mask, safe_mask, cmd0_pll, cmd0_phy);
}
void nv_rs_nvlink_link_log(u32 gpu_a, u32 link_a, u32 gpu_b, u32 link_b, u32 state_a, u32 state_b)
{
    pr_info("nvidia_rs: GV100 NVLink ACTIVE gpu=0x%08x:L%u <-> gpu=0x%08x:L%u (state=%u/%u)\n",
            gpu_a, link_a, gpu_b, link_b, state_a, state_b);
}
void nv_rs_nvlink_hshub_log(u32 gpu_id, u32 peer_id, u32 link_mask, u32 cfg0, u32 cfg1, u32 cfg2)
{
    pr_info("nvidia_rs: GV100 NVLink HSHUB gpu=0x%08x peer=%u mask=0x%02x cfg0=0x%08x cfg1=0x%08x cfg2=0x%08x\n",
            gpu_id, peer_id, link_mask, cfg0, cfg1, cfg2);
}
#define NV_RS_MAX_RUNTIME_OWNERS 32
static DEFINE_MUTEX(runtime_owner_lock);
static struct nv_rs_gpu_owner *nv_rs_runtime_owners[NV_RS_MAX_RUNTIME_OWNERS];
static struct task_struct *nv_rs_runtime_tasks[NV_RS_MAX_RUNTIME_OWNERS];

bool nv_rs_is_runtime_kthread(void)
{
    int i;
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (READ_ONCE(nv_rs_runtime_tasks[i]) == current)
            return true;
    }
    return false;
}

u32 nv_rs_pci_gpu_id(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev;
    if (!device)
        return U32_MAX;
    pdev = to_pci_dev(device);
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) |
           (u32)PCI_SLOT(pdev->devfn);
}

bool nv_rs_pci_bdf(struct nv_rs_pci *pci, u16 *domain, u8 *bus, u8 *dev, u8 *func)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev;
    if (!device || !domain || !bus || !dev || !func)
        return false;
    pdev = to_pci_dev(device);
    *domain = (u16)pci_domain_nr(pdev->bus);
    *bus = pdev->bus->number;
    *dev = (u8)PCI_SLOT(pdev->devfn);
    *func = (u8)PCI_FUNC(pdev->devfn);
    return true;
}

/* PCI vendor << 16 | device of the GPU (config space as the PCI core read it); 0 unknown. */
u32 nv_rs_pci_ids(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    struct pci_dev *pdev;
    if (!device)
        return 0;
    pdev = to_pci_dev(device);
    return ((u32)pdev->vendor << 16) | (u32)pdev->device;
}

u64 nv_rs_pci_dsn(struct nv_rs_pci *pci)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    if (!device)
        return 0;
    return pci_get_dsn(to_pci_dev(device));
}

static int runtime_kthread_fn(void *data)
{
    struct nv_rs_gpu_owner *owner = data;
    int err = nv_rs_gpu_first_open(&owner->key);
    int i;
    if (!owner->runtime_parked) {
        owner->runtime_error = err ? err : -EIO;
        complete(&owner->runtime_ready);
    } else {
        WRITE_ONCE(owner->runtime_error, err);
        if (err)
            dev_err(nv_rs_pci_device(owner->pci),
                    "nvidia_rs: runtime worker teardown failed (%d); GPU session quarantined\n",
                    err);
    }
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] == owner) {
            nv_rs_runtime_owners[i] = NULL;
            WRITE_ONCE(nv_rs_runtime_tasks[i], NULL);
            break;
        }
    }
    mutex_unlock(&runtime_owner_lock);
    complete_all(&owner->runtime_stopped);
    return err;
}

static struct nv_rs_gpu_owner *find_runtime_owner(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = NULL;
    int i;
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] && nv_rs_runtime_owners[i]->pci == pci) {
            owner = nv_rs_runtime_owners[i];
            break;
        }
    }
    mutex_unlock(&runtime_owner_lock);
    return owner;
}

bool nv_rs_runtime_is_current(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    return owner && READ_ONCE(owner->runtime_task) == current;
}

static void nv_rs_runtime_publish_ready_cb(void *ctx)
{
    struct nv_rs_gpu_owner *owner = ctx;

    owner->runtime_parked = true;
    owner->runtime_error = 0;
    complete(&owner->runtime_ready);
}

int nv_rs_runtime_park_wait(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    bool stopping;
    /* Only the dedicated nvidia_rs_rtN kthread may park here. A direct VFS
     * open (/dev/nvidia-rs-<bdf>) holds misc_mtx and nv_rs_rm_api_lock and
     * must never sleep waiting on runtime_stop_req (#57). Still serialize
     * against lost-device suspend revocation under p->access so a direct open
     * cannot report success after DMA revocation. */
    if (!owner || READ_ONCE(owner->runtime_task) != current)
        return nv_rs_pci_call_unless_suspend_revoked(pci, NULL, NULL);
    if (!owner->runtime_parked) {
        /* Publish readiness inside p->access (non-sleeping: complete() takes
         * only the completion's internal wait-queue spinlock) so a successful
         * runtime_ready signal is strictly ordered against
         * nv_rs_pci_revoke_bus_master_for_suspend() and can never follow
         * completed lost-device revocation. On revocation (-EIO/-ENODEV),
         * keep rm_api held for the caller's guard, leave runtime_parked false,
         * and let runtime_kthread_fn complete runtime_ready with the error
         * once teardown finishes. */
        int ready_rc = nv_rs_pci_call_unless_suspend_revoked(
            pci, nv_rs_runtime_publish_ready_cb, owner);
        if (ready_rc)
            return ready_rc;
        /* Release the global RM API lock while parked so additional GPUs can initialize
         * and run concurrently; re-acquire before teardown so ApiGuard stays balanced. */
        nv_rs_rm_api_unlock();
    }
    /* Park in TASK_IDLE (TASK_UNINTERRUPTIBLE | TASK_NOLOAD) so idle nvidia_rs_rtN
     * workers do not inflate system load average by +1 per GPU or appear as D-state
     * tasks while retaining identical wake_up() and signal-ignoring semantics. */
    wait_event_idle_timeout(owner->runtime_wq,
                            READ_ONCE(owner->runtime_stop_req) ||
                                READ_ONCE(owner->runtime_gr_reset_req) ||
                                READ_ONCE(owner->runtime_hshub_req) ||
                                READ_ONCE(owner->runtime_clock_pending),
                            msecs_to_jiffies(READ_ONCE(owner->runtime_park_ms) ?: 1000));
    if (READ_ONCE(owner->runtime_gr_reset_req) && !READ_ONCE(owner->runtime_stop_req)) {
        WRITE_ONCE(owner->runtime_gr_reset_req, false);
        return 1;
    }
    if (READ_ONCE(owner->runtime_hshub_req) && !READ_ONCE(owner->runtime_stop_req)) {
        WRITE_ONCE(owner->runtime_hshub_req, false);
        return 3;
    }
    mutex_lock(&owner->runtime_clock_lock);
    stopping = READ_ONCE(owner->runtime_stop_req);
    if (!stopping && owner->runtime_clock_pending) {
        WRITE_ONCE(owner->runtime_clock_pending, false);
        mutex_unlock(&owner->runtime_clock_lock);
        return 4;
    }
    mutex_unlock(&owner->runtime_clock_lock);
    /* Observe a later stop in the next iteration, where it can cancel
     * any request submitted before stop_runtime closed admission. */
    if (!stopping) {
        /* A short wake (nv_rs_runtime_set_park_ms) before the next full one: 6, which
         * the caller serves without the once-a-second work. */
        if (READ_ONCE(owner->runtime_park_ms) &&
            time_before(jiffies, owner->runtime_park_due))
            return 6;
        owner->runtime_park_due = jiffies + msecs_to_jiffies(1000);
        return 2;
    }
    nv_rs_rm_api_lock();
    return READ_ONCE(owner->runtime_abandon) ? 5 : 0;
}

/* The park wake period of the runtime thread: ms in 10..999 wakes that often (return 6
 * between the once-a-second wakes, which still return 2); anything else, once a second.
 * Only the runtime thread itself calls it. */
void nv_rs_runtime_set_park_ms(struct nv_rs_pci *pci, unsigned int ms)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner || READ_ONCE(owner->runtime_task) != current)
        return;
    if (ms < 10 || ms >= 1000)
        ms = 0;
    if (ms && !READ_ONCE(owner->runtime_park_ms))
        owner->runtime_park_due = jiffies + msecs_to_jiffies(1000);
    WRITE_ONCE(owner->runtime_park_ms, ms);
}

/* The runtime thread, before its first park: GR reset and HSHUB requests are answered
 * -EOPNOTSUPP by their submitters from now on, without waking it. The barrier orders the flag
 * before runtime_parked, which park_wait sets later; a submitter reads runtime_parked first
 * (smp_rmb in the request functions), so one that sees the runtime parked sees the flag.
 * Only the runtime thread itself calls it, and only before its first park. */
void nv_rs_runtime_refuse_requests(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner || READ_ONCE(owner->runtime_task) != current || owner->runtime_parked)
        return;
    WRITE_ONCE(owner->runtime_refuse_requests, true);
    smp_wmb();
}

int nv_rs_runtime_park(struct nv_rs_pci *pci)
{
    int ev;
    while ((ev = nv_rs_runtime_park_wait(pci)) > 0) {
        if (ev == 1)
            nv_rs_runtime_gr_reset_complete(pci, -ENOSYS);
        else if (ev == 3)
            nv_rs_runtime_hshub_complete(pci, -ENOSYS);
        else if (ev == 4)
            nv_rs_runtime_complete_clock_request(pci, 0x56);
    }
    return ev;
}

void nv_rs_runtime_set_clock_available(struct nv_rs_pci *pci, bool available)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner)
        return;
    mutex_lock(&owner->runtime_clock_lock);
    owner->runtime_clock_available = available && !READ_ONCE(owner->runtime_stop_req);
    if (owner->runtime_clock_available)
        owner->runtime_clock_tick = jiffies + msecs_to_jiffies(1000);
    mutex_unlock(&owner->runtime_clock_lock);
}

bool nv_rs_runtime_clock_tick_due(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    bool due = false;

    if (!owner)
        return false;
    mutex_lock(&owner->runtime_clock_lock);
    if (owner->runtime_clock_available && !READ_ONCE(owner->runtime_stop_req) &&
        time_after_eq(jiffies, owner->runtime_clock_tick)) {
        owner->runtime_clock_tick = jiffies + msecs_to_jiffies(1000);
        due = true;
    }
    mutex_unlock(&owner->runtime_clock_lock);
    return due;
}

bool nv_rs_runtime_get_clock_request(struct nv_rs_pci *pci, u32 *args)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    bool ready;

    if (!owner || READ_ONCE(owner->runtime_task) != current || !args)
        return false;
    mutex_lock(&owner->runtime_clock_lock);
    ready = owner->runtime_clock_busy && !owner->runtime_clock_pending;
    if (ready)
        memcpy(args, owner->runtime_clock_args, sizeof(owner->runtime_clock_args));
    mutex_unlock(&owner->runtime_clock_lock);
    return ready;
}

void nv_rs_runtime_complete_clock_request(struct nv_rs_pci *pci, u32 status)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner)
        return;
    mutex_lock(&owner->runtime_clock_lock);
    owner->runtime_clock_status = status;
    complete(&owner->runtime_clock_done);
    mutex_unlock(&owner->runtime_clock_lock);
}

/* The live RM path retains the PCI owner. Wait until the worker has applied
 * the bounded transition or cancelled the request before acquiring the RM API lock. */
u32 nv_rs_runtime_request_clock(struct nv_rs_pci *pci, u32 client, u32 handle,
                                u32 flags, u32 duration, bool destroy)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    u32 status;

    if (!owner)
        return 0x56; /* NV_ERR_NOT_SUPPORTED */
    mutex_lock(&owner->runtime_clock_lock);
    if (!READ_ONCE(owner->runtime_parked) || !owner->runtime_clock_available ||
        READ_ONCE(owner->runtime_stop_req) || owner->runtime_clock_busy) {
        mutex_unlock(&owner->runtime_clock_lock);
        return 0x56;
    }
    reinit_completion(&owner->runtime_clock_done);
    owner->runtime_clock_busy = true;
    owner->runtime_clock_args[0] = client;
    owner->runtime_clock_args[1] = handle;
    owner->runtime_clock_args[2] = flags;
    owner->runtime_clock_args[3] = duration;
    owner->runtime_clock_args[4] = destroy;
    WRITE_ONCE(owner->runtime_clock_pending, true);
    mutex_unlock(&owner->runtime_clock_lock);
    wake_up(&owner->runtime_wq);

    wait_for_completion(&owner->runtime_clock_done);
    mutex_lock(&owner->runtime_clock_lock);
    status = owner->runtime_clock_status;
    owner->runtime_clock_busy = false;
    mutex_unlock(&owner->runtime_clock_lock);
    return status;
}

/* Non-sleeping readiness publication for native GSP-RM sessions: verifies the
 * PCI lease is not suspend-DMA-revoked under p->access and (for the dedicated
 * runtime kthread) signals runtime_ready without touching rm_api. Caller may
 * hold gsp_sessions_lock while calling this, then release it before waiting in
 * nv_rs_runtime_wait_stop(). */
int nv_rs_runtime_publish_ready(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner || READ_ONCE(owner->runtime_task) != current)
        return nv_rs_pci_call_unless_suspend_revoked(pci, NULL, NULL);
    if (!owner->runtime_parked)
        return nv_rs_pci_call_unless_suspend_revoked(
            pci, nv_rs_runtime_publish_ready_cb, owner);
    return 0;
}

/* Sleeps the dedicated runtime kthread until runtime_stop_req is set, without
 * acquiring or releasing rm_api or gsp_sessions_lock. Direct VFS opens return
 * immediately. */
void nv_rs_runtime_wait_stop(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);

    if (!owner || READ_ONCE(owner->runtime_task) != current)
        return;
    for (;;) {
        wait_event_idle_timeout(owner->runtime_wq,
                                READ_ONCE(owner->runtime_stop_req) ||
                                    READ_ONCE(owner->runtime_gr_reset_req) ||
                                    READ_ONCE(owner->runtime_hshub_req),
                                msecs_to_jiffies(1000));
        if (READ_ONCE(owner->runtime_gr_reset_req) && !READ_ONCE(owner->runtime_stop_req)) {
            WRITE_ONCE(owner->runtime_gr_reset_req, false);
            nv_rs_runtime_gr_reset_complete(pci, -ENOSYS);
            continue;
        }
        if (READ_ONCE(owner->runtime_hshub_req) && !READ_ONCE(owner->runtime_stop_req)) {
            WRITE_ONCE(owner->runtime_hshub_req, false);
            nv_rs_runtime_hshub_complete(pci, -ENOSYS);
            continue;
        }
        if (READ_ONCE(owner->runtime_stop_req))
            return;
    }
}

void nv_rs_runtime_hshub_get_args(struct nv_rs_pci *pci, u32 *out_cfg4)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner || !out_cfg4)
        return;
    out_cfg4[0] = owner->runtime_hshub_cfg[0];
    out_cfg4[1] = owner->runtime_hshub_cfg[1];
    out_cfg4[2] = owner->runtime_hshub_cfg[2];
    out_cfg4[3] = owner->runtime_hshub_cfg[3];
}

void nv_rs_runtime_hshub_complete(struct nv_rs_pci *pci, int rc)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return;
    owner->runtime_hshub_rc = rc;
    complete(&owner->runtime_hshub_done);
}

int nv_rs_runtime_request_hshub_update(struct nv_rs_pci *pci, u32 cfg0, u32 cfg1, u32 cfg2, u32 cfg6)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    unsigned long left;
    if (!owner || !owner->runtime_parked || READ_ONCE(owner->runtime_stop_req))
        return -ENODEV;
    smp_rmb();
    if (READ_ONCE(owner->runtime_refuse_requests))
        return -EOPNOTSUPP;
    reinit_completion(&owner->runtime_hshub_done);
    owner->runtime_hshub_cfg[0] = cfg0;
    owner->runtime_hshub_cfg[1] = cfg1;
    owner->runtime_hshub_cfg[2] = cfg2;
    owner->runtime_hshub_cfg[3] = cfg6;
    owner->runtime_hshub_rc = -EIO;
    WRITE_ONCE(owner->runtime_hshub_req, true);
    wake_up(&owner->runtime_wq);
    left = wait_for_completion_timeout(&owner->runtime_hshub_done, msecs_to_jiffies(5000));
    if (left == 0)
        return -ETIMEDOUT;
    return owner->runtime_hshub_rc;
}

void nv_rs_runtime_gr_reset_complete(struct nv_rs_pci *pci, int rc)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    if (!owner)
        return;
    owner->runtime_gr_reset_rc = rc;
    complete(&owner->runtime_gr_reset_done);
}

int nv_rs_runtime_request_gr_reset(struct nv_rs_pci *pci)
{
    struct nv_rs_gpu_owner *owner = find_runtime_owner(pci);
    unsigned long left;
    if (!owner || !owner->runtime_parked || READ_ONCE(owner->runtime_stop_req))
        return -ENODEV;
    smp_rmb();
    if (READ_ONCE(owner->runtime_refuse_requests))
        return -EOPNOTSUPP;
    reinit_completion(&owner->runtime_gr_reset_done);
    owner->runtime_gr_reset_rc = -EIO;
    WRITE_ONCE(owner->runtime_gr_reset_req, true);
    wake_up(&owner->runtime_wq);
    left = wait_for_completion_timeout(&owner->runtime_gr_reset_done, msecs_to_jiffies(5000));
    if (left == 0)
        return -ETIMEDOUT;
    return owner->runtime_gr_reset_rc;
}

/* Must be called with owner->runtime_lock held. If a previously timed-out
 * bounded stop left a retired worker pending join, finish kthread_stop()
 * and clear runtime_task / runtime_stopping so startup can proceed. */
static bool nv_rs_gpu_owner_runtime_reclaim_locked(struct nv_rs_gpu_owner *owner)
{
    struct task_struct *task = READ_ONCE(owner->runtime_task);

    if (!task && !smp_load_acquire(&owner->runtime_stopping))
        return true;
    if (!try_wait_for_completion(&owner->runtime_stopped))
        return false;
    if (task) {
        int krc = kthread_stop(task);
        put_task_struct(task);
        WRITE_ONCE(owner->runtime_task, NULL);
        if (krc < 0 && !READ_ONCE(owner->runtime_error))
            WRITE_ONCE(owner->runtime_error, krc);
    }
    owner->runtime_parked = false;
    smp_store_release(&owner->runtime_stopping, false);
    return true;
}

int nv_rs_gpu_owner_runtime_start(struct nv_rs_gpu_owner *owner)
{
    struct nv_rs_pci *pci;
    struct task_struct *task;
    int err, slot = -1, i;
    if (!owner || !runtime_engines)
        return 0;
    if (owner->gp107 && smp_load_acquire(&owner->aer_recovering))
        return -EBUSY;
    /* Acquire a runtime-PM power reference BEFORE taking runtime_lock so any
     * concurrent runtime suspend finishes first and no new runtime suspend can
     * start while startup waits on runtime_ready (breaks the AB-BA deadlock
     * between Linux PM runtime and runtime_lock). Only the active PM resume
     * task (and the runtime kthread it spawns) takes the non-blocking bypass;
     * concurrent callers block in Linux PM core until resume finishes. */
    pci = nv_rs_gpu_owner_pci_get(owner);
    if (!pci)
        return -ENODEV;
    err = nv_rs_pci_power_get(pci);
    if (err) {
        nv_rs_pci_put(pci);
        return err;
    }
    mutex_lock(&owner->runtime_lock);
    if (!READ_ONCE(owner->runtime_started) && !nv_rs_gpu_owner_runtime_reclaim_locked(owner)) {
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return -EBUSY;
    }
    /* Defense-in-depth: never spawn a runtime worker if PCI was rolled back
     * out of D0 / disabled, or if a non-resume caller raced with a suspended
     * PmState (e.g., failed resume that refused D3hot). */
    if (nv_rs_pci_is_suspended(pci) ||
        (!nv_rs_pci_is_pm_resume_caller(pci) &&
         (nv_rs_gpu_pm_is_suspended(owner->gpu) ||
          nv_rs_gpu_pm_is_runtime_suspended(owner->gpu)))) {
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return -EIO;
    }
    if (smp_load_acquire(&owner->runtime_draining) ||
        (owner->gp107 && (smp_load_acquire(&owner->aer_recovering) ||
                         READ_ONCE(owner->runtime_stopping) ||
                         nv_rs_gp107_runtime_quarantined(pci)))) {
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return -EBUSY;
    }
    if (READ_ONCE(owner->runtime_started)) {
        err = owner->runtime_error;
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return err;
    }
    atomic_inc(&owner->runtime_starting);
    smp_mb__after_atomic();
    init_completion(&owner->runtime_ready);
    init_completion(&owner->runtime_stop);
    reinit_completion(&owner->runtime_stopped);
    init_completion(&owner->runtime_gr_reset_done);
    init_completion(&owner->runtime_hshub_done);
    init_waitqueue_head(&owner->runtime_wq);
    owner->runtime_parked = false;
    owner->runtime_stop_req = false;
    owner->runtime_park_ms = 0;
    owner->runtime_refuse_requests = false;
    WRITE_ONCE(owner->runtime_stopping, false);
    owner->runtime_gr_reset_req = false;
    owner->runtime_gr_reset_rc = 0;
    owner->runtime_hshub_req = false;
    owner->runtime_hshub_rc = 0;
    owner->runtime_error = 0;
    mutex_lock(&runtime_owner_lock);
    for (i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        if (nv_rs_runtime_owners[i] == owner) {
            slot = i;
            break;
        }
        if (slot < 0 && !nv_rs_runtime_owners[i])
            slot = i;
    }
    if (slot < 0) {
        mutex_unlock(&runtime_owner_lock);
        atomic_dec(&owner->runtime_starting);
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return -ENOSPC;
    }
    nv_rs_runtime_owners[slot] = owner;
    mutex_unlock(&runtime_owner_lock);
    task = kthread_create(runtime_kthread_fn, owner, "nvidia_rs_rt%d", slot);
    if (IS_ERR(task)) {
        mutex_lock(&runtime_owner_lock);
        if (nv_rs_runtime_owners[slot] == owner)
            nv_rs_runtime_owners[slot] = NULL;
        mutex_unlock(&runtime_owner_lock);
        err = PTR_ERR(task);
        atomic_dec(&owner->runtime_starting);
        mutex_unlock(&owner->runtime_lock);
        nv_rs_pci_power_put(pci);
        nv_rs_pci_put(pci);
        return err;
    }
    get_task_struct(task);
    mutex_lock(&runtime_owner_lock);
    WRITE_ONCE(nv_rs_runtime_tasks[slot], task);
    mutex_unlock(&runtime_owner_lock);
    if (nv_rs_pci_is_pm_resuming_current(pci))
        nv_rs_pci_pm_resume_set_rt_task(pci, task);
    WRITE_ONCE(owner->runtime_task, task);
    wake_up_process(task);
    wait_for_completion(&owner->runtime_ready);
    err = owner->runtime_error;
    if (err) {
        wait_for_completion(&owner->runtime_stopped);
        kthread_stop(task);
        put_task_struct(task);
        WRITE_ONCE(owner->runtime_task, NULL);
    } else {
        smp_store_release(&owner->runtime_started, true);
    }
    if (nv_rs_pci_is_pm_resuming_current(pci))
        nv_rs_pci_pm_resume_set_rt_task(pci, NULL);
    atomic_dec(&owner->runtime_starting);
    mutex_unlock(&owner->runtime_lock);
    nv_rs_pci_power_put(pci);
    nv_rs_pci_put(pci);
    return err;
}

bool nv_rs_gpu_owner_runtime_active(struct nv_rs_gpu_owner *owner)
{
    if (!owner)
        return false;
    /* Lockless read so PM runtime suspend callbacks never block on runtime_lock
     * while startup holds it waiting for the worker's power reference. */
    return smp_load_acquire(&owner->runtime_started) ||
           atomic_read(&owner->runtime_starting) > 0 ||
           smp_load_acquire(&owner->runtime_stopping);
}

bool nv_rs_gpu_owner_gp107_runtime_retired(struct nv_rs_gpu_owner *owner)
{
    return !owner || !owner->gp107 ||
        (!READ_ONCE(owner->runtime_stopping) && !READ_ONCE(owner->runtime_task) &&
         !nv_rs_gp107_runtime_quarantined(owner->pci));
}

static void request_runtime_stop(struct nv_rs_gpu_owner *owner)
{
    smp_store_release(&owner->runtime_stopping, true);
    smp_store_release(&owner->runtime_started, false);
    mutex_lock(&owner->runtime_clock_lock);
    owner->runtime_clock_available = false;
    WRITE_ONCE(owner->runtime_stop_req, true);
    if (owner->runtime_clock_pending) {
        /* A request already taken by the worker still completes there. */
        WRITE_ONCE(owner->runtime_clock_pending, false);
        owner->runtime_clock_status = 0x56; /* NV_ERR_NOT_SUPPORTED */
        complete(&owner->runtime_clock_done);
    }
    mutex_unlock(&owner->runtime_clock_lock);
    wake_up(&owner->runtime_wq);
    complete(&owner->runtime_stop);
}

/* The runtime stop's wait on GP100 (nv_rs_core::gpu::gp100_restore::STOP_WAIT_MS, which a test
 * compares with this line): the 10 s of every other GPU plus the VRAM snapshot restore at the end
 * of the stop (16 MiB written, sparse read back: 4201470 register accesses) at 8 us per access with
 * a quarter on top. Behind a slow root complex the restore alone took 25 to 28 s before the read
 * back became sparse (issue 141). */
#define NV_RS_GP100_RUNTIME_STOP_WAIT_MS 53000

static unsigned int runtime_stop_wait_ms(const struct nv_rs_gpu_owner *owner)
{
    return owner->gp100 ? NV_RS_GP100_RUNTIME_STOP_WAIT_MS : 10000;
}

/* runtime_lock owns the task reference until kthread_stop() joins it. */
static int stop_runtime_locked(struct nv_rs_gpu_owner *owner, unsigned long deadline,
                               bool wait_forever, bool interruptible)
{
    struct task_struct *task = READ_ONCE(owner->runtime_task);
    long stopped;
    int krc;
    unsigned long remaining;

    if (!task)
        return 0;
    request_runtime_stop(owner);
    if (wait_forever) {
        while (!wait_for_completion_timeout(&owner->runtime_stopped,
                                            msecs_to_jiffies(runtime_stop_wait_ms(owner))))
            sched_show_task(task);
    } else {
        unsigned long now = jiffies;

        remaining = time_before(now, deadline) ? deadline - now : 0;
        if (interruptible)
            stopped = wait_for_completion_interruptible_timeout(&owner->runtime_stopped,
                                                                 remaining);
        else
            stopped = wait_for_completion_timeout(&owner->runtime_stopped, remaining);
        if (stopped < 0)
            return stopped;
        if (!stopped) {
            sched_show_task(task);
            return -ETIMEDOUT;
        }
    }
    krc = kthread_stop(task);
    put_task_struct(task);
    WRITE_ONCE(owner->runtime_task, NULL);
    if (krc < 0 && !READ_ONCE(owner->runtime_error))
        WRITE_ONCE(owner->runtime_error, krc);
    owner->runtime_parked = false;
    smp_store_release(&owner->runtime_stopping, false);
    return 0;
}

static bool runtime_lock_until(struct nv_rs_gpu_owner *owner, unsigned long deadline)
{
    while (!mutex_trylock(&owner->runtime_lock)) {
        if (time_after_eq(jiffies, deadline))
            return false;
        msleep(10);
    }
    return true;
}

static bool nv_rs_gpu_owner_runtime_stop_impl(struct nv_rs_gpu_owner *owner,
                                              unsigned int timeout_ms, bool wait_forever,
                                              int *out_err)
{
    int status;
    int stop_err = 0;
    bool had_runtime;
    unsigned long deadline = 0;

    if (out_err)
        *out_err = 0;
    if (!owner)
        return true;
    if (wait_forever) {
        mutex_lock(&owner->runtime_lock);
    } else {
        deadline = jiffies + msecs_to_jiffies(timeout_ms);
        if (!runtime_lock_until(owner, deadline)) {
            dev_warn(nv_rs_pci_device(owner->pci),
                     "nvidia_rs: bounded runtime stop timed out after %ums waiting for runtime_lock\n",
                     timeout_ms);
            return false;
        }
    }
    had_runtime = READ_ONCE(owner->runtime_started) || READ_ONCE(owner->runtime_task);
    status = stop_runtime_locked(owner, deadline, wait_forever, false);
    if (status == 0 && had_runtime)
        stop_err = READ_ONCE(owner->runtime_error);
    mutex_unlock(&owner->runtime_lock);
    if (out_err)
        *out_err = stop_err;
    return status == 0;
}

int nv_rs_gpu_owner_runtime_stop(struct nv_rs_gpu_owner *owner)
{
    int stop_err = 0;
    (void)nv_rs_gpu_owner_runtime_stop_impl(owner, 0, true, &stop_err);
    return stop_err;
}

bool nv_rs_gpu_owner_runtime_stop_bounded(struct nv_rs_gpu_owner *owner, unsigned int timeout_ms)
{
    /* A GP100 stop gets at least the time its VRAM restore can take; still a bounded wait. */
    if (owner && owner->gp100 && timeout_ms < NV_RS_GP100_RUNTIME_STOP_WAIT_MS)
        timeout_ms = NV_RS_GP100_RUNTIME_STOP_WAIT_MS;
    return nv_rs_gpu_owner_runtime_stop_impl(owner, timeout_ms, false, NULL);
}

bool nv_rs_gpu_owner_runtime_lost(struct nv_rs_gpu_owner *owner)
{
    return owner && READ_ONCE(owner->runtime_lost);
}

bool nv_rs_gpu_owner_stop_lost_runtime(struct nv_rs_gpu_owner *owner)
{
    bool dma_quiesced;

    if (!owner || !owner->gp107)
        return true;
    mutex_lock(&owner->runtime_lock);
    smp_store_release(&owner->runtime_draining, true);
    WRITE_ONCE(owner->runtime_lost, true);
    WRITE_ONCE(owner->runtime_abandon, true);
    stop_runtime_locked(owner, jiffies + msecs_to_jiffies(runtime_stop_wait_ms(owner)), false,
                        false);
    /* Suspend only needs the worker gone and the DMA fence verified.
     * Quarantined firmware remains pinned and resume still refuses reuse. */
    dma_quiesced = nv_rs_gpu_owner_quiesce_retained_dma(owner);
    mutex_unlock(&owner->runtime_lock);
    return dma_quiesced;
}

bool nv_rs_gpu_owner_stop_frozen_runtime(struct nv_rs_gpu_owner *owner, bool permanent)
{
    unsigned long deadline = jiffies + msecs_to_jiffies(runtime_stop_wait_ms(owner));
    bool stopped;

    if (!runtime_lock_until(owner, deadline))
        return false;
    if (permanent) {
        smp_store_release(&owner->runtime_draining, true);
        WRITE_ONCE(owner->runtime_lost, true);
    }
    WRITE_ONCE(owner->runtime_abandon, true);
    stop_runtime_locked(owner, deadline, false, false);
    stopped = !READ_ONCE(owner->runtime_task) && !READ_ONCE(owner->runtime_stopping);
    mutex_unlock(&owner->runtime_lock);
    return stopped;
}

bool nv_rs_gpu_owner_runtime_stop_for_remove(struct nv_rs_gpu_owner *owner)
{
    nv_rs_gpu_owner_runtime_stop(owner);
    return nv_rs_gpu_owner_gp107_runtime_retired(owner);
}

bool nv_rs_gpu_owner_is_gp107(struct nv_rs_gpu_owner *owner)
{
    return owner && owner->gp107;
}

int nv_rs_gpu_owner_prepare_remove(struct nv_rs_gpu_owner *owner)
{
    int status;

    if (!nv_rs_gpu_owner_is_gp107(owner))
        return -EOPNOTSUPP;
    if (!mutex_trylock(&owner->diagnostic_open_lock))
        return -EBUSY;
    if (!mutex_trylock(&owner->runtime_lock)) {
        mutex_unlock(&owner->diagnostic_open_lock);
        return -EBUSY;
    }
    /* Start and diagnostic open stay closed until a new driver bind.
     * Firmware and DMA ownership stay in place if the caller is interrupted
     * or the worker misses the deadline. A later preflight can retry. */
    smp_store_release(&owner->runtime_draining, true);
    status = stop_runtime_locked(owner, jiffies + msecs_to_jiffies(runtime_stop_wait_ms(owner)),
                                 false, true);
    if (!status && !nv_rs_gpu_owner_gp107_runtime_retired(owner))
        status = -EIO;
    mutex_unlock(&owner->runtime_lock);
    mutex_unlock(&owner->diagnostic_open_lock);
    return status;
}

void nv_rs_gpu_owner_begin_remove(struct nv_rs_gpu_owner *owner)
{
    if (owner->gp107) {
        smp_store_release(&owner->runtime_draining, true);
        if (owner->open_registered) {
            misc_deregister(&owner->open_device);
            owner->open_registered = false;
        }
    }
}

bool nv_rs_gpu_owner_quiesce_retained_dma(struct nv_rs_gpu_owner *owner)
{
    return owner && !READ_ONCE(owner->runtime_stopping) &&
           !READ_ONCE(owner->runtime_task) &&
           nv_rs_pci_quiesce_dma(owner->pci) == 0;
}

void nv_rs_gpu_owner_set_aer_recovering(struct nv_rs_gpu_owner *owner, bool recovering)
{
    if (!owner)
        return;
    if (!recovering)
        WRITE_ONCE(owner->runtime_abandon, false);
    smp_store_release(&owner->aer_recovering, recovering);
}
void nv_rs_bringup_note(struct nv_rs_pci *pci, u32 code, u32 value)
{
    if (!pci)
        return;
    dev_info(nv_rs_pci_device(pci), "bringup note %08x %08x\n", code, value);
}
/* The internal VRAM arena of the legacy Pascal runtime (rmapi_engine.rs alloc_vram, a bump
 * allocator; only 4 KiB instance blocks and method buffers are recycled) refused an allocation. Rust calls this once per engine for the life of
 * the module (notes 0x4c470400..0x4c470405). used_kib/left_kib: the arena's use; request: bytes. */
void nv_rs_vram_arena_full_log(struct nv_rs_pci *pci, u32 used_kib, u32 left_kib, u32 request)
{
    if (!pci)
        return;
    dev_warn(nv_rs_pci_device(pci),
             "internal video memory arena is full (%u KiB used, %u KiB left, %u bytes asked for): new channels, contexts and page tables on this GPU will fail with NO_MEMORY until nvidia_rs is reloaded\n",
             used_kib, left_kib, request);
}
void nv_rs_gsp_falcon_stop_error(struct nv_rs_pci *pci, u32 status)
{
    dev_err(nv_rs_pci_device(pci), "GSP Falcon stop failed (NvStatus 0x%08x)\n", status);
}
void nv_rs_open_trace(const char *where)
{
    if (!READ_ONCE(open_trace))
        return;
    pr_info("nvidia_rs: open-trace: %s\n", where);
}

/* hwtest 22: one dmesg line from the Rust golden-path write log. */
void nv_rs_dmesg_line(const char *line)
{
    printk("%s", line);
}
void nv_rs_hardware_inventory_log(struct nv_rs_pci *pci, u32 offset, u32 value)
{
    if (!pci)
        return;
    dev_info(nv_rs_pci_device(pci), "inventory %06x %08x\n", offset, value);
}
void nv_rs_hardware_inventory_firmware(struct nv_rs_pci *pci, int error, u32 records, u32 bytes)
{
    if (!pci)
        return;
    if (error)
        dev_info(nv_rs_pci_device(pci), "inventory firmware container unavailable: %d\n", error);
    else
        dev_info(nv_rs_pci_device(pci), "inventory firmware container: %u records, %u bytes\n",
                 records, bytes);
}
/* Process context. The loader owns the buffer until the matching release. */
int nv_rs_firmware_request(struct nv_rs_pci *pci, const char *name, const u8 **data,
                           size_t *size, void **handle)
{
    const struct firmware *firmware;
    int error;
    if (!pci || !name || !data || !size || !handle)
        return -EINVAL;
    might_sleep();
    error = nv_rs_request_gsp_firmware(&firmware, name, nv_rs_pci_device(pci));
    if (error)
        return error;
    *data = firmware->data;
    *size = firmware->size;
    *handle = (void *)firmware;
    return 0;
}
void nv_rs_firmware_release(void *handle)
{
    release_firmware(handle);
}
/* Process context. Whether one firmware file can be loaded: 0 or the request errno (-ENOENT
 * when it is missing). No warning and the buffer is released at once; used only to name the
 * missing file after a GP100 runtime fallback. */
int nv_rs_firmware_probe(struct nv_rs_pci *pci, const char *name)
{
    const struct firmware *firmware;
    int error;
    if (!pci || !name)
        return -EINVAL;
    might_sleep();
    error = firmware_request_nowarn(&firmware, name, nv_rs_pci_device(pci));
    if (!error)
        release_firmware(firmware);
    return error;
}
/* Process context. As nv_rs_firmware_request, without the loader's warning when the file is
 * missing (and without the user-mode helper fallback): for an optional file whose absence is
 * normal, the GP100 private per-card image on a plain load. */
int nv_rs_firmware_request_nowarn(struct nv_rs_pci *pci, const char *name, const u8 **data,
                                  size_t *size, void **handle)
{
    const struct firmware *firmware;
    int error;
    if (!pci || !name || !data || !size || !handle)
        return -EINVAL;
    might_sleep();
    error = firmware_request_nowarn(&firmware, name, nv_rs_pci_device(pci));
    if (error)
        return error;
    *data = firmware->data;
    *size = firmware->size;
    *handle = (void *)firmware;
    return 0;
}
/* A plain load (none of gp100_pmu_rtos, gp100_pmu_step, gp100_pmu_perf, gp100_pmu_hub given) on a
 * P100: the automatic choice of the clock plan (adapter_start.rs gp100_plan_choice; reasons in
 * nv_rs_core::gpu::gp100_plan_default::Why). Rust calls this once per device and bind. reason 0:
 * the plan, a the bus; 1 no address; 2 no plan for the card, a domain << 16 | bus << 8 | devfn;
 * 3 gp100_pmu_plan_top refused, a its value; 4 the file not loaded, a the bus, b the errno; 5 the
 * file fails its checks, a the bus, b the check; 6 no slot. */
void nv_rs_gp100_plan_default_log(struct nv_rs_pci *pci, u32 reason, u32 a, u32 b)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    static const char *const checks[] = { "?", "magic", "length", "record count", "record header",
                                          "record size", "CRC32", "trailing bytes" };

    if (!device)
        return;
    switch (reason) {
    case 0:
        dev_info(device, "GP100 clock plan on: no gp100_pmu_* parameter given and the private per-card image nvidia-rs/gp100-replay-%02x.bin passed its checks, so the card runs NVIDIA's clock plan as with gp100_pmu_rtos=4 gp100_pmu_step=15 gp100_pmu_perf=1 gp100_pmu_hub=1 (gp100_pmu_rtos=0 switches it off)\n", a & 0xff);
        break;
    case 1:
        dev_info(device, "GP100 clocks stay at their boot values: the PCI address could not be read, so no clock plan applies\n");
        break;
    case 2:
        dev_info(device, "GP100 clocks stay at their boot values: this card (%04x:%02x:%02x.%x) has no built-in clock plan\n",
                 a >> 16, (a >> 8) & 0xff, (a >> 3) & 0x1f, a & 7);
        break;
    case 3:
        dev_info(device, "GP100 clocks stay at their boot values: gp100_pmu_plan_top=%u is not a value the clock plan accepts\n", a);
        break;
    case 4:
        dev_info(device, "GP100 clocks stay at their boot values: the private per-card image nvidia-rs/gp100-replay-%02x.bin is %s (%d), so the clock plan does not run\n",
                 a & 0xff, (int)b == -ENOENT ? "not installed" : "not readable", (int)b);
        break;
    case 5:
        dev_info(device, "GP100 clocks stay at their boot values: the private per-card image nvidia-rs/gp100-replay-%02x.bin fails its %s check, so the clock plan does not run\n",
                 a & 0xff, b < ARRAY_SIZE(checks) ? checks[b] : "?");
        break;
    case 7:
        dev_warn(device, "GP100 clock plan: this card is not one the plan was made for (PCI %04x:%04x; the plan's ladders were made on Tesla P100 PCIe 16 GB boards, 10de:15f8), so the plan is off and the card keeps its boot clocks and boot voltage\n",
                 a >> 16, a & 0xffff);
        break;
    default:
        dev_info(device, "GP100 clocks stay at their boot values: the clock plan choice could not be recorded for this device (reason %u)\n", reason);
        break;
    }
}
/* The GP100 signed runtime was not taken (adapter_start.rs gp100_runtime_fallback; reasons and
 * notes in nv_rs_core::gpu::gp100_fallback). Rust calls this once per reason per device and
 * bind. reason 2: a usable VRAM, b WPR shadow, c legacy window floor (MiB). reasons 3 and 4:
 * a files missing, b files probed, c bit 0 when none was found, bit 1 fecs_bl.bin missing,
 * bit 2 gpccs_bl.bin missing (gp100_fallback::Survey::log_flags); name the first missing file
 * or NULL. reason 5: the legacy runtime is up on the GP100 after one of those fallbacks. */
void nv_rs_gp100_runtime_fallback_log(struct nv_rs_pci *pci, u32 reason, u32 a, u32 b, u32 c,
                                      const char *name)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;
    const char *step = reason == 3 ? "GR netlist" : "FECS/GPCCS/ACR";

    if (!device)
        return;
    switch (reason) {
    case 1:
        dev_warn(device, "GP100 runtime path not taken: this first open does not run on the GPU's runtime thread (nvidia_rs_rtN), e.g. a direct open of the device node; legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n");
        break;
    case 2:
        dev_warn(device, "GP100 runtime path not taken: usable VRAM %u MiB is too small (WPR shadow at %u MiB is not above the legacy window floor at %u MiB; more than 1024 MiB needed, check vram_limit_mb); legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n",
                 a, b, c);
        break;
    case 3:
    case 4:
        if (c & 1)
            dev_warn(device, "GP100 runtime path not taken: firmware directory nvidia/gp100 is missing or empty (none of its %u files found, %s step); install linux-firmware's nvidia/gp100 files and reload nvidia_rs; legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n",
                     b, step);
        else if (name)
            dev_warn(device, "GP100 runtime path not taken: firmware %s is missing (%u of %u nvidia/gp100 files missing, %s step); install linux-firmware's nvidia/gp100 files and reload nvidia_rs; legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n",
                     name, a, b, step);
        else
            dev_warn(device, "GP100 runtime path not taken: an nvidia/gp100 firmware request failed with ENOENT (%s step), but all %u files load now; check linux-firmware's nvidia/gp100 files and reload nvidia_rs; legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n",
                     step, b);
        if (c & 6)
            dev_warn(device, "GP100 firmware missing: %s%s%s; in linux-firmware nvidia/gp100/gr/fecs_bl.bin and nvidia/gp100/gr/gpccs_bl.bin are links to files in nvidia/gm200/gr/, so both the nvidia/gp100 and the nvidia/gm200 directories must be installed\n",
                     (c & 2) ? "nvidia/gp100/gr/fecs_bl.bin" : "",
                     (c & 6) == 6 ? " and " : "",
                     (c & 4) ? "nvidia/gp100/gr/gpccs_bl.bin" : "");
        break;
    case 5:
        dev_warn(device, "GP100 runtime did NOT start: this GPU runs on the legacy Pascal fallback path (see the \"GP100 runtime path not taken\" warning above); FECS/GPCCS are not running and CUDA will not work on this path\n");
        break;
    default:
        dev_warn(device, "GP100 runtime path not taken (reason %u); legacy Pascal path instead, FECS/GPCCS will not start and CUDA work will hang\n",
                 reason);
        break;
    }
}
/* GP100 clock plan, a limit move that did not arrive (gp100_pmu.rs Rtos::lower_ceiling and
 * Rtos::failed_down; the card went back to the rung it held, checked). Rust calls this once per
 * event, never per tick; clocks in MHz as nvidia-smi shows them. event 1: a asked, b held.
 * event 2: a failed, b held, c the new highest clock. event 3: a failed, b held, c failures
 * in a row. Moves down that did not settle (the card went back up): event 4 a asked, b held;
 * event 5 the same for the idle drop. The card is not one the plan was made for (gp100_pmu.rs
 * Rtos::ladder_refused, before the first voltage request): event 6 a vendor << 16 | device;
 * event 7 a rail << 24 | its evaluated limit (uV), b..c the ladder card's range; event 8 a the
 * refusal code, b the word. */
/* GP100 board power through NVIDIA's PMU firmware (gp100_pmgr.rs). kind: 1 not started (a = why,
 * b = gp100_pmgr, c = gp100_pmu_step), 2 the SETs answered (a = the SETs left out, bit stock
 * index - 5), 3 PMGR_LOAD answered (a as for 2), 4 the first reading (a = mW, b = mask, c = channel 0's first
 * word), 5 stopped (a = stock index, b = function, c = status), 6 the unload answered, 7 the first reading outside the window, 8 dropped
 * after a PMU halt or guard trip (a = 1 after PMGR_LOAD, b = latch bits, c = phase), 9 THERM
 * function 2 answered (a = body). */
void nv_rs_gp100_pmgr_log(struct nv_rs_pci *pci, u32 kind, u32 a, u32 b, u32 c)
{
    static const char *const off[] = {
        "?", "gp100_pmgr has a bit other than 1, 2, 4, 8 and 16, a bit without 1, or leaves out a SET class without every later one", "PMGR stopped earlier in this module's life",
        "the clock plan's settings are not in force (gp100_pmu_rtos=4, gp100_pmu_step=15 without 16 added)",
        "this card has no built-in clock plan (gp100_pmu_perf, board and address)",
    };
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;

    if (!device)
        return;
    switch (kind) {
    case 1:
        dev_warn(device, "GP100 PMGR off: %s (gp100_pmgr=%u gp100_pmu_step=%u); nothing PMGR is sent\n",
                 a < ARRAY_SIZE(off) ? off[a] : off[0], b, c);
        break;
    case 2:
        dev_info(device, "GP100 PMGR: the PMGR SETs (classes 0x2a, 0x26, 0x27, 0x28, 0x29, from this card's private image) were sent in stock order and answered; left out (gp100_pmgr bits 4, 8, 16): %s%s%s\n",
                 a & 0x10 ? "0x29 " : "", a & 0x08 ? "0x28 " : "", a & 0x04 ? "0x27" : (a ? "" : "none"));
        break;
    case 3:
        if (a & 0x10)
            dev_info(device, "GP100 PMGR: PMGR_LOAD answered; NVIDIA's firmware runs its power monitor without its power policies (none sent, so it caps nothing); power.draw is read from it once a second while the plan holds%s\n",
                     a & 0x08 ? " (no monitor sent: N/A here)" : "");
        else
            dev_info(device, "GP100 PMGR: PMGR_LOAD answered; NVIDIA's firmware runs its power monitor and policies with the limits in this card's image; power.draw is read from it once a second while the plan holds\n");
        break;
    case 4:
        dev_info(device, "GP100 PMGR: first board power reading %u.%03u W (mask 0x%x, channel 0 word 0x%x)\n",
                 a / 1000, a % 1000, b, c);
        break;
    case 5:
        dev_warn(device, "GP100 PMGR stopped for this module's life: stock request #%u (PMGR function %u) got 0x%x (0x1xxxx: the transport refused or failed, 0x20000: the transport stopped, 0x3xxxx: not built from the image); no more PMGR requests are sent, power.draw is N/A, the clock plan goes on\n",
                 a, b, c);
        break;
    case 6:
        dev_info(device, "GP100 PMGR: unloaded after the last point\n");
        break;
    case 7:
        dev_warn(device, "GP100 PMGR: a board power reading of %u mW (mask 0x%x, channel 0 word 0x%x) is outside 0..300 W or not filled; power.draw is N/A for it\n",
                 a, b, c);
        break;
    case 8:
        dev_warn(device, "GP100 PMGR dropped for this module's life: the PMU %s after %s (latch 0x%x, phase %u); the bring-up's retry runs the clock plan without PMGR\n",
                 b & 2 ? "halted" : "tripped the voltage guard", a ? "PMGR_LOAD" : "the PMGR SETs", b, c);
        break;
    case 9:
        dev_info(device, "GP100 PMGR: THERM function 2 with body %u answered (gp100_pmgr bit 2, stock's request %s)\n",
                 a, a ? "after PMGR_LOAD" : "before the PMGR unload");
        break;
    default:
        dev_warn(device, "GP100 PMGR: event %u (0x%x, 0x%x, 0x%x)\n", kind, a, b, c);
        break;
    }
}

/* GP100 power cap (gp100_pwr_cap, gp100_power_cap.rs). kind: 1 engaged (a = cap mW, b = mean mW,
 * c = MHz now the highest), 3 released (a = cap mW or 0 when cleared, b = mean mW), 4 at the floor
 * (a = cap mW, b = mean mW, c = MHz), 5 reading lost (a = cap mW, c = MHz held at most, 0: none). */
void nv_rs_gp100_cap_log(struct nv_rs_pci *pci, u32 kind, u32 a, u32 b, u32 c)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;

    if (!device)
        return;
    switch (kind) {
    case 1:
        dev_info(device, "GP100 power cap: board power %u.%01u W is above the %u W limit (nvidia-smi -pl); the highest clock point is lowered one point at a time, now %u MHz\n",
                 b / 1000, (b % 1000) / 100, a / 1000, c);
        break;
    case 3:
        if (a)
            dev_info(device, "GP100 power cap: board power %u.%01u W is well below the %u W limit; the clock points are no longer capped\n",
                     b / 1000, (b % 1000) / 100, a / 1000);
        else
            dev_info(device, "GP100 power cap: the power limit is back at its default; the clock points are no longer capped\n");
        break;
    case 4:
        dev_warn(device, "GP100 power cap: board power %u.%01u W is above the %u W limit at the lowest point the cap uses (%u MHz); the card holds it\n",
                 b / 1000, (b % 1000) / 100, a / 1000, c);
        break;
    case 5:
        if (c)
            dev_warn(device, "GP100 power cap: no board power reading for 3 s (gp100_pmgr stopped or not answering); the %u W limit is not kept, the highest point stays at %u MHz and is not raised\n",
                     a / 1000, c);
        else
            dev_warn(device, "GP100 power cap: no board power reading for 3 s (gp100_pmgr off, stopped or not answering); the %u W limit is not kept\n",
                     a / 1000);
        break;
    default:
        dev_warn(device, "GP100 power cap: event %u (0x%x, 0x%x, 0x%x)\n", kind, a, b, c);
        break;
    }
}

void nv_rs_gp100_limit_log(struct nv_rs_pci *pci, u32 event, u32 a, u32 b, u32 c)
{
    struct device *device = pci ? nv_rs_pci_device(pci) : NULL;

    if (!device)
        return;
    switch (event) {
    case 1:
        dev_warn(device, "GP100 clock plan: the move up to %u MHz did not arrive; the card went back to %u MHz and holds it\n",
                 a, b);
        break;
    case 2:
        dev_warn(device, "GP100 clock plan: after %u MHz failed, clock moves now go to at most %u MHz for 10 minutes, or until the application clock limit is set to a different value (nvidia-smi -ac with another clock, or -rac; the same value sent again, idle and wake keep it) or the module is reloaded; holding %u MHz, the next tick moves to the highest point at or below that the limit and idle allow\n",
                 a, c, b);
        break;
    case 3:
        dev_warn(device, "GP100 clock plan: moves up stopped after %u failed in a row (the last to %u MHz; also when the next try would be below the lowest limit point); the card stays at %u MHz, with no move up and no idle drop, until the application clock limit is set to a different value (nvidia-smi -ac with another clock, or -rac; the same value sent again, idle and wake keep it) or the module is reloaded\n",
                 c, a, b);
        break;
    case 4:
        dev_warn(device, "GP100 clock plan: the move down to %u MHz did not settle; the card went back to %u MHz (its voltage had not been lowered yet) and holds it; that point is not tried again for 10 minutes, or until the application clock limit is set to a different value (nvidia-smi -ac with another clock, or -rac; the same value sent again, idle and wake keep it)\n",
                 a, b);
        break;
    case 5:
        dev_warn(device, "GP100 clock plan: the idle drop to %u MHz did not settle; the card went back to %u MHz (its voltage had not been lowered yet) and holds it; idle clocks (gp100_pmu_idle_s) are off until the module is reloaded\n",
                 a, b);
        break;
    case 6:
        dev_warn(device, "GP100 clock plan: this card is not one the plan was made for (PCI %04x:%04x; the ladders were made on Tesla P100 PCIe 16 GB boards, 10de:15f8); no voltage or clock request was sent, the card keeps its boot clocks and boot voltage\n",
                 a >> 16, a & 0xffff);
        break;
    case 7:
        dev_warn(device, "GP100 clock plan: this card is not one the plan was made for: NVIDIA's firmware evaluates its rail %u limit to %u uV, the ladder at this address was made on a card at %u..%u uV; no voltage or clock request was sent, the card keeps its boot clocks and boot voltage\n",
                 a >> 24, a & 0xffffff, b, c);
        break;
    case 8:
        dev_warn(device, "GP100 clock plan: this card is not one the plan was made for: its rail limit evaluation is missing or unlike the ladder card's (code %#x, %u uV); no voltage or clock request was sent, the card keeps its boot clocks and boot voltage\n",
                 a, b);
        break;
    case 9:
        dev_warn(device, "GP100 clock plan: GPU temperature %u C, at or above the thermal threshold %u C for 3 readings in a row; clock moves now go to at most %u MHz until it stays 5 C under the threshold for 30 s\n",
                 a, b, c);
        break;
    case 10:
        dev_warn(device, "GP100 clock plan: GPU temperature %u C, 5 C or more under the thermal threshold %u C for 30 s; the thermal ceiling is released (it held for %u s)\n",
                 a, b, c);
        break;
    default:
        dev_warn(device, "GP100 clock plan: limit move event %u (%u, %u, %u MHz)\n", event, a, b, c);
        break;
    }
}
void nv_rs_rm_api_lock(void) { mutex_lock(&rm_api); }
void nv_rs_rm_api_unlock(void) { mutex_unlock(&rm_api); }
void nv_rs_gsp_sessions_lock(void) { mutex_lock(&gsp_sessions_lock); }
void nv_rs_gsp_sessions_unlock(void) { mutex_unlock(&gsp_sessions_lock); }
unsigned long nv_rs_gpu_registry_lock(void)
{ unsigned long flags;spin_lock_irqsave(&registry_lock,flags);return flags; }
void nv_rs_gpu_registry_unlock(unsigned long flags)
{ spin_unlock_irqrestore(&registry_lock,flags); }
static struct workqueue_struct *cleanup_queue;
static atomic_t pending_owners = ATOMIC_INIT(0);
static atomic_t cleanup_retries = ATOMIC_INIT(0);
static DECLARE_WAIT_QUEUE_HEAD(owner_wait);
static bool module_init_committed;
bool nv_rs_gpu_module_get(void) { return try_module_get(THIS_MODULE); }
void nv_rs_gpu_module_put(void) { module_put(THIS_MODULE); }
void nv_rs_gpu_module_init_commit(void) { smp_store_release(&module_init_committed, true); }
bool nv_rs_gpu_module_init_committed(void) { return smp_load_acquire(&module_init_committed); }
unsigned int nv_rs_gpu_owner_pending(void) { return atomic_read(&pending_owners); }
unsigned int nv_rs_gpu_owner_retries(void) { return atomic_read(&cleanup_retries); }
unsigned int nv_rs_gpu_owner_waiters(struct nv_rs_gpu_owner *owner) { return owner ? atomic_read(&owner->operation_waiters) : 0; }
static void wait_operation(struct nv_rs_gpu_owner *owner)
{
    atomic_inc(&owner->operation_waiters);
    mutex_lock(&owner->operation);
    atomic_dec(&owner->operation_waiters);
}
static int lock_operation(void *opaque)
{
    struct nv_rs_gpu_owner *owner=opaque;
    if (in_interrupt() || irqs_disabled() || in_atomic()) return -EWOULDBLOCK;
    wait_operation(owner);
    return 0;
}
static void unlock_operation(void *opaque)
{
    struct nv_rs_gpu_owner *owner=opaque;
    mutex_unlock(&owner->operation);
}
static void owner_cleanup_finished(void)
{
    if (atomic_dec_and_test(&pending_owners))
        wake_up_all(&owner_wait);
}

static void destroy_owner(void *opaque)
{
    struct nv_rs_gpu_owner *owner = opaque;
    kfree(owner->gpu);
    kfree(owner->open_device.name);
    /* Probe failures do not consume the caller's PCI lease. The DMA context
     * has its own retained PCI reference through any delayed cleanup. */
    if (owner->owns_pci) nv_rs_pci_put(owner->pci);
    if (!owner->reboot_retained)
        owner_cleanup_finished();
    kfree(owner);
}
static void schedule_retry(void *opaque)
{
    struct nv_rs_gpu_owner *owner = opaque;
    atomic_inc(&cleanup_retries);
    pr_warn_ratelimited("nvidia_rs: retaining removed GPU for cleanup retry\n");
    queue_delayed_work(cleanup_queue, &owner->retry, msecs_to_jiffies(100));
}
static void retry_worker(struct work_struct *work)
{
    struct nv_rs_gpu_owner *owner = container_of(to_delayed_work(work), struct nv_rs_gpu_owner, retry);
    if (owner->retiring_dma) {
        if (!nv_rs_gpu_pm_retry_dma_leases(nv_rs_pci_gpu_id(owner->pci))) {
            schedule_retry(owner);
            return;
        }
        owner->retiring_dma = false;
        nv_rs_gpu_release_driver(owner->gpu);
    } else {
        nv_rs_gpu_retry_cleanup(owner->gpu);
    }
}
int nv_rs_gpu_owner_queue_init(void)
{
    cleanup_queue = alloc_ordered_workqueue("nvidia_rs_cleanup", WQ_MEM_RECLAIM);
    return cleanup_queue ? 0 : -ENOMEM;
}
void nv_rs_gpu_owner_queue_destroy(void)
{
    /* External GPU leases pin this module, but the driver's base reference
     * must not: idle bound devices still need to reach PCI remove at unload.
     * PCI unregister has stopped new owners before this call. Retained base
     * cleanup can still have a delayed timer during MODULE_STATE_GOING, so
     * wait for owners before destroying the queue; destroy_workqueue alone
     * cannot drain delayed work whose timer has not yet queued the work.
     * The final destroy also joins a worker finishing after the zero wakeup. */
    if (cleanup_queue) {
        wait_event(owner_wait, atomic_read(&pending_owners) == 0);
        destroy_workqueue(cleanup_queue);
        cleanup_queue = NULL;
    }
}
int nv_rs_gpu_owner_create(struct nv_rs_pci *pci, const struct nv_rs_probe_info *info,
        struct nv_rs_gpu_owner **result)
{
    struct nv_rs_gpu_owner *owner;
    struct device *device;
    struct pci_dev *pdev;
    int error;
    if (!result || !pci || !info || !cleanup_queue) return -EINVAL;
    *result = NULL;
    if (nv_rs_gpu_state_align() > ARCH_KMALLOC_MINALIGN || nv_rs_gpu_state_size() > 65536) return -EINVAL;
    owner = kzalloc(sizeof(*owner), GFP_KERNEL);
    if (!owner) return -ENOMEM;
    owner->pci = pci;
    /* The signed Pascal runtime (firmware reservation, quarantine, stop on remove)
     * runs on GP107 and, with the gm200 ACR on the PMU, on GP100. */
    owner->gp107 = ((info->boot0 >> 20) & 0x1ff) == 0x137 ||
                   ((info->boot0 >> 20) & 0x1ff) == 0x130;
    owner->gp100 = ((info->boot0 >> 20) & 0x1ff) == 0x130;
    mutex_init(&owner->operation);
    mutex_init(&owner->diagnostic_open);
    init_waitqueue_head(&owner->diagnostic_wait);
    mutex_init(&owner->runtime_lock);
    mutex_init(&owner->diagnostic_open_lock);
    mutex_init(&owner->runtime_clock_lock);
    init_completion(&owner->runtime_clock_done);
    init_completion(&owner->runtime_stopped);
    atomic_set(&owner->operation_waiters,0);
    INIT_DELAYED_WORK(&owner->retry, retry_worker);
    owner->gpu = kzalloc(nv_rs_gpu_state_size(), GFP_KERNEL);
    if (!owner->gpu) { kfree(owner); return -ENOMEM; }
    error = nv_rs_gpu_prepare_owned(pci, info, owner->gpu, owner, destroy_owner, schedule_retry, lock_operation, unlock_operation);
    if (error) { kfree(owner->gpu); kfree(owner); return error; }
    atomic_inc(&pending_owners);
    device=nv_rs_pci_device(pci);
    if (!device) error=-ENODEV;
    else {
        pdev=to_pci_dev(device);
        error=nv_rs_gpu_set_probe_identity(owner->gpu,(u32)pci_domain_nr(pdev->bus),
                pdev->bus->number,PCI_SLOT(pdev->devfn),PCI_FUNC(pdev->devfn),pdev->is_virtfn?1:0);
    }
    if (!error) error=nv_rs_gpu_registry_publish(owner->gpu,pci,&owner->key);
    if (error) {
        /* No registry publication on failure. Retain partial cleanup as usual,
         * while leaving the incoming PCI reference owned by the caller. */
        nv_rs_gpu_release_driver(owner->gpu);
        return error;
    }
    owner->registered=true;owner->owns_pci=true;
    *result = owner;
    return 0;
}
void *nv_rs_gpu_owner_state(struct nv_rs_gpu_owner *owner) { return owner ? owner->gpu : NULL; }
struct nv_rs_pci *nv_rs_gpu_owner_pci_get(struct nv_rs_gpu_owner *owner)
{
    if (!owner || !owner->pci)
        return NULL;
    return nv_rs_pci_get(owner->pci) ? owner->pci : NULL;
}

bool nv_rs_gpu_owner_trylock_diagnostic_open(struct nv_rs_gpu_owner *owner)
{
    return mutex_trylock(&owner->diagnostic_open);
}

void nv_rs_gpu_owner_unlock_diagnostic_open(struct nv_rs_gpu_owner *owner)
{
    mutex_unlock(&owner->diagnostic_open);
    wake_up_all(&owner->diagnostic_wait);
}

bool nv_rs_gpu_owner_wait_diagnostic_open(struct nv_rs_gpu_owner *owner, unsigned int timeout_ms)
{
    if (!wait_event_timeout(owner->diagnostic_wait,
                            nv_rs_gpu_owner_trylock_diagnostic_open(owner),
                            msecs_to_jiffies(timeout_ms)))
        return false;
    nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return true;
}

static bool nv_rs_runtime_stop_pending(struct nv_rs_gpu_owner *owner)
{
    return smp_load_acquire(&owner->runtime_stopping) &&
           !completion_done(&owner->runtime_stopped);
}

static int open_gpu_locked(struct nv_rs_gpu_owner *owner)
{
    int status;

    if (smp_load_acquire(&owner->open_removing))
        return -ENODEV;
    if (smp_load_acquire(&owner->runtime_draining))
        return -EBUSY;
    if (nv_rs_gp107_runtime_quarantined(owner->pci))
        return -EIO;

    /* If the background runtime worker already owns a live, ready session,
     * reuse it instead of re-entering first-open under misc_mtx (#57).
     * While bring-up, teardown, or AER recovery is in flight, return -EBUSY
     * instead of reporting false success or racing into first-open. Once a
     * stop and any AER recovery complete cleanly, allow first-open again. */
    if (nv_rs_runtime_stop_pending(owner) ||
        smp_load_acquire(&owner->aer_recovering) ||
        (nv_rs_gpu_pm_is_suspended(owner->gpu) &&
         !nv_rs_gpu_pm_has_resume_failed(owner->gpu)))
        return -EBUSY;
    if (smp_load_acquire(&owner->runtime_started)) {
        if (smp_load_acquire(&owner->runtime_draining) ||
            nv_rs_runtime_stop_pending(owner) ||
            smp_load_acquire(&owner->aer_recovering))
            return -EBUSY;
        return 0;
    }
    if ((READ_ONCE(owner->runtime_task) && !completion_done(&owner->runtime_stopped)) ||
        atomic_read(&owner->runtime_starting) > 0 ||
        nv_rs_runtime_stop_pending(owner) ||
        smp_load_acquire(&owner->aer_recovering))
        return -EBUSY;

    /* misc_open holds its registration lock through this callback.
     * Remove joins the callback before retiring and freeing the owner. */
    nv_rs_open_trace("glue-enter");
    if (!owner->gp107)
        return nv_rs_gpu_first_open(&owner->key);
    if (!mutex_trylock(&owner->diagnostic_open_lock))
        return -EBUSY;
    if (smp_load_acquire(&owner->runtime_draining))
        status = -EBUSY;
    else
        status = nv_rs_gpu_first_open(&owner->key);
    mutex_unlock(&owner->diagnostic_open_lock);
    return status;
}

static int open_gpu(struct inode *inode, struct file *file)
{
    struct miscdevice *device = file->private_data;
    struct nv_rs_gpu_owner *owner;
    int error;

    if (!device)
        return -ENODEV;
    owner = container_of(device, struct nv_rs_gpu_owner, open_device);
    if (!nv_rs_gpu_owner_trylock_diagnostic_open(owner))
        return -EBUSY;
    error = open_gpu_locked(owner);
    nv_rs_gpu_owner_unlock_diagnostic_open(owner);
    return error;
}

static const struct file_operations gpu_open_operations = {
    .owner = THIS_MODULE,
    .open = open_gpu,
    /* Match stock 580.178.04 nvidia_fops: omit .llseek (NULL -> -ESPIPE on all kernels). */
};

int nv_rs_gpu_owner_register_open(struct nv_rs_gpu_owner *owner)
{
    struct device *device;
    int error;

    if (!owner || !owner->pci)
        return -EINVAL;
    device = nv_rs_pci_device(owner->pci);
    if (!device)
        return -ENODEV;
    if (!owner->registered || owner->open_device.name)
        return -EINVAL;
    owner->open_device.name = kasprintf(GFP_KERNEL, "nvidia-rs-%s", dev_name(device));
    if (!owner->open_device.name)
        return -ENOMEM;
    owner->open_device.parent = device;
    owner->open_device.minor = MISC_DYNAMIC_MINOR;
    owner->open_device.mode = 0600;
    owner->open_device.fops = &gpu_open_operations;
    error = misc_register(&owner->open_device);
    if (!error) {
        owner->open_registered = true;
    } else {
        kfree(owner->open_device.name);
        owner->open_device.name = NULL;
    }
    return error;
}

void nv_rs_gpu_owner_unregister_open(struct nv_rs_gpu_owner *owner)
{
    if (!owner)
        return;
    smp_store_release(&owner->open_removing, true);
    if (owner->open_registered) {
        misc_deregister(&owner->open_device);
        owner->open_registered = false;
    }
}

void nv_rs_gpu_owner_remove(struct nv_rs_gpu_owner *owner)
{
    bool quarantined;

    if (!owner)
        return;
    nv_rs_gpu_owner_unregister_open(owner);
    quarantined = owner->gp107 && !nv_rs_gpu_owner_runtime_stop_for_remove(owner);
    nv_rs_gpu_mark_removed(owner->gpu);
    if (owner->registered) {
        int error=nv_rs_gpu_registry_retire(owner->gpu,&owner->key);
        if (error) {
            /* A live slot may still reference this storage. Preserve its
             * driver base rather than releasing an inconsistent registration. */
            pr_err("nvidia_rs: retaining GPU after registry retirement error %d\n",error);
            return;
        }
        owner->registered=false;
    }
    /* Registry entries have been unpublished. Abort new Rust operations and
     * drain an existing sequence before PCI removal; no registry lock needed
     * by a running sequence may be held here. Hardware quiescence is a separate
     * prerequisite, not a consequence of this process-context mutex. */
    wait_operation(owner);
    if (!quarantined) {
        int hbm_rc = nv_rs_gpu_retry_gp100_hbm_restore(owner->gpu);
        int p0_rc = nv_rs_gpu_retry_gv100_p0_restore(owner->gpu);
        if (hbm_rc)
            pr_err("nvidia_rs: GP100 HBM baseline restore failed (%d) during removal; retaining stock baseline\n",
                   hbm_rc);
        if (p0_rc)
            pr_err("nvidia_rs: GV100 P0/VOLT restore incomplete (%d) during removal; pinning module and retaining recovery baseline until the same die rebinds and restores, completes a verified cold reset, or host reboot\n",
                   p0_rc);
    }
    nv_rs_pci_mark_removed(owner->pci);
    unlock_operation(owner);
    if (quarantined) {
        /* The quarantined firmware retains the GPU lease and pins the
         * module when it is still live. During module exit the joined
         * worker still leaves the backing pinned for reboot. */
        owner->reboot_retained = true;
        owner_cleanup_finished();
        dev_err(nv_rs_pci_device(owner->pci),
                "nvidia_rs: GP107 retirement failed, reboot required before reuse or unload\n");
        nv_rs_gpu_release_driver(owner->gpu);
    } else if (!nv_rs_gpu_pm_retry_dma_leases(nv_rs_pci_gpu_id(owner->pci))) {
        owner->retiring_dma = true;
        schedule_retry(owner);
    } else {
        nv_rs_gpu_release_driver(owner->gpu);
    }
}
