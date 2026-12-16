#!/usr/bin/env python3
"""Pure-FMA CUDA load via libcuda + JIT'd PTX (no nvcc/torch needed). usage: gpu_load.py SECONDS. Prints "pci_bus_id=<bdf>" once the device is known and "load_ready=1" after its first kernel has completed"""
import ctypes as C, errno, glob, math, os, signal, sys, time

try:
    DURATION = float(sys.argv[1])
except (IndexError, ValueError):
    sys.exit("usage: gpu_load.py SECONDS")
if not math.isfinite(DURATION) or DURATION <= 0:  # nan/inf/zero/negative would run no load or never stop
    sys.exit("SECONDS must be a finite number > 0")
# hard deadline outside the CUDA calls: a hung cuInit/cuCtxSynchronize cannot be stopped by the loop check below,
# the default SIGALRM action ends a process that is running or in an interruptible wait; a task stuck in an
# uninterruptible (D state) kernel wait cannot be ended by any signal, so this is a deadline, not a guarantee
signal.alarm(math.ceil(DURATION) + 30)

# Health gate from AGENTS.md section 2: never open /dev/nvidia* on a sick driver.
# (the same check lives in tools/ac_unplug_log.sh and tools/dev_health.sh, see the comment there; GPU_LOAD_PROC is a test hook)
PROC = os.environ.get("GPU_LOAD_PROC", "/proc")
try:
    with open(f"{PROC}/sys/kernel/tainted") as f:
        taint = int(f.read().strip())
except (OSError, ValueError) as e:
    sys.exit(f"failed to read /proc/sys/kernel/tainted ({e}): stop")
if taint & 128:
    sys.exit(f"kernel oops taint ({taint}): stop")
# hidepid hides other users' tasks, so a stuck root-owned nvidia task would be invisible to the scan below
try:
    with open(f"{PROC}/self/mounts", errors="replace") as f:
        for ln in f:
            m = ln.split()
            if len(m) > 3 and m[1] == "/proc" and m[2] == "proc" and any(
                    o.startswith("hidepid=") and o[8:] not in ("0", "off") for o in m[3].split(",")):
                if os.geteuid() != 0:
                    sys.exit("/proc is mounted with hidepid: other users' tasks are hidden, the D-state gate cannot pass (run as root): stop")
except OSError as e:
    sys.exit(f"failed to read /proc/self/mounts ({e}): stop")
for stat_path in glob.glob(f"{PROC}/[0-9]*/stat"):
    try:
        st = open(stat_path, errors="replace").read()
        rp = st.rfind(")")
        if rp == -1:
            continue
        comm = st[st.find("(") + 1:rp]
        state = st[rp + 2:rp + 3]
        if state == "D" and ("nv_open_q" in comm or "nvidia" in comm):
            sys.exit(f"D-state {comm} task ({os.path.dirname(stat_path)}): stop")
    except OSError as e:
        # departed processes are fine; an unreadable live one (EPERM under hidepid) could hide the stuck task
        if e.errno not in (errno.ENOENT, errno.ESRCH):
            sys.exit(f"failed to read {stat_path} ({e}): stop")

if PROC != "/proc":
    sys.exit("GPU_LOAD_PROC is a test hook: the gate passed on a fake /proc, not loading CUDA")

# shortcut: sm_50 PTX is JIT-compiled by the driver for every later arch (Volta, Turing, Ada...) (only fma/mad/cvt used); raise if a newer instruction is added.
PTX = b"""
.version 8.0
.target sm_50
.address_size 64
.visible .entry spin(.param .u64 out, .param .u32 iters)
{
 .reg .b64 %rd<3>; .reg .b32 %r<6>; .reg .f32 %f<8>; .reg .pred %p1;
 ld.param.u64 %rd1,[out]; ld.param.u32 %r1,[iters];
 mov.u32 %r2,%tid.x; mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mad.lo.s32 %r5,%r3,%r4,%r2;
 cvt.rn.f32.s32 %f1,%r5; mov.f32 %f5,0f3F800001; mov.f32 %f6,0f3F000000;
 mov.f32 %f2,%f1; mov.f32 %f3,%f1; mov.f32 %f4,%f1;
L: fma.rn.f32 %f1,%f1,%f5,%f6; fma.rn.f32 %f2,%f2,%f5,%f6;
 fma.rn.f32 %f3,%f3,%f5,%f6; fma.rn.f32 %f4,%f4,%f5,%f6;
 sub.s32 %r1,%r1,1; setp.ne.s32 %p1,%r1,0; @%p1 bra L;
 add.f32 %f1,%f1,%f2; add.f32 %f3,%f3,%f4; add.f32 %f1,%f1,%f3;
 mul.wide.s32 %rd2,%r5,4; add.s64 %rd1,%rd1,%rd2; st.global.f32 [%rd1],%f1; ret;
}
"""
cu = C.CDLL("libcuda.so.1")
def ck(r, what):
    if r: sys.exit(f"{what} failed: CUresult {r}")
BLOCKS, THREADS = 4096, 256
ck(cu.cuInit(0), "cuInit")
dev, ctx, mod, fn, buf = C.c_int(), C.c_void_p(), C.c_void_p(), C.c_void_p(), C.c_uint64()
ck(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
# identity for the paired logger: the PCI address of the device this helper really loads
_bus = C.create_string_buffer(32)
ck(cu.cuDeviceGetPCIBusId(_bus, 32, dev), "cuDeviceGetPCIBusId")
print(f"gpu_load pci_bus_id={_bus.value.decode()}", flush=True)
ck(cu.cuCtxCreate_v2(C.byref(ctx), 0, dev), "cuCtxCreate")
ck(cu.cuModuleLoadData(C.byref(mod), PTX), "cuModuleLoadData")
ck(cu.cuModuleGetFunction(C.byref(fn), mod, b"spin"), "cuModuleGetFunction")
ck(cu.cuMemAlloc_v2(C.byref(buf), BLOCKS * THREADS * 4), "cuMemAlloc")
iters = C.c_uint32(200000)
args = (C.c_void_p * 2)(C.cast(C.pointer(buf), C.c_void_p), C.cast(C.pointer(iters), C.c_void_p))
end = time.monotonic() + DURATION; n = 0
while time.monotonic() < end:
    ck(cu.cuLaunchKernel(fn, BLOCKS, 1, 1, THREADS, 1, 1, 0, None, args, None), "launch")
    ck(cu.cuCtxSynchronize(), "sync"); n += 1
    if n == 1:  # the load is really on the GPU now: the paired logger waits for this line before it prompts
        print("gpu_load load_ready=1", flush=True)
print(f"done: {n} launches")
