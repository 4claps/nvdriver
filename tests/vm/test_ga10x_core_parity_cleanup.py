#!/usr/bin/env python3
"""Host test: ga10x_core_parity checks release CUDA resources on every error path (fake libcuda)."""
import ctypes, importlib.util, os

spec = importlib.util.spec_from_file_location(
    "ga10x", os.path.join(os.path.dirname(__file__), "..", "..", "tools", "vm", "ga10x_core_parity.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def must(cond, msg=""):
    """assert that survives python -O (validate_all.sh may inherit PYTHONOPTIMIZE)"""
    if not cond:
        raise AssertionError(msg)


class FakeCU:
    def __init__(self, fail=()):
        self.calls, self.fail = [], dict(fail)

    def has(self, name):
        return False

    def raw(self, name, *a):
        self.calls.append(name)
        if name in ("cuStreamCreate", "cuStreamEndCapture", "cuGraphInstantiateWithFlags") and name not in self.fail:
            next(x for x in a if hasattr(x, "_obj"))._obj.value = 1  # fake non-null handle
        return self.fail.get(name, 0)

    def call(self, name, *a):
        rc = self.raw(name, *a)
        if rc:
            raise m.CudaError(name, rc, "fake")
        return rc


class FakeG:
    def __init__(self, cu, launch_fails=False):
        self.cu, self.launch_fails = cu, launch_fails
        self.dev, self.freed, self.allocated = ctypes.c_int(0), [], []

    def alloc(self, n):
        self.allocated.append(0x1000 + len(self.allocated))  # distinct handle per allocation
        return self.allocated[-1]

    def free(self, p): self.freed.append(p)
    def h2d(self, *a): pass
    def sync(self): pass

    def d2h(self, p, n): return b"".join((i + 1).to_bytes(4, "little") for i in range(n // 4))

    def launch(self, *a):
        if self.launch_fails:
            raise RuntimeError("launch boom")


def expect(fn, g, text):
    try:
        fn(g)
    except Exception as e:
        must(text in str(e), (text, str(e)))
        return
    raise AssertionError(f"expected failure containing {text!r}")


def binding_cases():
    # CUDA ordinal 0 and NVML index 0 must be the same GPU (case/domain-width insensitive)
    m.require_same_gpu({"busid": "00000000:B3:00.0"}, "0000:b3:00.0")
    for st, cuda in (({"busid": "00000000:b3:00.0"}, "0000:b4:00.0"), ({}, "0000:b3:00.0")):
        try:
            m.require_same_gpu(st, cuda)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"different GPU accepted: {st} {cuda}")


def hwmon_cases():
    import tempfile
    # hwmon: two nvdriver nodes, the one bound to the tested BDF must be chosen; unknown BDF finds nothing
    tmp = tempfile.TemporaryDirectory()
    root = tmp.name
    for i, bdf in enumerate(("0000:01:00.0", "0000:b3:00.0")):
        hw = os.path.join(root, f"hwmon{i}")
        os.makedirs(os.path.join(root, "pci", bdf))
        os.mkdir(hw)
        open(os.path.join(hw, "name"), "w").write("nvdriver\n")
        os.symlink(os.path.join(root, "pci", bdf), os.path.join(hw, "device"))
    must(m.find_hwmon("00000000:B3:00.0", root) == os.path.join(root, "hwmon1"), "wrong hwmon for b3")
    must(m.find_hwmon("0000:01:00.0", root) == os.path.join(root, "hwmon0"), "wrong hwmon for 01")
    must(m.find_hwmon("0000:99:00.0", root) is None, "hwmon found for an absent device")
    must(m.find_hwmon("", root) == os.path.join(root, "hwmon0"), "unbound lookup")
    tmp.cleanup()


def nvml_cases():
    import tempfile
    MiB = 1 << 20
    # NVML v2 (readings differ on whether used contains reserved: either reading is accepted); stock idle capture
    must(m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 32495 * MiB), "stock idle values rejected")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 4096 * MiB, 32495 * MiB), "over-reported used accepted")
    must(not m.memory_v2_consistent(0, 0, 0, 0), "zero total accepted")
    # the other reading (used contains reserved): 274 reserved inside 274 used, free 32494
    must(m.memory_v2_consistent(32768 * MiB, 274 * MiB, 274 * MiB, 32494 * MiB), "used-includes-reserved reading rejected")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 4096 * MiB, 32494 * MiB), "over-reported used (reading 2) accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 40000 * MiB, 0, 32768 * MiB), "reserved above total accepted")
    # neither reading: free too small, or free not reduced by reserved (round-11 bug of the first either-sum form)
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 0), "free=0 accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 0, 32768 * MiB), "free not reduced by reserved accepted")
    must(not m.memory_v2_consistent(32768 * MiB, 274 * MiB, 100 * MiB, 32768 * MiB), "used below reserved, sum too big accepted")
    # CUmemAllocationProp is 32 bytes (allocFlags is 8)
    must(ctypes.sizeof(m.CuMemAllocationProp) == 32 and ctypes.sizeof(m.CuMemAllocFlags) == 8, "alloc prop layout")
    # ProcView: `mount` missing -> RuntimeError and no leaked directory
    made, o_isfile, o_run, o_mk = [], m.os.path.isfile, m.subprocess.run, m.tempfile.mkdtemp
    m.os.path.isfile = lambda p: False
    m.tempfile.mkdtemp = lambda **k: made.append(o_mk(**k)) or made[-1]
    def nomount(*a, **k):
        raise FileNotFoundError("mount")
    m.subprocess.run = nomount
    try:
        try:
            m.ProcView().__enter__()
        except RuntimeError as e:
            must("fresh proc mount failed" in str(e), e)
        else:
            raise AssertionError("ProcView entered without mount")
        must(len(made) == 1 and not os.path.exists(made[0]), made)
    finally:
        m.os.path.isfile, m.subprocess.run, m.tempfile.mkdtemp = o_isfile, o_run, o_mk
    # a requested lane that only skipped is not a pass
    import argparse
    ns = lambda pw: argparse.Namespace(allow_power_limit_test=pw)
    skipped = [("nvml_power_limit_roundtrip", "SKIP", False)]
    must(m.unrun_requested(skipped, ns(False)) == [], "unrequested lane flagged")
    must(len(m.unrun_requested(skipped, ns(True))) == 1, "skipped power lane accepted")
    must(m.unrun_requested([("nvml_power_limit_roundtrip", "PASS", False)], ns(True)) == [], "ran lane flagged")
    os.environ["GA10X_ALLOW_POWER_LIMIT_TEST"] = "1"
    try:
        must(m.unrun_requested(skipped, ns(False)) == ["nvml_power_limit_roundtrip_requested_not_run"], "env opt-in not seen")
    finally:
        os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    # rows that did not do the check are SKIP, with the reason
    class FakeNv:
        h = 0
        def __init__(self, lim=None, enf=None): self.lim, self.enf = lim, enf
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetPowerUsage": 100000, "nvmlDeviceGetPowerManagementLimit": self.lim,
                    "nvmlDeviceGetEnforcedPowerLimit": self.enf}[name]
        def opt(self, name, h, mn, mx):
            mn._obj.value, mx._obj.value = 100000, 300000
            return True
    os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    for nvf in (FakeNv(), FakeNv(lim=200000)):
        try:
            m.check_nvml_power(nvf, {})
        except m.Skip as e:
            must("no set/readback round trip" in str(e), e)
        else:
            raise AssertionError("power row passed without a round trip")
    cu = FakeCU(); g = FakeG(cu); g.d2h = lambda p, n: (5).to_bytes(4, "little") * (n // 4)
    try:
        m.check_graph(g)
    except m.Skip as e:
        must("cuGraphExecUpdate" in str(e) and len(g.allocated) == 2 and sorted(g.freed) == sorted(g.allocated), (e, g.freed))
    else:
        raise AssertionError("graph row passed without the update")
    # managed: data compare ok but advise/prefetch NOT_SUPPORTED -> Skip; a wrong value still FAILs
    class ManCU(FakeCU):
        bufs = []
        def raw(self, name, *a):
            if name == "cuMemAllocManaged":
                b = (ctypes.c_uint32 * 65536)(); self.bufs.append(b)
                a[0]._obj.value = ctypes.addressof(b)
                self.calls.append(name)
                return 0
            return super().raw(name, *a)
    class ManG(FakeG):
        corrupt = False
        def launch(self, name, grid, blk, st, *p):
            n = 65536
            if name == "vec_add":
                A, B, C = (ctypes.c_float * n).from_address(p[0].value), (ctypes.c_float * n).from_address(p[1].value), (ctypes.c_float * n).from_address(p[2].value)
                for i in range(n):
                    C[i] = A[i] + B[i]
                if self.corrupt:
                    C[40000] = -1.0
            elif name == "inc_u32":
                for i in range(n):
                    (ctypes.c_uint32 * n).from_address(p[0].value)[i] += 1
    cu = ManCU({"cuMemAdvise": 801, "cuMemPrefetchAsync": 801}); g = ManG(cu)
    try:
        m.check_managed(g)
    except m.Skip as e:
        must("not exercised" in str(e), e)
    else:
        raise AssertionError("managed row passed with NOT_SUPPORTED advise/prefetch")
    cu = ManCU({"cuMemAdvise": 801}); g = ManG(cu); g.corrupt = True
    try:
        m.check_managed(g)
    except RuntimeError as e:
        must("mismatch at 40000" in str(e), e)
    else:
        raise AssertionError("corrupt managed data passed")
    # async allocator unsupported: clean skip, but a teardown failure under it fails
    for fail, want in (({"cuMemAllocAsync": 801}, m.Skip), ({"cuMemAllocAsync": 801, "cuStreamDestroy_v2": 1}, RuntimeError)):
        cu = FakeCU(fail); cu.has = lambda name: True; g = FakeG(cu)
        try:
            m.check_async_alloc(g)
        except Exception as e:
            must(type(e) is want, (fail, type(e), e))
        else:
            raise AssertionError("async row passed")
    cu = FakeCU({"cuGraphDestroy": 1}); g = FakeG(cu); g.d2h = lambda p, n: (5).to_bytes(4, "little") * (n // 4)  # cleanup failure under the Skip must still fail
    try:
        m.check_graph(g)
    except m.Skip:
        raise AssertionError("cleanup failure hidden by Skip") from None
    except RuntimeError as e:
        must("cleanup failed" in str(e), e)
    else:
        raise AssertionError("graph cleanup failure passed")
    # hwmon applies to the nvdriver arm only: stock is a SKIP, not a FAIL
    must(not m.nvdriver_loaded("/nonexistent-pci-drivers"), "nvidia_rs reported loaded")
    # the Rust-arm guest bind-mounts /sys/module with only nvidia and nvidia_uvm (run_vfio_guest.py): the marker is the
    # PCI driver directory, so the Rust arm still runs the hwmon check; a stock arm (driver `nvidia`) skips it
    with tempfile.TemporaryDirectory() as t:
        for sub in ("sys_module/nvidia", "sys_module/nvidia_uvm", "pci_drivers/nvidia_rs"):
            os.makedirs(os.path.join(t, sub))
        must(m.nvdriver_loaded(os.path.join(t, "pci_drivers")), "Rust arm not detected")
        must(not m.nvdriver_loaded(os.path.join(t, "sys_module")), "stub /sys/module taken for a driver list")
        os.makedirs(os.path.join(t, "stock/nvidia"))
        must(not m.nvdriver_loaded(os.path.join(t, "stock")), "stock arm detected as nvdriver")
    orig = m.nvdriver_loaded
    m.nvdriver_loaded = lambda root="/sys/module": False
    try:
        try:
            m.check_hwmon_if_nvdriver(None, {})
        except m.Skip:
            pass
        else:
            raise AssertionError("stock driver did not skip the nvdriver hwmon check")
    finally:
        m.nvdriver_loaded = orig


def vm_guard_cases():
    import subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as t:
        vm, host, none = (os.path.join(t, n) for n in ("vm", "host", "none"))
        open(vm, "w").write("processor : 0\nflags\t\t: fpu vme hypervisor lahf_lm\n")
        open(host, "w").write("processor : 0\nflags\t\t: fpu vme lahf_lm\nmodel name : hypervisor-like name\n")
        open(none, "w").write("")
        must(m.in_vm(vm), "guest not detected")
        must(not m.in_vm(host), "host taken for a guest (flag text elsewhere in the file)")
        must(not m.in_vm(none) and not m.in_vm(os.path.join(t, "absent")), "unreadable cpuinfo taken for a guest")
        orig = m.in_vm
        try:
            m.in_vm = lambda: False
            try:
                m.require_vm()
            except SystemExit as e:
                must("outside a VM" in str(e.code), e.code)
            else:
                raise AssertionError("ran outside a VM")
            m.in_vm = lambda: True
            m.require_vm()
        finally:
            m.in_vm = orig
    # --help works anywhere; a real run on a non-VM host exits non-zero before any CUDA/NVML call
    r = subprocess.run([sys.executable, m.__file__, "--help"], capture_output=True, text=True, timeout=60, check=False)
    must(r.returncode == 0, r)
    # in-process (never the real tool on this host): with in_vm false main() and the child modes exit before any
    # NVML/CUDA/child entry point is reached
    def reached(*a, **k):
        raise AssertionError("a GPU entry point was reached outside a VM")
    saved = (m.in_vm, m.Nvml, m.Gpu, m.child_main, sys.argv)
    m.in_vm, m.Nvml, m.Gpu, m.child_main = (lambda: False), reached, reached, reached
    try:
        for argv in (["ga10x"], ["ga10x", "--child", "rc-fault"], ["ga10x", "--allow-power-limit-test"]):
            sys.argv = argv
            try:
                m.main()
            except SystemExit as e:
                must(isinstance(e.code, str) and "outside a VM" in e.code, e.code)
            else:
                raise AssertionError(f"{argv} ran outside a VM")
    finally:
        m.in_vm, m.Nvml, m.Gpu, m.child_main, sys.argv = saved


def unsupported_rows_cases():
    class Nv:
        h = 0
        def __init__(self, off=()): self.off = set(off)
        def uint(self, name, *pre, required=True):
            if name in self.off:
                if required:
                    raise AssertionError(name)
                return None
            return 50
        def opt(self, name, *a):
            if name in self.off:
                return False
            o = a[1]._obj if len(a) > 1 and hasattr(a[1], "_obj") else None
            if name == "nvmlDeviceGetMemoryInfo_v2":
                o.total, o.free = 100 << 20, 100 << 20
            elif name == "nvmlDeviceGetBAR1MemoryInfo":
                o.total, o.free = 100 << 20, getattr(self, "bar1_free", 1 << 20)
            return True
        def call(self, name, *a): pass
    # all answered: pcie/thermal rows pass; any NOT_SUPPORTED sub-query turns the row into a SKIP naming it
    must("gen=50" in m.check_nvml_pcie(Nv(), {}), "pcie")
    for fn, off, want in ((m.check_nvml_pcie, ("nvmlDeviceGetMaxPcieLinkWidth",), "max_width"),
                          (m.check_nvml_thermal, ("nvmlDeviceGetTemperatureThreshold",), "shutdown_threshold"),
                          (m.check_nvml_memory, ("nvmlDeviceGetBAR1MemoryInfo",), "bar1"),
                          (m.check_nvml_memory, ("nvmlDeviceGetMemoryInfo_v2",), "memory_v2"),
                          (m.check_nvml_clocks_pstate_util, ("nvmlDeviceGetPerformanceState",), "pstate")):
        nv = Nv(off)
        try:
            if fn is m.check_nvml_memory:
                nv.call = lambda name, h, p: (setattr(p._obj, "total", 100 << 20), setattr(p._obj, "free", 50 << 20)) if name == "nvmlDeviceGetMemoryInfo" else None
            fn(nv, {})
        except m.Skip as e:
            must(want in str(e) and "NOT_SUPPORTED" in str(e), (fn.__name__, e))
        except Exception as e:
            raise AssertionError(f"{fn.__name__}: {type(e).__name__}: {e}") from None
        else:
            raise AssertionError(f"{fn.__name__} passed with {off} NOT_SUPPORTED")
    # BAR1 free above total FAILs
    nv = Nv(); nv.bar1_free = 200 << 20
    nv.call = lambda name, h, p: (setattr(p._obj, "total", 100 << 20), setattr(p._obj, "free", 50 << 20)) if name == "nvmlDeviceGetMemoryInfo" else None
    try:
        m.check_nvml_memory(nv, {})
    except RuntimeError as e:
        must("BAR1" in str(e), e)
    else:
        raise AssertionError("BAR1 free above total accepted")
    # a valid-looking but wrong value in a neighbouring query still FAILs
    class Bad(Nv):
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetCurrPcieLinkWidth": 16, "nvmlDeviceGetMaxPcieLinkWidth": 8}.get(name, 1)
    try:
        m.check_nvml_pcie(Bad(), {})
    except RuntimeError as e:
        must("width" in str(e), e)
    else:
        raise AssertionError("width above max accepted")
    class Ps(Nv):
        def opt(self, name, *a):
            if name == "nvmlDeviceGetPerformanceState":
                a[1]._obj.value = 32
                return True
            return super().opt(name, *a)
        def call(self, name, *a): pass
    try:
        m.check_nvml_clocks_pstate_util(Ps(), {})
    except RuntimeError as e:
        must("P0..P15" in str(e), e)
    else:
        raise AssertionError("NVML_PSTATE_UNKNOWN accepted")
    # clocks: the video clock NOT_SUPPORTED skips (names it); a missing graphics clock FAILs
    for off, want in (("video", m.Skip), ("graphics", RuntimeError)):
        class Ck(Nv):
            idx = {"video": 3, "graphics": 0}[off]
            def uint(self, name, *pre, required=True):
                if name == "nvmlDeviceGetClockInfo" and pre[0].value == self.idx:
                    return None
                return 50
            def opt(self, name, *a):
                if name == "nvmlDeviceGetPerformanceState":
                    a[1]._obj.value = 0
                return True
            def call(self, name, *a): pass
        try:
            m.check_nvml_clocks_pstate_util(Ck(), {})
        except Exception as e:
            must(type(e) is want, (off, type(e), e))
        else:
            raise AssertionError(f"{off} clock unsupported passed")
    # identity: vbios/gsp version NOT_SUPPORTED is a Skip, and the identity is still recorded for later rows
    class Id(Nv):
        def string(self, name, size=96, required=True):
            return None if name == "nvmlDeviceGetVbiosVersion" else ("GPU-x" if "UUID" in name else "name")
        def call(self, name, *a):
            if name == "nvmlDeviceGetPciInfo_v3":
                a[1]._obj.busId, a[1]._obj.pciDeviceId = b"0000:01:00.0", 0x10DE
            elif name == "nvmlSystemGetDriverVersion":
                a[0].value = b"580"
        def opt(self, name, *a): return False
    st = {}
    try:
        m.check_nvml_identity(Id(), st)
    except m.Skip as e:
        must("vbios_version" in str(e) and st.get("busid") == "0000:01:00.0", (e, st))
    else:
        raise AssertionError("identity passed with vbios/gsp NOT_SUPPORTED")
    # power: unsupported usage/constraints is a Skip, not a FAIL
    for off in ("nvmlDeviceGetPowerUsage", "nvmlDeviceGetPowerManagementLimitConstraints"):
        try:
            m.check_nvml_power(Nv((off,)), {})
        except m.Skip as e:
            must("NOT_SUPPORTED" in str(e), e)
        else:
            raise AssertionError("power row passed without usage/constraints")
    # power set sits inside the try/finally: a setter that raises still restores; NOT_SUPPORTED does not try to restore
    class PNv(Nv):
        def __init__(self, set_rc, raises=False):
            super().__init__(); self.set_rc, self.raises, self.sets, self.cur = set_rc, raises, [], 200000
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetPowerUsage": 1, "nvmlDeviceGetPowerManagementLimit": self.cur,
                    "nvmlDeviceGetEnforcedPowerLimit": self.cur}[name]
        def opt(self, name, *a):
            a[1]._obj.value, a[2]._obj.value = 100000, 300000
            return True
        def raw(self, name, h, v):
            self.sets.append(v.value)
            if self.raises and len(self.sets) == 1:
                raise OSError("setter boom")
            if not self.set_rc:
                self.cur = v.value
            return self.set_rc
    class RNv(PNv):  # set path variants: ok round trip, no-op setter, restore refused
        def __init__(self, mode):
            super().__init__(0); self.mode = mode
        def raw(self, name, h, v):
            self.sets.append(v.value)
            if self.mode == "noop":
                return 0
            if self.mode == "refuse_restore" and len(self.sets) == 2:
                return 4
            if self.mode == "rc_set" and len(self.sets) == 1:  # the setter applied the value but reports a failure
                self.cur = v.value
                return 999
            if self.mode == "rc_restore" and len(self.sets) == 2:  # status says failed although the value reads back
                self.cur = v.value
                return 999
            self.cur = v.value
            return 0
    os.environ["GA10X_ALLOW_POWER_LIMIT_TEST"] = "1"
    om = (m.require_same_gpu, m.cuda_ordinal0_busid, m.CU)
    m.require_same_gpu, m.cuda_ordinal0_busid, m.CU = (lambda *a: None), (lambda cu: ""), (lambda: None)
    try:
        nv = PNv(0, raises=True)
        try:
            m.check_nvml_power(nv, {})
        except OSError:
            must(len(nv.sets) == 2 and nv.sets[-1] == 200000, nv.sets)
        else:
            raise AssertionError("setter exception swallowed")
        nv = RNv("ok")
        must("verified" in m.check_nvml_power(nv, {}) and nv.sets == [198000, 200000] and nv.cur == 200000, nv.sets)
        for mode, text in (("noop", "the limit reads"), ("refuse_restore", "FAILED TO RESTORE"), ("rc_restore", "FAILED TO RESTORE")):
            nv = RNv(mode)
            try:
                m.check_nvml_power(nv, {})
            except RuntimeError as e:
                must(text in str(e), (mode, e))
            else:
                raise AssertionError(f"power {mode} passed")
        # limit 100500 with minimum 100000: the downward step is too small, the upward one is used
        nv = RNv("ok"); nv.cur = 100500
        m.check_nvml_power(nv, {})
        must(nv.sets == [102500, 100500], nv.sets)
        nv = RNv("rc_set")
        try:
            m.check_nvml_power(nv, {})
        except Exception as e:
            must("nvmlReturn=999" in str(e) and nv.sets == [198000, 200000] and nv.cur == 200000, (e, nv.sets, nv.cur))
        else:
            raise AssertionError("failing setter passed")
        # a refused setter changed nothing: no restore call, no false "FAILED TO RESTORE"
        nv = PNv(4)
        try:
            m.check_nvml_power(nv, {})
        except Exception as e:
            must("FAILED TO RESTORE" not in str(e) and len(nv.sets) == 1, (e, nv.sets))
        else:
            raise AssertionError("refused setter passed")
        # a different GPU is never mutated
        m.require_same_gpu = om[0]
        nv = RNv("ok")
        try:
            m.check_nvml_power(nv, {"busid": "0000:01:00.0"})
        except RuntimeError:
            must(nv.sets == [], nv.sets)
        else:
            raise AssertionError("mutated a GPU that is not the compute target")
        m.require_same_gpu = lambda *a: None
        nv = PNv(m.NVML_NOT_SUPPORTED)
        try:
            m.check_nvml_power(nv, {})
        except m.Skip:
            must(len(nv.sets) == 1, nv.sets)
        else:
            raise AssertionError("NOT_SUPPORTED setter passed")
    finally:
        m.require_same_gpu, m.cuda_ordinal0_busid, m.CU = om
        os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)


def child_result_cases():
    import subprocess
    def cp(rc, out):
        return subprocess.CompletedProcess([], rc, out, "")
    FAULT_OK, VEC_OK = cp(0, "RC_FAULT_700"), cp(0, "VEC_ADD_CHILD_OK")
    cu = FakeCU()
    g = FakeG(cu)
    g.d2h = lambda p, n: b"".join((i * 7 + 3 + m.IPC_PRE_INCS + 1).to_bytes(4, "little") for i in range(n // 4))
    orig = m.run_child
    def seq(*res):
        it = iter(res)
        return lambda a, timeout=120: next(it)
    def want(fn, text):
        try:
            fn(g)
        except RuntimeError as e:
            must(text in str(e), (text, str(e)))
        else:
            raise AssertionError(f"expected failure containing {text!r}")
    try:
        # each child result is judged on its own: the other one is good
        m.run_child = seq(cp(1, "RC_FAULT_700"), VEC_OK)
        want(m.check_rc_fault_and_recovery, "fault child did not get")
        m.run_child = seq(cp(0, "nothing"), VEC_OK)
        want(m.check_rc_fault_and_recovery, "fault child did not get")
        m.run_child = seq(FAULT_OK, cp(1, "VEC_ADD_CHILD_OK"))
        want(m.check_rc_fault_and_recovery, "fresh process vec_add")
        m.run_child = seq(FAULT_OK, cp(0, "nothing"))
        want(m.check_rc_fault_and_recovery, "fresh process vec_add")
        for res in (cp(1, "IPC_CHILD_OK"), cp(0, "no marker")):
            m.run_child = seq(res)
            want(m.check_ipc, "IPC child failed")
        m.run_child = seq(cp(0, "IPC_CHILD_OK"))
        must("cuIpcGet" in m.check_ipc(g), "good ipc child rejected")
    finally:
        m.run_child = orig


def hwmon_value_cases():
    import tempfile
    base = {"temp1_input": 40000, "temp1_max": 90000, "temp1_crit": 95000, "power1_average": 1, "power1_cap": 2,
            "in0_input": 1, "gpc_clock_mhz": 1, "mem_clock_mhz": 1, "gpu_util_pct": 1, "mem_util_pct": 1, "pstate": "P8"}
    orig_find = m.find_hwmon
    with tempfile.TemporaryDirectory() as t:
        m.find_hwmon = lambda bdf="": t
        try:
            def run(**over):
                for k, v in {**base, **over}.items():
                    open(os.path.join(t, k), "w").write(f"{v}\n")
                return m.check_hwmon(None, {})
            must("pstate=P8" in run(), "valid node rejected")
            for over, text in (({"pstate": "P32"}, "pstate"), ({"pstate": ""}, "pstate"), ({"gpc_clock_mhz": -1}, "negative"),
                               ({"in0_input": -5}, "negative"), ({"gpu_util_pct": 101}, "out of range")):
                try:
                    run(**over)
                except RuntimeError as e:
                    must(text in str(e), (over, e))
                else:
                    raise AssertionError(f"hwmon {over} accepted")
            # no hwmon class at all (CONFIG_HWMON off): Skip; a missing node on a kernel that has the class is a FAIL
            m.find_hwmon = lambda bdf="": None
            orig_isdir = m.os.path.isdir
            m.os.path.isdir = lambda p: False if p == "/sys/class/hwmon" else orig_isdir(p)
            try:
                try:
                    m.check_hwmon(None, {})
                except m.Skip:
                    pass
                else:
                    raise AssertionError("no hwmon class not skipped")
                m.os.path.isdir = lambda p: True if p == "/sys/class/hwmon" else orig_isdir(p)
                try:
                    m.check_hwmon(None, {})
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("missing node on a hwmon kernel passed")
            finally:
                m.os.path.isdir = orig_isdir
        finally:
            m.find_hwmon = orig_find
    # NVML telemetry range checks
    class T:
        h = 0
        def uint(self, name, *pre, required=True):
            return {"nvmlDeviceGetFanSpeed": 4294967295, "nvmlDeviceGetPowerUsage": 4294967295}.get(name, 1)
        def opt(self, name, *a):
            if name == "nvmlDeviceGetPerformanceState":
                a[1]._obj.value = 0
            if name == "nvmlDeviceGetPowerManagementLimitConstraints":
                a[2]._obj.value, a[3]._obj.value = 100000, 300000
            return True
        def call(self, name, *a): pass
    for fn in (m.check_nvml_clocks_pstate_util, m.check_nvml_power):
        try:
            fn(T(), {})
        except RuntimeError as e:
            must("out of range" in str(e) or "implausible" in str(e), (fn.__name__, e))
        else:
            raise AssertionError(f"{fn.__name__} accepted an impossible value")


def verdict_cases():
    import io, contextlib, sys
    # a FAIL row from a check, and a requested lane that only skipped, each fail the run
    class FNv:
        def shutdown(self): pass
    def fail_check(nv, st):
        raise RuntimeError("stub fail")
    def skip_check(nv, st):
        raise m.Skip("stub skip")
    def noop(*a, **k): return "ok"
    def fail_check_g(g):
        raise RuntimeError("stub cuda fail")
    def mainrun(checks, argv, gpu=None):
        saved = (m.Nvml, m.Gpu, m.require_vm, sys.argv, m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory,
                 m.check_nvml_clocks_pstate_util, m.check_nvml_thermal, m.check_nvml_power, m.nvdriver_loaded, m.check_proc)
        m.Nvml, m.Gpu, m.require_vm, sys.argv = FNv, gpu or (lambda: (_ for _ in ()).throw(RuntimeError("no gpu"))), (lambda: None), argv
        (m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory, m.check_nvml_clocks_pstate_util,
         m.check_nvml_thermal, m.check_nvml_power) = checks
        m.nvdriver_loaded, m.check_proc = (lambda *a: False), noop
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = m.main()
        finally:
            (m.Nvml, m.Gpu, m.require_vm, sys.argv, m.check_nvml_identity, m.check_nvml_pcie, m.check_nvml_memory,
             m.check_nvml_clocks_pstate_util, m.check_nvml_thermal, m.check_nvml_power, m.nvdriver_loaded, m.check_proc) = saved
        return rc, out.getvalue()
    # all checks pass: exit 0 and the PASS banner (a wrong rc on the PASS path is caught)
    class OkGpu:
        name, sm, cu = "n", (8, 9), None
        def close(self): pass
    def ident(nv, st):
        st.update(busid="0000:01:00.0", nvml_name="n")
        return "ok"
    names = ("check_vec_add", "check_fp64_int32_shfl", "check_streams_pinned", "check_async_alloc", "check_managed",
             "check_graph", "check_vmm", "check_ipc", "check_rc_fault_and_recovery", "check_hwmon_if_nvdriver")
    sv = {n: getattr(m, n) for n in names + ("require_same_gpu", "cuda_ordinal0_busid")}
    try:
        for n in names:
            setattr(m, n, noop)
        m.require_same_gpu, m.cuda_ordinal0_busid = (lambda *a: None), (lambda cu: "")
        def run_ok(checks, argv):
            old = m.Gpu
            try:
                r = mainrun(checks, argv, gpu=OkGpu)
            finally:
                m.Gpu = old
            return r
        rc, o = run_ok((ident, noop, noop, noop, noop, skip_check), ["ga10x"])
        must(rc == 0 and "GA10X_CORE_PARITY_PASS" in o and "cuda_ctx_teardown" in o and "cuda_nvml_same_gpu" in o, (rc, o))
        m.check_vmm = fail_check_g
        rc, o = run_ok((ident, noop, noop, noop, noop, skip_check), ["ga10x"])
        must(rc == 1 and "GA10X_CORE_PARITY_PASS" not in o, (rc, o))
    finally:
        for n, v in sv.items():
            setattr(m, n, v)
    rc, o = mainrun((noop, noop, noop, noop, noop, skip_check), ["ga10x", "--allow-power-limit-test"])
    must(rc == 1 and "nvml_power_limit_roundtrip_requested_not_run" in o, (rc, o))
    os.environ.pop("GA10X_ALLOW_POWER_LIMIT_TEST", None)
    rc, o = mainrun((fail_check, noop, noop, noop, noop, skip_check), ["ga10x"])
    must(rc == 1 and "nvml_identity_pci" in o.split("GA10X_CORE_PARITY_FAIL")[-1], (rc, o))
    must("cuda_context_ptx_jit" in o, o)
    def boom(*a, **k):
        raise RuntimeError("stub")
    saved = (m.Nvml, m.Gpu, m.require_vm, sys.argv)
    m.Nvml, m.Gpu, m.require_vm, sys.argv = boom, boom, lambda: None, ["ga10x"]
    old_loaded, m.nvdriver_loaded = m.nvdriver_loaded, (lambda *a: False)  # never read a live hwmon node from the host
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            rc = m.main()
    finally:
        m.Nvml, m.Gpu, m.require_vm, sys.argv = saved
        m.nvdriver_loaded = old_loaded
    must(rc == 1 and "GA10X_CORE_PARITY_FAIL" in out.getvalue() and "GA10X_CORE_PARITY_PASS" not in out.getvalue(), (rc, out.getvalue()))


def main():
    for k in [k for k in os.environ if k.startswith("GA10X_")] + ["LC_ALL"]:
        os.environ.pop(k, None)  # the cases must not depend on the caller's environment
    # graph: launch fails after BeginCapture -> capture ended, stream/buffers released, original error kept
    cu = FakeCU(); g = FakeG(cu, launch_fails=True)
    expect(m.check_graph, g, "launch boom")
    must(cu.calls.count("cuStreamEndCapture") == 1 and "cuStreamDestroy_v2" in cu.calls
         and len(g.allocated) == 2 and sorted(g.freed) == sorted(g.allocated), (cu.calls, g.allocated, g.freed))

    # vmm: reserve fails -> handle released, nothing unmapped
    cu = FakeCU({"cuMemAddressReserve": 2}); g = FakeG(cu)
    expect(m.check_vmm, g, "cuMemAddressReserve")
    must("cuMemRelease" in cu.calls and "cuMemUnmap" not in cu.calls, cu.calls)

    # cleanup failure must not pass silently
    cu = FakeCU({"cuMemRelease": 1}); g = FakeG(cu)
    try:
        m.check_vmm(g)
    except Exception as e:
        must("cuMemRelease" in str(e), e)
    else:
        raise AssertionError("expected failure")
    # fp64 / vec_add: launch fails -> every buffer freed
    for fn in (m.check_fp64_int32_shfl, m.check_vec_add):
        cu = FakeCU(); g = FakeG(cu, launch_fails=True)
        expect(fn, g, "launch boom")
        must(g.allocated and sorted(g.freed) == sorted(g.allocated), (fn.__name__, g.allocated, g.freed))

    # graph: second alloc fails -> first buffer still freed
    cu = FakeCU(); g = FakeG(cu)
    orig_alloc = g.alloc

    def flaky(n):
        if g.allocated:
            raise RuntimeError("alloc boom")
        return orig_alloc(n)
    g.alloc = flaky
    expect(m.check_graph, g, "alloc boom")
    must(len(g.allocated) == 1 and g.freed == g.allocated, (g.allocated, g.freed))

    # IPC handles must be exactly 64 bytes
    try:
        m.ipc_handle_from_bytes(b"\x01" * 8)
    except ValueError:
        pass
    else:
        raise AssertionError("short IPC handle accepted")

    binding_cases()
    hwmon_cases()
    nvml_cases()
    vm_guard_cases()
    unsupported_rows_cases()
    child_result_cases()
    hwmon_value_cases()
    verdict_cases()
    print("ga10x_core_parity cleanup: ok")


if __name__ == "__main__":
    main()
