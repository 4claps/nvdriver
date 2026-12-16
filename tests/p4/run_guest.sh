#!/bin/sh
# Guest-side wrapper: stage optional /proc/driver/nvidia version/registry nodes, dump
# nvdriver's telemetry surface, then run the sm_61 CUDA smoke test.
#
# Host-side setup before launching via tools/vm/run_vfio_guest.py:
#   1. Build the sm_61 smoke binary (static cudart so it uses host /usr libcuda.so.1):
#        mkdir -p target/p4
#        nvcc -arch=sm_61 --cudart=static tests/p4/p4_smoke.cu -o target/p4/p4_smoke
#   2. (Optional) Capture stock /proc/driver/nvidia/{version,registry} from a stock host
#      or --driver stock VM run if you want matching version/registry files staged:
#        mkdir -p target/p4/procdriver-files
#        cp /proc/driver/nvidia/version /proc/driver/nvidia/registry target/p4/procdriver-files/
#   3. Run inside the VFIO guest:
#        sudo python3 tools/vm/run_vfio_guest.py --bdf <PCI_BDF> --driver rust --cmd /repo/tests/p4/run_guest.sh
for f in /repo/target/p4/procdriver-files/*; do
    [ -e "$f" ] || continue
    cp -f "$f" /tmp/proc_driver/nvidia/ 2>/dev/null || true
done

echo "--- EVIDENCE: procdriver tree ---"
ls /tmp/proc_driver/nvidia/ 2>/dev/null
echo "--- EVIDENCE: per-gpu information ---"
cat "/tmp/proc_driver/nvidia/gpus/0000:01:00.0/information" 2>/dev/null || echo "(no information file)"
echo "--- EVIDENCE: /dev/nvidia* ---"
ls -l /dev/nvidia* 2>/dev/null | head -10
echo "--- EVIDENCE: hwmon (name=nvdriver) ---"
for h in /sys/class/hwmon/hwmon*; do
    n=$(cat "$h/name" 2>/dev/null)
    [ "$n" = "nvdriver" ] || continue
    echo "hwmon=$h name=$n temp=$(cat $h/temp1_input 2>/dev/null) power=$(cat $h/power1_average 2>/dev/null) gpc=$(cat $h/gpc_clock_mhz 2>/dev/null) mem=$(cat $h/mem_clock_mhz 2>/dev/null) util=$(cat $h/gpu_util_pct 2>/dev/null)"
done
echo "--- EVIDENCE: module params in use ---"
cat /sys/module/nvidia_rs/parameters/driver_version 2>/dev/null
echo "--- EVIDENCE: nvidia-smi ---"
/usr/bin/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -4

echo "--- SMOKE ---"
if [ ! -x /repo/target/p4/p4_smoke ]; then
    echo "SMOKE: FAIL missing /repo/target/p4/p4_smoke"
    echo "Build on host first: mkdir -p target/p4 && nvcc -arch=sm_61 --cudart=static tests/p4/p4_smoke.cu -o target/p4/p4_smoke"
    exit 1
fi
/repo/target/p4/p4_smoke
RC=$?

echo "--- nvidia_rs dmesg ---"
dmesg | grep -iE "nvidia_rs|bringup|acr|pmu|xid" | tail -40
exit $RC
