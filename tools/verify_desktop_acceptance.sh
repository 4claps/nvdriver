#!/usr/bin/env bash
# Phase 4 live desktop acceptance check suite (run after booting into nvidia_rs Stage 1 or Stage 2).
# Enforces AGENTS.md safety rules: checks taint + D-state before touching /dev/nvidia* and
# wraps every GPU probe in a short foreground timeout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS=0
FAIL=0
GPU_PROBE_ABORTED=0

check() {
    local is_gpu=0
    if [ "${1:-}" = "--gpu" ]; then
        is_gpu=1
        shift
    fi
    local name="$1"
    shift
    if [ "${is_gpu}" -eq 1 ] && [ "${GPU_PROBE_ABORTED}" -ne 0 ]; then
        echo "FAIL: ${name} (skipped after earlier GPU probe failure/timeout)"
        FAIL=$((FAIL + 1))
        return 0
    fi
    if "$@"; then
        echo "PASS: ${name}"
        PASS=$((PASS + 1))
    else
        echo "FAIL: ${name}"
        FAIL=$((FAIL + 1))
        if [ "${is_gpu}" -eq 1 ]; then
            GPU_PROBE_ABORTED=1
        fi
    fi
}

check_log_absent() {
    local pattern="$1"
    shift
    local out
    if ! out="$("$@")"; then
        echo "error: failed to acquire log via: $*" >&2
        return 1
    fi
    ! grep -qE -- "${pattern}" <<<"${out}"
}

nvidia_egl_vendor_json() {
    # glvnd picks the default EGL vendor; on a hybrid laptop pin the NVIDIA one so the checks test it
    local j
    for j in /usr/share/glvnd/egl_vendor.d/10_nvidia.json /etc/glvnd/egl_vendor.d/10_nvidia.json; do
        [ -r "$j" ] && { printf '%s\n' "$j"; return 0; }
    done
    return 0
}
run_gl_egl_gbm_probe() {
    local out vendor_json
    vendor_json="$(nvidia_egl_vendor_json)"
    local node gles_line
    node="$(find_nvidia_render_node)" && [ -e "${node}" ] || {
        echo "error: NVIDIA DRM render node not found" >&2
        return 1
    }
    out="$(
        [ -z "${vendor_json}" ] || export __EGL_VENDOR_LIBRARY_FILENAMES="${vendor_json}"
        timeout -k 2 15 "${PROBE}" "${node}"
    )" || return $?
    printf '%s\n' "${out}" >&2
    grep -qE 'gl_pixel=64,(12[4-9]|13[0-2]),191,255([^0-9]|$)' <<<"${out}" || return 1
    # a pixel match alone does not say which GPU rendered it: the probe's gles_result line carries the renderer
    gles_line="$(grep -E '^gles_result=' <<<"${out}" | head -n 1 || true)"
    [ -n "${gles_line}" ] || { echo "error: probe printed no gles_result (rebuild ${PROBE})" >&2; return 1; }
    # match the pattern against the renderer name only (an anchored pattern such as ^NVIDIA must work as it does for Vulkan)
    grep -qE '^gles_result=PASS renderer=' <<<"${gles_line}" &&
        grep -qE -- "${EXPECTED_GPU_PATTERN}" <<<"${gles_line#gles_result=PASS renderer=}"
}

EXPECTED_GPU_PATTERN="${EXPECTED_GPU_PATTERN:-NVIDIA}"
EXPECTED_MODE_PATTERN="${EXPECTED_MODE_PATTERN:-[0-9]+x[0-9]+}"
DRM_SYSFS_ROOT="${DRM_SYSFS_ROOT:-/sys/class/drm}"
REQUIRE_VAAPI="${REQUIRE_VAAPI:-0}"
REQUIRE_AUDIO_ELD="${REQUIRE_AUDIO_ELD:-0}"

find_nvidia_drm_card() {
    if [ -n "${EXPECTED_DRM_CARD:-}" ]; then
        printf '%s\n' "${EXPECTED_DRM_CARD}"
        return 0
    fi
    # one card for the mode check AND the render probes: the first NVIDIA card with a render node, else the first NVIDIA card
    local card base vendor first=""
    for card in "${DRM_SYSFS_ROOT}"/card[0-9]*; do
        [ -e "$card" ] || continue
        base="$(basename -- "$card")"
        case "$base" in
            card*-*) continue ;;
        esac
        vendor="$(cat "$card/device/vendor" 2>/dev/null || true)"
        if [ "${vendor,,}" = "0x10de" ]; then
            [ -n "${first}" ] || first="${base}"
            if compgen -G "${card}/device/drm/renderD*" >/dev/null; then
                printf '%s\n' "$base"
                return 0
            fi
        fi
    done
    [ -n "${first}" ] || return 1
    printf '%s\n' "${first}"
}

nvidia_card_count() {
    # PCI display-class NVIDIA functions, not DRM cards: a GPU whose DRM registration failed still counts
    local dev vendor class n=0
    for dev in "${PCI_SYSFS_ROOT:-/sys/bus/pci/devices}"/*; do
        [ -e "$dev/vendor" ] || continue
        vendor="$(cat "$dev/vendor" 2>/dev/null || true)"
        class="$(cat "$dev/class" 2>/dev/null || true)"
        if [ "${vendor,,}" = "0x10de" ] && [[ "${class,,}" == 0x03* ]]; then
            n=$((n + 1))
        fi
    done
    printf '%s\n' "${n}"
}
# EGL (4b), Vulkan and CUDA pick their device themselves and are not tied to the card chosen above: with more than one
# NVIDIA card they cannot say which card they tested, so they do not PASS (the run is not accepted).
check_one_card() {
    local name="$1" n
    [ "$name" != "--gpu" ] || name="$2"
    n="$(nvidia_card_count)"
    if [ "${n}" -gt 1 ]; then
        echo "FAIL: ${name} (${n} NVIDIA cards: the tested card is ambiguous)"
        FAIL=$((FAIL + 1))
        return 0
    fi
    check "$@"
}
run_connected_mode_probe() {
    local card
    card="$(find_nvidia_drm_card)" || return 1
    local modes=()
    shopt -s nullglob
    modes=("${DRM_SYSFS_ROOT}/${card}"-*/modes)
    shopt -u nullglob
    [ "${#modes[@]}" -gt 0 ] || return 1
    grep -qE -- "${EXPECTED_MODE_PATTERN}" "${modes[@]}" 2>/dev/null
}

extract_vulkan_device_names() {
    awk '
        /^Devices:/ { in_dev = 1; next }
        in_dev && /^[A-Za-z]/ && !/^GPU[0-9]+:/ { in_dev = 0 }
        in_dev && /^[[:space:]]*deviceName[[:space:]]*=/ {
            sub(/^[^=]*=[[:space:]]*/, "")
            print
        }
    '
}

run_vulkan_probe() {
    local out devices
    out="$(timeout -k 2 15 vulkaninfo --summary 2>/dev/null)" || return $?
    printf '%s\n' "${out}" >&2
    devices="$(extract_vulkan_device_names <<<"${out}")"
    grep -qE -- "${EXPECTED_GPU_PATTERN}" <<<"${devices}"
}

has_nvidia_vaapi_backend() {
    local dir
    if [ -n "${LIBVA_DRIVERS_PATH:-}" ]; then
        local IFS=:
        for dir in ${LIBVA_DRIVERS_PATH}; do
            [ -r "${dir}/nvidia_drv_video.so" ] && return 0
        done
    fi
    for dir in /usr/lib/x86_64-linux-gnu/dri /usr/lib64/dri /usr/lib/dri /usr/local/lib/dri; do
        [ -r "${dir}/nvidia_drv_video.so" ] && return 0
    done
    return 1
}

find_nvidia_render_node() {
    if [ -n "${EXPECTED_RENDER_NODE:-}" ]; then
        printf '%s\n' "${EXPECTED_RENDER_NODE}"
        return 0
    fi
    local card rnode
    card="$(find_nvidia_drm_card)" || return 1
    for rnode in "${DRM_SYSFS_ROOT}/${card}/device/drm"/renderD*; do
        [ -e "$rnode" ] || continue
        printf '/dev/dri/%s\n' "$(basename -- "$rnode")"
        return 0
    done
    return 1
}

driver_health_ok() {
    local taint stuck
    taint="$(cat /proc/sys/kernel/tainted 2>/dev/null || echo 0)"
    # Bit 7 (128): TAINT_DIE (oops); bit 9 (512): TAINT_WARN (kernel warning).
    if [ $((taint & (128 | 512))) -ne 0 ]; then
        return 1
    fi
    stuck="$(ps -eLo stat,comm,wchan:32 2>/dev/null | awk '$1 ~ /^D/ && ($2 ~ /nv_open_q|nvidia/) && !($2 ~ /^nvidia_rs_rt/ && $3 == "nv_rs_runtime_park_wait")')"
    [ -z "${stuck}" ]
}

run_vaapi_probe() {
    local render_node="$1" out
    out="$(LIBVA_DRIVER_NAME=nvidia NVD_BACKEND=direct timeout -k 2 15 vainfo --display drm --device "${render_node}" 2>&1)" || return $?
    printf '%s\n' "${out}" >&2
    grep -qE 'VAProfileH264|VAProfileHEVC|VAProfileAV1' <<<"${out}"
}

run_hda_eld_probe() {
    local f
    for f in "${ASOUND_PROC_ROOT:-/proc/asound}"/card*/eld#*; do
        [ -r "$f" ] || continue
        if grep -qE '^monitor_present[[:space:]]+1$' "$f" &&
           grep -qE '^eld_valid[[:space:]]+1$' "$f"; then
            grep -E '^(monitor_present|eld_valid|monitor_name|connection_type|sad0_rates)' "$f" >&2 || true
            return 0
        fi
    done
    return 1
}

echo "=== 0. Machine safety pre-check ==="
TAINT="$(cat /proc/sys/kernel/tainted)"
echo "tainted=${TAINT}"
if (( (TAINT & 128) != 0 || (TAINT & 512) != 0 )); then
    echo "STOP: kernel oops/WARN bit set in /proc/sys/kernel/tainted (${TAINT})" >&2
    exit 1
fi
STUCK_NV="$(ps -eLo pid,stat,comm,wchan:32 | awk '$2 ~ /^D/ && ($3 ~ /nv_open_q|nvidia|rmmod/) && !($3 ~ /^nvidia_rs_rt/ && $4 == "nv_rs_runtime_park_wait")')"
if [ -n "${STUCK_NV}" ]; then
    echo "STOP: uninterruptible D-state NVIDIA task detected!" >&2
    echo "${STUCK_NV}" >&2
    exit 1
fi

echo "=== 1. Loaded modules & cmdline ==="
cat /proc/cmdline
lsmod | grep -E 'nvidia|drm' || true
check "nvidia_rs_loaded" bash -c "lsmod | grep -q '^nvidia_rs '"

echo "=== 2. Physical DRM connectors ==="
NV_DRM_CARD="$(find_nvidia_drm_card || true)"
if [ -n "${NV_DRM_CARD}" ]; then
    for c in "${DRM_SYSFS_ROOT}/${NV_DRM_CARD}"-*/status; do
        [ -e "$c" ] || continue
        d="$(dirname "$c")"
        echo "  $(basename "$d"): $(cat "$c") modes=$(head -n 1 "$d/modes" 2>/dev/null || echo none)"
    done
else
    echo "  (no NVIDIA DRM card found under ${DRM_SYSFS_ROOT})"
fi
check "connected_mode_present" run_connected_mode_probe

echo "=== 3. GDM / GNOME Shell / Wayland health ==="
ps -eo pid,user,stat,comm | grep -E 'gdm|gnome-shell|Xwayland' || true
check "gnome_shell_running" pgrep -x gnome-shell >/dev/null
check "xwayland_running" pgrep -x Xwayland >/dev/null
check "zero_lock_front_buffer_err" check_log_absent 'Failed to lock front buffer' journalctl -b -t gnome-shell --no-pager
check "zero_flip_timeouts" check_log_absent 'Flip event timeout' dmesg
check "zero_rm_3d06_0x3b" check_log_absent 'cmd=0x3d06 status=0x3b' dmesg

echo "=== 4. OpenGL ES / EGL / GBM render probe ==="
PROBE="${REPO_ROOT}/target/desktop-gl-vk-probe"
if [ -x "${PROBE}" ]; then
    check --gpu "gl_egl_gbm_probe" run_gl_egl_gbm_probe
else
    echo "SKIP: ${PROBE} not built (mkdir -p target && gcc -O2 -Wall -Wextra -o target/desktop-gl-vk-probe tools/ioctl_capture/desktop_gl_vk_probe.c -ldl)"
fi

echo "=== 4b. OpenGL ES depth+stencil (S8Z24) clear & readback ==="
NV_EGL_VENDOR_JSON="$(nvidia_egl_vendor_json)"
check_one_card --gpu "gl_depth_stencil_clear" env -u PYTHONOPTIMIZE ${NV_EGL_VENDOR_JSON:+__EGL_VENDOR_LIBRARY_FILENAMES="${NV_EGL_VENDOR_JSON}"} EXPECTED_GPU_PATTERN="${EXPECTED_GPU_PATTERN}" timeout -k 2 15 python3 -c '
import ctypes, os, subprocess

c_void_p = ctypes.c_void_p
c_int = ctypes.c_int
c_uint = ctypes.c_uint
c_float = ctypes.c_float
c_ubyte = ctypes.c_ubyte
c_char_p = ctypes.c_char_p
INT_P = ctypes.POINTER(c_int)
VOID_PP = ctypes.POINTER(c_void_p)

egl = ctypes.CDLL("libEGL.so.1")
gl = ctypes.CDLL("libGLESv2.so.2")

egl.eglGetDisplay.argtypes = [c_void_p]
egl.eglGetDisplay.restype = c_void_p
egl.eglInitialize.argtypes = [c_void_p, INT_P, INT_P]
egl.eglInitialize.restype = c_uint
egl.eglChooseConfig.argtypes = [c_void_p, INT_P, VOID_PP, c_int, INT_P]
egl.eglChooseConfig.restype = c_uint
egl.eglCreatePbufferSurface.argtypes = [c_void_p, c_void_p, INT_P]
egl.eglCreatePbufferSurface.restype = c_void_p
egl.eglCreateContext.argtypes = [c_void_p, c_void_p, c_void_p, INT_P]
egl.eglCreateContext.restype = c_void_p
egl.eglMakeCurrent.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
egl.eglMakeCurrent.restype = c_uint

gl.glViewport.argtypes = [c_int, c_int, c_int, c_int]
gl.glClearColor.argtypes = [c_float, c_float, c_float, c_float]
gl.glClearDepthf.argtypes = [c_float]
gl.glClearStencil.argtypes = [c_int]
gl.glClear.argtypes = [c_uint]
gl.glEnable.argtypes = [c_uint]
gl.glDepthFunc.argtypes = [c_uint]
gl.glStencilFunc.argtypes = [c_uint, c_int, c_uint]
gl.glStencilOp.argtypes = [c_uint, c_uint, c_uint]
gl.glCreateShader.argtypes = [c_uint]
gl.glCreateShader.restype = c_uint
gl.glShaderSource.argtypes = [c_uint, c_int, ctypes.POINTER(c_char_p), INT_P]
gl.glCompileShader.argtypes = [c_uint]
gl.glGetShaderiv.argtypes = [c_uint, c_uint, INT_P]
gl.glCreateProgram.argtypes = []
gl.glCreateProgram.restype = c_uint
gl.glAttachShader.argtypes = [c_uint, c_uint]
gl.glLinkProgram.argtypes = [c_uint]
gl.glGetProgramiv.argtypes = [c_uint, c_uint, INT_P]
gl.glUseProgram.argtypes = [c_uint]
gl.glGetAttribLocation.argtypes = [c_uint, c_char_p]
gl.glGetAttribLocation.restype = c_int
gl.glGetUniformLocation.argtypes = [c_uint, c_char_p]
gl.glGetUniformLocation.restype = c_int
gl.glEnableVertexAttribArray.argtypes = [c_uint]
gl.glVertexAttribPointer.argtypes = [c_uint, c_int, c_uint, c_ubyte, c_int, c_void_p]
gl.glUniform4f.argtypes = [c_int, c_float, c_float, c_float, c_float]
gl.glDrawArrays.argtypes = [c_uint, c_int, c_int]
gl.glFinish.argtypes = []
gl.glReadPixels.argtypes = [c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p]
gl.glGetError.argtypes = []
gl.glGetError.restype = c_uint

dpy = egl.eglGetDisplay(None)
assert dpy
assert egl.eglInitialize(dpy, None, None)
cfg_attr = (c_int * 15)(0x3033, 0x0001, 0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3025, 24, 0x3026, 8, 0x3038)
cfg = c_void_p(); ncfg = c_int()
assert egl.eglChooseConfig(dpy, cfg_attr, ctypes.byref(cfg), 1, ctypes.byref(ncfg)) and ncfg.value > 0
surf = egl.eglCreatePbufferSurface(dpy, cfg, (c_int * 5)(0x3057, 64, 0x3056, 64, 0x3038))
assert surf
ctx = egl.eglCreateContext(dpy, cfg, None, (c_int * 3)(0x3098, 2, 0x3038))
assert ctx
assert egl.eglMakeCurrent(dpy, surf, surf, ctx)
# the default EGL display may be AMD/llvmpipe on a hybrid laptop: require the expected renderer
gl.glGetString.argtypes = [c_uint]
gl.glGetString.restype = c_char_p
rend = (gl.glGetString(0x1F01) or b"").decode(errors="replace")
want = os.environ["EXPECTED_GPU_PATTERN"]
# same regex engine as every other check of this script (grep -E)
if subprocess.run(["grep", "-qE", "--", want], input=rend.encode(), check=False).returncode != 0:
    raise SystemExit(f"GL_RENDERER {rend!r} does not match {want!r}")

def read_px():
    px = (c_ubyte * 4)()
    gl.glReadPixels(32, 32, 1, 1, 0x1908, 0x1401, px)
    return list(px)

def is_clear_px(px):
    return px[0] == 64 and 124 <= px[1] <= 132 and px[2] == 191 and px[3] == 255

gl.glViewport(0, 0, 64, 64)
gl.glClearColor(c_float(0.25), c_float(0.5), c_float(0.75), c_float(1.0))
gl.glClearDepthf(c_float(0.5))
gl.glClearStencil(0x5a)
gl.glClear(0x4000 | 0x0100 | 0x0400)
gl.glFinish()
px = read_px()
print("depth_stencil_pixel=" + ",".join(str(x) for x in px))
assert is_clear_px(px), f"unexpected clear pixel: {px}"

def compile_shader(kind, src):
    sh = gl.glCreateShader(kind)
    buf = c_char_p(src.encode())
    gl.glShaderSource(sh, 1, ctypes.byref(buf), None)
    gl.glCompileShader(sh)
    ok = c_int(0)
    gl.glGetShaderiv(sh, 0x8B81, ctypes.byref(ok))
    assert ok.value == 1
    return sh

vs = compile_shader(0x8B31, "attribute vec3 a_pos; void main() { gl_Position = vec4(a_pos, 1.0); }")
fs = compile_shader(0x8B30, "precision mediump float; uniform vec4 u_color; void main() { gl_FragColor = u_color; }")
prog = gl.glCreateProgram()
gl.glAttachShader(prog, vs)
gl.glAttachShader(prog, fs)
gl.glLinkProgram(prog)
ok = c_int(0)
gl.glGetProgramiv(prog, 0x8B82, ctypes.byref(ok))
assert ok.value == 1
gl.glUseProgram(prog)
loc_pos = gl.glGetAttribLocation(prog, b"a_pos")
loc_col = gl.glGetUniformLocation(prog, b"u_color")
assert loc_pos >= 0 and loc_col >= 0
gl.glEnableVertexAttribArray(loc_pos)
gl.glEnable(0x0B71)  # GL_DEPTH_TEST
gl.glEnable(0x0B90)  # GL_STENCIL_TEST
gl.glDepthFunc(0x0201)  # GL_LESS
gl.glStencilOp(0x1E00, 0x1E00, 0x1E00)  # GL_KEEP

def draw_fullscreen(z_ndc, stencil_ref, r, g, b):
    verts = (c_float * 9)(-1.0, -1.0, z_ndc, 3.0, -1.0, z_ndc, -1.0, 3.0, z_ndc)
    gl.glStencilFunc(0x0202, stencil_ref, 0xFF)  # GL_EQUAL
    gl.glUniform4f(loc_col, r, g, b, 1.0)
    gl.glVertexAttribPointer(loc_pos, 3, 0x1406, 0, 0, verts)
    gl.glDrawArrays(0x0004, 0, 3)
    gl.glFinish()
    return read_px()

# Depth fail (window z=0.75 > cleared 0.5) with matching stencil 0x5a must preserve clear color.
px_dfail = draw_fullscreen(0.5, 0x5a, 1.0, 0.0, 0.0)
assert is_clear_px(px_dfail), f"depth test failed to reject z=0.75 > 0.5: {px_dfail}"
# Stencil fail (0x5b != cleared 0x5a) with passing depth (window z=0.25 < 0.5) must preserve clear color.
px_sfail = draw_fullscreen(-0.5, 0x5b, 1.0, 0.0, 0.0)
assert is_clear_px(px_sfail), f"stencil test failed to reject 0x5b != 0x5a: {px_sfail}"
# Both depth (0.25 < 0.5) and stencil (0x5a == 0x5a) pass -> must write green.
px_pass = draw_fullscreen(-0.5, 0x5a, 0.0, 1.0, 0.0)
print("depth_stencil_draw_pixel=" + ",".join(str(x) for x in px_pass))
assert px_pass == [0, 255, 0, 255], f"depth+stencil pass draw failed: {px_pass}"
assert gl.glGetError() == 0
'

echo "=== 5. Vulkan 1.4 enumeration ==="
if command -v vulkaninfo >/dev/null 2>&1; then
    check_one_card --gpu "vulkan_nvidia_device" run_vulkan_probe
else
    echo "SKIP: vulkaninfo not installed"
fi

echo "=== 5b. VA-API hardware video decode (NVDEC) ==="
NV_RENDER_NODE="$(find_nvidia_render_node || true)"
if [ "${REQUIRE_VAAPI}" = "1" ] || {
    command -v vainfo >/dev/null 2>&1 &&
    [ -n "${NV_RENDER_NODE}" ] &&
    [ -e "${NV_RENDER_NODE}" ] &&
    has_nvidia_vaapi_backend
}; then
    if [ "${GPU_PROBE_ABORTED}" -ne 0 ]; then
        echo "FAIL: vaapi_nvdec_profiles (skipped after earlier GPU probe failure/timeout)"
        FAIL=$((FAIL + 1))
    elif command -v vainfo >/dev/null 2>&1 && [ -n "${NV_RENDER_NODE}" ] && [ -e "${NV_RENDER_NODE}" ]; then
        # Run without tripping GPU_PROBE_ABORTED on a benign backend/profile mismatch,
        # but re-check driver health and abort subsequent GPU probes on timeout or oops/D-state.
        vaapi_rc=0
        run_vaapi_probe "${NV_RENDER_NODE}" || vaapi_rc=$?
        if [ "${vaapi_rc}" -eq 0 ]; then
            echo "PASS: vaapi_nvdec_profiles"
            PASS=$((PASS + 1))
        else
            echo "FAIL: vaapi_nvdec_profiles (rc=${vaapi_rc}, device=${NV_RENDER_NODE})"
            FAIL=$((FAIL + 1))
            if [ "${vaapi_rc}" -eq 124 ] || [ "${vaapi_rc}" -eq 137 ] || ! driver_health_ok; then
                GPU_PROBE_ABORTED=1
            fi
        fi
    else
        echo "FAIL: vaapi_nvdec_profiles (REQUIRE_VAAPI=1 but vainfo or NVIDIA render node missing)"
        FAIL=$((FAIL + 1))
    fi
else
    echo "SKIP: vainfo, NVIDIA render node, or NVIDIA VA-API backend (nvidia_drv_video.so) absent"
fi

echo "=== 5c. HDMI/DP audio ELD presence ==="
if [ "${REQUIRE_AUDIO_ELD}" = "1" ]; then
    check "hda_hdmi_dp_eld_valid" run_hda_eld_probe
else
    echo "SKIP: HDMI/DP audio ELD not required (set REQUIRE_AUDIO_ELD=1 to require)"
fi

echo "=== 6. CUDA coexistence while GDM/Wayland active ==="
check_one_card --gpu "cuda_coexistence_h2d_d2h" env -u PYTHONOPTIMIZE timeout -k 2 15 python3 -c '
import ctypes
cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0
cnt = ctypes.c_int()
assert cu.cuDeviceGetCount(ctypes.byref(cnt)) == 0 and cnt.value >= 1
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
name = ctypes.create_string_buffer(128)
assert cu.cuDeviceGetName(name, 128, dev) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 4096) == 0
src = (ctypes.c_uint32 * 1024)(*[0xA5000000 + i for i in range(1024)])
dst = (ctypes.c_uint32 * 1024)()
assert cu.cuMemcpyHtoD_v2(dptr, src, 4096) == 0
assert cu.cuMemcpyDtoH_v2(dst, dptr, 4096) == 0
assert list(dst) == list(src)
cu.cuMemFree_v2(dptr)
cu.cuCtxDestroy_v2(ctx)
print(f"cuda_coexistence=OK count={cnt.value} dev={name.value.decode()}")
'

echo "=== 7. Zero GPU Xid errors ==="
check "zero_xid_errors" check_log_absent 'Xid,|NVRM: Xid' dmesg

echo "=== Summary: ${PASS} passed, ${FAIL} failed ==="
[ "${FAIL}" -eq 0 ]
