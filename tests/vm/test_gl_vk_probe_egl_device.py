#!/usr/bin/env python3
"""--egl-device search of tools/ioctl_capture/desktop_gl_vk_probe.c against stub libEGL/libGLESv2 (no GPU, no device node).

STUB_DEVICES lists the renderer of each EGL device, STUB_BAD the 1-based devices that read back wrong pixels."""
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EGL = r'''
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
static void *cur;
void *stub_current(void) { return cur; }
static int ndev(void) { const char *s = getenv("STUB_DEVICES"); int n = s && *s; for (; s && *s; s++) n += *s == ','; return n; }
int eglQueryDevicesEXT(int max, void **devs, int *num) {
    int n = ndev(); if (num) *num = n;
    for (int i = 0; devs && i < n && i < max; i++) devs[i] = (void *)(long)(i + 1);
    return 1; }
const char *eglQueryDeviceStringEXT(void *d, int name) { (void)d; (void)name; return NULL; }
void *eglGetProcAddress(const char *n) {
    if (!strcmp(n, "eglQueryDevicesEXT")) return eglQueryDevicesEXT;
    if (!strcmp(n, "eglQueryDeviceStringEXT")) return eglQueryDeviceStringEXT;
    return NULL; }
void *eglGetPlatformDisplay(unsigned p, void *dev, const long *a) { (void)p; (void)a; return dev; }
int eglInitialize(void *d, int *a, int *b) { (void)d; *a = 1; *b = 5; return 1; }
int eglTerminate(void *d) { (void)d; return 1; }
const char *eglQueryString(void *d, int n) { (void)d; (void)n; return "stub"; }
int eglBindAPI(unsigned a) { (void)a; return 1; }
int eglChooseConfig(void *d, const int *a, void **c, int n, int *num) { (void)d; (void)a; (void)n; *c = (void *)1; *num = 1; return 1; }
void *eglCreatePbufferSurface(void *d, void *c, const int *a) { (void)d; (void)c; (void)a; return (void *)1; }
void *eglCreateContext(void *d, void *c, void *s, const int *a) { (void)d; (void)c; (void)s; (void)a; return (void *)1; }
int eglMakeCurrent(void *d, void *s, void *r, void *c) { (void)r; (void)c; cur = s ? d : NULL; return 1; }
int eglDestroyContext(void *d, void *c) { (void)d; (void)c; return 1; }
int eglDestroySurface(void *d, void *s) { (void)d; (void)s; return 1; }
'''
GBM = r'''
#include <stdlib.h>
#include <stdint.h>
void *gbm_create_device(int fd) { (void)fd; return (void *)1; }
void gbm_device_destroy(void *g) { (void)g; }
const char *gbm_device_get_backend_name(void *g) { (void)g; return "stub"; }
void *gbm_bo_create(void *g, uint32_t w, uint32_t h, uint32_t f, uint32_t u) { (void)g; (void)w; (void)h; (void)f; (void)u; return getenv("STUB_BO_FAIL") ? NULL : (void *)1; }
void gbm_bo_destroy(void *b) { (void)b; }
int gbm_bo_get_fd(void *b) { (void)b; return getenv("STUB_FD_FAIL") ? -1 : 0; }
uint32_t gbm_bo_get_stride(void *b) { (void)b; return 1024; }
uint64_t gbm_bo_get_modifier(void *b) { (void)b; return 0; }
'''
GLES = r'''
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
extern void *stub_current(void);
static const char *field(const char *list, int idx, char *buf) {
    const char *p = list; for (int i = 1; i < idx && p; i++) { p = strchr(p, ','); if (p) p++; }
    if (!p) return ""; size_t n = strcspn(p, ","); memcpy(buf, p, n); buf[n] = 0; return buf; }
static int is_bad(int idx) { const char *s = getenv("STUB_BAD"); char b[16]; snprintf(b, sizeof b, "%d", idx);
    for (const char *p = s; p && *p; ) { size_t n = strcspn(p, ","); if (n == strlen(b) && !strncmp(p, b, n)) return 1; p += n + (p[n] ? 1 : 0); } return 0; }
const unsigned char *glGetString(unsigned n) {
    static char buf[128]; if (n != 0x1F01) return (const unsigned char *)"OpenGL ES 3.2 stub";
    return (const unsigned char *)field(getenv("STUB_DEVICES"), (int)(long)stub_current(), buf); }
void glClearColor(float r, float g, float b, float a) { (void)r; (void)g; (void)b; (void)a; }
void glClear(unsigned m) { (void)m; }
void glFinish(void) {}
void glReadPixels(int x, int y, int w, int h, unsigned f, unsigned t, void *out) {
    (void)x; (void)y; (void)f; (void)t; unsigned char *p = out; int bad = is_bad((int)(long)stub_current());
    for (int i = 0; i < w * h; i++) { p[4*i] = bad ? 0 : 64; p[4*i+1] = bad ? 0 : 128; p[4*i+2] = bad ? 0 : 191; p[4*i+3] = 255; } }
'''


def must(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    with tempfile.TemporaryDirectory() as d:
        for name, src in (("egl.c", EGL), ("gles.c", GLES), ("gbm.c", GBM)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(d, "libEGL.so.1"), os.path.join(d, "egl.c")], check=True)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(d, "libGLESv2.so.2"), os.path.join(d, "gles.c"),
                        os.path.join(d, "libEGL.so.1"), "-Wl,-rpath," + d], check=True)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(d, "libgbm.so.1"), os.path.join(d, "gbm.c")], check=True)
        exe = os.path.join(d, "probe")
        subprocess.run(["gcc", "-O0", "-Wall", "-Wextra", "-Werror", "-o", exe,
                        os.path.join(ROOT, "tools/ioctl_capture/desktop_gl_vk_probe.c"), "-ldl"], check=True)

        def run(devices, bad, *args):
            env = {"PATH": os.environ["PATH"], "LD_LIBRARY_PATH": d, "STUB_DEVICES": devices, "STUB_BAD": bad}
            cp = subprocess.run([exe, "--egl-device", *args], capture_output=True, text=True, timeout=10, env=env)
            line = [x for x in cp.stdout.splitlines() if x.startswith("gles_result=")]
            return cp.returncode, (line[0] if line else "")

        # F6: the GBM path must not print PASS when the buffer or its dma-buf export failed (node: a plain file, no device)
        node = os.path.join(d, "node"); open(node, "w").close()

        def gbm(**extra):
            env = {"PATH": os.environ["PATH"], "LD_LIBRARY_PATH": d, "STUB_DEVICES": "NVIDIA A", "STUB_BAD": "", **extra}
            cp = subprocess.run([exe, node, "--expect-renderer", "NVIDIA"], capture_output=True, text=True, timeout=10, env=env)
            return cp.returncode, [x for x in cp.stdout.splitlines() if x.startswith("gles_result=")]

        must(gbm() == (0, ["gles_result=PASS renderer=NVIDIA A"]), f"gbm healthy: {gbm()}")
        must(gbm(STUB_BO_FAIL="1") == (10, ["gles_result=FAIL renderer=NVIDIA A"]), f"gbm bo fail: {gbm(STUB_BO_FAIL='1')}")
        must(gbm(STUB_FD_FAIL="1") == (10, ["gles_result=FAIL renderer=NVIDIA A"]), f"gbm fd fail: {gbm(STUB_FD_FAIL='1')}")
        # sanity: a healthy expected device passes
        must(run("NVIDIA A", "", "--expect-renderer", "NVIDIA") == (0, "gles_result=PASS renderer=NVIDIA A"), "healthy")
        # F1 (a): two matching devices, the first reads back wrong pixels: final, later device cannot turn it into PASS
        r = run("NVIDIA A,NVIDIA B", "1", "--expect-renderer", "NVIDIA")
        must(r == (7, "gles_result=FAIL renderer=NVIDIA A"), f"two matching, first bad: {r}")
        # without an expectation a later llvmpipe device does not hide the failure either
        r = run("NVIDIA A,llvmpipe", "1")
        must(r == (7, "gles_result=FAIL renderer=NVIDIA A"), f"no expectation, first bad: {r}")
        # F1 (b): expected device bad, second device a renderer mismatch: exit 7 and the expected device's name
        r = run("NVIDIA A,llvmpipe", "1", "--expect-renderer", "NVIDIA")
        must(r == (7, "gles_result=FAIL renderer=NVIDIA A"), f"bad then mismatch: {r}")
        # reverse order: a mismatching device first, then the expected one with wrong pixels
        r = run("AMD X,NVIDIA A", "2", "--expect-renderer", "NVIDIA")
        must(r == (7, "gles_result=FAIL renderer=NVIDIA A"), f"mismatch then bad: {r}")
        # a mismatching device with wrong pixels does not end the search; the expected one can still pass
        r = run("llvmpipe,NVIDIA A", "1", "--expect-renderer", "NVIDIA")
        must(r == (0, "gles_result=PASS renderer=NVIDIA A"), f"other bad, expected good: {r}")
        # only mismatching devices: renderer mismatch (8)
        r = run("AMD X", "", "--expect-renderer", "NVIDIA")
        must(r[0] == 8, f"mismatch only: {r}")
    print("gl_vk_probe egl-device: ok")


if __name__ == "__main__":
    main()
