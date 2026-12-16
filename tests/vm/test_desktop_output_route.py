"""Exercise the desktop DRM probe on a two-CRTC topology with a disconnected first port."""

from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = r'''
#include <assert.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <string.h>
#include <errno.h>
#include <stdio.h>
static char opened[64][256];
static int nopened;
static char card_file[64], ms_file[64], other_card_file[64];
static int guarded_open(const char *path, int flags, ...) {
    /* nothing here may reach a real node: device paths are redirected to temporary files or fail */
    assert(strncmp(path, "/sys/", 5) != 0);
    assert(nopened < 64);
    snprintf(opened[nopened++], sizeof(opened[0]), "%s", path);   /* a copy: callers' buffers die */
    if (!strcmp(path, "/dev/dri/card0") && card_file[0]) return open(card_file, flags);
    if (!strcmp(path, "/dev/dri/card1") && other_card_file[0]) return open(other_card_file, flags);
    if (!strcmp(path, "/dev/nvidia-rs-modeset") && ms_file[0]) return open(ms_file, flags);
    if (!strncmp(path, "/dev/", 5)) { errno = ENOENT; return -1; }
    return open(path, flags);
}
static int mock_ioctl(int fd, unsigned long op, ...);
#define ioctl mock_ioctl
#define main desktop_smoke_main
#define open guarded_open
#include "tools/desktop_drm_smoke.c"
#undef main
#undef open

static int ioctl_count, nvkms_calls;
static uint32_t dev_gpu_id = 7;
static const char *drv_name = "nvidia-drm";
static int all_disconnected, active_encoder, grow_modes = 1, both_connected, dev_info_fail, nvkms_cmd4_seen;
static uint32_t atomic_plane;
static int mock_ioctl(int fd, unsigned long op, ...) {
    va_list ap;
    va_start(ap, op);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    (void)fd;
    ioctl_count++;
    if (op == DRM_IOCTL_VERSION) {
        struct drm_version *q = arg;
        size_t n = strlen(drv_name);
        if (q->name) memcpy(q->name, drv_name, n < q->name_len ? n : q->name_len);
        q->name_len = n;
    } else if (op == DRM_IOCTL_MODE_GETRESOURCES) {
        struct drm_mode_card_res *q = arg;
        uint32_t crtcs[] = {41, 79}, conns[] = {23, 55};
        if (q->count_crtcs >= 2 && q->crtc_id_ptr) memcpy((void *)(uintptr_t)q->crtc_id_ptr, crtcs, sizeof(crtcs));
        if (q->count_connectors >= 2 && q->connector_id_ptr) memcpy((void *)(uintptr_t)q->connector_id_ptr, conns, sizeof(conns));
        q->count_crtcs = q->count_connectors = 2; q->count_encoders = 1;
    } else if (op == DRM_IOCTL_MODE_GETCONNECTOR) {
        struct drm_mode_get_connector *q = arg;
        int connected = (q->connector_id == 55 || (both_connected && q->connector_id == 23)) && !all_disconnected;
        q->connection = connected ? 1 : 2;
        q->connector_type = DRM_MODE_CONNECTOR_DisplayPort; q->connector_type_id = (both_connected && q->connector_id == 55) ? 2 : 1;
        if (connected && q->count_modes >= 80 && q->modes_ptr) {
            struct drm_mode_modeinfo *m = (void *)(uintptr_t)q->modes_ptr;
            m[0].hdisplay = 1920; m[0].vdisplay = 1080;
        }
        if (connected && q->count_encoders && q->encoders_ptr)
            *(uint32_t *)(uintptr_t)q->encoders_ptr = 81;
        if (connected && !q->modes_ptr && grow_modes) {
            q->count_modes = 65;
            grow_modes = 0;
        } else {
            q->count_modes = connected ? 80 : 0;
        }
        q->count_encoders = connected;
        q->encoder_id = connected && active_encoder ? 81 : 0;
    } else if (op == DRM_IOCTL_MODE_GETENCODER) {
        struct drm_mode_get_encoder *q = arg;
        assert(q->encoder_id == 81);
        q->possible_crtcs = active_encoder ? 3 : 2; q->crtc_id = active_encoder ? 79 : 0;
    } else if (op == DRM_IOCTL_MODE_GETPLANERESOURCES) {
        struct drm_mode_get_plane_res *q = arg;
        uint32_t planes[] = {21, 33};
        if (q->count_planes >= 2 && q->plane_id_ptr) memcpy((void *)(uintptr_t)q->plane_id_ptr, planes, sizeof(planes));
        q->count_planes = 2;
    } else if (op == DRM_IOCTL_MODE_GETPLANE) {
        struct drm_mode_get_plane *q = arg;
        q->possible_crtcs = q->plane_id == 33 ? 2 : 1;
    } else if (op == DRM_IOCTL_MODE_OBJ_GETPROPERTIES) {
        struct drm_mode_obj_get_properties *q = arg;
        if (q->obj_type != DRM_MODE_OBJECT_PLANE) { q->count_props = 0; return 0; }
        if (q->count_props >= 1 && q->props_ptr) {
            *(uint32_t *)(uintptr_t)q->props_ptr = q->obj_id + 100;
            *(uint64_t *)(uintptr_t)q->prop_values_ptr = DRM_PLANE_TYPE_PRIMARY;
        }
        q->count_props = 1;
    } else if (op == DRM_IOCTL_MODE_GETPROPERTY) {
        struct drm_mode_get_property *q = arg;
        strcpy(q->name, "type");
        atomic_plane = q->prop_id - 100;
    } else if (op == DRM_IOCTL_NVIDIA_GET_DEV_INFO) {
        struct drm_nvidia_get_dev_info_params *q = arg;
        if (dev_info_fail) return -1;
        q->gpu_id = dev_gpu_id; q->supports_alloc = q->supports_sync_fd = q->supports_semsurf = 1;
    } else if (op == NVKMS_IOCTL_IOWR) {
        nvkms_calls++;
        struct nv_rs_nvkms_ioctl_params *q = arg;
        uint8_t *b = (uint8_t *)(uintptr_t)q->address;
        uint32_t h;
        memcpy(&h, b + 8, 4);          /* connector handle (cmd 3) or display ID (cmd 6) */
        if (q->cmd == 0) {             /* ALLOC_DEVICE: status 0, device 1, 1 head, 1 disp, disp handle 1 */
            uint32_t v[5] = {0, 1, 1, 1, 1};
            memcpy(b + 624, &v[0], 4); memcpy(b + 628, &v[1], 4); memcpy(b + 636, &v[2], 4);
            memcpy(b + 640, &v[3], 4); memcpy(b + 644, &v[4], 4);
        } else if (q->cmd == 1) {      /* FREE_DEVICE */
        } else if (q->cmd == 2) {      /* QUERY_DISP: displays 0x100..0x3ff valid, 3 connectors, first handle 1 */
            uint32_t valid = 0x3ff, n = 3, c = 1;
            memcpy(b + 8, &valid, 4); memcpy(b + 24, &n, 4); memcpy(b + 28, &c, 4);
        } else if (q->cmd == 3) {      /* a DP connector: isDP=1, type DP (0), signal format DP (3) */
            uint32_t dpy = 0x100 + h, sf = 3; memcpy(b + 12, &dpy, 4); b[16] = 1; memcpy(b + 32, &sf, 4);
        }
        else if (q->cmd == 4) { b[12] = 1; nvkms_cmd4_seen = 1; }
        else if (q->cmd == 6) b[0x818 + 0x084] = (h == 0x101 || h == 0x103);   /* handles 1 and 3 are connected */
        else return -1;                /* the sequence past the display-ID check is not simulated */
    } else {
        errno = ENOTTY;               /* DRM permission ioctls and the rest are not simulated */
        return -1;
    }
    return 0;
}

int main(void) {
    for (active_encoder = 0; active_encoder < 2; active_encoder++) {
        struct smoke_result result = {0};
        assert(check_resources_and_connector(-1, &result, NULL));
        assert(result.resources && result.connector && result.count_modes == 80);
        assert(result.first_connector_id == 55 && result.first_crtc_id == 79);
        assert(result.first_mode.hdisplay == 1920);
        atomic_plane = 0;
        (void)check_atomic_modeset_vblank(-1, &result);
        assert(atomic_plane == 33);
    }
    /* connector filter: matching name selects 55, a non-matching name selects nothing */
    {
        struct smoke_result named = {0}, other = {0};
        grow_modes = 1;
        assert(check_resources_and_connector(-1, &named, "DP-1") && named.first_connector_id == 55);
        assert(!strcmp(named.connector_name, "DP-1"));
        grow_modes = 1;
        assert(!check_resources_and_connector(-1, &other, "HDMI-A-1") && !other.connector);
    }
    /* both ports connected as DisplayPort (type IDs 1 and 2, connectors 23 and 55): the name decides, not the order */
    {
        struct smoke_result first = {0}, dp1 = {0}, dp2 = {0}, dp3 = {0};
        both_connected = 1;
        grow_modes = 1;
        assert(check_resources_and_connector(-1, &first, NULL) && first.first_connector_id == 23);
        grow_modes = 1;
        assert(check_resources_and_connector(-1, &dp1, "DP-1") && dp1.first_connector_id == 23 && !strcmp(dp1.connector_name, "DP-1"));
        grow_modes = 1;
        assert(check_resources_and_connector(-1, &dp2, "DP-2") && dp2.first_connector_id == 55 && !strcmp(dp2.connector_name, "DP-2"));
        grow_modes = 1;
        assert(!check_resources_and_connector(-1, &dp3, "DP-3") && !dp3.connector);
        both_connected = 0;
        grow_modes = 1;
    }
    assert(nvkms_first_connected_conn(3, 1, 1, 3) == 1);
    /* the live NVKMS gate */
    {
        struct smoke_result g = {0};
        char tmpl[] = "./ms-XXXXXX", root[] = "./pci-XXXXXX", p[256];
        int mfd = mkstemp(tmpl);
        assert(mfd >= 0); close(mfd);
        dev_info_fail = 1;
        assert(!check_dev_info(-1, &g) && !g.gpu_id_known);
        dev_info_fail = 0;
        assert(check_dev_info(-1, &g) && g.gpu_id_known && g.gpu_id == 7);
        {
            struct smoke_result t = {0};
            t.open_drm = 1; t.gpu_id_known = 1; t.gpu_id = 7;
            /* exactly two pairs run: real GPU (known, nonzero id) with one function, virtual device with none */
            assert(live_nvkms_refusal(&t, 0, 1) == NULL);             /* real + 1 */
            assert(live_nvkms_refusal(&t, 0, 0) != NULL);             /* real + 0: a GPU the census did not see */
            assert(live_nvkms_refusal(&t, 0, 2) != NULL);             /* real + 2 */
            assert(live_nvkms_refusal(&t, 0, -1) != NULL);            /* census error */
            assert(live_nvkms_refusal(&t, 1, 1) != NULL);             /* named card, connector or node */
            t.gpu_id = 0;
            assert(virtual_device(&t));
            assert(live_nvkms_refusal(&t, 0, 0) == NULL);             /* virtual + 0 */
            assert(live_nvkms_refusal(&t, 0, 1) != NULL);             /* virtual + 1: a real GPU may be NVKMS device 0 */
            assert(live_nvkms_refusal(&t, 0, 2) != NULL);
            assert(live_nvkms_refusal(&t, 0, -1) != NULL);
            assert(live_nvkms_refusal(&t, 1, 0) != NULL);
            t.gpu_id_known = 0;                                        /* GET_DEV_INFO failed: unknown, never virtual */
            assert(!virtual_device(&t));
            assert(live_nvkms_refusal(&t, 0, 0) != NULL && live_nvkms_refusal(&t, 0, 1) != NULL);
            t.gpu_id_known = 1; t.gpu_id = 7; t.open_drm = 0;
            assert(live_nvkms_refusal(&t, 0, 1) != NULL);             /* the DRM node was not opened */
        }
        assert(smoke_exit_code(1, 1, 0) == 0 && smoke_exit_code(0, 1, 1) == 3);
        assert(smoke_exit_code(0, 1, 0) == 1 && smoke_exit_code(0, 0, 1) == 1);
        /* PCI census: NVIDIA display-class functions only; any read error is -1 */
        assert(mkdtemp(root));
        {
            const char *devs[][3] = {{"0000:01:00.0", "0x10de", "0x030000"}, {"0000:01:00.1", "0x10de", "0x040300"},
                                     {"0000:02:00.0", "0x1002", "0x030000"}};
            for (int k = 0; k < 3; k++) {
                FILE *f;
                snprintf(p, sizeof(p), "%s/%s", root, devs[k][0]); mkdir(p, 0700);
                snprintf(p, sizeof(p), "%s/%s/vendor", root, devs[k][0]);
                f = fopen(p, "w"); assert(f); fputs(devs[k][1], f); fclose(f);
                snprintf(p, sizeof(p), "%s/%s/class", root, devs[k][0]);
                f = fopen(p, "w"); assert(f); fputs(devs[k][2], f); fclose(f);
            }
            assert(count_nvidia_display_functions(root) == 1);
            assert(count_nvidia_display_functions("/nonexistent/pci") == -1);
            snprintf(p, sizeof(p), "%s/0000:03:00.0", root); mkdir(p, 0700);   /* a device without a vendor file */
            assert(count_nvidia_display_functions(root) == -1);
            snprintf(p, sizeof(p), "%s/0000:03:00.0/vendor", root);
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x10de", f); fclose(f); }
            assert(count_nvidia_display_functions(root) == -1);               /* NVIDIA without a class file */
            snprintf(p, sizeof(p), "%s/0000:03:00.0/class", root);
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x038000", f); fclose(f); }
            assert(count_nvidia_display_functions(root) == 2);                /* display controller (other) counts */
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x030200", f); fclose(f); }
            assert(count_nvidia_display_functions(root) == 2);                /* 3D controller (V100, many dGPUs) counts */
            { FILE *f = fopen(p, "w"); assert(f); fputs("junk", f); fclose(f); }
            assert(count_nvidia_display_functions(root) == -1);
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x038000", f); fclose(f); }
        }
        /* main(): which nodes each kind of run opens. Device paths are redirected to temporary files. */
        {
            char one[] = "./pci1-XXXXXX";
            char cardt[] = "./card-XXXXXX", cardu[] = "./cardu-XXXXXX", mst[] = "./mst-XXXXXX";
            char *bare[] = {"smoke"};
            char *named[] = {"smoke", "--card", "/dev/dri/card1"};
            char *conn[] = {"smoke", "--connector", "DP-2"};
            char *pos[] = {"smoke", "/dev/dri/card0", "/dev/nvidia-rs-modeset"};
            char *pos1[] = {"smoke", "/dev/dri/card1"};
            char *card_eq[] = {"smoke", "--card=/dev/dri/card1"};
            char *conn_eq[] = {"smoke", "--connector=DP-2"};
            char *blank_pos[] = {"smoke", ""};
            int fdt;
            assert(mkdtemp(one));
            snprintf(p, sizeof(p), "%s/0000:01:00.0", one); mkdir(p, 0700);
            snprintf(p, sizeof(p), "%s/0000:01:00.0/vendor", one);
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x10de", f); fclose(f); }
            snprintf(p, sizeof(p), "%s/0000:01:00.0/class", one);
            { FILE *f = fopen(p, "w"); assert(f); fputs("0x030000", f); fclose(f); }
            fdt = mkstemp(cardt); assert(fdt >= 0); close(fdt);
            fdt = mkstemp(cardu); assert(fdt >= 0); close(fdt);
            fdt = mkstemp(mst); assert(fdt >= 0); close(fdt);
            snprintf(card_file, sizeof(card_file), "%s", cardt);
            snprintf(other_card_file, sizeof(other_card_file), "%s", cardu);
            snprintf(ms_file, sizeof(ms_file), "%s", mst);
            freopen("smoke.out", "w", stdout);
#define RUN(av, n) (nopened = ioctl_count = nvkms_calls = 0, desktop_smoke_main(n, av))
#define OPENED(path) ({ int c_ = 0; for (int k_ = 0; k_ < nopened; k_++) c_ += !strcmp(opened[k_], path); c_; })
            pci_devices_root = one;
#define NVKMS_OPENS() (OPENED("/dev/nvidia-rs-modeset") + OPENED("/dev/nvidia-modeset"))
            /* good bare run (real GPU, one function): the card and the NVKMS node */
            RUN(bare, 1);
            assert(OPENED("/dev/dri/card0") >= 1 && OPENED("/dev/nvidia-rs-modeset") >= 1 && nvkms_calls > 0);
            /* virtual device (gpu_id 0): runs with no PCI function, is refused with one */
            dev_gpu_id = 0;
            { char empty[] = "./pci0-XXXXXX"; assert(mkdtemp(empty)); pci_devices_root = empty;
              RUN(bare, 1); assert(nvkms_calls > 0);
              pci_devices_root = one; RUN(bare, 1); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0); }
            dev_gpu_id = 7;
            pci_devices_root = one;
            /* NVKMS node lost: the stock node is tried as before (candidate order), but no permission check and no
             * open of an empty path follow */
            { char save[64]; snprintf(save, sizeof(save), "%s", ms_file); ms_file[0] = 0;
              RUN(bare, 1);
              assert(OPENED("/dev/nvidia-rs-modeset") == 1 && OPENED("/dev/nvidia-modeset") == 1 && nvkms_calls == 0 && OPENED("") == 0);
              snprintf(ms_file, sizeof(ms_file), "%s", save); }
            /* foreign driver (an AMD/Intel node answers the private ioctls too): the node is opened, one ioctl, exit 1 */
            drv_name = "amdgpu";
            assert(RUN(bare, 1) == 1);
            assert(ioctl_count == 1 && nvkms_calls == 0 && NVKMS_OPENS() == 0 && nopened == 1);
            drv_name = "nvidia-drm";
            /* every way to name a card, connector or node: DRM checks only, no NVKMS node, never exit 0 */
            RUN(named, 3); assert(OPENED("/dev/dri/card1") >= 1 && OPENED("/dev/dri/card0") == 0);
            assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            RUN(card_eq, 2); assert(OPENED("/dev/dri/card1") >= 1 && NVKMS_OPENS() == 0 && nvkms_calls == 0);
            RUN(conn, 3); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            RUN(conn_eq, 2); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            RUN(pos1, 2); assert(OPENED("/dev/dri/card1") >= 1 && NVKMS_OPENS() == 0 && nvkms_calls == 0);
            assert(RUN(pos, 3) != 0); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            RUN(blank_pos, 2); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);   /* an empty positional still names a node */
            /* census failure and two GPUs: no NVKMS node */
            pci_devices_root = "/nonexistent/pci";
            RUN(bare, 1); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            pci_devices_root = root;                                  /* two NVIDIA display functions */
            RUN(bare, 1); assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            pci_devices_root = one;
            /* the card cannot be opened: nothing else is */
            card_file[0] = 0;
            assert(RUN(bare, 1) == 1 && nopened == 1 && ioctl_count == 0 && nvkms_calls == 0);
            snprintf(card_file, sizeof(card_file), "%s", cardt);
            /* the GET_DEV_INFO ioctl fails: no NVKMS node */
            dev_info_fail = 1; RUN(bare, 1); dev_info_fail = 0;
            assert(NVKMS_OPENS() == 0 && nvkms_calls == 0);
            /* run_live_part itself: refusal is final, a missing NVKMS node skips the permission check */
            {
                struct smoke_result m;
                memset(&m, 0, sizeof(m));
                m.open_drm = 1; m.gpu_id_known = 1; m.gpu_id = 7; m.dpy_id = 0x103; m.dpy_conn_roundtrip = 1;
                nopened = nvkms_calls = 0;
                run_live_part(-1, tmpl, 1, 1, &m);
                assert(nopened == 0 && nvkms_calls == 0 && !m.modeset_path[0]);
                nopened = 0; m.modeset_path[0] = 0;
                run_live_part(-1, "./no-such-ms-node", 0, 1, &m);   /* NVKMS node cannot be opened */
                assert(nvkms_calls == 0 && !m.modeset_path[0] && !m.drm_permissions && OPENED("") == 0 && nopened == 1);
                run_live_part(-1, tmpl, 0, 1, &m);
                assert(nvkms_calls > 0 && !strcmp(m.modeset_path, tmpl));
            }
#undef RUN
#undef OPENED
        }
        unlink(tmpl);
    }
    assert(check_drm_permissions(-1, "/nonexistent", 0) == 0);    /* never a guessed display ID */
    all_disconnected = 1;
    struct smoke_result empty = {0};
    assert(!check_resources_and_connector(-1, &empty, NULL));
    assert(empty.resources && !empty.connector && empty.first_crtc_id == 41);
}
'''


class DesktopOutputRouteTests(unittest.TestCase):
    def test_selects_connected_encoder_crtc_and_primary_plane(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o", probe],
                           input=FIXTURE, text=True, cwd=ROOT, check=True)
            subprocess.run([probe], cwd=tmp, check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
