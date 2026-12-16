"""Exercise the desktop smoke test's CRC ioctl checks without a DRM device."""

import errno
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = r"""
#include <stdarg.h>
#include <sys/ioctl.h>
static int mock_ioctl(int fd, unsigned long request, ...);
#define ioctl mock_ioctl
#define main desktop_smoke_main
#include "tools/desktop_drm_smoke.c"
#undef main

enum { CRTC_ID = 40 };
static int valid_errors[2], missing_errors[2];

static int mock_ioctl(int fd, unsigned long request, ...)
{
    struct drm_nvidia_get_crtc_crc32_v2_params *reply = NULL;
    va_list args;
    unsigned int id;
    int v2 = request == DRM_IOCTL_NVIDIA_GET_CRTC_CRC32_V2;

    (void)fd;
    va_start(args, request);
    if (v2) {
        reply = va_arg(args, struct drm_nvidia_get_crtc_crc32_v2_params *);
        id = reply->crtc_id;
    } else if (request == DRM_IOCTL_NVIDIA_GET_CRTC_CRC32) {
        id = va_arg(args, struct drm_nvidia_get_crtc_crc32_params *)->crtc_id;
    } else if (request == DRM_IOCTL_MODE_GETCRTC) {
        struct drm_mode_crtc *crtc = va_arg(args, struct drm_mode_crtc *);
        if (crtc->crtc_id != CRTC_ID)
            abort();
        crtc->mode_valid = 0;
        va_end(args);
        return 0;
    } else {
        abort();
    }
    va_end(args);
    if (id != 0 && id != CRTC_ID)
        abort();
    errno = id ? valid_errors[v2] : missing_errors[v2];
    if (errno)
        return -1;
    if (reply)
        memset(&reply->crc32, 0, sizeof(reply->crc32));
    return 0;
}

int main(int argc, char **argv)
{
    struct smoke_result result = { .dev_info = 1, .gpu_id_known = 1, .first_crtc_id = CRTC_ID };
    if (argc != 6)
        return 2;
    result.gpu_id = atoi(argv[1]);
    for (int i = 0; i < 2; i++) {
        valid_errors[i] = atoi(argv[2 + i]);
        missing_errors[i] = atoi(argv[4 + i]);
    }
    return check_crtc_crc32(-1, &result) ? 0 : 1;
}
"""


class DesktopCrcTests(unittest.TestCase):
    def test_crc_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "crc-test"
            subprocess.run(
                ["cc", "-x", "c", "-", "-o", str(binary)],
                cwd=ROOT, input=FIXTURE, text=True, check=True,
            )
            unavailable = (errno.ENODEV, errno.ENODEV)
            missing = (errno.ENOENT, errno.ENOENT)
            cases = [
                ("virtual CRTC without notifier", 0, unavailable, missing, 0),
                ("v1 returns CRC on virtual CRTC", 0, (0, errno.ENODEV), missing, 1),
                ("v2 returns CRC on virtual CRTC", 0, (errno.ENODEV, 0), missing, 1),
                ("v1 ignores missing CRTC", 0, unavailable, (errno.ENODEV, errno.ENOENT), 1),
                ("v2 ignores missing CRTC", 0, unavailable, (errno.ENOENT, errno.ENODEV), 1),
                ("nonzero GPU ID", 1, unavailable, missing, 0),
                ("existing unsupported response", 1, (errno.EOPNOTSUPP, 0), missing, 1),
            ]
            for name, gpu, valid_errors, missing_errors, expected in cases:
                with self.subTest(name=name):
                    args = (gpu, *valid_errors, *missing_errors)
                    result = subprocess.run([binary, *map(str, args)])
                    self.assertEqual(result.returncode, expected)


if __name__ == "__main__":
    unittest.main()
