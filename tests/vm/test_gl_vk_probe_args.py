#!/usr/bin/env python3
"""Argument handling of tools/ioctl_capture/desktop_gl_vk_probe.c, via --dry-run (opens no device)."""
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def must(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "probe")
        subprocess.run(["gcc", "-O0", "-Wall", "-Wextra", "-Werror", "-o", exe,
                        os.path.join(ROOT, "tools/ioctl_capture/desktop_gl_vk_probe.c"), "-ldl"], check=True)

        def run(*a):
            cp = subprocess.run([exe, "--dry-run", *a], capture_output=True, text=True, timeout=10)
            return cp.returncode, cp.stdout.strip()

        # a bare run and a lone render node stay GBM GLES only (the merge-base behaviour)
        must(run() == (0, "plan: gles=1 vk=0 egl_device=0 node=/dev/dri/renderD128"), f"bare: {run()}")
        must(run("/dev/dri/renderD129")[0] == 0 and run("/dev/dri/renderD129")[1].startswith("plan: gles=1 vk=0 egl_device=0 node=/dev/dri/renderD129"), "node")
        must(run("--only-gles")[0] == 0 and run("--only-gles")[1].startswith("plan: gles=1 vk=0"), "only-gles")
        must(run("--egl-device")[0] == 0 and run("--egl-device")[1] == "plan: gles=1 vk=0 egl_device=1 node=-", "egl-device")
        # Vulkan only when asked
        must(run("--only-vk")[0] == 0 and run("--only-vk")[1].startswith("plan: gles=0 vk=1"), "only-vk")
        must(run("--with-vk")[0] == 0 and run("--with-vk")[1].startswith("plan: gles=1 vk=1"), "with-vk")
        # a render node cannot be honored by Vulkan or the EGL device path
        for bad in (("/dev/dri/renderD129", "--only-vk"), ("/dev/dri/renderD129", "--with-vk"),
                    ("/dev/dri/renderD129", "--egl-device"), ("--bogus",), ("a", "b"),
                    ("--with-vk", "--only-gles"), ("--only-gles", "--only-vk"), ("--only-vk", "--egl-device")):
            must(run(*bad)[0] == 2, f"accepted {bad}")
    print("gl_vk_probe args: ok")


if __name__ == "__main__":
    main()
