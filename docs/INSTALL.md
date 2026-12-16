# Installation Guide (`nvdriver` / `nvidia_rs.ko`)

This step-by-step guide walks through building, installing, verifying, and (if needed) uninstalling `nvdriver` on the most common Linux distributions.

> **Before you start:** `nvdriver` is a Linux **kernel driver** replacement. You still need the standard NVIDIA **userspace** libraries (`libcuda.so`, `nvidia-smi`, etc. — 580.178.04 is the primary verified baseline) installed from your distribution. Check [PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md) to confirm your GPU's current support status before installing on a primary desktop machine.

---

## Step 1 — Install Build Prerequisites (Choose Your Distro)

### Ubuntu / Debian / Pop!\_OS / Linux Mint

```sh
sudo apt update
sudo apt install -y \
  build-essential git curl python3 binutils kmod zstd mokutil \
  linux-headers-"$(uname -r)"
```

*(If your kernel was built with Clang/LLVM, also install `clang lld llvm`.)*

### Arch Linux / CachyOS / EndeavourOS / Manjaro

```sh
sudo pacman -Syu --needed \
  base-devel git curl python binutils kmod zstd mokutil \
  linux-headers
```

*(Replace `linux-headers` with the headers package matching your running kernel — for example `linux-cachyos-headers`, `linux-zen-headers`, or `linux-lts-headers`.)*

### Fedora / Nobara / RHEL-family

```sh
sudo dnf install -y \
  gcc make git curl python3 binutils kmod zstd mokutil openssl \
  kernel-devel-"$(uname -r)" kernel-headers
```

`tools/validate_all.sh --offline` also runs the host sanitizer fixtures, so the
sanitizer runtimes must be present even when the kernel build succeeds without
them. Install the package that matches the compiler's libasan soname: on
Fedora/Nobara and Arch that is `libasan`/`libubsan` (gcc 14+, providing
`libasan.so.8`), on Ubuntu/Debian `libasan8`/`libubsan1` (Ubuntu 22.04's GCC 11
uses `libasan6`/`libubsan6` and reports `libasan.so.6`). A version mismatch
leaves the same failure: without a matching runtime the `test_file_cleanup` step
stops with `libasan.so.8: cannot open shared object file`.

### NixOS

NixOS does not populate `/lib/modules/$(uname -r)/build` or writable `/lib/modules` / `/etc/modprobe.d` paths like conventional FHS distributions. Enter a build shell that includes the matching kernel development tree (replace `linuxPackages` with your configured `boot.kernelPackages` attribute, e.g. `linuxPackages_latest`):

```sh
nix-shell -p gnumake gcc binutils kmod zstd pahole python3 git curl rustup linuxPackages.kernel.dev
```

(`pahole` is required by `gen-btf.sh` on kernels built with `CONFIG_DEBUG_INFO_BTF=y`, which is enabled by default in NixOS `linuxPackages`.)

Continue through Step 2 to clone the repository and install the Rust toolchain, then follow the **NixOS build & install** instructions in Step 4 instead of `./install.sh`.

---

## Step 2 — Install Rust (`rustup`)

`nvdriver` uses a pinned Rust toolchain specified in `rust-toolchain.toml` (currently `1.100.0` with the bare-metal `x86_64-unknown-none` target; `aarch64-unknown-none` for ARM64). Installing via `rustup` downloads the exact version automatically when you enter the repository:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

Clone the repository and verify Rust resolves the pinned toolchain:

```sh
git clone https://github.com/nvdriver/nvdriver.git
cd nvdriver
rustc --version
rustup target list --installed
```

You should see `x86_64-unknown-none` listed on x86\_64 hosts (if not, run `rustup target add x86_64-unknown-none`). On ARM64 (`aarch64`) hosts, install the bare-metal ARM64 target as well:

```sh
rustup target add aarch64-unknown-none
```

---

## Step 3 — Check Secure Boot (If Enabled)

Make sure `mokutil` is installed (Step 1), then check whether UEFI Secure Boot is turned on:

```sh
mokutil --sb-state
```

> **Important:** Require a working `mokutil --sb-state` before running `./install.sh`. If `mokutil` is missing or fails, **stop and install `mokutil` first** — `./install.sh` relies on `mokutil` to detect Secure Boot and treats a failed check as Secure Boot disabled (skipping signing, so the kernel will reject the unsigned modules).

- **If Secure Boot is disabled:** skip to Step 4.
- **If Secure Boot is enabled:** Linux refuses to load unsigned kernel modules. `./install.sh` automatically signs `nvidia_rs.ko` using your Machine Owner Key (MOK) at `/var/lib/shim-signed/mok/MOK.{priv,der}` (or custom `MOK_PRIV` / `MOK_DER` paths). If you do not have an enrolled MOK yet:
  - **Ubuntu / Debian:**
    ```sh
    sudo update-secureboot-policy --new-key
    sudo mokutil --import /var/lib/shim-signed/mok/MOK.der
    ```
  - **Fedora / RHEL / Arch / other distros (portable OpenSSL key):**
    Keep the private key protected under `/root/mok`, and store the public `.der` certificate in a user-readable directory (such as `/etc/nvdriver`) so `./install.sh`'s non-root `mokutil --test-key` enrollment check can read it:
    ```sh
    sudo install -d -m 700 /root/mok
    sudo install -d -m 755 /etc/nvdriver
    sudo openssl req -new -x509 -newkey rsa:2048 \
      -keyout /root/mok/MOK.priv -outform DER -out /etc/nvdriver/MOK.der \
      -nodes -days 36500 -subj "/CN=nvdriver MOK/"
    sudo chmod 600 /root/mok/MOK.priv
    sudo chmod 644 /etc/nvdriver/MOK.der
    sudo mokutil --import /etc/nvdriver/MOK.der
    ```
    Then pass those key paths when installing in Step 4:
    ```sh
    MOK_PRIV=/root/mok/MOK.priv MOK_DER=/etc/nvdriver/MOK.der ./install.sh
    ```
  - **NixOS:** sign modules through your NixOS Secure Boot setup (for example Lanzaboote / `sbctl`) or configure kernel module signing in your NixOS kernel build.

  Reboot, choose **Enroll MOK** in the blue MokManager screen, and then continue to Step 4.

---

## Step 4 — Build & Install

### Option A: One-command install (recommended)

```sh
./install.sh
```

What `./install.sh` does automatically:
1. Builds `nvidia_rs.ko` (plus `nvidia_rs_drm.ko`, `nvidia_rs_modeset.ko`, `nvidia_rs_peermem.ko`, and the optional UVM/modeset compatibility bridges) and runs the static kernel-hygiene audit (`tools/check_kernel_module.py`).
2. Signs the modules if Secure Boot is enabled.
3. Extracts pre-GSP firmware packs (`gv100.fw`, `gp100.fw`, `gp10x.fw`, `gm20x.fw`) from your installed 580.178.04 `nv-kernel.o_binary` (checking both `/usr/src/nvidia-srv-580.178.04/` and `/usr/src/nvidia-580.178.04/`) and copies GSP firmware blobs (`gsp_*.bin`) to `/lib/firmware/nvidia/`.
4. Installs the kernel modules into `/lib/modules/$(uname -r)/updates/nvdriver`, writes `/etc/modprobe.d/nvdriver.conf` with the module options (blacklisting `nouveau` and stock `nvidia*` with `install nvidia /bin/false` only under `AUTOLOAD=1`), configures udev rules + `nvdriver-devnodes.service` (Docker/Podman CDI-compatible bind mounts), and loads `nvidia_rs`.
   The boot binder is armed when `nvidia_rs` is expected to load at boot: with `AUTOLOAD=1`, or with `CONFIGURE_MODPROBE=0` (module loading managed outside the installer). Trial mode leaves it installed but disabled, and a rerun with `BIND_DEV_NODES=0` disables a unit an earlier run enabled, because nothing would create the control node at boot and the unit would wait 60 s before failing.
   Autoloading at boot is opt-in (`AUTOLOAD=1`): by default the installer loads the modules for the current boot only and writes no blacklist, so stock `nvidia` comes back on a reboot instead of a half-broken `nvidia_rs_drm` with `fbdev=0` and no stock driver behind it. That live rewrite does not touch the initramfs: if the image still embeds an earlier nvdriver blacklist, rebuild it before rebooting (Step 5).

#### Common `./install.sh` options

| Environment Variable | Example | When to use |
|---|---|---|
| `AUTOLOAD=1` | `AUTOLOAD=1 ./install.sh` | Run `nvidia_rs` as the machine's only display driver: blacklist stock `nvidia*`, point `char-major-195-*` at `nvidia_rs`, and autoload it from `/etc/modules-load.d/nvdriver.conf`. Off by default, because a reboot after a failed bring-up then comes back black: `nvidia_rs_drm` has no fbdev and the blacklist keeps stock out. |
| `BUILD_BRIDGES=0` | `BUILD_BRIDGES=0 ./install.sh` | Skip building the stock `nvidia-uvm.ko` / `nvidia-modeset.ko` bridge modules (use `nvidia_rs.ko`'s built-in UVM instead — useful if stock kernel modules aren't installed or have a different ABI). |
| `SKIP_VOLTA_FOREVER=1` | `SKIP_VOLTA_FOREVER=1 ./install.sh` | Skip automatic `volta-forever` installation on Volta (V100) GPUs. |
| `MODPROBE_ARGS=...` | `MODPROBE_ARGS="pci_target=* runtime_engines=1 v100_hbm_ndiv=0" ./install.sh` | Pass options to the immediate `modprobe nvidia_rs` load. With the default `CONFIGURE_MODPROBE=1`, the installer also saves them in `/etc/modprobe.d/nvdriver.conf`. Set `CONFIGURE_MODPROBE=0` to leave modprobe configuration untouched. If the initramfs includes the configuration, rebuild it before rebooting (Step 5). |
| `LLVM=1` | `LLVM=1 make modules` | Required if your distro kernel (such as some Arch/CachyOS kernels) was built with Clang/LLVM. |

Concurrent installs serialize their configuration writes through `/run/lock/nvdriver-policy.lock`; if an install was killed mid-way, remove that directory before the next run.

#### Read-only installation preflight

Before building or replacing a working driver, run:

```sh
python3 tools/install_preflight.py
```

The JSON report distinguishes unreadable or missing prepared kernel files,
a mismatched kernel release, module-version/signature settings, compiler
availability, Secure Boot state, PCI device ownership and visible firmware
files across the base, updates and target-release firmware roots, including
the private nvdriver store. Explicit RUSTC overrides are checked as a single
executable pathname, matching the build, without running the compiler. Malformed or duplicate reported boolean flags are unverified, with no raw assignment values disclosed. Disagreements between readable `.config` and `include/config/auto.conf` are also reported as unverified. The report distinguishes parsed, missing, inaccessible and undecodable configuration files. Source-only values are identified separately; an undecodable prepared configuration cannot confirm them. It performs no build, signing, GPU access or system modification.
For a different prepared kernel tree, use `--kernel-release` and
`--kernel-output`; otherwise the tool follows the build's environment
overrides. Missing information is explicitly reported; this is advisory
diagnostics, not an installation gate or proof of driver compatibility.
The report does not explicitly collect hostnames, GPU UUIDs or absolute user
paths. Kernel release strings (`running_kernel`, `target_kernel` and
`kernel_build.configured_release`) are reported verbatim and may contain a
hostname or other identifying build label. Review these fields and the rest
of the report before sharing.

### Option B: Build-only / Safe Offline Verification (Does Not Touch Your Running GPU)

If you want to verify the build first without loading anything on your host:

```sh
cargo test --workspace --lib
make modules
```

*(Use `--lib` on a fresh clone — some integration tests under `src/nvidia/tests/` read untracked local 580.178.04 analysis files.)*

### Option C: NixOS Build & Persistent Configuration

After cloning the repository and installing Rust in Step 2 (inside the `nix-shell` from Step 1), resolve both the kernel dev tree (`KDEV`) and its module version (`KVER`) directly from your system's configured `config.boot.kernelPackages.kernel` (so the build never mismatches a flake input or a newly configured kernel vs `uname -r`):

```sh
# Flake-based NixOS (adjust flake path/host if your config lives outside /etc/nixos):
HOST="$(hostname)"
KDEV="$(nix build --no-link --print-out-paths "/etc/nixos#nixosConfigurations.${HOST}.config.boot.kernelPackages.kernel.dev")"
KVER="$(nix eval --raw "/etc/nixos#nixosConfigurations.${HOST}.config.boot.kernelPackages.kernel.modDirVersion")"
KERNEL_SOURCES="$KDEV/lib/modules/$KVER/build" make modules

# Channel / non-flake configuration.nix:
# KDEV="$(nix-build '<nixpkgs/nixos>' -A config.boot.kernelPackages.kernel.dev --no-out-link)"
# KVER="$(nix-instantiate --eval --raw '<nixpkgs/nixos>' -A config.boot.kernelPackages.kernel.modDirVersion)"
# KERNEL_SOURCES="$KDEV/lib/modules/$KVER/build" make modules
```

For quick non-persistent testing, load `kernel-open/nvidia_rs.ko` interactively with `sudo insmod` — make sure `KVER` matches your currently running kernel (`uname -r`), or reboot into the configured kernel first before loading the module.

Because `./install.sh` assumes writable FHS paths, persist the modules on NixOS by packaging them into a derivation and adding it to `boot.extraModulePackages` and `boot.kernelModules` (required because `nvidia_rs` omits a PCI modalias table). Because Nix builds run in a network-isolated sandbox (so `rustup` cannot download toolchains at build time), add `oxalica/rust-overlay` to `nixpkgs.overlays` (e.g. via your flake's `rust-overlay` input) and supply the pinned Rust toolchain from `rust-toolchain.toml` (`1.100.0` with `x86_64-unknown-none`, or `aarch64-unknown-none` on ARM64) in `nativeBuildInputs`.

For **pre-GSP GPUs (Maxwell / Pascal / Volta)**, extract the firmware packs (`gm20x.fw`, `gp100.fw`, `gp10x.fw`, `gv100.fw`) from the matching NVIDIA `580.178.04` `nv-kernel.o_binary` (which passes the script's built-in SHA-256 check). Because NixOS does not populate `/usr/src/nvidia-580.178.04/`, extract the official `580.178.04` `.run` installer (or point at your local extracted `580.178.04` tree) and pass `--rm-object`:

```sh
sh NVIDIA-Linux-x86_64-580.178.04.run --extract-only
python3 tools/extract_gv100_firmware.py --family all \
  --rm-object ./NVIDIA-Linux-x86_64-580.178.04/kernel/nvidia/nv-kernel.o_binary
# Produces target/firmware/nvidia-rs/580.178.04/*.fw
```

Then expose the kernel module (and, optionally for pre-GSP GPUs only, the versioned firmware directory) in your NixOS module (`configuration.nix`):

```nix
# In your NixOS module (pass `rust-overlay` and `nvdriver-src` via `specialArgs` / flake inputs;
# pass `nvdriver-fw` ONLY on pre-GSP Maxwell/Pascal/Volta GPUs after extracting firmware above,
# or omit it on GSP-RM Turing+ GPUs):
args@{ config, pkgs, lib, rust-overlay, nvdriver-src, ... }:
let
  kernel = config.boot.kernelPackages.kernel;
  # Read optional `nvdriver-fw` from `args` (`specialArgs`) / `_module.args` rather than a
  # formal `? null` parameter, because NixOS's `applyModuleArgs` treats declared formal
  # arguments as required.
  nvdriverFw = args.nvdriver-fw or config._module.args.nvdriver-fw or null;
  rustTarget = if pkgs.stdenv.hostPlatform.isAarch64 then "aarch64-unknown-none" else "x86_64-unknown-none";
  rustToolchain = pkgs.rust-bin.stable."1.100.0".minimal.override {
    targets = [ rustTarget ];
  };
  nvdriver = pkgs.stdenv.mkDerivation {
    pname = "nvdriver";
    version = "0.1.0";
    src = nvdriver-src; # flake input (or /path/to/nvdriver for non-flake / --impure rebuilds)
    nativeBuildInputs = kernel.moduleBuildDependencies ++ [ pkgs.python3 rustToolchain ];
    buildPhase = ''
      make modules KERNEL_SOURCES=${kernel.dev}/lib/modules/${kernel.modDirVersion}/build
    '';
    installPhase = ''
      mkdir -p $out/lib/modules/${kernel.modDirVersion}/extra
      cp kernel-open/nvidia_rs*.ko $out/lib/modules/${kernel.modDirVersion}/extra/
    '';
  };
  # Pre-GSP GPUs (Maxwell/Pascal/Volta) only; preserves nvidia-rs/580.178.04/*.fw.
  # Lazy evaluation skips this derivation when `nvdriverFw` is null (GSP-RM hosts).
  nvdriverFirmware = pkgs.runCommand "nvdriver-firmware" {} ''
    mkdir -p $out/lib/firmware/nvidia-rs
    cp -r ${nvdriverFw}/. $out/lib/firmware/nvidia-rs/
  '';
in {
  nixpkgs.overlays = [ rust-overlay.overlays.default ];
  boot.extraModulePackages = [ nvdriver ];
  boot.kernelModules = [ "nvidia_rs" ];
  hardware.firmware = lib.optional (nvdriverFw != null) nvdriverFirmware;
  boot.blacklistedKernelModules = [ "nouveau" "nvidia" "nvidia_uvm" "nvidia_modeset" "nvidia_drm" ];
}
```

- **Flake-based NixOS (pure evaluation):** declare `nvdriver-src` (`flake = false;`) — and, for pre-GSP GPUs, `nvdriver-fw` (`url = "path:/path/to/nvdriver/target/firmware/nvidia-rs"; flake = false;`) — as flake inputs and pass them via `specialArgs`. Alternatively, if you substitute absolute host paths directly in `src` / `nvdriver-fw`, pass `--impure` when rebuilding (`sudo nixos-rebuild switch --impure`).
- **Channel / non-flake `/etc/nixos/configuration.nix`:** absolute host paths (`/path/to/nvdriver` and `/path/to/nvdriver/target/firmware/nvidia-rs`) evaluate directly without `--impure` (replace `rust-overlay.overlays.default` with `import /path/to/rust-overlay` if not using a flake).

---

## Step 5 — Rebuild Initramfs, Reboot & Verify

The steps here depend on which mode the installer ran in, because only `AUTOLOAD=1` makes `nvidia_rs` load at boot.

### Opt-in mode (`AUTOLOAD=1`)

If your distribution embeds `nvidia.ko` (or `nouveau`) in the initramfs, **rebuild the initramfs before rebooting** so `/etc/modprobe.d/nvdriver.conf` takes effect during early boot and stock `nvidia` cannot claim the GPU first:

- **Ubuntu / Debian / Pop!\_OS / Linux Mint:**
  ```sh
  sudo update-initramfs -u
  ```
- **Fedora / Nobara / RHEL-family** (see also `contrib/rhel-5.14-boot/` for RHEL-specific notes):
  ```sh
  sudo dracut --force --regenerate-all
  ```
- **Arch Linux / CachyOS / EndeavourOS / Manjaro:**
  ```sh
  sudo mkinitcpio -P
  # (Or `sudo dracut-rebuild` / `sudo booster build` if your install uses dracut or booster.)
  ```

If stock `nvidia.ko` previously initialized your GPU during the current boot, **reboot once** after rebuilding the initramfs so `nvidia_rs.ko` claims the GPU cleanly from cold boot (stock `nvidia.ko` leaves some GPUs in a state that prevents clean handoff without a reboot).

### Trial mode (`AUTOLOAD=0`, the default)

With `CONFIGURE_MODPROBE=1` (the default), the installer loaded `nvidia_rs` for the current boot only and removed the boot-time policy it manages, so a reboot **ends the trial**: stock `nvidia` initializes the GPU again and the module is not loaded. That is the intended recovery path and needs no step of its own. The installer verifies both files after the conversion and aborts if one of them still says otherwise; if a run was interrupted, rerun `./install.sh`, or check by hand:

```sh
ls /etc/modules-load.d/nvdriver.conf 2>/dev/null             # must print nothing
grep -E '^(blacklist|install) nvidia' /etc/modprobe.d/nvdriver.conf   # must match nothing
```

With `CONFIGURE_MODPROBE=0` the installer writes no boot-time policy at all, so it cannot end a takeover: a blacklist or an autoload entry you manage yourself (a drop-in under `/etc/modprobe.d` or `/etc/modules-load.d`, a systemd unit, or the initramfs) still decides the next boot. Remove any externally managed blacklists or autoload configuration yourself before relying on the stock fallback (`./uninstall.sh` only removes installer-managed files), and rebuild the initramfs if it still embeds a stock blacklist.

The only thing to rebuild is a stale initramfs: if an earlier `AUTOLOAD=1` install embedded a blacklist for stock `nvidia` in the boot image, rebuild it with the command for your distribution above, so the blacklist is gone and the stock driver can take the card back. The live `/etc/modprobe.d/nvdriver.conf` was already rewritten by the installer; the initramfs is the copy that survives a reboot.

To run the trial again after that reboot, rerun `./install.sh`; to switch to boot-time autoloading, run `AUTOLOAD=1 ./install.sh` and follow the opt-in section above.

### Verify the running driver

After the opt-in reboot, or on the trial boot before it, confirm the driver is loaded and bound:

```sh
lsmod | grep nvidia_rs
dmesg | grep -i nvidia_rs | tail -n 30
# When stock nvidia.ko is unloaded, run NVML/CUDA clients via the namespace launcher
# (see Troubleshooting below; find your BDF with `lspci -D | grep -i nvidia`):
sudo python3 tools/rmapi_namespace_launcher.py \
  --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
  --bdf 0=0000:01:00.0 -- nvidia-smi
```

Check native Linux `hwmon` telemetry (works even without `nvidia-smi`):

```sh
for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = "nvdriver" ] && \
    echo "$h: temp=$(($(cat "$h/temp1_input")/1000))C gpc=$(cat "$h/gpc_clock_mhz")MHz mem=$(cat "$h/mem_clock_mhz")MHz"
done
```

---

## Troubleshooting

### `Failed to initialize NVML: GPU access blocked by the operating system`

Stock `libnvidia-ml.so` and `libcuda.so` check `/sys/module/nvidia/initstate == "live"` before opening `/dev/nvidia0`. When `nvidia_rs.ko` owns the major-195 nodes (`/dev/nvidiactl`, `/dev/nvidia0`), through the standard registration or `compat_chardev_major=1` (the Stage 1 desktop scripts), it presents `/sys/module/nvidia` itself as a link to `/sys/module/nvidia_rs`. Check with `cat /sys/module/nvidia/initstate` (prints `live`).

When it does not own those nodes, `/sys/module/nvidia` does not exist unless presented via a mount namespace:

1. Make sure `/etc/modprobe.d/nvdriver.conf` contains:
   ```text
   install nvidia /bin/false
   install nvidia_uvm /bin/false
   ```
   (A plain `blacklist nvidia` is bypassed by setuid `nvidia-modprobe`.)
2. Run your workload through `tools/rmapi_namespace_launcher.py`, passing your GPU node and PCI address (find your BDF with `lspci -D | grep -i nvidia`):
   ```sh
   sudo python3 tools/rmapi_namespace_launcher.py \
     --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
     --bdf 0=0000:01:00.0 -- nvidia-smi
   ```

### NVIDIA CDI refresh requires PyYAML

For NVIDIA Container Toolkit installations, nvdriver's CDI refresh hook adds a
read-only `/dev/char` mount so NVML can resolve nvdriver device nodes inside
containers. Install the PyYAML package for your system Python
(`python3-yaml` on Debian/Ubuntu, `python3-pyyaml` on Fedora/RHEL,
or `python-yaml` on Arch), then regenerate the spec:

```sh
sudo systemctl restart nvidia-cdi-refresh.service
```

### Bridge build fails with `modprobe: FATAL: could not get modversions ... No data available`

Some custom kernels (such as CachyOS or custom Gentoo kernels) disable `CONFIG_MODVERSIONS`. Update to the latest `master` (or pass `BUILD_BRIDGES=0 ./install.sh` to use `nvidia_rs.ko`'s built-in UVM).

### Firmware file not found (`gv100.fw` / `gp10x.fw` / `gsp_*.bin`)

- **Pre-GSP cards (Maxwell / Pascal / Volta):** Extract the signed firmware packs from your installed 580.178.04 driver package:
  ```sh
  sudo python3 tools/extract_gv100_firmware.py --family all
  sudo cp -r target/firmware/nvidia-rs /lib/firmware/
  ```
- **GSP-RM cards (Turing / Ampere / Ada / Hopper / Blackwell):** Ensure `/lib/firmware/nvidia/<version>/gsp_tu10x.bin` or `gsp_ga10x.bin` is installed (provided by your distro's `linux-firmware` or NVIDIA driver package).

### GP104 recovery after a Devinit DMA timeout

If a Tesla P4 or GTX 1070 logs `Devinit DMA retained`, close its clients and unbind it from `nvidia_rs`. The driver keeps the DMA buffers and pins the module, so an unload attempt reports that the module is in use. Cleanup checks for disabled bus mastering and drained PCIe transactions while the function is unbound.

Binding the function to `nvidia_rs` retries the drain during PCI probe. The probe returns `EAGAIN` while the old owner finishes cleanup. Once the kernel logs `Devinit DMA cleanup complete; BAR0 released`, bind again. If the device remains connected and the drain keeps failing, arrange a maintenance power cycle. The driver can also release the buffers when PCI reports a physical disconnect.

### Testing Safely Without Risking Your Host Desktop (VFIO VM)

If you have an iGPU or second GPU and IOMMU enabled, test `nvdriver` inside a disposable QEMU/KVM VFIO VM instead of bare metal:

```sh
sudo python3 tools/vm/run_vfio_guest.py --bdf 0000:01:00.0 --driver rust
```

---

## Upgrading nvdriver

You do **not** need to run `./uninstall.sh` or reboot just to upgrade to a newer commit or release tag. `./install.sh` compiles the new modules first (so a build failure leaves your running driver untouched), unloads the old `nvidia_rs*` modules, installs the new ones, and reloads them in place.

If `./install.sh` stops during the unload step with `Module nvidia_rs is in use` (or `ABORT: nvidia_rs is still loaded`), a running process still has a GPU device node open:

1. **Pull the new source:**
   ```sh
   # If HEAD is detached (for example after a release tag checkout), return to your branch first:
   # git checkout master
   git pull --ff-only
   # Or check out a specific release tag, e.g. git checkout v0.3.2
   ```
2. **Stop GPU users:**
   - Check which processes hold the GPU:
     ```sh
     sudo fuser -v /dev/nvidia* /dev/dri/card* /dev/dri/renderD* 2>/dev/null
     ```
   - Stop any CUDA/LLM workloads, Docker/Podman GPU containers, or `nvtop`/`nvidia-smi` monitors.
   - If `nvidia_rs_drm` is driving your active desktop session, switch to a virtual console (`Ctrl+Alt+F3`) and stop your display manager (for example `sudo systemctl stop gdm`, `sddm`, or `lightdm`).
3. **Rebuild and reload in place** using the same options you originally installed with (for example, keep `AUTOLOAD=1` and any custom `MODPROBE_ARGS` if you use boot-time autoloading):
   ```sh
   ./install.sh
   # Or, if you use boot-time autoloading:
   # AUTOLOAD=1 ./install.sh
   ```
   Then restart your display manager or GPU services (`sudo systemctl start gdm` / `sddm` / `lightdm`). If you use `AUTOLOAD=1` and your initramfs embeds GPU modules, rebuild the initramfs for the running kernel before you reboot (for example `sudo update-initramfs -u -k "$(uname -r)"` on Ubuntu/Debian, or the matching command in Step 5 above) so the next boot does not load the older module from the initramfs.
4. **If you upgraded the Linux kernel at the same time** (or cannot stop the active desktop session):
   - **Kernel upgrade:** boot into the target kernel first (since `./install.sh` requires `KREL` to match `uname -r`), or stage modules into a staging directory with `make modules_install KERNEL_UNAME=<target-krel> INSTALL_MOD_PATH=<staging-dir>`. When `AUTOLOAD=1` is enabled and your initramfs embeds GPU modules, rebuild the initramfs after installing (see Step 5 above).
   - **Desktop session cannot be stopped live:** boot into multi-user (non-graphical) target once (for example `sudo systemctl set-default multi-user.target` or add `systemd.unit=multi-user.target` on the kernel command line), run `./install.sh` from the console while no display manager holds `nvidia_rs_drm`, then restore `graphical.target` and reboot.

---

## Rolling Back / Uninstalling

To remove `nvdriver` and return to your distribution's stock `nvidia` or `nouveau` driver:

```sh
sudo systemctl disable --now nvdriver-devnodes.service 2>/dev/null || true
sudo rm -f \
  /etc/modprobe.d/nvdriver.conf \
  /etc/modules-load.d/nvdriver.conf \
  /etc/udev/rules.d/70-nvdriver.rules \
  /etc/systemd/system/nvdriver-devnodes.service \
  /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf \
  /usr/local/sbin/nvdriver-bind-dev-nodes \
  /usr/local/sbin/nvdriver-cdi-patch
sudo rm -rf "/lib/modules/$(uname -r)/updates/nvdriver"
sudo depmod -a
sudo systemctl daemon-reload
# Rebuild your distro's initramfs (update-initramfs -u / dracut --force --regenerate-all / mkinitcpio -P)
sudo reboot
```

### NixOS Rollback

If you installed `nvdriver` via `configuration.nix`:
1. Remove `nvdriver` from `boot.extraModulePackages`, `"nvidia_rs"` from `boot.kernelModules`, and `nvdriverFirmware` from `hardware.firmware` (if added).
2. Remove `"nouveau"`, `"nvidia"`, `"nvidia_uvm"`, `"nvidia_modeset"`, and `"nvidia_drm"` from `boot.blacklistedKernelModules`.
3. Rebuild and reboot:
   ```sh
   sudo nixos-rebuild boot
   sudo reboot
   ```
