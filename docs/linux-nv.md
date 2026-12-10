# Running on Linux (`AnstupX/larp` fork, `linux-nv` branch)

The `linux-nv` branch is based on **`v1.3.1-linux-rc.3`** and adds Linux + NVIDIA stability and performance fixes on top:
- GPU hang protection (`Xid 109` / `OpRawAccessChainNV`) on wave32-translated shaders (`IDLE_BUFFER_READS`, `IDLE_LDS_READS`, `far_jump` EXEC-clear mark, and opt-in `LARP_GUARD_LEFT_LOADS=1`);
- tiled cascade shadow synchronization (`191ecaed66eea3b1.compute.hlsl`);
- denormal float flushing (`FTZ/DAZ`) on title threads and the XMA decoder — prevents rising CPU usage and audio crackle over long sessions (`LARP_DENORMALS=keep` disables it);
- opt-in release GPU hang diagnostics (`LARP_DUMP_FLIGHTS=1`).

> **Important:** This repository contains no game files, Proton, `d3dcompiler_47.dll`, or NVIDIA DLSS binaries. You must supply those files locally.

---

## 1. Prerequisites

Install **Proton - Experimental** through Steam (or **GE-Proton 11-16+** if you hit a black screen / frame-0 crash at startup).

### Arch Linux
```bash
sudo pacman -S clang lld llvm cargo-xwin directx-shader-compiler umu-launcher winetricks cabextract
```

### Fedora
```bash
sudo dnf install clang lld llvm cargo-xwin directx-shader-compiler umu-launcher winetricks cabextract
```

### Debian / Ubuntu
Install `clang`, `lld`, `llvm`, `winetricks`, `cabextract`, `umu-launcher`, then install `cargo-xwin` (`cargo install cargo-xwin`) and the `dxc` binary from DirectXShaderCompiler releases (make sure `dxc` is on your `PATH`).

### Nix / NixOS
The repository includes `flake.nix` and `devenv.nix` — the `linux/*.sh` scripts automatically enter `nix develop` when any required tool is missing from `PATH`. You only need `rustup` with the toolchain below.

### Rust toolchain (all distros)
```bash
rustup toolchain install 1.98.1 --profile minimal --target x86_64-pc-windows-msvc
```

---

## 2. Clone and Build

```bash
git clone -b linux-nv https://github.com/AnstupX/larp.git
cd larp

# Cross-compile larp.exe (x86_64-pc-windows-msvc) and replacement shaders (.dxil)
./linux/build.sh --install-toolchain
```

This produces `target/x86_64-pc-windows-msvc/release/larp.exe` and the compiled replacement shaders in `target/shader-replace/`.

---

## 3. Prepare the Proton Prefix and DLLs

```bash
./linux/setup.sh
```

What `setup.sh` does:
- creates runtime directories outside the repository (`~/.local/share/larp` and `~/.cache/larp`, or `$LARP_HOME` if set);
- initializes the Proton prefix via `umu-run`;
- installs native Microsoft `d3dcompiler_47.dll` (required for host ray tracing; automatically upgrades the outdated 2013 version if present);
- on NVIDIA, automatically symlinks `nvngx_dlssg.dll` and `nvngx_dlssd.dll` from your installed driver.

### Optional: NVIDIA DLSS Upscaling
The Linux NVIDIA driver does not ship `nvngx_dlss.dll` itself (`nvngx_dlssg.dll` and `nvngx_dlssd.dll` are symlinked automatically by `setup.sh`). You can obtain a signed `nvngx_dlss.dll` from any of these sources:
- **NVIDIA DLSS SDK** (<https://github.com/NVIDIA/DLSS>, under `lib/Windows_x86_64/rel/nvngx_dlss.dll`)
- **NVIDIA Streamline SDK** (<https://github.com/NVIDIA-RTX/Streamline/releases>)
- **Any installed DLSS-enabled game** in your library, or the upstream Windows `FULL` release zip (`bin/dlss/nvngx_dlss.dll`)

Pass its folder during setup:
```bash
./linux/setup.sh --dlss-dir /path/to/folder/with/nvngx_dlss
```
Or manually copy/symlink `nvngx_dlss.dll` into `~/.local/share/larp/dlss/`.

You can check your setup status at any time with:
```bash
./linux/setup.sh --check
```

---

## 4. Persistent Configuration (`~/.config/larp/linux.env`)

Create a user config from [linux/config.example.env](../linux/config.example.env):
```bash
mkdir -p ~/.config/larp
cp linux/config.example.env ~/.config/larp/linux.env
```

At minimum, set the path to your game executable in `~/.config/larp/linux.env`:
```bash
LARP_GAME_EXE="/path/to/game/game_scarlett_master.exe"

# Optional: place caches, Proton prefix, and saves on another drive
# LARP_HOME="/mnt/fast-ssd/larp-data"

# Optional: enable branch-guarded loads on left-out wave32 lanes (Xid 109 protection)
# (off by default; changes the shader cache key)
LARP_GUARD_LEFT_LOADS=1
```

> **Note:** On Xbox Series X builds, leave `LARP_RESOLUTION` **unset** (the title allocates a fixed 64 MiB 4K backbuffer arena and can assert on lower resolutions). Control internal render scale via DLSS/upscaler settings, and window/fullscreen mode via `Alt+Enter` or `LARP_DISPLAY_MODE=borderless`.

---

## 5. Launch

```bash
./linux/run.sh
```
Or pass the game path directly without a config file:
```bash
./linux/run.sh /path/to/game/game_scarlett_master.exe
```

Useful `linux/run.sh` flags:
- `--print-env` — print resolved environment variables and paths without launching;
- `--no-tail` — do not stream `play.log` to stdout;
- `--setup` — run `linux/setup.sh` before launching.

When `nvngx_dlss.dll` and `nvngx_dlssg.dll` are present in `~/.local/share/larp/dlss/`, the launcher automatically enables `LARP_UPSCALER=dlss` (`balanced`), `LARP_REFLEX=boost`, and `LARP_FRAME_GENERATION=2x`.

---

## 6. First Launch and Controls

- **Two-stage shader pre-warming:** On a cold first run, ~60,000 pipelines compile on the title screen (input is held until finished). Once input unlocks, press **Cross (`X`) / `A` / `Enter`** — a second batch (~23,500 pipelines) compiles as loading begins. Subsequent launches load from disk cache.
- **Hotkeys:**
  - `F9` — toggle performance overlay;
  - `F10` — live settings menu (saved to `settings.ini`);
  - `Alt+Enter` — toggle borderless fullscreen.
- **Controllers:** DualSense / DualShock 4 work natively over USB and Bluetooth HID.

---

## 7. Troubleshooting

- **Black screen at startup and crash after 20–30 s (frame 0):** try GE-Proton 11-16+:
  ```bash
  PROTONPATH=~/.local/share/Steam/steamapps/common/GE-Proton11-17 ./linux/run.sh
  ```
- **Long hitches repeat in the same places even with a warm `larp` cache:** delete the NVIDIA driver shader cache folder `~/.cache/larp/gl-shader-cache` (or `$LARP_HOME/cache/gl-shader-cache`) and let it rebuild in one session.
- **Debugging rare GPU hangs / Xid 109:**
  ```bash
  LARP_DUMP_FLIGHTS=1 VKD3D_CONFIG=pipeline_library_app_cache,fault VKD3D_DISABLE_EXTENSIONS=VK_EXT_device_address_binding_report ./linux/run.sh
  ```
  Logs are written to `~/.local/share/larp/play.log` (or `$LARP_HOME/play.log`).

For additional Linux/AMD/environment variable details, see [docs/linux.md](linux.md) and [docs/environment-variables.md](environment-variables.md).
