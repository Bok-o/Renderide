# Renderide (Bok-o fork)

[Bok-o/Renderide](https://github.com/Bok-o/Renderide) is an independent, AI-assisted fork of DoubleStyx's Rust and wgpu renderer for [Resonite](https://store.steampowered.com/app/2519830/Resonite/). The original MIT license and copyright notice are preserved in [LICENSE](LICENSE).

Keep all development and feedback in this fork. The original project prohibits AI-generated and AI-assisted contributions.

## Photosensitivity Warning

Renderide is experimental and may have visual bugs that are more severe or unexpected than Resonite's default Unity renderer, including flicker, flashing frames, incorrect brightness or contrast, broken post-processing, and rapidly changing patterns. These renderer artifacts, as well as user-created content, can trigger seizures or other symptoms in people with photosensitive epilepsy or related sensitivities. Stop using Renderide immediately and move away from the display if you feel dizzy, disoriented, nauseated, experience eye discomfort, or notice involuntary movement or vision changes.

## Status

Experimental: performance, stability, and platform support are still evolving.
*Visual bugs and missing features are expected.*

## What is Renderide

Resonite ships with a Unity-based renderer driven by the FrooxEngine host. Renderide is a drop-in replacement for that renderer, written in Rust on top of [wgpu](https://wgpu.rs/) and [OpenXR](https://www.khronos.org/openxr/). The host process is unchanged; Renderide attaches to it over shared-memory queues and takes over rendering, windowing, and XR.

The split lets the engine and renderer evolve independently and lets the renderer target Vulkan, Metal, and DirectX 12 from a single Rust codebase. OpenGL can also be selected as a fallback backend in the renderer config.

## Building and Running

Prerequisites: a GPU with a wgpu-supported desktop backend (Vulkan, Metal, DirectX 12, or OpenGL fallback) and a Steam installation of [Resonite](https://store.steampowered.com/app/2519830/Resonite/). OpenXR VR startup currently uses Vulkan regardless of the configured desktop graphics API.

1. Clone this repository and switch to the `Renderide/` directory:

   ```bash
   git clone https://github.com/Bok-o/Renderide.git
   cd Renderide
   ```

1. Install Rust with [Rustup](https://rustup.rs/) (if missing) and build the renderer:

   ```bash
   cargo build --release
   ```

1. Run the launcher:

   ```bash
   ./target/release/renderide
   ```

The launcher will start the Resonite host and connect Renderide automatically.

### Desktop packages

These builds target the message format in Resonite `2026.12.17.1160`. The packages contain the renderer and launcher. Supply your own Resonite installation with `Renderite.Host.dll`. Keep the launcher, renderer, shaders, XR bindings and platform libraries together in a writable folder.

| Platform | Archive | Desktop launch |
| --- | --- | --- |
| Windows x64 | `Renderide-Windows.zip` | `.\renderide.exe -Screen` |
| Linux x86-64 | `renderide-linux-x86_64.tar.gz` | `./renderide -Screen` |
| Linux ARM64 | `renderide-linux-aarch64.tar.gz` | `./renderide -Screen` |
| macOS Intel | `renderide-macos-x86_64.tar.gz` | `./renderide -Screen --resonite-dir "$HOME/Games/ResoniteWindows"` |
| macOS Apple silicon | `renderide-macos-aarch64.tar.gz` | `./renderide -Screen --resonite-dir "$HOME/Games/ResoniteWindows"` |

On Linux and macOS, download the appropriate artifact from [Unix desktop packages](https://github.com/Bok-o/Renderide/actions/workflows/unix-packages.yml). Unzip the GitHub artifact and extract the inner archive with `tar -xzf <archive>` to preserve executable permissions. Change into the extracted directory before running the launcher. To build your own archive on either OS, run `bash scripts/package-unix.sh` from the repository root. The archive goes into `target/packages/` by default.

Use a native .NET runtime matching the `Microsoft.NETCore.App` version in `Renderite.Host.runtimeconfig.json` (11 for the tested depot). Run `dotnet --list-runtimes` to check. Linux and macOS use a temporary runtime configuration when the Windows depot requests Windows Desktop. The original configuration stays in place. Architecture-specific native Resonite dependencies must also support the machine running the host.

### Windows

If Visual Studio lacks the ATL component and linking fails on `atls.lib`, build with `cargo build --release --locked --no-default-features`. This omits bundled DXC. DirectX 12 can fall back to the slower FXC shader compiler. Launch desktop mode with `.\target\release\renderide.exe -Screen`.

### Linux

The workspace uses winit `0.31.0-beta.5`, which includes the Wayland tablet event fix. Use a Vulkan-capable driver and an active graphical session. On Ubuntu, install `pkg-config libwayland-dev libxkbcommon-dev` before running the launcher tests. The ready-made packages need glibc 2.35 or newer, which Ubuntu 22.04, Debian 12 and later releases have. The launcher searches Steam libraries, including those of the Flatpak and Snap packages of Steam. If the install is elsewhere, pass the directory explicitly.

```bash
./renderide -Screen --resonite-dir "$HOME/.local/share/Steam/steamapps/common/Resonite"
```

Run the Linux binary directly. Starting Resonite through Steam also installs the .NET runtime it needs. Without that, run `bash dotnet-install.sh --channel 11.0 --runtime dotnet --install-dir ./dotnet-runtime` in the Resonite folder, and again when Resonite moves to a newer .NET. The native host and renderer share queues under `/dev/shm`. Linux VR also requires an OpenXR runtime such as SteamVR or Monado and the system's OpenXR loader (`libopenxr-loader1` on Debian and Ubuntu, `openxr-libs` on Fedora).

### Checking the protocol after a Resonite update

Run the appropriate command from the repository root with Rust, rustfmt and the .NET 11 SDK or newer. Supply the folder containing `Renderite.Shared.dll`.

```powershell
.\scripts\Test-RenderiteProtocol.ps1 -ResoniteDir 'E:\SteamLibrary\steamapps\common\Resonite'
```

```bash
bash scripts/test-renderite-protocol.sh "$HOME/Games/ResoniteWindows"
```

The check compares freshly generated Rust code with the checkout before running the C# and Rust packing tests. If the types changed, add `-Update` in PowerShell or `--update` in Bash to replace the generated file. Review the diff and update affected handlers before rebuilding. A successful packing test verifies message layout only.

### Desktop behavior

Render texture readback supports RGBAHalf, RGBAFloat, RGBA32, ARGB32, BGRA32 and RGB24. Readback uses the last completed texture and waits for the GPU. Video texture readback and unsupported formats return failure to the host.

Desktop mode accepts window size and borderless fullscreen changes from Resonite. Fullscreen uses the monitor resolution. The host can adjust bloom, ambient occlusion and motion blur for the session. Bloom and shutter strengths scale local controls. For a previously saved configuration, try bloom intensity `0.1` and a motion blur limit of `16` pixels. Check the build ID on the Renderide fork panel or in the bootstrapper log when reporting a problem. Renderide's local enable switches and VR restrictions still apply. The host's screen-space reflection and antialiasing selections are currently unused.

- Enable GPU validation layers in the config HUD to get more detailed error messages for GPU crashes. Requires a restart.

- Logs are timestamped files under a selected logs root. Source builds normally resolve the active repository and write renderer logs to `logs/renderer/`. Installed release binaries fall back to the current user's platform log root: `$XDG_STATE_HOME/renderide/logs` or `~/.local/state/renderide/logs` on Linux, `~/Library/Logs/Renderide` on macOS, and `%LOCALAPPDATA%\Renderide\logs` on Windows. Set `RENDERIDE_LOGS_ROOT` to choose the root explicitly; component logs then live under `renderer/`, `bootstrapper/`, `host/`, `renderer-test/`, and `SharedTypeGenerator/`. The Renderer config HUD also shows the selected log folder and includes an "Open log folder" button.

- You can add Steam-style launch arguments after the launcher to enable mods: `<path-to-renderide> -LoadAssembly Libraries/ResoniteModLoader.dll`

### macOS

Renderide runs the Resonite Host from the Windows depot and renders natively through Metal. For source builds, install Xcode Command Line Tools and the .NET 11 SDK before running Cargo. The Mac package includes `Renderide.MacOS.dll` and `libRenderideIPC.dylib`. The launcher uses a .NET startup hook for the child host to translate long Cloudtoid semaphore names to the same short names used by the Rust renderer.

1. Install the Windows Resonite depot with SteamCMD:

   ```bash
   steamcmd +@sSteamCmdForcePlatformType windows \
     +force_install_dir "$HOME/Games/ResoniteWindows" \
     +login anonymous \
     +app_update 2519830 validate \
     +quit
   ```

   If anonymous access is unavailable, use the Steam login that owns Resonite.

1. Install the .NET runtime requested by the Resonite Host so `dotnet` is available on `PATH`.

1. Run the launcher with the Windows depot path:

   ```bash
   ./target/release/renderide -Screen --resonite-dir "$HOME/Games/ResoniteWindows"
   ```

   From an extracted package, run

   ```bash
   ./renderide -Screen --resonite-dir "$HOME/Games/ResoniteWindows"
   ```

To package for Apple silicon from an Intel Mac, first run `rustup target add aarch64-apple-darwin`, then `CARGO_BUILD_TARGET=aarch64-apple-darwin bash scripts/package-unix.sh`. Test the resulting archive on Apple silicon. The workflow builds unsigned development archives. A working desktop session does not verify OpenXR support on the same machine.

Leave `RENDERIDE_INTERPROCESS_DIR` unset unless every participating Renderide and Host process is configured to the same path. For host-limited framerates, Resonite's forced separation setting can improve throughput, but it is not required for startup.

## Design goals

- **Cross-platform parity** - Linux, macOS, and Windows are all first-class. Mobile is a future direction; portability constraints are respected today.
- **Data-driven render graph** - Passes, materials, and resources route through shared systems rather than one-off code paths.
- **Allocation-conscious hot paths** - The frame loop leans on pooled buffers, persistent scratch, cached graph resources, and reusable asset slots so steady-state rendering avoids avoidable churn.
- **OpenXR-first VR** - Stereo rendering and head-tracked input are part of the core path, not an afterthought.
- **Profiling-friendly** - Tracy CPU and GPU instrumentation is built in and zero-cost when disabled.
- **Safe by default** - `unsafe` is restricted to FFI and justified hot paths; library code avoids `unwrap`, `expect`, and `panic!`.

## Architecture

Renderide runs as a sibling process to the Resonite host. The bootstrapper launches both and wires up the IPC channels:

```
Bootstrapper  --shm queues-->  Host (.NET / Resonite)
                                   |
                              shm queues (Primary + Background)
                                   |
                                   v
                              Renderer (renderide-renderer)
```

Inside the renderer, work is organized by layer and supporting renderer subsystems:

1. **App** - owns process bootstrap, logging, config loading, shutdown handling, the winit event loop, frame clock, window target, and OpenXR target selection.
2. **Frontend** - owns Host transport: IPC queues, shared memory, init handshake, input conversion, output-device policy, and lock-step state.
3. **Scene** - owns the host world mirror: transforms, render spaces, mesh and skinned renderables, lights, cameras, and overrides. Pure data; does not touch wgpu.
4. **Assets and materials** - translate host payloads and material properties into resident GPU resources, shader routes, reflected bind groups, and pipeline state.
5. **Backend, render graph, and GPU** - own device-facing state, frame resources, world-mesh draw preparation, pass registration, transient/history resources, command recording, and presentation helpers.
6. **Runtime** - coordinates frontend, scene, assets, backend, XR, offscreen tasks, and diagnostics in the fixed per-tick order used by the app driver.

Each tick: poll IPC, integrate a budgeted slice of pending assets, drain offscreen camera/reflection-probe tasks, run the optional OpenXR begin step, complete the lock-step exchange with the host, schedule and render views, present or submit the HMD frame, then update HUD and diagnostics state.

## Repository layout

The workspace lives under `crates/`:

| Crate | Purpose |
| --- | --- |
| [`bootstrapper`](crates/bootstrapper) | Builds the `renderide` launcher. Launches the Resonite host and renderer, owns bootstrap IPC (heartbeats, clipboard, renderer argv), and ties child process lifetimes together. |
| [`renderide`](crates/renderide) | Builds the `renderide-renderer` process and `roundtrip` helper. Owns winit, wgpu, OpenXR, scene mirroring, asset integration, materials, particles, render graph, diagnostics, and presentation. |
| [`renderide-shared`](crates/renderide-shared) | Generated IPC types, binary packing helpers, shared-memory accessors/writers, and dual-queue wrappers. |
| [`interprocess`](crates/interprocess) | Cloudtoid-compatible shared-memory ring queues used by every IPC channel. |
| [`logger`](crates/logger) | File-first logging used by the bootstrapper, host capture, and renderer. |
| [`renderide-test`](crates/renderide-test) | Integration test harness that drives the renderer end-to-end. |

A C# generator under [`generators/SharedTypeGenerator`](generators/SharedTypeGenerator) emits `crates/renderide-shared/src/shared.rs`. Its test project lives under [`generators/SharedTypeGenerator.Tests`](generators/SharedTypeGenerator.Tests) and uses the `roundtrip` binary to compare C# and Rust packing. [`RenderideMod`](RenderideMod) contains the host-side Resonite mod, [`crates/renderide/assets`](crates/renderide/assets) contains runtime XR bindings and the shipped skybox model, and [`third_party/openxr_loader`](third_party/openxr_loader) contains vendored OpenXR loader binaries used by release artifacts on Windows and macOS.

## Feature flags

The `renderide` crate exposes opt-in Cargo features for capabilities that depend on platform-specific system libraries or that are only useful in some workflows. Stock builds (`cargo build`) enable none of them.

Multiple features can be combined as a single space-separated argument:

```bash
cargo build --release --features "tracy video-textures"
```

### `tracy`

CPU and GPU profiling integration. Activates `profiling::scope!` zones, frame marks, and `wgpu-profiler` GPU timestamp queries that stream into the [Tracy](https://github.com/wolfpld/tracy) profiler GUI on port 8086. The Tracy client links statically, so this feature has no system-library prerequisites.

```bash
cargo build --release --features tracy
```

See [Profiling](#profiling) for adapter requirements and connection details.

### `video-textures`

GStreamer-backed video texture playback. With the feature off (the default), video texture IPC commands still allocate a GPU placeholder, but no decoding runs and the placeholder stays black.

System dependencies:

- **Linux, to build**: `libgstreamer1.0-dev` and `libgstreamer-plugins-base1.0-dev` on Debian/Ubuntu, or `gstreamer1-devel` and `gstreamer1-plugins-base-devel` on Fedora.
- **Linux, to play**: `gstreamer1.0-plugins-good`, `gstreamer1.0-plugins-bad`, and `gstreamer1.0-libav` on Debian/Ubuntu, or `gstreamer1-plugins-good`, `gstreamer1-plugins-bad-free`, and `gstreamer1-plugin-openh264` on Fedora. The Good Plugins package provides `videoflip`, which Renderide uses to match the renderer's texture orientation. MP4 files and live streams need the others. If something is missing, the renderer log names it, for example `GStreamer has no H.264 (High Profile) decoder`.
- **macOS**: `brew install gstreamer`.
- **Windows**: the official GStreamer MSVC SDK plus a working `pkg-config` (`pkgconf` rather than `pkgconfiglite`).

```bash
cargo build --release --features video-textures
```

## Configuration

Renderide reads its settings from a TOML file discovered (or created) at startup. Set `RENDERIDE_CONFIG` to point at a specific file; otherwise Renderide uses the current user's platform config directory and writes `Renderide/config.toml` there on first launch when possible.

The in-renderer ImGui config HUD edits the shared in-memory settings and persists them back to the same TOML file. Manual file edits are not watched or hot-reloaded while the process is running. Some settings, including GPU validation layers, graphics API, adapter power preference, and watchdog settings, are startup-only and require a renderer restart after changing. Explicit desktop graphics API choices are used for screen and headless startup; OpenXR startup logs a warning for non-Vulkan choices and uses its Vulkan path.

### Linux / Wayland notes

On Linux, choose **Renderer config → Rendering → Presentation → Window backend** or set `window_backend` under `[rendering]` in `config.toml`, then restart. The default `"auto"` lets winit choose, except that OpenGL prefers X11 when `DISPLAY` is available. Both native Wayland and `"x11"` (including XWayland) support file drag-and-drop. Explicit `"wayland"` also applies to OpenGL. If the requested display environment is missing, Renderide warns and uses Auto. For a single launch, run `RENDERIDE_WINDOW_BACKEND=x11 ./renderide -Screen`. The override accepts all three values.

- Native Wayland file drops use winit 0.31.0-beta.5. The native Wayland clipboard falls back to X11/XWayland only when the renderer is not serving it. Failed native reads produce empty pastes.
- Input assumes one seat. Touchscreens send individual contacts. On Wayland, pen hover moves the cursor and tip contact holds the left button.
- If the compositor restarts, relaunch Resonite after the desktop returns.

The full schema lives next to the loader in [`crates/renderide/src/config`](crates/renderide/src/config).

### Realtime shadows

Use **Renderer config → Rendering → Shadows** for live changes or edit the `[shadows]` table in `config.toml` while Renderide is stopped. On Linux the default path is `$XDG_CONFIG_HOME/Renderide/config.toml` or `~/.config/Renderide/config.toml`. Older configs without a resolution setting also use the new 150% default.

| Key | Default | Effect |
| --- | --- | --- |
| `enabled` | `true` | Set to `false` to disable realtime shadow maps for all lights. Ambient occlusion is independent. |
| `resolution_percent` | `150` | Scale Resonite's map edges by 50% to 200%. Use `100` for the original resolution. Explicit per-light overrides take priority. |
| `directional_distance` | `0` | Use Resonite's distance at `0`, or set a distance in whole metres from `1` to `1000` for directional cascades. |
| `max_local_lights` | `32` | Limit shadowed point and spot lights together per view, within Resonite's budget. Set to `0` to keep only directional shadows. |

At High quality, the default requests 3072 pixels per directional cascade or spot map and 1536 per point face. The shared atlas uses the largest requested edge for every layer, subject to GPU limits and a 512 MiB budget. Four 32-bit depth layers at 3072 use 144 MiB, up from 64 MiB at 2048. Lowering the setting can reduce rendering work immediately while the atlas retains spare capacity.

## Profiling

Renderide integrates with [Tracy](https://github.com/wolfpld/tracy) for CPU and GPU profiling.
CPU spans come from the `profiling` crate; GPU timestamp queries come from `wgpu-profiler`.
CPU profiling only requires the `tracy` feature. Pass-level GPU profiling requires `TIMESTAMP_QUERY` adapter support; frame-bracket and encoder-level GPU timing also require `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
If timestamp queries are unavailable, a warning is logged and Tracy still receives CPU spans.

### Building with profiling enabled

```bash
cargo build --release --features tracy
```

### Connecting Tracy

1. Download the Tracy profiler GUI from the [Tracy releases page](https://github.com/wolfpld/tracy/releases)
   and launch it.

1. Start Renderide normally (launcher or renderer directly).

1. In the Tracy GUI, connect to `localhost` on port **8086**.

Renderide uses Tracy's `ondemand` mode: data is only streamed while the GUI is connected, so
profiled builds carry near-zero runtime cost when Tracy is not attached.

## Cross-platform support

Linux, macOS, and Windows are all tier-1 targets and exercised in CI ([`.github/workflows/`](.github/workflows)). iOS and Android are not yet supported, but the codebase avoids hard dependencies on desktop-only APIs where portable alternatives exist.

## Contributing

Contributions are welcome. The workspace builds with the standard Cargo commands listed above; lints (`cargo clippy --all-targets`, with feature coverage matching CI) and formatting (`cargo fmt`, plus `taplo fmt` when editing `Cargo.toml`) are expected to be clean before opening a pull request, and CI runs the same checks across all three platforms.

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) to learn how to get started.

## Whitepaper

For a longer overview of the renderer architecture and motivation, see the [Renderide whitepaper](renderide_whitepaper/renderide_whitepaper.pdf).

## AI Policy

This fork contains AI-assisted changes. The original project's policy prohibits AI-assisted submissions, including code, documentation, tests, issues, pull requests and review comments. Never submit work from this fork to the original repository. Check that the base repository is `Bok-o/Renderide` before any GitHub action.

## License

MIT - see [`LICENSE`](LICENSE).
