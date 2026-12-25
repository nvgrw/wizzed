# GAEM — Workspace & Deployment Notes

- **Public URL:** `https://h.vangerow.net/gaem/`
- **Caddy route:** Registered in `/workspace/vibe/apps/gaem.caddy` (`redir /gaem /gaem/ 308` + `handle_path /gaem/* { encode zstd gzip; reverse_proxy gaem:8080 }`) and listed in `/workspace/vibe/www/apps.json`.
- **Docker network:** Attached to the external DinD Docker network `vibe-proxy` (`restart: unless-stopped`), with SQLite persisted in the `gaem-data` named volume.
- **Reload Caddy after route edits:** `docker exec vibe-caddy caddy reload --config /etc/caddy/Caddyfile`
- **Architecture:** Modular pure-Rust workspace with a minimal HTML/JS/touch/PWA wrapper in `web/` so all core crates remain clean and native-portable:
  - `gaem-proto`: Wire protocol (`PROTOCOL_VERSION`, `CompactWorldSnapshot`, ordered `InputAction`, dedicated `PropKind::MagmaMine`/`TeslaTurret`) + shared pure-Rust `gaem_proto::movement` (identical player motion & circle-tile/prop collision shared between server `gaem-sim` and client `gaem-web`).
  - `gaem-sim`: Authoritative 20Hz simulation (`src/world/` modular split, `dungeon.rs`, `spells.rs`) with procedural 5×5 spine-with-branches dungeons (6 combat templates, 3 shuffle-bag puzzles incl. Volt Sluice, generate-and-verify solvability) and dual multi-source BFS flow-field tactical AI.
  - `gaem-render`: Pure-Rust `wgpu 24` True 3D HD-2D renderer (`src/{targets,camera,lighting,scene,hud,pipelines,mesh,atlas,particles}.rs` + external `shaders/*.wgsl` with shared `prelude.wgsl`), supporting WebGPU, WebGL2 fallback, and native desktop backends.
  - `gaem-audio` & `gaem-audio-worklet`: Stereo PolyBLEP chiptune synthesizer (lookahead peak limiter, SFX→BGM ducking, beat/bar-quantized BGM transitions & intensity layering) compiled as a standalone 74 KB zero-`wasm-bindgen` WASM module running directly inside `AudioWorkletProcessor`.
  - `gaem-server`: Lock-free single-owner `World` actor (`watch::channel` coalescing snapshots, `DbWorker` SQLite thread, WS `4001` `session_replaced` eviction).
  - `gaem-web`: Thin `wasm-bindgen` bridge (client prediction/reconciliation, 2-snapshot remote interpolation, 60/120fps local beam rotation prediction, stride-5 audio command queue, protocol-version auto-reload hook).
- **Auth abstraction:** `gaem-server` uses an `IdentityProvider` trait + `AccountStore` trait keyed by opaque `account_id` (currently backed by Cloudflare Access `Cf-Access-Authenticated-User-Email` with a local dev fallback; public snapshots/leaderboard expose only hashed `public_id`), ready to swap to a standalone login/account server later.
- **Current Architecture Highlights:**
  - **HD-2D Visual Pipeline:** Linear offscreen HDR (`Rgba16Float` with `Rgba8UnormSrgb` 0..4× headroom fallback), 4-level dual-filter Kawase bloom, Khronos PBR Neutral tonemapping, t3ssel8r low-res pixel-3D + sub-pixel smooth camera upscaling, 3-band cel lighting across 3D articulated models & stonework, planar water reflections, toggleable tilt-shift DOF (`DOF ON/OFF`), and crisp native-res HUD/minimap (strictly zero CRT scanlines).
  - **Audio & Mobile Ergonomics:** Dedicated-thread stereo WASM-in-Worklet audio (`navigator.audioSession = "playback"`, clickless iOS interruption recovery), iOS standalone fullscreen PWA (`manifest.webmanifest` + `icon-192.png`), WebGPU Retina `2×` DPR / 120Hz ProMotion toggles, safe-area inset forwarding to Rust minimap, Colemak/QWERTY scan-code controls, and Brawl-Stars mobile touch arc.
- **Headless testing & builds (via cached DinD toolchain `gaem-toolchain:latest`):**
  - Unit, simulation, movement-parity & Naga WGSL → MSL + GLSL ES 3.00 + reflected struct-span contract tests:
    `docker run --rm -v /workspace/gaem:/workspace/gaem -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/gaem/target -w /workspace/gaem gaem-toolchain:latest cargo test --workspace --exclude gaem-web --exclude gaem-audio-worklet`
  - Headless 2-player dungeon playthrough:
    `docker run --rm -v /workspace/gaem:/workspace/gaem -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/gaem/target -w /workspace/gaem gaem-toolchain:latest cargo run -p gaem-sim --example sim_runner`
  - Production build & deploy (compiles release server + `gaem-web` + `gaem-audio-worklet` `wasm-release` + Safari-safe `wasm-opt -Oz` + atomic `?v=` build hash):
    `cd /workspace/gaem && docker compose up -d --build`
