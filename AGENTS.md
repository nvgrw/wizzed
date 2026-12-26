# Wizzed — Repository & Architecture Notes

> **Public MIT repository:** Keep personal hostnames, reverse-proxy routes, credentials, and host-specific deployment overrides out of tracked files. Put local deployment notes in `AGENTS.local.md` and Compose overrides in `docker-compose.override.yml` (both gitignored).

- **Architecture:** Modular pure-Rust workspace with a minimal HTML/JS/PWA platform wrapper in `web/` and data-driven `data/*.toml` blueprints, biomes, balance, and encounters so core crates stay portable:
  - `wizzed-proto`: Wire protocol (`PROTOCOL_VERSION = 9`, `BiomeKind`, `SpawnTelegraph`, `CompactWorldSnapshot`, `ClientMsg::SetPaused`, `SimEvent::RoomCleared`, ordered `InputAction`), validated `data/*.toml` config loader (`--data-dir` / `WIZZED_DATA_DIR`), and shared pure-Rust `wizzed_proto::movement` (identical player motion & circle-tile/prop collision shared between `wizzed-sim` and `wizzed-web`).
  - `wizzed-sim`: Authoritative 20Hz simulation (`src/world/`, `dungeon.rs`, `spells.rs`) featuring `120×90` procedural multi-biome dungeons across 6 biomes plus Camp Hub, encounter-on-entry spawn telegraphs, server-culled anti-peek fog-of-war, shuffle-bag puzzles with bypass fuzzing, dual flow-field tactical AI, pause & reconnect player-state stashing, and physics-driven elemental alchemy.
  - `wizzed-render`: Pure-Rust `wgpu 24` True 3D HD-2D renderer (`src/{targets,camera,lighting,scene,hud,pipelines,mesh,models,atlas,particles,preview}.rs`, `src/ui/` pure-Rust `egui-wgpu` HUD/modals/multi-touch, and `shaders/*.wgsl`), supporting WebGPU, WebGL2 fallback, and native desktop backends.
  - `wizzed-audio` & `wizzed-audio-worklet`: Zero-allocation seeded 6-biome procedural synthesizer & SFX engine compiled as a standalone WASM `AudioWorkletProcessor`.
  - `wizzed-server`: Single-owner `World` actor (`watch::channel` coalescing snapshots, 60s empty-world Hub auto-reset via `WIZZED_EMPTY_RESET_SECS` suspended while paused, SQLite `DbWorker`, WS `4001` `session_replaced` eviction).
  - `wizzed-web`: Thin `wasm-bindgen` bridge (shared movement prediction/reconciliation, remote interpolation, local beam rotation prediction, stride-5 audio command queue, protocol-version auto-reload).
- **Auth abstraction:** `wizzed-server` uses `IdentityProvider` + `AccountStore` traits keyed by opaque `account_id` (supports reverse-proxy `Cf-Access-Authenticated-User-Email` header or local dev guest fallback via `WIZZED_ALLOW_DEV_AUTH`; public snapshots/leaderboards expose only hashed `public_id`).
- **Build & Test:**
  - Quick start with Docker Compose: `docker compose up --build` (serves on `http://localhost:8080`).
  - Pre-baked toolchain image (optional, for fast local tests): `docker build -f Dockerfile.toolchain -t wizzed-toolchain:latest .`
  - Unit, simulation, movement-parity, puzzle-fuzzer, audio & Naga WGSL/MSL/GLSL tests:
    `cargo test --workspace --exclude wizzed-web --exclude wizzed-audio-worklet`
  - Headless 2-player dungeon playthrough:
    `cargo run -p wizzed-sim --example sim_runner`
