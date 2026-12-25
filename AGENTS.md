# Wizzed — Workspace & Deployment Notes

- **Public URL:** `https://h.vangerow.net/gaem/`
- **Caddy route:** Registered in `/workspace/vibe/apps/gaem.caddy` (`redir /gaem /gaem/ 308` + `handle_path /gaem/* { encode zstd gzip; reverse_proxy wizzed:8080 }`) and listed in `/workspace/vibe/www/apps.json`.
- **Docker network:** Attached to the external DinD Docker network `vibe-proxy` (`restart: unless-stopped`), with SQLite persisted in the `wizzed-data` named volume.
- **Reload Caddy after route edits:** `docker exec vibe-caddy caddy reload --config /etc/caddy/Caddyfile`
- **Architecture (Wizzed):** Modular pure-Rust workspace with a minimal HTML/JS/touch/PWA wrapper in `web/` and data-driven `data/*.toml` blueprints/biomes/balance/encounters so all core crates remain clean and native-portable:
  - `wizzed-proto`: Wire protocol (`PROTOCOL_VERSION = 8`, `BiomeKind`, `SpawnTelegraph`, `CompactWorldSnapshot`, ordered `InputAction` incl. `CastHeal`, dedicated `PropKind::MagmaMine`/`TeslaTurret`), validated `data/*.toml` config loader (`--data-dir` / `WIZZED_DATA_DIR`), and shared pure-Rust `wizzed_proto::movement` (`PLAYER_MAX_SPEED = 5.8`, identical player motion & circle-tile/prop collision shared between `wizzed-sim` and `wizzed-web`).
  - `wizzed-sim`: Authoritative 20Hz simulation (`src/world/` modular split, `dungeon.rs`, `spells.rs`) featuring spacious `120×90` procedural 5×5 spine-with-branches zones across 6 per-room biomes (`HighlandRuins`, `AutumnSanctuary`, `DesertOasis`, `FrostTundra`, `Catacombs`, `ObsidianCitadel`) plus outdoor `Camp` Hub, encounter-on-entry `0.9s` spawn telegraphs, server-culled anti-peek fog-of-war, 9 shuffle-bag puzzles with automated bypass fuzzer, dual flow-field tactical AI with mass-weighted separation & `0.38s` telegraphed melee windups, 1-tap `HEAL` Mend (`+38 HP` + ally heal + burn cleanse), `0.55s` post-hit i-frames, unified wall-LOS `aoe_reaches`, and high-impact physics props.
  - `wizzed-render`: Pure-Rust `wgpu 24` True 3D HD-2D renderer (`src/{targets,camera,lighting,scene,hud,pipelines,mesh,models,atlas,particles}.rs` + external `shaders/*.wgsl` with shared `prelude.wgsl`), supporting WebGPU, WebGL2 fallback, and native desktop backends.
  - `wizzed-audio` & `wizzed-audio-worklet`: Zero-allocation seeded 6-biome procedural multi-section composer + stereo PolyBLEP chiptune synthesizer compiled as a standalone zero-`wasm-bindgen` WASM module running directly inside `AudioWorkletProcessor`.
  - `wizzed-server`: Lock-free single-owner `World` actor (`watch::channel` coalescing snapshots, idle event drain, 60s empty-world Hub auto-reset via `WIZZED_EMPTY_RESET_SECS`, `DbWorker` SQLite thread, WS `4001` `session_replaced` eviction).
  - `wizzed-web`: Thin `wasm-bindgen` bridge (shared `wizzed_proto::movement` client prediction/reconciliation, 2-snapshot remote interpolation, 60/120fps local beam rotation prediction, auto-face walk + aim override, stride-5 audio command queue, protocol-version auto-reload hook).
- **Auth abstraction:** `wizzed-server` uses an `IdentityProvider` trait + `AccountStore` trait keyed by opaque `account_id` (currently backed by Cloudflare Access `Cf-Access-Authenticated-User-Email` with a local dev fallback; public snapshots/leaderboard expose only hashed `public_id`).
- **Headless testing & builds (via cached DinD toolchain `wizzed-toolchain:latest`):**
  - Unit, simulation, movement-parity, puzzle-fuzzer, PolyBLEP/composer & Naga WGSL → MSL + GLSL ES 3.00 + reflected struct-span/member-offset contract tests:
    `docker run --rm -v /workspace/gaem:/workspace/wizzed -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/wizzed/target -w /workspace/wizzed wizzed-toolchain:latest cargo test --workspace --exclude wizzed-web --exclude wizzed-audio-worklet`
  - Headless 2-player dungeon playthrough:
    `docker run --rm -v /workspace/gaem:/workspace/wizzed -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/wizzed/target -w /workspace/wizzed wizzed-toolchain:latest cargo run -p wizzed-sim --example sim_runner`
  - Production build & deploy:
    `cd /workspace/gaem && docker compose up -d --build`
