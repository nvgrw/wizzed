# GAEM — Workspace & Deployment Notes

- **Public URL:** `https://h.vangerow.net/gaem/`
- **Caddy route:** Registered in `/workspace/vibe/apps/gaem.caddy` (`redir /gaem /gaem/ 308` + `handle_path /gaem/* { encode zstd gzip; reverse_proxy gaem:8080 }`) and listed in `/workspace/vibe/www/apps.json`.
- **Docker network:** Attached to the external DinD Docker network `vibe-proxy` (`restart: unless-stopped`), with SQLite persisted in the `gaem-data` named volume.
- **Reload Caddy after route edits:** `docker exec vibe-caddy caddy reload --config /etc/caddy/Caddyfile`
- **Architecture:** Modular pure-Rust workspace (`gaem-proto`, `gaem-sim`, `gaem-render` via `wgpu` 3D HD-2D, `gaem-audio` client-side chiptune PCM synth, `gaem-server` Axum/SQLite, `gaem-web` thin WASM bridge) with a minimal HTML/JS/touch/PWA wrapper in `web/` so core crates remain clean and native-portable.
- **Auth abstraction:** `gaem-server` uses an `IdentityProvider` trait + `AccountStore` trait keyed by opaque `account_id` (currently backed by Cloudflare Access `Cf-Access-Authenticated-User-Email` with a local dev fallback; public snapshots/leaderboard expose only hashed `public_id`), ready to swap to a standalone login/account server later.
- **Headless testing & builds (via cached DinD toolchain `gaem-toolchain:latest`):**
  - Unit & simulation tests (36 tests, incl. 20Hz physics parity + Naga WGSL → MSL & GLSL ES 3.00 shader validation):
    `docker run --rm -v /workspace/gaem:/workspace/gaem -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/gaem/target -w /workspace/gaem gaem-toolchain:latest cargo test --workspace --exclude gaem-web`
  - Headless 2-player dungeon playthrough:
    `docker run --rm -v /workspace/gaem:/workspace/gaem -v gaem-cargo-registry:/usr/local/cargo/registry -v gaem-cargo-target:/workspace/gaem/target -w /workspace/gaem gaem-toolchain:latest cargo run -p gaem-sim --example sim_runner`
  - Production build & deploy (compiles release server + `wasm-release` + Safari-safe `wasm-opt -Oz` + atomic `?v=` build hash):
    `cd /workspace/gaem && docker compose up -d --build`
- **Agreed Next-Iteration Directions (v2):**
  1. Upgrade **both mobs and the player wizard** in `gaem-render` from 2D billboards to **True 3D stylized low-poly/articulated models** (mini-Magicka 3D hooded wizard with hats/staff + 3D skeletons, horned Dread Knights with frontal shields, Oil-Pot Goblins, hooded Necromancers, Frost Wraiths, and crowned Reliquary Lich with 360° facing & Blinn-Phong highlights).
  2. Anchor/snap the **Prism Cloister (Puzzle Gate II)** Glass Prism cleanly onto its `PrismPedestal` (and/or add `USE` reset) so bumping it slightly off-axis cannot break the beam sightline through the wall gap to the `BeamSensor`.
