# Wizzed

A co-op 3D magic-physics dungeon crawler built in Rust (`wgpu` + `egui` + WebAssembly + Tokio/Axum), inspired by *Magicka* and *Tunic*.

Combine **Fire**, **Ice**, **Shock**, and **Shield** elements on the fly to cast beams, mortars, landmines, Tesla turrets, shield domes, and emergent elemental alchemy reactions — across procedural multi-biome dungeons packed with physics puzzles and boss fights.

## Quick Start (Docker)

```bash
docker compose up --build
```

Then open **http://localhost:8080** in any modern browser (WebGPU or WebGL2, desktop or mobile touch).

To test local co-op with multiple players in separate browser tabs, append `?guest=alice` / `?guest=bob` to the URL.

## Controls

| Action | Desktop (QWERTY) | Mobile |
|---|---|---|
| Move | `WASD` | Left virtual thumbstick |
| Aim | Mouse (click canvas for pointer lock) | Movement direction |
| Queue Elements | `1`/`Q` Fire, `2`/`E` Ice, `3`/`R` Shock, `4`/`F` Shield | Element arc buttons |
| Cast Forward / Channel | Left-click (tap or hold) | `CAST` orb |
| Area Cast | Right-click or `Space` | `AREA` |
| Self Cast | `Shift` | `SELF` |
| Mend / Heal | `H` | `+ HEAL` |
| Interact / Reset Puzzle | `G` | `USE` |
| Clear Queue | `C` | `CLR` |
| Spell Guide / Pause | `Tab` / `P` | `= MENU` / `\|\| PAUSE` |

*(Colemak key labels are also toggleable in the bottom bar.)*

## Workspace Crates

- `crates/wizzed-proto` — Wire protocol, `data/*.toml` loader, and shared client/server movement physics.
- `crates/wizzed-sim` — Headless deterministic 20Hz authoritative game simulation, procedural floor generator, puzzles, and AI.
- `crates/wizzed-render` — Pure-Rust `wgpu 24` 3D HD-2D renderer, procedural low-poly models, WGSL shaders, and `egui-wgpu` UI/touch overlay.
- `crates/wizzed-audio` & `crates/wizzed-audio-worklet` — Procedural chiptune SFX/BGM synth compiled to a zero-`wasm-bindgen` WASM `AudioWorklet`.
- `crates/wizzed-server` — Authoritative Axum WebSocket server with SQLite profile/leaderboard persistence.
- `crates/wizzed-web` — Minimal `wasm-bindgen` browser bridge.

## Running Headless Tests

```bash
cargo test --workspace --exclude wizzed-web --exclude wizzed-audio-worklet
cargo run -p wizzed-sim --example sim_runner
```

## Configuration

Environment variables for `wizzed-server`:

- `WIZZED_BIND` (default `0.0.0.0:8080`) — Listen address
- `WIZZED_STATIC_DIR` (default `./web`) — Static web assets directory
- `WIZZED_DB_PATH` — SQLite database file path
- `WIZZED_DATA_DIR` — Optional external override directory for `data/*.toml`
- `WIZZED_ALLOW_DEV_AUTH` (default `1`) — Set to `0` behind Cloudflare Access to strictly require `Cf-Access-Authenticated-User-Email`
- `WIZZED_EMPTY_RESET_SECS` (default `60`) — Auto-reset an empty unpaused run back to Camp Hub (`0` disables)

## License

[MIT](LICENSE)
