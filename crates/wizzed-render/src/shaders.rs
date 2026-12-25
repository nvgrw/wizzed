//! WebGPU (MSL) + WebGL2 (GLSL ES 3.00) + Native compatible WGSL shader composer.
//!
//! All shaders live as standalone `.wgsl` files in `crates/wizzed-render/shaders/` and share
//! `prelude.wgsl` (`Scene3DUniform`, `srgb_to_linear`, `linear_to_srgb`, 3-band stepped cel
//! lighting, and shadow-occluder ray tests) with array sizes & bitflag constants injected
//! directly from Rust constants (never WGSL `override` array sizes).

pub const MAX_LIGHTS: usize = 12;
pub const MAX_SHADOW_LIGHTS: usize = 4;
pub const MAX_OCCLUDERS: usize = 24;

pub const FLAG_EMISSIVE_U32: u32 = 2;
pub const FLAG_FLAT_XZ_U32: u32 = 4;
pub const FLAG_UNLIT_U32: u32 = 8;
pub const FLAG_SHADOW_U32: u32 = 16;

pub const FLAG_EMISSIVE: f32 = FLAG_EMISSIVE_U32 as f32;
pub const FLAG_FLAT_XZ: f32 = FLAG_FLAT_XZ_U32 as f32;
pub const FLAG_UNLIT: f32 = FLAG_UNLIT_U32 as f32;
pub const FLAG_SHADOW: f32 = FLAG_SHADOW_U32 as f32;

const PRELUDE_RAW: &str = include_str!("../shaders/prelude.wgsl");
const WORLD_RAW: &str = include_str!("../shaders/world.wgsl");
const BILLBOARD_RAW: &str = include_str!("../shaders/billboard.wgsl");
const WATER_RAW: &str = include_str!("../shaders/water.wgsl");
const GLOW_RAW: &str = include_str!("../shaders/glow.wgsl");
const BLOOM_EXTRACT_RAW: &str = include_str!("../shaders/bloom_extract.wgsl");
const KAWASE_RAW: &str = include_str!("../shaders/kawase.wgsl");
const COMPOSITE_RAW: &str = include_str!("../shaders/composite.wgsl");
const HUD_RAW: &str = include_str!("../shaders/hud.wgsl");

fn color_prelude() -> &'static str {
    PRELUDE_RAW
        .split("// __SCENE3D_PRELUDE__")
        .next()
        .unwrap_or(PRELUDE_RAW)
}

fn substitute_consts(src: &str) -> String {
    src.replace("__MAX_LIGHTS__", &MAX_LIGHTS.to_string())
        .replace("__MAX_OCCLUDERS__", &MAX_OCCLUDERS.to_string())
        .replace("__FLAG_EMISSIVE__", &FLAG_EMISSIVE_U32.to_string())
        .replace("__FLAG_FLAT_XZ__", &FLAG_FLAT_XZ_U32.to_string())
        .replace("__FLAG_UNLIT__", &FLAG_UNLIT_U32.to_string())
        .replace("__FLAG_SHADOW__", &FLAG_SHADOW_U32.to_string())
}

fn compose_scene_3d(body: &str) -> String {
    let mut out = String::with_capacity(PRELUDE_RAW.len() + body.len() + 2);
    out.push_str(&substitute_consts(PRELUDE_RAW));
    out.push('\n');
    out.push_str(body);
    out
}

fn compose_color_only(body: &str) -> String {
    let pre = color_prelude();
    let mut out = String::with_capacity(pre.len() + body.len() + 2);
    out.push_str(pre);
    out.push('\n');
    out.push_str(body);
    out
}

pub fn world_3d_wgsl() -> String {
    compose_scene_3d(WORLD_RAW)
}

pub fn billboard_3d_wgsl() -> String {
    compose_scene_3d(BILLBOARD_RAW)
}

pub fn water_3d_wgsl() -> String {
    compose_scene_3d(WATER_RAW)
}

pub fn glow_3d_wgsl() -> String {
    compose_scene_3d(GLOW_RAW)
}

pub fn bloom_extract_wgsl() -> String {
    BLOOM_EXTRACT_RAW.to_string()
}

pub fn kawase_wgsl() -> String {
    KAWASE_RAW.to_string()
}

pub fn composite_wgsl() -> String {
    compose_color_only(COMPOSITE_RAW)
}

pub fn hud_2d_wgsl() -> String {
    compose_color_only(HUD_RAW)
}

/// All 8 composed WGSL shaders paired with their diagnostic names (for Naga validation & reflection).
pub fn all_composed_shaders() -> [(&'static str, String); 8] {
    [
        ("WORLD_3D_WGSL", world_3d_wgsl()),
        ("BILLBOARD_3D_WGSL", billboard_3d_wgsl()),
        ("WATER_3D_WGSL", water_3d_wgsl()),
        ("GLOW_3D_WGSL", glow_3d_wgsl()),
        ("BLOOM_EXTRACT_WGSL", bloom_extract_wgsl()),
        ("KAWASE_WGSL", kawase_wgsl()),
        ("COMPOSITE_WGSL", composite_wgsl()),
        ("HUD_2D_WGSL", hud_2d_wgsl()),
    ]
}
