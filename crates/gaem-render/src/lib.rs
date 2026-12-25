//! Pure-Rust `wgpu 24` True 3D HD-2D Midnight Crypt renderer for GAEM
//! (Magicka / Tunic / Octopath Traveler inspired).
//!
//! Supports Native (Vulkan/Metal/DX12/GLES), WebGPU, and automatic WebGL2
//! (`downlevel_webgl2_defaults`) fallback.
//!
//! 3-pass native-resolution hardware-depth 3D pipeline:
//! 1. Half-resolution 3D planar reflection pass (`refl_tex` + `refl_depth`, skipped when no water visible)
//!    mirroring dungeon walls, 3D props, and HD-2D wizards across `Y = WATER_Y (-0.12)`.
//! 2. Native-resolution 3D perspective Midnight Crypt scene directly onto the swapchain
//!    with `Depth32Float` occlusion, smooth floating-point sub-pixel camera glide (ZERO low-res
//!    scroll staircasing!), cached extruded 3D stone masonry & baked wall AO, rolling 3D boulders,
//!    wooden oil casks, hovering spinning crystal prisms, 3D translucent shield domes / molten bells /
//!    self-frozen ice cubes, planar-reflected water & elemental floor alchemy, crisp upright HD-2D
//!    pixel-art wizards (3-tone robe swap + 5 hats), enemies, 24x24 Reliquary Lich, raised 3D beams,
//!    and bouncing 3D pixel particles.
//! 3. Crisp unlit 2D screen-space pixel-art HUD overlay (projected overhead 3-element pips, micro HP
//!    bars, aim reticle, floating `SCROMZORPATE!` pixel chants, Boss bar & corner minimap — STRICTLY
//!    ZERO CRT scanlines).

pub mod atlas;
pub mod mesh;
pub mod models;
pub mod particles;
pub mod shaders;

use atlas::{font_glyph_uv, SpriteId, ATLAS_SIZE};
use bytemuck::{Pod, Zeroable};
use gaem_proto::{
    BeamSegment, ChannelKind, Element, EnemyKind, EnemySnapshot, PlayerId, PlayerSnapshot,
    ProjectileKind, PropKind, PropSnapshot, RoomInfo, RoomKind, TileKind, TileOverlayKind,
    WizardHat, WorldSnapshot,
};
use glam::{Mat4, Vec2, Vec3};
use mesh::{CpuMesh, WorldVertex, WATER_Y};
use particles::{ParticleShape, ParticleSystem};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub const TILE_PX: f32 = 16.0;
const TARGET_VIRTUAL_PIXELS: f32 = 96_000.0;

const MAX_LIGHTS: usize = 12;
const MAX_SHADOW_LIGHTS: usize = 4;
const MAX_OCCLUDERS: usize = 24;

const FLAG_EMISSIVE: f32 = 2.0;
const FLAG_FLAT_XZ: f32 = 4.0;
const FLAG_UNLIT: f32 = 8.0;
const FLAG_SHADOW: f32 = 16.0;

/// Transform a screen-space direction/motion vector `(sx, sy)` into a normalized
/// world-space XZ direction (1:1 screen-to-world matching our south-facing 3D camera).
#[inline]
pub fn screen_vec_to_world_dir(sx: f32, sy: f32) -> (f32, f32) {
    let len = (sx * sx + sy * sy).sqrt();
    if len > 1e-6 {
        (sx / len, sy / len)
    } else {
        (0.0, 0.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBackend {
    WebGpu,
    WebGl2,
    Native,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    corner: [f32; 2],
}

const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex { corner: [0.0, 0.0] },
    QuadVertex { corner: [1.0, 0.0] },
    QuadVertex { corner: [1.0, 1.0] },
    QuadVertex { corner: [0.0, 1.0] },
];

const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight3D {
    /// `xyz` = 3D world position in tiles, `w` = radius in tiles.
    pos_radius: [f32; 4],
    /// `rgb` = light color * intensity, `w` = casts_shadows (> 0.5).
    color_kind: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Scene3DUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos_time: [f32; 4],
    /// `rgb` = linear Midnight Crypt ambient, `w` = `hdr_scale` (1.0 on f16, 0.25 on sRGB fallback).
    ambient_hdr: [f32; 4],
    /// `xyz` = unit camera forward vector, `w` = `inv_hdr_scale` (1.0 on f16, 4.0 on sRGB fallback).
    cam_fwd_inv_hdr: [f32; 4],
    counts_flags: [f32; 4],
    lights: [GpuLight3D; MAX_LIGHTS],
    occluders: [[f32; 4]; MAX_OCCLUDERS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PropInstance {
    /// `xyz` = world pos, `w` = uniform scale.
    pos_scale: [f32; 4],
    /// `xyz` = Euler radians `(rot_x, rot_y, rot_z)`, `w` = extra emissive lift (0..1).
    rot_emissive: [f32; 4],
    /// `rgba` sRGB tint (decoded to linear in vertex shader).
    tint: [f32; 4],
    /// `xyz` = non-uniform scale `(sx, sy, sz)`, `w` = entity hit flash (0..1).
    scale_xyz: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BillboardInstance {
    /// `xyz` = world anchor, `w` = rot radians.
    pos_rot: [f32; 4],
    /// `xy` = width/height in tiles, `z` = flip_x (> 0.5), `w` = flags bitmask.
    size_flip: [f32; 4],
    uv_rect: [f32; 4],
    tint: [f32; 4],
    /// `x` = hit flash (0..1), `y` = alpha cutoff (0.04 blend / 0.25 cutout), `zw` = reserved.
    fx_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    /// `xy` = source texel size `(1/w, 1/h)`, `z` = `hdr_scale`, `w` = `inv_hdr_scale`.
    texel_hdr: [f32; 4],
    /// `x` = bloom threshold, `y` = soft knee, `z` = filter radius scale, `w` = unused.
    params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KawaseUniform {
    /// `xy` = half-texel step `(0.5/src_w, 0.5/src_h)`, `z` = radius scale, `w` = add-base weight.
    step_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniform {
    /// `xy` = subpixel UV offset, `zw` = HDR target size `(hdr_w, hdr_h)`.
    subpixel_hdr_size: [f32; 4],
    /// `x` = `inv_hdr_scale`, `y` = bloom intensity, `z` = focus depth `(0..1)`, `w` = dof_enabled (`>0.5`).
    hdr_bloom_dof: [f32; 4],
    /// `x` = `surface_is_srgb` (`>0.5`), `y` = dof strength, `z` = sharp center depth band, `w` = unused.
    surface_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Water3DInstance {
    /// `x` = tile_x, `y` = water_y, `z` = tile_z, `w` = tile_size (1.0).
    pos_y_size: [f32; 4],
    uv_rect: [f32; 4],
    /// `x` = mode (0 water, 1 oil, 2 ice), `y` = electrified, `z` = oil_gloss, `w` = refl_strength.
    state: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlowInstance {
    /// `xyz` = 3D world center, `w` = mode (`0` = camera-facing halo, `1` = flat XZ pool, `2` = torch aura).
    pos_mode: [f32; 4],
    /// `xy` = width/height in tiles, `z` = hot-core boost (`0..1`), `w` = ring accent (`0..1`).
    size_core: [f32; 4],
    /// `rgb` = jewel light color, `a` = alpha intensity.
    color_alpha: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudUniform {
    /// `xy` = virtual HUD width/height, `z` = surface_is_srgb (> 0.5), `w` = 0.
    screen_srgb: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudInstance {
    pos_size: [f32; 4],
    uv_rect: [f32; 4],
    tint: [f32; 4],
}

struct DynamicBuffer<T: Pod> {
    buffer: wgpu::Buffer,
    capacity: usize,
    usage: wgpu::BufferUsages,
    label: &'static str,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Pod> DynamicBuffer<T> {
    fn new(
        device: &wgpu::Device,
        label: &'static str,
        usage: wgpu::BufferUsages,
        initial_capacity: usize,
    ) -> Self {
        let cap = initial_capacity.max(16);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (cap * std::mem::size_of::<T>()) as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity: cap,
            usage,
            label,
            _marker: std::marker::PhantomData,
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) -> u32 {
        if data.is_empty() {
            return 0;
        }
        if data.len() > self.capacity {
            let new_cap = data.len().next_power_of_two();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: (new_cap * std::mem::size_of::<T>()) as u64,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = new_cap;
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(data));
        data.len() as u32
    }
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

impl GpuMesh {
    fn from_cpu(device: &wgpu::Device, label: &str, cpu: &CpuMesh) -> Self {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&cpu.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&cpu.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self {
            vb,
            ib,
            index_count: cpu.indices.len() as u32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum CharModel {
    WizardRobe = 0,
    WizardDetails = 1,
    HatPointedHood = 2,
    HatTinBucket = 3,
    HatSparkCrown = 4,
    HatPlagueBeak = 5,
    HatJesterCowl = 6,
    Skeleton = 7,
    OilGoblin = 8,
    DreadKnight = 9,
    Necromancer = 10,
    FrostWraith = 11,
    ReliquaryLich = 12,
    TrainingDummy = 13,
    FriendlySkull = 14,
    WizardBoot = 15,
    WizardStaff = 16,
    MobLeg = 17,
}

const CHAR_MODEL_COUNT: usize = 18;

struct CharMeshBatch {
    mesh: GpuMesh,
    buf: DynamicBuffer<PropInstance>,
    insts: Vec<PropInstance>,
    uploaded: u32,
}

impl CharMeshBatch {
    fn new(device: &wgpu::Device, label: &'static str, cpu: &CpuMesh, cap: usize) -> Self {
        Self {
            mesh: GpuMesh::from_cpu(device, label, cpu),
            buf: DynamicBuffer::new(device, label, wgpu::BufferUsages::VERTEX, cap),
            insts: Vec::with_capacity(cap),
            uploaded: 0,
        }
    }
}

struct RenderTargets {
    swap_w: u32,
    swap_h: u32,
    virt_w: u32,
    virt_h: u32,
    hdr_w: u32,
    hdr_h: u32,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _hdr_depth_tex: wgpu::Texture,
    hdr_depth_view: wgpu::TextureView,
    _refl_tex: wgpu::Texture,
    refl_view: wgpu::TextureView,
    _refl_depth_tex: wgpu::Texture,
    refl_depth_view: wgpu::TextureView,
    water_tex_bg: wgpu::BindGroup,
    hdr_single_bg: wgpu::BindGroup,
    _extract_uni_buf: wgpu::Buffer,
    extract_uni_bg: wgpu::BindGroup,
    _dof_uni_buf: wgpu::Buffer,
    dof_uni_bg: wgpu::BindGroup,
    _dof_blur_tex: wgpu::Texture,
    dof_blur_view: wgpu::TextureView,
    _bloom_down_tex: [wgpu::Texture; 4],
    bloom_down_view: [wgpu::TextureView; 4],
    _bloom_up_tex: [wgpu::Texture; 4],
    bloom_up_view: [wgpu::TextureView; 4],
    _down_uni_buf: [wgpu::Buffer; 3],
    down_uni_bg: [wgpu::BindGroup; 3],
    down_tex_bg: [wgpu::BindGroup; 3],
    _up_uni_buf: [wgpu::Buffer; 4],
    up_uni_bg: [wgpu::BindGroup; 4],
    up_tex_bg: [wgpu::BindGroup; 4],
    composite_tex_bg: wgpu::BindGroup,
}

pub struct Renderer {
    backend: ActiveBackend,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    surface_is_srgb: bool,
    hdr_format: wgpu::TextureFormat,
    hdr_scale: f32,
    inv_hdr_scale: f32,
    dof_enabled: bool,
    minimized: bool,

    quad_vb: wgpu::Buffer,
    quad_ib: wgpu::Buffer,

    _atlas_tex: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    nearest_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    uniform_bgl: wgpu::BindGroupLayout,
    single_tex_bgl: wgpu::BindGroupLayout,
    dual_tex_bgl: wgpu::BindGroupLayout,
    composite_tex_bgl: wgpu::BindGroupLayout,
    atlas_bg: wgpu::BindGroup,

    // Uniforms
    main_scene_uni_buf: wgpu::Buffer,
    main_scene_uni_bg: wgpu::BindGroup,
    refl_scene_uni_buf: wgpu::Buffer,
    refl_scene_uni_bg: wgpu::BindGroup,
    composite_uni_buf: wgpu::Buffer,
    composite_uni_bg: wgpu::BindGroup,
    hud_uni_buf: wgpu::Buffer,
    hud_uni_bg: wgpu::BindGroup,

    // Offscreen low-res HDR 3D scene pipelines
    world_main_pipeline: wgpu::RenderPipeline,
    prop_opaque_main_pipeline: wgpu::RenderPipeline,
    prop_alpha_main_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    bb_cutout_main_pipeline: wgpu::RenderPipeline,
    bb_blend_main_pipeline: wgpu::RenderPipeline,
    glow_main_pipeline: wgpu::RenderPipeline,

    // Pass 1 half-res planar reflection pipelines (same HDR format, flipped `FrontFace::Cw` culling!)
    world_refl_pipeline: wgpu::RenderPipeline,
    prop_opaque_refl_pipeline: wgpu::RenderPipeline,
    prop_alpha_refl_pipeline: wgpu::RenderPipeline,
    bb_cutout_refl_pipeline: wgpu::RenderPipeline,
    bb_blend_refl_pipeline: wgpu::RenderPipeline,
    glow_refl_pipeline: wgpu::RenderPipeline,

    // Post-processing & native-resolution composite + HUD pipelines
    bloom_extract_pipeline: wgpu::RenderPipeline,
    dof_blur_pipeline: wgpu::RenderPipeline,
    kawase_down_pipeline: wgpu::RenderPipeline,
    kawase_up_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,

    // Offscreen HDR, depth, reflection, DOF blur & 4-level Kawase bloom pyramid
    targets: RenderTargets,

    // Cached static 3D dungeon mesh (rebuilt ONLY on `tiles_rev` change!)
    dungeon_cpu: CpuMesh,
    dungeon_vb: DynamicBuffer<WorldVertex>,
    dungeon_ib: DynamicBuffer<u32>,
    dungeon_index_count: u32,
    cached_tiles_rev: u32,
    cached_map_w: u16,
    cached_map_h: u16,
    cached_wall_occluders: Vec<[f32; 4]>,

    // Pre-built procedural 3D prop meshes
    mesh_boulder: GpuMesh,
    mesh_cask: GpuMesh,
    mesh_prism: GpuMesh,
    mesh_pillar: GpuMesh,
    mesh_brazier: GpuMesh,
    mesh_dome: GpuMesh,
    mesh_ice_cube: GpuMesh,

    // Pre-built procedural 3D character, hat, mob & Reliquary Lich boss models (15 modular meshes!)
    char_batches: [CharMeshBatch; CHAR_MODEL_COUNT],

    // Dynamic instance buffers
    inst_boulder_buf: DynamicBuffer<PropInstance>,
    inst_cask_buf: DynamicBuffer<PropInstance>,
    inst_brazier_buf: DynamicBuffer<PropInstance>,
    inst_pillar_opaque_buf: DynamicBuffer<PropInstance>,
    inst_pillar_alpha_buf: DynamicBuffer<PropInstance>,
    inst_prism_buf: DynamicBuffer<PropInstance>,
    inst_dome_buf: DynamicBuffer<PropInstance>,
    inst_ice_cube_buf: DynamicBuffer<PropInstance>,
    water_buf: DynamicBuffer<Water3DInstance>,
    bb_cutout_buf: DynamicBuffer<BillboardInstance>,
    bb_blend_buf: DynamicBuffer<BillboardInstance>,
    glow_buf: DynamicBuffer<GlowInstance>,
    hud_buf: DynamicBuffer<HudInstance>,

    // Reusable CPU staging Vecs (zero per-frame heap churn!)
    boulder_insts: Vec<PropInstance>,
    cask_insts: Vec<PropInstance>,
    brazier_insts: Vec<PropInstance>,
    pillar_opaque_insts: Vec<PropInstance>,
    pillar_alpha_insts: Vec<PropInstance>,
    prism_insts: Vec<PropInstance>,
    dome_insts: Vec<PropInstance>,
    ice_cube_insts: Vec<PropInstance>,
    water_tiles: Vec<Water3DInstance>,
    has_visible_water: bool,
    bb_cutout: Vec<BillboardInstance>,
    bb_blend: Vec<BillboardInstance>,
    glow_insts: Vec<GlowInstance>,
    hud_insts: Vec<HudInstance>,
    light_candidates: Vec<(f32, GpuLight3D)>,
    occ_candidates: Vec<(f32, [f32; 4])>,
    tethers: Vec<(Vec3, Vec3)>,
    /// Safe-area insets `[top, right, bottom, left]` in physical swapchain pixels (for iOS standalone fullscreen).
    safe_insets: [f32; 4],

    // Rolling 3D boulder spin angles & smooth 360-deg character/mob yaw angles keyed by entity ID
    boulder_rot: HashMap<u32, Vec3>,
    player_yaw: HashMap<u32, f32>,
    enemy_yaw: HashMap<u32, f32>,

    // Smooth 3D floating-point camera & juice state (ZERO low-res staircasing!)
    camera_focus: Vec2,
    smooth_aim: Vec2,
    camera_initialized: bool,
    last_view_proj: Mat4,
    last_inv_view_proj: Mat4,
    current_ambient: Vec3,
    local_time: f32,
    particles: ParticleSystem,
}

impl Renderer {
    /// Explicit single-backend browser entry point (`use_webgpu = true` for WebGPU, `false` for WebGL2).
    /// Allows the web wrapper to replace `<canvas>` with a fresh untouched element between
    /// a failed WebGPU attempt and WebGL2 fallback (avoiding HTML5 canvas context lock).
    #[cfg(target_arch = "wasm32")]
    pub async fn new_from_canvas_backend(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
        use_webgpu: bool,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let tag = if use_webgpu { "webgpu" } else { "webgl2" };

        let backends = if use_webgpu {
            wgpu::Backends::BROWSER_WEBGPU
        } else {
            wgpu::Backends::GL
        };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        // For WebGPU, probe adapter availability BEFORE binding `canvas.getContext("webgpu")`
        // so unavailable WebGPU fails cleanly without touching the canvas.
        if use_webgpu {
            let probe = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await;
            if probe.is_none() {
                return Err("[webgpu:adapter-probe] No WebGPU adapter available".to_string());
            }
        }

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("[{tag}:surface] {e}"))?;

        let renderer = Self::new_with_surface(instance, surface, w, h).await?;
        log::info!("gaem-render: initialized True 3D HD-2D renderer on {tag}");
        Ok(renderer)
    }

    /// Browser entry point: probes WebGPU first and falls back to WebGL2.
    #[cfg(target_arch = "wasm32")]
    pub async fn new_from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        match Self::new_from_canvas_backend(canvas.clone(), width, height, true).await {
            Ok(renderer) => Ok(renderer),
            Err(webgpu_err) => {
                log::warn!("gaem-render: WebGPU unavailable ({webgpu_err}); trying WebGL2");
                Self::new_from_canvas_backend(canvas, width, height, false)
                    .await
                    .map_err(|gl_err| format!("{gl_err} (after WebGPU: {webgpu_err})"))
            }
        }
    }

    /// Cross-platform initializer accepting a pre-created `wgpu::Instance` and `Surface<'static>`.
    pub async fn new_with_surface(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "[wgpu:adapter] No compatible GPU adapter found".to_string())?;

        let adapter_info = adapter.get_info();
        let tag = match adapter_info.backend {
            wgpu::Backend::BrowserWebGpu => "webgpu",
            wgpu::Backend::Gl => "webgl2",
            _ => "native",
        };
        let adapter_limits = adapter.limits();
        let limits = safe_limits_for_adapter(adapter_info.backend, &adapter_limits);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("gaem-render-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::default(),
                },
                None,
            )
            .await
            .map_err(|e| format!("[{tag}:device] request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| format!("[{tag}:caps] Surface reported no supported texture formats"))?;

        let surface_is_srgb = format.is_srgb();
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|&m| m == wgpu::CompositeAlphaMode::Opaque)
            .or_else(|| caps.alpha_modes.first().copied())
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w,
            height: h,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        #[cfg(target_arch = "wasm32")]
        let backend = match adapter_info.backend {
            wgpu::Backend::Gl => ActiveBackend::WebGl2,
            _ => ActiveBackend::WebGpu,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let backend = {
            let _ = adapter_info;
            ActiveBackend::Native
        };

        // Select offscreen HDR format: prefer `Rgba16Float` when filterable + blendable + renderable,
        // else fall back to `Rgba8UnormSrgb` with 0.25x HDR radiance packing (`0..4` linear headroom)!
        let f16_feats = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let needed_usages =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let supports_f16_hdr = f16_feats.allowed_usages.contains(needed_usages)
            && f16_feats.flags.contains(
                wgpu::TextureFormatFeatureFlags::FILTERABLE
                    | wgpu::TextureFormatFeatureFlags::BLENDABLE,
            );
        let (hdr_format, hdr_scale, inv_hdr_scale) = if supports_f16_hdr {
            (wgpu::TextureFormat::Rgba16Float, 1.0_f32, 1.0_f32)
        } else {
            (wgpu::TextureFormat::Rgba8UnormSrgb, 0.25_f32, 4.0_f32)
        };
        log::info!(
            "gaem-render: HDR format {:?} (scale={}, inv={}) on {tag}",
            hdr_format,
            hdr_scale,
            inv_hdr_scale
        );

        // Upload 256x256 Midnight Crypt crisp pixel-art atlas as hardware sRGB (`Rgba8UnormSrgb`)!
        let atlas_bytes = atlas::build_atlas();
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gaem-atlas-tex"),
            size: wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_SIZE * 4),
                rows_per_image: Some(ATLAS_SIZE),
            },
            wgpu::Extent3d {
                width: ATLAS_SIZE,
                height: ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gaem-nearest-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gaem-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaem-quad-vb"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaem-quad-ib"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Bind group layouts
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaem-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let single_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaem-single-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let dual_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaem-dual-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let composite_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaem-composite-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let default_scene_uni = Scene3DUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_time: [0.0, 10.0, 10.0, 0.0],
            ambient_hdr: [0.18, 0.14, 0.36, hdr_scale],
            cam_fwd_inv_hdr: [0.0, -0.75, -0.66, inv_hdr_scale],
            counts_flags: [0.0; 4],
            lights: [GpuLight3D {
                pos_radius: [0.0; 4],
                color_kind: [0.0; 4],
            }; MAX_LIGHTS],
            occluders: [[0.0; 4]; MAX_OCCLUDERS],
        };

        let make_scene_uni = |label: &str| {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&default_scene_uni),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &uniform_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg)
        };
        let (main_scene_uni_buf, main_scene_uni_bg) = make_scene_uni("gaem-main-scene-uni");
        let (refl_scene_uni_buf, refl_scene_uni_bg) = make_scene_uni("gaem-refl-scene-uni");

        let composite_uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaem-composite-uni"),
            contents: bytemuck::bytes_of(&CompositeUniform {
                subpixel_hdr_size: [0.0, 0.0, 640.0, 360.0],
                hdr_bloom_dof: [inv_hdr_scale, 0.34, 0.32, 1.0],
                surface_params: [if surface_is_srgb { 1.0 } else { 0.0 }, 0.68, 0.085, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let composite_uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaem-composite-uni-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: composite_uni_buf.as_entire_binding(),
            }],
        });

        let hud_uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaem-hud-uni"),
            contents: bytemuck::bytes_of(&HudUniform {
                screen_srgb: [412.0, 232.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let hud_uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaem-hud-uni-bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: hud_uni_buf.as_entire_binding(),
            }],
        });

        let atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaem-atlas-bg"),
            layout: &single_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
            ],
        });

        // Shader modules
        let world_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-world-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::WORLD_3D_WGSL)),
        });
        let bb_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-billboard-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                shaders::BILLBOARD_3D_WGSL,
            )),
        });
        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-water-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::WATER_3D_WGSL)),
        });
        let glow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-glow-3d-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::GLOW_3D_WGSL)),
        });
        let bloom_extract_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-bloom-extract-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                shaders::BLOOM_EXTRACT_WGSL,
            )),
        });
        let kawase_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-kawase-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::KAWASE_WGSL)),
        });
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-composite-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::COMPOSITE_WGSL)),
        });
        let hud_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaem-hud-2d-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::HUD_2D_WGSL)),
        });

        let uniform_only_pl_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gaem-uniform-only-pl-layout"),
                bind_group_layouts: &[&uniform_bgl],
                push_constant_ranges: &[],
            });
        let single_tex_pl_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gaem-single-tex-pl-layout"),
                bind_group_layouts: &[&uniform_bgl, &single_tex_bgl],
                push_constant_ranges: &[],
            });
        let dual_tex_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaem-dual-tex-pl-layout"),
            bind_group_layouts: &[&uniform_bgl, &dual_tex_bgl],
            push_constant_ranges: &[],
        });
        let composite_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaem-composite-pl-layout"),
            bind_group_layouts: &[&uniform_bgl, &composite_tex_bgl],
            push_constant_ranges: &[],
        });

        // Vertex layouts (all <= 255B stride & <= 16 attributes for WebGL2!)
        let world_vb_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WorldVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let prop_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PropInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let quad_vb_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<QuadVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            }],
        };

        let bb_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<BillboardInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let water_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Water3DInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let glow_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GlowInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let hud_inst_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HudInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let depth_write = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let depth_readonly = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        // Alpha blend preserving opaque linear depth stored in `hdr_tex.a` (NEVER corrupted by translucents!)
        let preserve_depth_alpha = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let hdr_alpha_blend = wgpu::BlendState {
            color: wgpu::BlendComponent::OVER,
            alpha: preserve_depth_alpha,
        };
        let hdr_additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: preserve_depth_alpha,
        };
        let refl_additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let make_world_pipeline =
            |label: &str, target_fmt: wgpu::TextureFormat, front_face: wgpu::FrontFace| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&single_tex_pl_layout),
                    vertex: wgpu::VertexState {
                        module: &world_shader,
                        entry_point: Some("vs_static"),
                        buffers: &[world_vb_layout.clone()],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &world_shader,
                        entry_point: Some("fs_opaque"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_fmt,
                            blend: Some(wgpu::BlendState::REPLACE),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: depth_write.clone(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };

        let make_prop_pipeline = |label: &str,
                                  target_fmt: wgpu::TextureFormat,
                                  translucent: bool,
                                  front_face: wgpu::FrontFace,
                                  preserve_alpha: bool| {
            let blend = if translucent {
                if preserve_alpha {
                    hdr_alpha_blend
                } else {
                    wgpu::BlendState::ALPHA_BLENDING
                }
            } else {
                wgpu::BlendState::REPLACE
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&single_tex_pl_layout),
                vertex: wgpu::VertexState {
                    module: &world_shader,
                    entry_point: Some("vs_prop"),
                    buffers: &[world_vb_layout.clone(), prop_inst_layout.clone()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &world_shader,
                    entry_point: Some(if translucent { "fs_alpha" } else { "fs_opaque" }),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face,
                    cull_mode: if translucent {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    ..Default::default()
                },
                depth_stencil: if translucent {
                    depth_readonly.clone()
                } else {
                    depth_write.clone()
                },
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let make_bb_pipeline = |label: &str,
                                target_fmt: wgpu::TextureFormat,
                                write_depth: bool,
                                preserve_alpha: bool| {
            let blend = if write_depth {
                wgpu::BlendState::REPLACE
            } else if preserve_alpha {
                hdr_alpha_blend
            } else {
                wgpu::BlendState::ALPHA_BLENDING
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&single_tex_pl_layout),
                vertex: wgpu::VertexState {
                    module: &bb_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[quad_vb_layout.clone(), bb_inst_layout.clone()],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bb_shader,
                    entry_point: Some(if write_depth { "fs_cutout" } else { "fs_blend" }),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: if write_depth {
                    depth_write.clone()
                } else {
                    depth_readonly.clone()
                },
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let make_glow_pipeline =
            |label: &str, target_fmt: wgpu::TextureFormat, preserve_alpha: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&uniform_only_pl_layout),
                    vertex: wgpu::VertexState {
                        module: &glow_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[quad_vb_layout.clone(), glow_inst_layout.clone()],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &glow_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_fmt,
                            blend: Some(if preserve_alpha {
                                hdr_additive_blend
                            } else {
                                refl_additive_blend
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: depth_readonly.clone(),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };

        let world_main_pipeline =
            make_world_pipeline("gaem-world-main", hdr_format, wgpu::FrontFace::Ccw);
        let world_refl_pipeline =
            make_world_pipeline("gaem-world-refl", hdr_format, wgpu::FrontFace::Cw);
        let prop_opaque_main_pipeline = make_prop_pipeline(
            "gaem-prop-opaque-main",
            hdr_format,
            false,
            wgpu::FrontFace::Ccw,
            false,
        );
        let prop_opaque_refl_pipeline = make_prop_pipeline(
            "gaem-prop-opaque-refl",
            hdr_format,
            false,
            wgpu::FrontFace::Cw,
            false,
        );
        let prop_alpha_main_pipeline = make_prop_pipeline(
            "gaem-prop-alpha-main",
            hdr_format,
            true,
            wgpu::FrontFace::Ccw,
            true,
        );
        let prop_alpha_refl_pipeline = make_prop_pipeline(
            "gaem-prop-alpha-refl",
            hdr_format,
            true,
            wgpu::FrontFace::Cw,
            false,
        );
        let bb_cutout_main_pipeline =
            make_bb_pipeline("gaem-bb-cutout-main", hdr_format, true, false);
        let bb_cutout_refl_pipeline =
            make_bb_pipeline("gaem-bb-cutout-refl", hdr_format, true, false);
        let bb_blend_main_pipeline =
            make_bb_pipeline("gaem-bb-blend-main", hdr_format, false, true);
        let bb_blend_refl_pipeline =
            make_bb_pipeline("gaem-bb-blend-refl", hdr_format, false, false);
        let glow_main_pipeline = make_glow_pipeline("gaem-glow-main", hdr_format, true);
        let glow_refl_pipeline = make_glow_pipeline("gaem-glow-refl", hdr_format, false);

        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gaem-water-3d-pipeline"),
            layout: Some(&dual_tex_pl_layout),
            vertex: wgpu::VertexState {
                module: &water_shader,
                entry_point: Some("vs_main"),
                buffers: &[quad_vb_layout.clone(), water_inst_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &water_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: Some(hdr_alpha_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_write,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let make_fullscreen_pipeline = |label: &str,
                                        layout: &wgpu::PipelineLayout,
                                        module: &wgpu::ShaderModule,
                                        fs_entry: &str,
                                        target_fmt: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_fmt,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let bloom_extract_pipeline = make_fullscreen_pipeline(
            "gaem-bloom-extract-pipeline",
            &single_tex_pl_layout,
            &bloom_extract_shader,
            "fs_extract",
            hdr_format,
        );
        let dof_blur_pipeline = make_fullscreen_pipeline(
            "gaem-dof-blur-pipeline",
            &single_tex_pl_layout,
            &bloom_extract_shader,
            "fs_dof_blur",
            hdr_format,
        );
        let kawase_down_pipeline = make_fullscreen_pipeline(
            "gaem-kawase-down-pipeline",
            &dual_tex_pl_layout,
            &kawase_shader,
            "fs_down",
            hdr_format,
        );
        let kawase_up_pipeline = make_fullscreen_pipeline(
            "gaem-kawase-up-pipeline",
            &dual_tex_pl_layout,
            &kawase_shader,
            "fs_up",
            hdr_format,
        );
        let composite_pipeline = make_fullscreen_pipeline(
            "gaem-composite-pipeline",
            &composite_pl_layout,
            &composite_shader,
            "fs_main",
            format,
        );

        let hud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gaem-hud-2d-pipeline"),
            layout: Some(&single_tex_pl_layout),
            vertex: wgpu::VertexState {
                module: &hud_shader,
                entry_point: Some("vs_main"),
                buffers: &[quad_vb_layout, hud_inst_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hud_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let targets = create_render_targets(
            &device,
            w,
            h,
            hdr_format,
            hdr_scale,
            inv_hdr_scale,
            &atlas_view,
            &nearest_sampler,
            &linear_sampler,
            &uniform_bgl,
            &single_tex_bgl,
            &dual_tex_bgl,
            &composite_tex_bgl,
        );

        // Pre-build static 3D procedural prop meshes once at boot
        let mesh_boulder = GpuMesh::from_cpu(&device, "gaem-mesh-boulder", &mesh::build_boulder_mesh());
        let mesh_cask = GpuMesh::from_cpu(&device, "gaem-mesh-cask", &mesh::build_oil_cask_mesh());
        let mesh_prism = GpuMesh::from_cpu(&device, "gaem-mesh-prism", &mesh::build_prism_mesh());
        let mesh_pillar = GpuMesh::from_cpu(
            &device,
            "gaem-mesh-pillar",
            &mesh::build_crystal_pillar_mesh(),
        );
        let mesh_brazier =
            GpuMesh::from_cpu(&device, "gaem-mesh-brazier", &mesh::build_brazier_mesh());
        let mesh_dome = GpuMesh::from_cpu(&device, "gaem-mesh-dome", &mesh::build_dome_mesh());
        let mesh_ice_cube =
            GpuMesh::from_cpu(&device, "gaem-mesh-ice-cube", &mesh::build_ice_cube_mesh());

        // Pre-build all 15 sculpted low-poly 3D wizard, hat, mob & Reliquary Lich boss models once at boot!
        let char_batches = [
            CharMeshBatch::new(&device, "gaem-char-wiz-robe", &models::build_wizard_robe_mesh(), 8),
            CharMeshBatch::new(&device, "gaem-char-wiz-details", &models::build_wizard_details_mesh(), 8),
            CharMeshBatch::new(&device, "gaem-char-hat-hood", &models::build_hat_pointed_hood(), 8),
            CharMeshBatch::new(&device, "gaem-char-hat-bucket", &models::build_hat_tin_bucket(), 8),
            CharMeshBatch::new(&device, "gaem-char-hat-crown", &models::build_hat_spark_crown(), 8),
            CharMeshBatch::new(&device, "gaem-char-hat-beak", &models::build_hat_plague_beak(), 8),
            CharMeshBatch::new(&device, "gaem-char-hat-jester", &models::build_hat_jester_cowl(), 8),
            CharMeshBatch::new(&device, "gaem-char-skeleton", &models::build_skeleton_mesh(), 32),
            CharMeshBatch::new(&device, "gaem-char-oil-goblin", &models::build_oil_goblin_mesh(), 24),
            CharMeshBatch::new(&device, "gaem-char-dread-knight", &models::build_dread_knight_mesh(), 16),
            CharMeshBatch::new(&device, "gaem-char-necromancer", &models::build_necromancer_mesh(), 16),
            CharMeshBatch::new(&device, "gaem-char-frost-wraith", &models::build_frost_wraith_mesh(), 16),
            CharMeshBatch::new(&device, "gaem-char-reliquary-lich", &models::build_reliquary_lich_mesh(), 4),
            CharMeshBatch::new(&device, "gaem-char-training-dummy", &models::build_training_dummy_mesh(), 8),
            CharMeshBatch::new(&device, "gaem-char-friendly-skull", &models::build_friendly_skull_mesh(), 16),
            CharMeshBatch::new(&device, "gaem-char-wizard-boot", &models::build_wizard_boot_mesh(), 16),
            CharMeshBatch::new(&device, "gaem-char-wizard-staff", &models::build_wizard_staff_mesh(), 8),
            CharMeshBatch::new(&device, "gaem-char-mob-leg", &models::build_mob_leg_mesh(), 96),
        ];

        let dungeon_vb = DynamicBuffer::new(
            &device,
            "gaem-dungeon-vb",
            wgpu::BufferUsages::VERTEX,
            4096,
        );
        let dungeon_ib = DynamicBuffer::new(
            &device,
            "gaem-dungeon-ib",
            wgpu::BufferUsages::INDEX,
            6144,
        );

        let inst_boulder_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-boulder",
            wgpu::BufferUsages::VERTEX,
            32,
        );
        let inst_cask_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-cask",
            wgpu::BufferUsages::VERTEX,
            32,
        );
        let inst_brazier_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-brazier",
            wgpu::BufferUsages::VERTEX,
            64,
        );
        let inst_pillar_opaque_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-pillar-opaque",
            wgpu::BufferUsages::VERTEX,
            32,
        );
        let inst_pillar_alpha_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-pillar-alpha",
            wgpu::BufferUsages::VERTEX,
            32,
        );
        let inst_prism_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-prism",
            wgpu::BufferUsages::VERTEX,
            32,
        );
        let inst_dome_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-dome",
            wgpu::BufferUsages::VERTEX,
            16,
        );
        let inst_ice_cube_buf = DynamicBuffer::new(
            &device,
            "gaem-inst-ice-cube",
            wgpu::BufferUsages::VERTEX,
            16,
        );
        let water_buf = DynamicBuffer::new(
            &device,
            "gaem-water-ibuf",
            wgpu::BufferUsages::VERTEX,
            256,
        );
        let bb_cutout_buf = DynamicBuffer::new(
            &device,
            "gaem-bb-cutout-ibuf",
            wgpu::BufferUsages::VERTEX,
            512,
        );
        let bb_blend_buf = DynamicBuffer::new(
            &device,
            "gaem-bb-blend-ibuf",
            wgpu::BufferUsages::VERTEX,
            2048,
        );
        let glow_buf = DynamicBuffer::new(
            &device,
            "gaem-glow-ibuf",
            wgpu::BufferUsages::VERTEX,
            256,
        );
        let hud_buf = DynamicBuffer::new(
            &device,
            "gaem-hud-ibuf",
            wgpu::BufferUsages::VERTEX,
            512,
        );

        Ok(Self {
            backend,
            surface,
            device,
            queue,
            config,
            surface_is_srgb,
            hdr_format,
            hdr_scale,
            inv_hdr_scale,
            dof_enabled: true,
            minimized: false,
            quad_vb,
            quad_ib,
            _atlas_tex: atlas_tex,
            atlas_view,
            nearest_sampler,
            linear_sampler,
            uniform_bgl,
            single_tex_bgl,
            dual_tex_bgl,
            composite_tex_bgl,
            atlas_bg,
            main_scene_uni_buf,
            main_scene_uni_bg,
            refl_scene_uni_buf,
            refl_scene_uni_bg,
            composite_uni_buf,
            composite_uni_bg,
            hud_uni_buf,
            hud_uni_bg,
            world_main_pipeline,
            prop_opaque_main_pipeline,
            prop_alpha_main_pipeline,
            water_pipeline,
            bb_cutout_main_pipeline,
            bb_blend_main_pipeline,
            glow_main_pipeline,
            world_refl_pipeline,
            prop_opaque_refl_pipeline,
            prop_alpha_refl_pipeline,
            bb_cutout_refl_pipeline,
            bb_blend_refl_pipeline,
            glow_refl_pipeline,
            bloom_extract_pipeline,
            dof_blur_pipeline,
            kawase_down_pipeline,
            kawase_up_pipeline,
            composite_pipeline,
            hud_pipeline,
            targets,
            dungeon_cpu: CpuMesh::with_capacity(4096, 6144),
            dungeon_vb,
            dungeon_ib,
            dungeon_index_count: 0,
            cached_tiles_rev: u32::MAX,
            cached_map_w: 0,
            cached_map_h: 0,
            cached_wall_occluders: Vec::with_capacity(128),
            mesh_boulder,
            mesh_cask,
            mesh_prism,
            mesh_pillar,
            mesh_brazier,
            mesh_dome,
            mesh_ice_cube,
            char_batches,
            inst_boulder_buf,
            inst_cask_buf,
            inst_brazier_buf,
            inst_pillar_opaque_buf,
            inst_pillar_alpha_buf,
            inst_prism_buf,
            inst_dome_buf,
            inst_ice_cube_buf,
            water_buf,
            bb_cutout_buf,
            bb_blend_buf,
            glow_buf,
            hud_buf,
            boulder_insts: Vec::with_capacity(32),
            cask_insts: Vec::with_capacity(32),
            brazier_insts: Vec::with_capacity(64),
            pillar_opaque_insts: Vec::with_capacity(32),
            pillar_alpha_insts: Vec::with_capacity(32),
            prism_insts: Vec::with_capacity(32),
            dome_insts: Vec::with_capacity(16),
            ice_cube_insts: Vec::with_capacity(16),
            water_tiles: Vec::with_capacity(256),
            has_visible_water: false,
            bb_cutout: Vec::with_capacity(512),
            bb_blend: Vec::with_capacity(2048),
            glow_insts: Vec::with_capacity(256),
            hud_insts: Vec::with_capacity(512),
            light_candidates: Vec::with_capacity(48),
            occ_candidates: Vec::with_capacity(96),
            tethers: Vec::with_capacity(8),
            safe_insets: [0.0; 4],
            boulder_rot: HashMap::with_capacity(32),
            player_yaw: HashMap::with_capacity(8),
            enemy_yaw: HashMap::with_capacity(64),
            camera_focus: Vec2::ZERO,
            smooth_aim: Vec2::ZERO,
            camera_initialized: false,
            last_view_proj: Mat4::IDENTITY,
            last_inv_view_proj: Mat4::IDENTITY,
            current_ambient: Vec3::new(0.20, 0.17, 0.33),
            local_time: 0.0,
            particles: ParticleSystem::new(),
        })
    }

    pub fn backend(&self) -> ActiveBackend {
        self.backend
    }

    /// Current virtual-HUD resolution `(width, height)`.
    pub fn virtual_size(&self) -> (u32, u32) {
        (self.targets.virt_w, self.targets.virt_h)
    }

    /// Enable or disable the subtle tilt-shift diorama depth of field in the native-res composite pass
    /// (default: `true`; persisted by the web toolbar).
    pub fn set_dof_enabled(&mut self, enabled: bool) {
        self.dof_enabled = enabled;
    }

    /// Set platform safe-area insets `(top, right, bottom, left)` in physical swapchain pixels
    /// so top-right minimap and top-center Boss HUD stay clear of iOS status bar / Dynamic Island
    /// in standalone fullscreen mode.
    pub fn set_safe_insets(&mut self, top: f32, right: f32, bottom: f32, left: f32) {
        let clean = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        self.safe_insets = [clean(top), clean(right), clean(bottom), clean(left)];
    }

    /// Raycast physical canvas/window pixel `(px, py)` onto the `Y = 0.0` dungeon floor plane,
    /// returning exact continuous world tile `(wx, wy)` for crisp 3D mouse aiming!
    pub fn screen_to_world(&self, px: f32, py: f32) -> (f32, f32) {
        let sw = self.config.width.max(1) as f32;
        let sh = self.config.height.max(1) as f32;
        let ndc_x = (px / sw) * 2.0 - 1.0;
        let ndc_y = 1.0 - (py / sh) * 2.0;

        let p_near = self
            .last_inv_view_proj
            .project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
        let p_far = self
            .last_inv_view_proj
            .project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let dir = p_far - p_near;
        if dir.y.abs() > 1e-5 {
            let t = -p_near.y / dir.y;
            let hit = p_near + dir * t;
            if hit.x.is_finite() && hit.z.is_finite() {
                return (hit.x, hit.z);
            }
        }
        (self.camera_focus.x, self.camera_focus.y)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.minimized = true;
            return;
        }
        self.minimized = false;
        if self.config.width == width && self.config.height == height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);

        if width != self.targets.swap_w || height != self.targets.swap_h {
            self.targets = create_render_targets(
                &self.device,
                width,
                height,
                self.hdr_format,
                self.hdr_scale,
                self.inv_hdr_scale,
                &self.atlas_view,
                &self.nearest_sampler,
                &self.linear_sampler,
                &self.uniform_bgl,
                &self.single_tex_bgl,
                &self.dual_tex_bgl,
                &self.composite_tex_bgl,
            );
        }
    }

    /// Update particles/camera juice and render the complete 3-pass True 3D HD-2D frame.
    pub fn update_and_render(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        dt: f32,
    ) {
        if let Err(err) = self.try_update_and_render(snap, local_player_id, dt) {
            match err {
                wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated => {
                    self.surface.configure(&self.device, &self.config);
                }
                wgpu::SurfaceError::Timeout => {}
                other => {
                    log::error!("gaem-render: swapchain error: {other}");
                }
            }
        }
    }

    /// Fallible render entry point ideal for native `winit` desktop loops.
    pub fn try_update_and_render(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        dt: f32,
    ) -> Result<(), wgpu::SurfaceError> {
        if self.minimized {
            return Ok(());
        }

        let clamped_dt = dt.clamp(0.0, 0.05);
        self.local_time = (self.local_time + clamped_dt).rem_euclid(3600.0);
        let t = self.local_time;

        let swap_w = self.config.width.max(1) as f32;
        let swap_h = self.config.height.max(1) as f32;
        let aspect = swap_w / swap_h;
        let virt_w = self.targets.virt_w as f32;
        let virt_h = self.targets.virt_h as f32;
        let hdr_w = self.targets.hdr_w as f32;
        let hdr_h = self.targets.hdr_h as f32;

        // 1. Smooth t3ssel8r sub-pixel stabilized 3D camera:
        //    - `snapped_main_vp` snaps 3D projection to the low-res HDR texel grid (zero geometry/pixel shimmer!)
        //    - `subpixel_uv` shifts the native-res composite smoothly at 60/120fps (zero staircasing!)
        //    - `smooth_main_vp` stays unsnapped for native-res HUD projection & mouse raycasting!
        let (
            cam_pos,
            cam_fwd,
            snapped_main_vp,
            smooth_main_vp,
            snapped_refl_vp,
            subpixel_uv,
            focus_depth,
            focus_xz,
        ) = self.update_camera_3d(snap, local_player_id, clamped_dt, aspect, hdr_w, hdr_h);
        self.last_view_proj = smooth_main_vp;
        self.last_inv_view_proj = smooth_main_vp.inverse();

        // Update 3D particles & rolling boulder spin
        self.particles.update(snap, focus_xz, clamped_dt);
        self.update_boulder_spins(snap, clamped_dt);

        // 2. Acquire swapchain texture BEFORE uploading uniforms/instance buffers!
        let frame = self.surface.get_current_texture()?;
        let swap_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // 3. Rebuild static 3D dungeon mesh & wall occluders ONLY when `tiles_rev` changes!
        self.ensure_dungeon_cached(snap);

        // 4. Populate all dynamic 3D prop, character/mob, water, billboard, and 2D HUD staging lists
        self.boulder_insts.clear();
        self.cask_insts.clear();
        self.brazier_insts.clear();
        self.pillar_opaque_insts.clear();
        self.pillar_alpha_insts.clear();
        self.prism_insts.clear();
        self.dome_insts.clear();
        self.ice_cube_insts.clear();
        for batch in &mut self.char_batches {
            batch.insts.clear();
        }
        self.water_tiles.clear();
        self.has_visible_water = false;
        self.bb_cutout.clear();
        self.bb_blend.clear();
        self.glow_insts.clear();
        self.hud_insts.clear();

        self.build_scene_3d(snap, local_player_id, focus_xz, virt_w, virt_h, t, clamped_dt);

        // Gate Pass-1 reflection strictly on at least one `TileKind::Water` tile in visible frustum:
        // when no water is visible, zero `refl_strength` on ice/oil overlays so stale reflection data is never sampled!
        if !self.has_visible_water {
            for wt in &mut self.water_tiles {
                wt.state[3] = 0.0;
            }
        }

        // Back-to-front depth sort for translucent 3D props & layered translucent billboards/particles!
        let depth_of = |p: [f32; 3]| -> f32 {
            (p[0] - cam_pos.x) * cam_fwd.x
                + (p[1] - cam_pos.y) * cam_fwd.y
                + (p[2] - cam_pos.z) * cam_fwd.z
        };
        let sort_props_b2f = |list: &mut Vec<PropInstance>| {
            if list.len() > 1 {
                list.sort_unstable_by(|a, b| {
                    let da = depth_of([a.pos_scale[0], a.pos_scale[1], a.pos_scale[2]]);
                    let db = depth_of([b.pos_scale[0], b.pos_scale[1], b.pos_scale[2]]);
                    db.total_cmp(&da)
                });
            }
        };
        sort_props_b2f(&mut self.prism_insts);
        sort_props_b2f(&mut self.pillar_alpha_insts);
        sort_props_b2f(&mut self.ice_cube_insts);
        sort_props_b2f(&mut self.dome_insts);
        if self.bb_blend.len() > 1 {
            let bb_layer = |b: &BillboardInstance| -> u8 {
                let flags = (b.size_flip[3] + 0.5) as u32;
                if (flags & 16) != 0 {
                    0 // ground contact shadows first
                } else if (flags & 4) != 0 && b.pos_rot[1] <= 0.08 {
                    1 // flat ground decals & rings second
                } else {
                    2 // upright flames, raised 3D beams & 3D particles sorted back-to-front
                }
            };
            self.bb_blend.sort_unstable_by(|a, b| {
                let la = bb_layer(a);
                let lb = bb_layer(b);
                la.cmp(&lb).then_with(|| {
                    let da = depth_of([a.pos_rot[0], a.pos_rot[1], a.pos_rot[2]]);
                    let db = depth_of([b.pos_rot[0], b.pos_rot[1], b.pos_rot[2]]);
                    db.total_cmp(&da)
                })
            });
        }

        let (main_scene_uni, refl_scene_uni) = self.build_scene_uniforms(
            snap,
            cam_pos,
            cam_fwd,
            focus_xz,
            snapped_main_vp,
            snapped_refl_vp,
            t,
            clamped_dt,
        );

        // 5. Upload uniforms & instance buffers
        self.queue
            .write_buffer(&self.main_scene_uni_buf, 0, bytemuck::bytes_of(&main_scene_uni));
        self.queue
            .write_buffer(&self.refl_scene_uni_buf, 0, bytemuck::bytes_of(&refl_scene_uni));
        let sharp_band = if aspect < 0.8 { 0.105 } else { 0.085 };
        self.queue.write_buffer(
            &self.composite_uni_buf,
            0,
            bytemuck::bytes_of(&CompositeUniform {
                subpixel_hdr_size: [subpixel_uv.x, subpixel_uv.y, hdr_w, hdr_h],
                hdr_bloom_dof: [
                    self.inv_hdr_scale,
                    0.34,
                    focus_depth,
                    if self.dof_enabled { 1.0 } else { 0.0 },
                ],
                surface_params: [
                    if self.surface_is_srgb { 1.0 } else { 0.0 },
                    0.68,
                    sharp_band,
                    0.0,
                ],
            }),
        );
        self.queue.write_buffer(
            &self.hud_uni_buf,
            0,
            bytemuck::bytes_of(&HudUniform {
                screen_srgb: [
                    virt_w,
                    virt_h,
                    if self.surface_is_srgb { 1.0 } else { 0.0 },
                    0.0,
                ],
            }),
        );

        let n_boulder = self
            .inst_boulder_buf
            .upload(&self.device, &self.queue, &self.boulder_insts);
        let n_cask = self
            .inst_cask_buf
            .upload(&self.device, &self.queue, &self.cask_insts);
        let n_brazier =
            self.inst_brazier_buf
                .upload(&self.device, &self.queue, &self.brazier_insts);
        let n_pillar_op = self.inst_pillar_opaque_buf.upload(
            &self.device,
            &self.queue,
            &self.pillar_opaque_insts,
        );
        let n_pillar_al = self.inst_pillar_alpha_buf.upload(
            &self.device,
            &self.queue,
            &self.pillar_alpha_insts,
        );
        let n_prism = self
            .inst_prism_buf
            .upload(&self.device, &self.queue, &self.prism_insts);
        let n_dome = self
            .inst_dome_buf
            .upload(&self.device, &self.queue, &self.dome_insts);
        let n_ice_cube =
            self.inst_ice_cube_buf
                .upload(&self.device, &self.queue, &self.ice_cube_insts);
        for batch in &mut self.char_batches {
            batch.uploaded = batch.buf.upload(&self.device, &self.queue, &batch.insts);
        }
        let n_water = self
            .water_buf
            .upload(&self.device, &self.queue, &self.water_tiles);
        let n_bb_cutout = self
            .bb_cutout_buf
            .upload(&self.device, &self.queue, &self.bb_cutout);
        let n_bb_blend = self
            .bb_blend_buf
            .upload(&self.device, &self.queue, &self.bb_blend);
        let n_glow = self
            .glow_buf
            .upload(&self.device, &self.queue, &self.glow_insts);
        let n_hud = self
            .hud_buf
            .upload(&self.device, &self.queue, &self.hud_insts);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaem-3d-frame-encoder"),
            });

        // PASS 1: Half-resolution 3D Planar Reflection Pass (strictly gated on visible `TileKind::Water`!)
        if self.has_visible_water {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gaem-pass-3d-reflection"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.refl_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.refl_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if self.dungeon_index_count > 0 {
                rpass.set_pipeline(&self.world_refl_pipeline);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.atlas_bg, &[]);
                rpass.set_vertex_buffer(0, self.dungeon_vb.buffer.slice(..));
                rpass.set_index_buffer(self.dungeon_ib.buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.dungeon_index_count, 0, 0..1);
            }

            rpass.set_pipeline(&self.prop_opaque_refl_pipeline);
            rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
            rpass.set_bind_group(1, &self.atlas_bg, &[]);
            draw_instanced_mesh(&mut rpass, &self.mesh_boulder, &self.inst_boulder_buf.buffer, n_boulder);
            draw_instanced_mesh(&mut rpass, &self.mesh_cask, &self.inst_cask_buf.buffer, n_cask);
            draw_instanced_mesh(&mut rpass, &self.mesh_brazier, &self.inst_brazier_buf.buffer, n_brazier);
            draw_instanced_mesh(&mut rpass, &self.mesh_pillar, &self.inst_pillar_opaque_buf.buffer, n_pillar_op);
            for batch in &self.char_batches {
                draw_instanced_mesh(&mut rpass, &batch.mesh, &batch.buf.buffer, batch.uploaded);
            }

            if n_bb_cutout > 0 {
                rpass.set_pipeline(&self.bb_cutout_refl_pipeline);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.atlas_bg, &[]);
                rpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                rpass.set_vertex_buffer(1, self.bb_cutout_buf.buffer.slice(..));
                rpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..n_bb_cutout);
            }

            if n_prism > 0 || n_pillar_al > 0 || n_dome > 0 || n_ice_cube > 0 {
                rpass.set_pipeline(&self.prop_alpha_refl_pipeline);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.atlas_bg, &[]);
                draw_instanced_mesh(&mut rpass, &self.mesh_prism, &self.inst_prism_buf.buffer, n_prism);
                draw_instanced_mesh(&mut rpass, &self.mesh_pillar, &self.inst_pillar_alpha_buf.buffer, n_pillar_al);
                draw_instanced_mesh(&mut rpass, &self.mesh_ice_cube, &self.inst_ice_cube_buf.buffer, n_ice_cube);
                draw_instanced_mesh(&mut rpass, &self.mesh_dome, &self.inst_dome_buf.buffer, n_dome);
            }

            if n_bb_blend > 0 {
                rpass.set_pipeline(&self.bb_blend_refl_pipeline);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.atlas_bg, &[]);
                rpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                rpass.set_vertex_buffer(1, self.bb_blend_buf.buffer.slice(..));
                rpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..n_bb_blend);
            }

            if n_glow > 0 {
                rpass.set_pipeline(&self.glow_refl_pipeline);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                rpass.set_vertex_buffer(1, self.glow_buf.buffer.slice(..));
                rpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..n_glow);
            }
        }

        // PASS 2: Offscreen Low-Res Linear HDR 3D Scene (t3ssel8r texel-density unified, depth in `.a`!)
        {
            let clear_col = wgpu::Color {
                r: 0.0032 * self.hdr_scale as f64,
                g: 0.0022 * self.hdr_scale as f64,
                b: 0.0082 * self.hdr_scale as f64,
                a: 1.0, // far linear depth = 1.0 for void background
            };
            let mut mpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gaem-pass-3d-hdr-main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_col),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.hdr_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 2a. Cached 3D Dungeon Geometry (opaque, writes linear_depth to `.a`)
            if self.dungeon_index_count > 0 {
                mpass.set_pipeline(&self.world_main_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                mpass.set_vertex_buffer(0, self.dungeon_vb.buffer.slice(..));
                mpass.set_index_buffer(self.dungeon_ib.buffer.slice(..), wgpu::IndexFormat::Uint32);
                mpass.draw_indexed(0..self.dungeon_index_count, 0, 0..1);
            }

            // 2b. Opaque 3D Props + True 3D Wizards, 5 Hats, All 7 Mobs & Reliquary Lich Boss!
            mpass.set_pipeline(&self.prop_opaque_main_pipeline);
            mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
            mpass.set_bind_group(1, &self.atlas_bg, &[]);
            draw_instanced_mesh(&mut mpass, &self.mesh_boulder, &self.inst_boulder_buf.buffer, n_boulder);
            draw_instanced_mesh(&mut mpass, &self.mesh_cask, &self.inst_cask_buf.buffer, n_cask);
            draw_instanced_mesh(&mut mpass, &self.mesh_brazier, &self.inst_brazier_buf.buffer, n_brazier);
            draw_instanced_mesh(&mut mpass, &self.mesh_pillar, &self.inst_pillar_opaque_buf.buffer, n_pillar_op);
            for batch in &self.char_batches {
                draw_instanced_mesh(&mut mpass, &batch.mesh, &batch.buf.buffer, batch.uploaded);
            }

            // 2c. Planar-Reflected 3D Water, Frozen Ice, Oil & Electrified Surfaces (preserves opaque `.a`!)
            if n_water > 0 {
                mpass.set_pipeline(&self.water_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.targets.water_tex_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.water_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_water);
            }

            // 2d. Cutout Billboards (projectiles, bone piles, relic pickups, altars; writes linear_depth to `.a`)
            if n_bb_cutout > 0 {
                mpass.set_pipeline(&self.bb_cutout_main_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.bb_cutout_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_bb_cutout);
            }

            // 2e. Sorted Translucent 3D Props (prisms, ice walls, ice cubes, enclosing shield domes; preserves `.a`!)
            if n_prism > 0 || n_pillar_al > 0 || n_dome > 0 || n_ice_cube > 0 {
                mpass.set_pipeline(&self.prop_alpha_main_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                draw_instanced_mesh(&mut mpass, &self.mesh_prism, &self.inst_prism_buf.buffer, n_prism);
                draw_instanced_mesh(&mut mpass, &self.mesh_pillar, &self.inst_pillar_alpha_buf.buffer, n_pillar_al);
                draw_instanced_mesh(&mut mpass, &self.mesh_ice_cube, &self.inst_ice_cube_buf.buffer, n_ice_cube);
                draw_instanced_mesh(&mut mpass, &self.mesh_dome, &self.inst_dome_buf.buffer, n_dome);
            }

            // 2f. Layered Back-to-Front Translucent Shadows, Decals, Torch Flames, Raised Beams & Particles!
            if n_bb_blend > 0 {
                mpass.set_pipeline(&self.bb_blend_main_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.bb_blend_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_bb_blend);
            }

            // 2g. Analytic Additive Linear HDR Volumetric Light Halos & Ground Bloom Pools (preserves `.a`!)
            if n_glow > 0 {
                mpass.set_pipeline(&self.glow_main_pipeline);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.glow_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_glow);
            }
        }

        // PASS 3: Dual-Filter Kawase HDR Bloom (4-level downsample + 4-level tent upsample) + Optional DOF Blur
        {
            let run_fs = |enc: &mut wgpu::CommandEncoder,
                          label: &str,
                          view: &wgpu::TextureView,
                          pipeline: &wgpu::RenderPipeline,
                          uni_bg: &wgpu::BindGroup,
                          tex_bg: &wgpu::BindGroup| {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, uni_bg, &[]);
                pass.set_bind_group(1, tex_bg, &[]);
                pass.draw(0..3, 0..1);
            };

            // 3a. Bright-pass extract + first Kawase downsample (`hdr -> down[0]`)
            run_fs(
                &mut encoder,
                "gaem-pass-bloom-extract",
                &self.targets.bloom_down_view[0],
                &self.bloom_extract_pipeline,
                &self.targets.extract_uni_bg,
                &self.targets.hdr_single_bg,
            );
            // 3b. 3 Kawase downsamples (`down[0] -> down[1] -> down[2] -> down[3]`)
            for i in 0..3 {
                run_fs(
                    &mut encoder,
                    "gaem-pass-kawase-down",
                    &self.targets.bloom_down_view[i + 1],
                    &self.kawase_down_pipeline,
                    &self.targets.down_uni_bg[i],
                    &self.targets.down_tex_bg[i],
                );
            }
            // 3c. 4 Kawase tent upsamples (`down[3] -> up[0] -> up[1] -> up[2] -> up[3]`)
            for i in 0..4 {
                run_fs(
                    &mut encoder,
                    "gaem-pass-kawase-up",
                    &self.targets.bloom_up_view[i],
                    &self.kawase_up_pipeline,
                    &self.targets.up_uni_bg[i],
                    &self.targets.up_tex_bg[i],
                );
            }
            // 3d. Subtle Tilt-Shift DOF blur pass (`hdr -> dof_blur`, skipped cleanly when DOF disabled!)
            if self.dof_enabled {
                run_fs(
                    &mut encoder,
                    "gaem-pass-dof-blur",
                    &self.targets.dof_blur_view,
                    &self.dof_blur_pipeline,
                    &self.targets.dof_uni_bg,
                    &self.targets.hdr_single_bg,
                );
            }
        }

        // PASS 4: Native-Resolution Composite Pass (t3ssel8r sub-pixel crisp upscale + DOF + Bloom + Khronos PBR Neutral!)
        {
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gaem-pass-composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            cpass.set_pipeline(&self.composite_pipeline);
            cpass.set_bind_group(0, &self.composite_uni_bg, &[]);
            cpass.set_bind_group(1, &self.targets.composite_tex_bg, &[]);
            cpass.draw(0..3, 0..1);
        }

        // PASS 5: Crisp Native-Resolution 2D Unlit Pixel HUD & Fog-of-War Minimap (AFTER composite!)
        if n_hud > 0 {
            let mut hpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gaem-pass-2d-hud"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            hpass.set_pipeline(&self.hud_pipeline);
            hpass.set_bind_group(0, &self.hud_uni_bg, &[]);
            hpass.set_bind_group(1, &self.atlas_bg, &[]);
            hpass.set_vertex_buffer(0, self.quad_vb.slice(..));
            hpass.set_vertex_buffer(1, self.hud_buf.buffer.slice(..));
            hpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
            hpass.draw_indexed(0..6, 0, 0..n_hud);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn update_camera_3d(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        dt: f32,
        aspect: f32,
        hdr_w: f32,
        hdr_h: f32,
    ) -> (Vec3, Vec3, Mat4, Mat4, Mat4, Vec2, f32, Vec2) {
        let focus_player = local_player_id
            .and_then(|pid| snap.players.iter().find(|p| p.id == pid))
            .or_else(|| snap.players.iter().find(|p| p.alive))
            .or_else(|| snap.players.first());

        let look_ahead_tiles = if aspect < 0.72 { 0.35 } else { 0.65 };
        let (target, wizard_world_xz) = if let Some(p) = focus_player {
            let raw_aim = Vec2::new(p.aim_x, p.aim_y).normalize_or_zero();
            if !self.camera_initialized {
                self.smooth_aim = raw_aim;
            } else {
                let aim_alpha = 1.0 - (-6.0 * dt).exp();
                self.smooth_aim = self.smooth_aim.lerp(raw_aim, aim_alpha);
            }
            let wiz_xz = Vec2::new(p.x, p.y);
            (wiz_xz + self.smooth_aim * look_ahead_tiles, wiz_xz)
        } else if let Some(room) = snap
            .map
            .rooms
            .iter()
            .find(|r| r.id == snap.map.active_room_id)
        {
            let c = Vec2::new(
                room.x as f32 + room.w as f32 * 0.5,
                room.y as f32 + room.h as f32 * 0.5,
            );
            (c, c)
        } else {
            let c = Vec2::new(
                snap.map.width as f32 * 0.5,
                snap.map.height as f32 * 0.5,
            );
            (c, c)
        };

        if !self.camera_initialized {
            self.camera_focus = target;
            self.camera_initialized = true;
        } else {
            let alpha = 1.0 - (-14.0 * dt).exp();
            self.camera_focus = self.camera_focus.lerp(target, alpha);
        }

        // Smooth portrait-to-desktop camera framing (slightly pulled back on tall iPhones so rooms fit cleanly!)
        let portrait_t = ((1.0 - aspect) / 0.45).clamp(0.0, 1.0);
        let cam_h = 10.4 + portrait_t * 2.2;
        let cam_z = 8.9 + portrait_t * 1.9;
        let fov_y = 38.0_f32.to_radians();
        let safe_aspect = aspect.max(0.25);

        let shake = self.particles.shake_offset_3d(self.local_time);
        let smooth_look_at = Vec3::new(self.camera_focus.x, 0.35, self.camera_focus.y) + shake * 0.35;
        let smooth_cam_pos = Vec3::new(
            self.camera_focus.x,
            cam_h,
            self.camera_focus.y + cam_z,
        ) + shake;

        let cam_fwd = (smooth_look_at - smooth_cam_pos).normalize();
        let cam_up = Vec3::X.cross(cam_fwd).normalize();
        let focal_dist = (smooth_look_at - smooth_cam_pos).length();
        let world_h = 2.0 * focal_dist * (fov_y * 0.5).tan();

        // t3ssel8r sub-pixel texel grid snapping: snap 3D camera XZ onto the low-res HDR texel lattice
        // and pass the exact fractional sub-pixel remainder (`[-0.5, +0.5]` texels) to native composite!
        let step_x = (world_h * safe_aspect) / hdr_w.max(1.0);
        let step_z = world_h / (hdr_h.max(1.0) * cam_up.z.abs().max(0.15));
        let raw_x = smooth_look_at.x;
        let raw_z = smooth_look_at.z;
        let snapped_x = (raw_x / step_x).round() * step_x;
        let snapped_z = (raw_z / step_z).round() * step_z;
        let dx = snapped_x - raw_x;
        let dz = snapped_z - raw_z;
        let subpixel_uv = Vec2::new(
            ((raw_x - snapped_x) / step_x) / hdr_w.max(1.0),
            ((raw_z - snapped_z) / step_z) / hdr_h.max(1.0),
        );

        let snapped_look_at = smooth_look_at + Vec3::new(dx, 0.0, dz);
        let snapped_cam_pos = smooth_cam_pos + Vec3::new(dx, 0.0, dz);

        let proj = Mat4::perspective_rh(fov_y, safe_aspect, 0.5, 80.0);
        let smooth_main_vp = proj * Mat4::look_at_rh(smooth_cam_pos, smooth_look_at, Vec3::Y);
        let snapped_main_vp = proj * Mat4::look_at_rh(snapped_cam_pos, snapped_look_at, Vec3::Y);

        // Exact planar reflection matrix mirroring across `Y = WATER_Y`
        let mirror = Mat4::from_translation(Vec3::new(0.0, 2.0 * WATER_Y, 0.0))
            * Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0));
        let snapped_refl_vp = snapped_main_vp * mirror;

        // Wizard's normalized linear camera depth for tilt-shift DOF focus plane!
        let wizard_world = Vec3::new(wizard_world_xz.x, 0.45, wizard_world_xz.y);
        let focus_depth = ((wizard_world - snapped_cam_pos).dot(cam_fwd) / 42.0).clamp(0.05, 0.95);

        (
            snapped_cam_pos,
            cam_fwd,
            snapped_main_vp,
            smooth_main_vp,
            snapped_refl_vp,
            subpixel_uv,
            focus_depth,
            self.camera_focus,
        )
    }

    fn update_boulder_spins(&mut self, snap: &WorldSnapshot, dt: f32) {
        if self.boulder_rot.len() > 64 {
            self.boulder_rot.retain(|id, _| {
                snap.props
                    .iter()
                    .any(|p| p.id == *id && p.kind == PropKind::StoneBoulder)
            });
        }
        for prop in &snap.props {
            if prop.kind == PropKind::StoneBoulder {
                let entry = self.boulder_rot.entry(prop.id).or_insert_with(|| {
                    Vec3::new(
                        (prop.id as f32 * 1.3).rem_euclid(std::f32::consts::TAU),
                        (prop.id as f32 * 2.1).rem_euclid(std::f32::consts::TAU),
                        0.0,
                    )
                });
                // Physically roll the 3D faceted rock based on linear velocity `(vx, vy)`!
                entry.x = (entry.x + prop.vy * dt / 0.45).rem_euclid(std::f32::consts::TAU);
                entry.z = (entry.z - prop.vx * dt / 0.45).rem_euclid(std::f32::consts::TAU);
            }
        }
    }

    #[inline]
    fn project_world_to_hud(&self, world_pos: Vec3, virt_w: f32, virt_h: f32) -> Option<(f32, f32)> {
        let clip = self.last_view_proj * world_pos.extend(1.0);
        if clip.w <= 0.05 {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let hx = (clip.x * inv_w * 0.5 + 0.5) * virt_w;
        let hy = (0.5 - clip.y * inv_w * 0.5) * virt_h;
        if hx < -96.0 || hx > virt_w + 96.0 || hy < -64.0 || hy > virt_h + 64.0 {
            return None;
        }
        Some((hx, hy))
    }

    /// Rebuild static 3D dungeon GPU mesh AND cached 2D XZ wall occluders ONLY when
    /// `snap.map.tiles_rev` or map dimensions change!
    fn ensure_dungeon_cached(&mut self, snap: &WorldSnapshot) {
        if self.cached_tiles_rev == snap.map.tiles_rev
            && self.cached_map_w == snap.map.width
            && self.cached_map_h == snap.map.height
            && self.dungeon_index_count > 0
        {
            return;
        }
        self.cached_tiles_rev = snap.map.tiles_rev;
        self.cached_map_w = snap.map.width;
        self.cached_map_h = snap.map.height;

        // 1. Build & upload static 3D dungeon mesh
        mesh::build_dungeon_mesh(snap, &mut self.dungeon_cpu);
        let _ = self
            .dungeon_vb
            .upload(&self.device, &self.queue, &self.dungeon_cpu.vertices);
        self.dungeon_index_count =
            self.dungeon_ib
                .upload(&self.device, &self.queue, &self.dungeon_cpu.indices);

        // 2. Build merged 2D XZ wall shadow occluders in world-tile units
        self.cached_wall_occluders.clear();
        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        if map_w <= 0 || map_h <= 0 || snap.map.tiles.len() != (map_w * map_h) as usize {
            return;
        }

        let blocks = |x: i32, y: i32| -> bool {
            if x < 0 || y < 0 || x >= map_w || y >= map_h {
                return false;
            }
            snap.map.tiles[(y * map_w + x) as usize].blocks_light()
        };

        // Horizontal (south & north) wall faces, inset slightly inside wall block so front brick faces stay lit
        for ty in 0..map_h {
            for (dy_check, z_off) in [(1i32, 0.88f32), (-1i32, 0.12f32)] {
                let mut run_start: Option<i32> = None;
                for tx in 0..=map_w {
                    let is_edge = tx < map_w && blocks(tx, ty) && !blocks(tx, ty + dy_check);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(tx),
                        (Some(sx), false) => {
                            let ax = sx as f32 + 0.08;
                            let bx = tx as f32 - 0.08;
                            let ez = ty as f32 + z_off;
                            if bx > ax {
                                self.cached_wall_occluders.push([ax, ez, bx, ez]);
                            }
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Vertical (east & west) wall faces
        for tx in 0..map_w {
            for (dx_check, x_off) in [(1i32, 0.88f32), (-1i32, 0.12f32)] {
                let mut run_start: Option<i32> = None;
                for ty in 0..=map_h {
                    let is_edge = ty < map_h && blocks(tx, ty) && !blocks(tx + dx_check, ty);
                    match (run_start, is_edge) {
                        (None, true) => run_start = Some(ty),
                        (Some(sy), false) => {
                            let ex = tx as f32 + x_off;
                            let az = sy as f32 + 0.08;
                            let bz = ty as f32 - 0.08;
                            if bz > az {
                                self.cached_wall_occluders.push([ex, az, ex, bz]);
                            }
                            run_start = None;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_scene_3d(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        focus_xz: Vec2,
        virt_w: f32,
        virt_h: f32,
        t: f32,
        dt: f32,
    ) {
        let map_w = snap.map.width as i32;
        let map_h = snap.map.height as i32;
        let cull_r = 17.0_f32;
        let min_tx = ((focus_xz.x - cull_r).floor() as i32).max(0);
        let max_tx = ((focus_xz.x + cull_r).ceil() as i32).min(map_w - 1);
        let min_ty = ((focus_xz.y - cull_r).floor() as i32).max(0);
        let max_ty = ((focus_xz.y + cull_r).ceil() as i32).min(map_h - 1);

        let anim_fast = ((t * 7.0) as u32) & 1;
        let anim_med = ((t * 4.5) as u32) & 1;

        let is_plate_pressed = |tx: i32, ty: i32| -> bool {
            let cx = tx as f32 + 0.5;
            let cy = ty as f32 + 0.5;
            snap.players
                .iter()
                .any(|p| p.alive && (p.x - cx).abs() < 0.58 && (p.y - cy).abs() < 0.58)
                || snap.props.iter().any(|pr| {
                    matches!(pr.kind, PropKind::StoneBoulder | PropKind::OilCask)
                        && (pr.x - cx).abs() < 0.62
                        && (pr.y - cy).abs() < 0.62
                })
                || snap
                    .enemies
                    .iter()
                    .any(|e| e.hp > 0.0 && (e.x - cx).abs() < 0.58 && (e.y - cy).abs() < 0.58)
        };

        self.tethers.clear();

        // 1. Dynamic tiles: Water planar reflection quads, PressurePlate caps, SummonCircle rings & floor alchemy overlays
        if map_w > 0 && map_h > 0 && snap.map.tiles.len() == (map_w * map_h) as usize {
            for ty in min_ty..=max_ty {
                for tx in min_tx..=max_tx {
                    let idx = (ty * map_w + tx) as usize;
                    let tile = snap.map.tiles[idx];
                    if tile == TileKind::Void {
                        continue;
                    }
                    let overlay = snap
                        .map
                        .overlays
                        .get(idx)
                        .copied()
                        .unwrap_or(TileOverlayKind::None);
                    let fx = tx as f32;
                    let fz = ty as f32;
                    let cx = fx + 0.5;
                    let cz = fz + 0.5;

                    if tile == TileKind::Water {
                        self.has_visible_water = true;
                        let (mode, elec, oil, refl_str) = match overlay {
                            TileOverlayKind::Ice => (2.0, 0.0, 0.0, 0.85),
                            TileOverlayKind::Electrified => (0.0, 1.0, 0.0, 0.90),
                            TileOverlayKind::Oil => (1.0, 0.0, 1.0, 0.85),
                            _ => (0.0, 0.0, 0.0, 0.92),
                        };
                        self.water_tiles.push(Water3DInstance {
                            pos_y_size: [fx, WATER_Y, fz, 1.0],
                            uv_rect: SpriteId::Water.uv_rect(),
                            state: [mode, elec, oil, refl_str],
                        });
                        self.push_tile_overlay_3d(cx, cz, WATER_Y + 0.02, tx, ty, overlay, anim_fast, anim_med, true);
                        continue;
                    }

                    if tile == TileKind::PressurePlate {
                        let pressed = is_plate_pressed(tx, ty);
                        let sp = if pressed {
                            SpriteId::PressurePlateDown
                        } else {
                            SpriteId::PressurePlateUp
                        };
                        self.bb_blend.push(make_flat_xz(
                            cx,
                            if pressed { 0.015 } else { 0.045 },
                            cz,
                            1.0,
                            1.0,
                            0.0,
                            sp,
                            [1.0; 4],
                            false,
                        ));
                    } else if tile == TileKind::SummonCircle {
                        let pulse = 0.55 + 0.45 * (t * 4.5).sin();
                        let glow_a = (0.28 + snap.summon_progress * 0.55 + pulse * 0.15).min(0.95);
                        self.bb_blend.push(make_flat_xz(
                            cx,
                            0.032,
                            cz,
                            1.25,
                            1.25,
                            t * 0.4,
                            SpriteId::RingCircle,
                            [0.78, 0.44, 1.0, glow_a],
                            true,
                        ));
                        // Mystical violet-gold additive ground bloom + rising arcane aura
                        self.glow_insts.push(make_glow_pool(
                            cx,
                            0.038,
                            cz,
                            2.5 + snap.summon_progress * 0.9,
                            [0.76, 0.42, 1.0, 0.24 + snap.summon_progress * 0.34 + pulse * 0.08],
                            0.85,
                        ));
                        self.glow_insts.push(make_glow_halo(
                            cx,
                            0.48,
                            cz,
                            1.65,
                            [0.92, 0.72, 1.0, 0.16 + snap.summon_progress * 0.24],
                            0.35,
                            0.0,
                        ));
                    }

                    // Reflective floor overlays (Ice / Oil / Electrified puddles on stone floors!)
                    match overlay {
                        TileOverlayKind::Ice => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.012, fz, 1.0],
                                uv_rect: SpriteId::OverlayIce.uv_rect(),
                                state: [2.0, 0.0, 0.0, 0.62],
                            });
                        }
                        TileOverlayKind::Oil => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.012, fz, 1.0],
                                uv_rect: SpriteId::OverlayOil.uv_rect(),
                                state: [1.0, 0.0, 1.0, 0.56],
                            });
                        }
                        TileOverlayKind::Electrified => {
                            self.water_tiles.push(Water3DInstance {
                                pos_y_size: [fx, 0.012, fz, 1.0],
                                uv_rect: SpriteId::Floor0.uv_rect(),
                                state: [1.0, 1.0, 0.0, 0.48],
                            });
                            self.push_tile_overlay_3d(cx, cz, 0.028, tx, ty, overlay, anim_fast, anim_med, false);
                        }
                        _ => {
                            self.push_tile_overlay_3d(cx, cz, 0.025, tx, ty, overlay, anim_fast, anim_med, false);
                        }
                    }
                }
            }
        }

        // 2. 3D Props & interactive relics/altars
        for prop in &snap.props {
            self.push_prop_3d(prop, focus_xz, t, anim_fast);
        }

        // 3. True 3D Wizards + All 5 3D Hats + Self-Frozen 3D Ice Cubes + Projected HUD
        if self.player_yaw.len() > 32 {
            self.player_yaw.retain(|id, _| snap.players.iter().any(|p| p.id == *id));
        }
        for player in &snap.players {
            let is_local = local_player_id == Some(player.id);
            self.push_player_3d(player, is_local, focus_xz, virt_w, virt_h, t, dt);
        }

        // 4. True 3D Mobs + Colossal 3D Reliquary Lich Boss + Projected HP Bars
        if self.enemy_yaw.len() > 128 {
            self.enemy_yaw.retain(|id, _| snap.enemies.iter().any(|e| e.id == *id));
        }
        for enemy in &snap.enemies {
            self.push_enemy_3d(enemy, snap, focus_xz, virt_w, virt_h, t, dt);
        }

        // 5. Necromancer dark-emerald 3D raise tethers
        for i in 0..self.tethers.len() {
            let (p1, p2) = self.tethers[i];
            push_beam_segment_3d(
                &mut self.bb_blend,
                p1,
                p2,
                0.13,
                [0.32, 0.96, 0.54, 0.85],
            );
        }

        // 6. Rift Singularities (3D glowing vortex + orbiting sparks)
        for sing in &snap.singularities {
            if (sing.x - focus_xz.x).abs() > 18.0 || (sing.y - focus_xz.y).abs() > 18.0 {
                continue;
            }
            let r = sing.radius.max(0.85);
            let pulse = 1.0 + 0.08 * (t * 9.0).sin();
            self.bb_blend.push(make_flat_xz(
                sing.x,
                0.05,
                sing.y,
                r * 2.0 * pulse,
                r * 2.0 * pulse,
                t * 1.4,
                SpriteId::RingCircle,
                [0.72, 0.34, 1.0, 0.78],
                true,
            ));
            self.bb_blend.push(make_flat_xz(
                sing.x,
                0.08,
                sing.y,
                r * 1.5,
                r * 1.5,
                -t * 1.8,
                SpriteId::SoftGlow,
                [0.58, 0.20, 0.96, 0.85],
                true,
            ));
            let core_d = (r * 0.72).max(0.60);
            self.bb_blend.push(make_upright(
                sing.x,
                0.18,
                sing.y,
                core_d,
                core_d,
                SpriteId::SoftCircle,
                [0.03, 0.02, 0.06, 0.98],
                false,
                true,
                0.04,
            ));
            for k in 0..4 {
                let ang = t * 4.2 + k as f32 * std::f32::consts::FRAC_PI_2;
                let orbit = r * 0.64;
                let sx = sing.x + ang.cos() * orbit;
                let sz = sing.y + ang.sin() * orbit;
                let sy = 0.35 + 0.16 * (t * 6.0 + k as f32).sin();
                self.bb_blend.push(make_upright(
                    sx,
                    sy,
                    sz,
                    0.34,
                    0.34,
                    SpriteId::SparkStar,
                    [0.92, 0.75, 1.0, 0.95],
                    true,
                    true,
                    0.04,
                ));
            }
            self.glow_insts.push(make_glow_halo(
                sing.x,
                0.52,
                sing.y,
                r * 2.5,
                [0.72, 0.32, 1.0, 0.44],
                0.25,
                0.9,
            ));
        }

        // 7. Raised 3D Channeled Beams (`Y = 0.56`)
        for beam in &snap.beams {
            self.push_beam_3d(beam, focus_xz, t);
        }

        // 8. 3D Projectiles & Meteor Shadows
        for proj in &snap.projectiles {
            if (proj.x - focus_xz.x).abs() > 18.0 || (proj.y - focus_xz.y).abs() > 18.0 {
                continue;
            }
            let vel = Vec2::new(proj.vx, proj.vy);
            let rot = if vel.length_squared() > 0.01 {
                vel.y.atan2(vel.x)
            } else {
                0.0
            };

            match proj.kind {
                ProjectileKind::MeteorShadow => {
                    // Plummeting 3D molten rock from the sky (`Y = 11.5 -> 0.0`) straight into blazing target sigil!
                    let d = (proj.radius * 2.0).max(1.8);
                    let fall_frac = (proj.ttl / 0.85).clamp(0.0, 1.25);
                    let progress = (1.0 - (proj.ttl / 0.85).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let pulse = 0.75 + 0.25 * (t * 18.0).sin();

                    // Ground impact shadow expanding as the meteor closes in
                    let sh_d = d * (0.45 + 0.55 * progress);
                    self.bb_blend.push(make_shadow(proj.x, proj.y, sh_d, sh_d * 0.82, 0.78));

                    // Outer blazing crimson-gold sigil ring + inner contracting lock-on ring
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.036,
                        proj.y,
                        d,
                        d,
                        t * 2.4,
                        SpriteId::RingCircle,
                        [1.0, 0.34, 0.14, 0.92 * pulse],
                        true,
                    ));
                    let inner_d = (d * (1.0 - progress * 0.72)).max(0.45);
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.042,
                        proj.y,
                        inner_d,
                        inner_d,
                        -t * 3.6,
                        SpriteId::RingCircle,
                        [1.0, 0.88, 0.32, 0.95],
                        true,
                    ));
                    self.glow_insts.push(make_glow_pool(
                        proj.x,
                        0.04,
                        proj.y,
                        d * 1.4,
                        [1.0, 0.38, 0.12, 0.34 + 0.36 * progress],
                        0.85,
                    ));

                    // Actual giant spinning molten 3D rock plummeting vertically from the sky!
                    let meteor_y = fall_frac * 11.5;
                    self.boulder_insts.push(PropInstance {
                        pos_scale: [proj.x, meteor_y + 0.68, proj.y, 1.65],
                        rot_emissive: [t * 7.2, t * 5.4, t * 4.1, 0.94],
                        tint: [1.0, 0.44, 0.16, 1.0],
                        scale_xyz: [1.0, 1.0, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_torch(
                        proj.x,
                        meteor_y + 0.70,
                        proj.y,
                        3.8,
                        [1.0, 0.56, 0.16, 0.88],
                    ));
                    self.glow_insts.push(make_glow_torch(
                        proj.x,
                        meteor_y + 1.85,
                        proj.y,
                        2.6,
                        [1.0, 0.38, 0.12, 0.56],
                    ));
                }
                ProjectileKind::Icicle | ProjectileKind::StormShard | ProjectileKind::GlassShard => {
                    let (sp, size) = match proj.kind {
                        ProjectileKind::Icicle => (SpriteId::ProjIcicle, 0.92),
                        ProjectileKind::StormShard => (SpriteId::ProjStormShard, 0.94),
                        ProjectileKind::GlassShard => (SpriteId::ProjGlassShard, 0.76),
                        _ => unreachable!(),
                    };
                    self.bb_blend.push(make_flat_xz(
                        proj.x,
                        0.52,
                        proj.y,
                        size,
                        size,
                        rot,
                        sp,
                        [1.0; 4],
                        true,
                    ));
                    if proj.kind == ProjectileKind::StormShard {
                        let tail = Vec3::new(proj.x - proj.vx * 0.11, 0.52, proj.y - proj.vy * 0.11);
                        let head = Vec3::new(proj.x, 0.52, proj.y);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.22, [0.42, 0.94, 1.0, 0.72]);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.09, [1.0, 0.96, 0.48, 0.95]);
                        self.glow_insts.push(make_glow_halo(
                            proj.x,
                            0.55,
                            proj.y,
                            1.75,
                            [1.0, 0.94, 0.38, 0.58],
                            0.85,
                            0.3,
                        ));
                    } else if proj.kind == ProjectileKind::Icicle {
                        let tail = Vec3::new(proj.x - proj.vx * 0.08, 0.52, proj.y - proj.vy * 0.08);
                        let head = Vec3::new(proj.x, 0.52, proj.y);
                        push_beam_segment_3d(&mut self.bb_blend, tail, head, 0.16, [0.52, 0.96, 1.0, 0.58]);
                        self.glow_insts.push(make_glow_halo(
                            proj.x,
                            0.55,
                            proj.y,
                            1.30,
                            [0.42, 0.94, 1.0, 0.42],
                            0.65,
                            0.1,
                        ));
                    }
                }
                ProjectileKind::SteamOrb => {
                    // Billowing layered translucent white-cyan steam puffs!
                    let puff_s = (proj.radius * 2.3).max(1.05);
                    let sp0 = if ((t * 6.0) as u32) & 1 == 0 {
                        SpriteId::OverlaySteam0
                    } else {
                        SpriteId::OverlaySteam1
                    };
                    self.bb_blend.push(make_upright(
                        proj.x,
                        0.12,
                        proj.y,
                        puff_s,
                        puff_s,
                        sp0,
                        [0.92, 0.98, 1.0, 0.86],
                        false,
                        false,
                        0.06,
                    ));
                    self.bb_blend.push(make_upright(
                        proj.x - proj.vx * 0.06,
                        0.22,
                        proj.y - proj.vy * 0.06,
                        puff_s * 0.82,
                        puff_s * 0.82,
                        SpriteId::SoftCircle,
                        [0.84, 0.95, 1.0, 0.58],
                        true,
                        true,
                        0.04,
                    ));
                    self.glow_insts.push(make_glow_halo(
                        proj.x,
                        0.58,
                        proj.y,
                        1.85,
                        [0.72, 0.94, 1.0, 0.34],
                        0.35,
                        0.0,
                    ));
                }
                _ => {
                    let (sp, size) = match proj.kind {
                        ProjectileKind::Fireball => (SpriteId::ProjFireball, (proj.radius * 2.1).clamp(0.84, 1.35)),
                        ProjectileKind::OilPot => (SpriteId::ProjOilPot, 0.72),
                        ProjectileKind::LichOrb => (SpriteId::ProjLichOrb, 0.94),
                        _ => unreachable!(),
                    };
                    self.bb_cutout.push(make_upright(
                        proj.x,
                        0.22,
                        proj.y,
                        size,
                        size,
                        sp,
                        [1.0; 4],
                        true,
                        false,
                        0.20,
                    ));
                    match proj.kind {
                        ProjectileKind::Fireball => {
                            let wake = Vec3::new(proj.x - proj.vx * 0.07, 0.56, proj.y - proj.vy * 0.07);
                            self.bb_blend.push(make_upright(
                                wake.x,
                                0.24,
                                wake.z,
                                size * 0.88,
                                size * 0.88,
                                SpriteId::OverlayFire0,
                                [1.0, 0.78, 0.30, 0.78],
                                true,
                                true,
                                0.06,
                            ));
                            self.glow_insts.push(make_glow_torch(
                                proj.x,
                                0.62,
                                proj.y,
                                2.25 * (size / 0.86),
                                [1.0, 0.50, 0.14, 0.68],
                            ));
                        }
                        ProjectileKind::LichOrb => {
                            self.glow_insts.push(make_glow_halo(
                                proj.x,
                                0.65,
                                proj.y,
                                1.95,
                                [0.36, 0.98, 0.62, 0.58],
                                0.75,
                                0.45,
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }

        // 8b. Expanding 3D Shockwave Rings & Sky-Light Pillars (from SimEvents!)
        for sw in &self.particles.shockwaves {
            if (sw.x - focus_xz.x).abs() > 20.0 || (sw.z - focus_xz.y).abs() > 20.0 {
                continue;
            }
            let frac = (sw.age / sw.lifetime).clamp(0.0, 1.0);
            let ease = 1.0 - (1.0 - frac).powi(3);
            let r = (sw.max_radius * ease).max(0.25);
            let alpha = (1.0 - frac).powi(2);
            self.bb_blend.push(make_flat_xz(
                sw.x,
                0.046,
                sw.z,
                r * 2.0,
                r * 2.0,
                frac * 1.6,
                SpriteId::RingCircle,
                [sw.color[0], sw.color[1], sw.color[2], alpha * 0.95],
                true,
            ));
            self.glow_insts.push(make_glow_pool(
                sw.x,
                0.042,
                sw.z,
                r * 2.5,
                [sw.color[0], sw.color[1], sw.color[2], alpha * 0.48],
                0.92,
            ));
        }

        for pil in &self.particles.pillars {
            if (pil.x - focus_xz.x).abs() > 20.0 || (pil.z - focus_xz.y).abs() > 20.0 {
                continue;
            }
            let frac = (pil.age / pil.lifetime).clamp(0.0, 1.0);
            let alpha = (1.0 - frac).powf(1.35);
            let w = pil.radius * (1.18 - 0.52 * frac);
            // Outer colored sky beam + white-hot central shaft
            self.bb_blend.push(make_upright(
                pil.x,
                0.0,
                pil.z,
                w * 1.4,
                pil.height,
                SpriteId::WhitePixel,
                [pil.color[0], pil.color[1], pil.color[2], alpha * 0.46],
                true,
                true,
                0.02,
            ));
            self.bb_blend.push(make_upright(
                pil.x,
                0.0,
                pil.z + 0.02,
                w * 0.52,
                pil.height,
                SpriteId::WhitePixel,
                [
                    (pil.color[0] * 0.4 + 0.6).min(1.0),
                    (pil.color[1] * 0.4 + 0.6).min(1.0),
                    (pil.color[2] * 0.4 + 0.6).min(1.0),
                    alpha * 0.88,
                ],
                true,
                true,
                0.02,
            ));
            self.glow_insts.push(make_glow_pool(
                pil.x,
                0.045,
                pil.z,
                w * 3.4,
                [pil.color[0], pil.color[1], pil.color[2], alpha * 0.65],
                0.75,
            ));
            for &hy in &[0.7_f32, 2.5, 4.8] {
                self.glow_insts.push(make_glow_halo(
                    pil.x,
                    hy,
                    pil.z,
                    w * 2.4,
                    [pil.color[0], pil.color[1], pil.color[2], alpha * 0.50],
                    0.80,
                    0.0,
                ));
            }
        }

        // 9. True 3D Pixel Particles
        for p in &self.particles.particles {
            if (p.pos.x - focus_xz.x).abs() > 17.0 || (p.pos.z - focus_xz.y).abs() > 17.0 {
                continue;
            }
            let frac = (p.age / p.lifetime).clamp(0.0, 1.0);
            let r = p.color[0] + (p.end_color[0] - p.color[0]) * frac;
            let g = p.color[1] + (p.end_color[1] - p.color[1]) * frac;
            let b = p.color[2] + (p.end_color[2] - p.color[2]) * frac;
            let a = (1.0 - frac * frac).clamp(0.0, 1.0);
            let sp = match p.shape {
                ParticleShape::Pixel => SpriteId::WhitePixel,
                ParticleShape::Spark => SpriteId::SparkStar,
                ParticleShape::Circle => SpriteId::SoftCircle,
            };
            self.bb_blend.push(make_upright(
                p.pos.x,
                (p.pos.y - p.size * 0.5).max(0.02),
                p.pos.z,
                p.size,
                p.size,
                sp,
                [r, g, b, a],
                p.emissive,
                p.emissive,
                0.04,
            ));
        }

        // 10. Projected Floating Cursed Pseudo-English Pixel Chants (`SCROMZORPATE!`)
        for ft in &snap.floating_texts {
            let frac = if ft.max_ttl > 0.001 {
                (ft.ttl / ft.max_ttl).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let alpha = (frac * 2.4).min(1.0);
            let lift_y = 1.25 + (1.0 - frac) * 0.95;
            if let Some((hx, hy)) =
                self.project_world_to_hud(Vec3::new(ft.x, lift_y, ft.y), virt_w, virt_h)
            {
                let col = [
                    ft.color[0] as f32 / 255.0,
                    ft.color[1] as f32 / 255.0,
                    ft.color[2] as f32 / 255.0,
                    alpha,
                ];
                let scale = ft.scale.clamp(0.75, 1.85);
                push_pixel_text_centered(
                    &mut self.hud_insts,
                    &ft.text,
                    hx.round(),
                    hy.round(),
                    scale,
                    col,
                );
            }
        }

        // 11. Screen-Space Top-Right Binding-of-Isaac Corner Minimap
        // (Boss HP/ward banner is rendered cleanly by HTML `#boss-banner` gated to BossSanctum!)
        self.push_corner_minimap(snap, virt_w, virt_h, t);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_tile_overlay_3d(
        &mut self,
        cx: f32,
        cz: f32,
        y: f32,
        tx: i32,
        ty: i32,
        overlay: TileOverlayKind,
        anim_fast: u32,
        anim_med: u32,
        on_water: bool,
    ) {
        match overlay {
            TileOverlayKind::Ice => {
                if on_water {
                    self.bb_blend.push(make_flat_xz(
                        cx,
                        y,
                        cz,
                        1.0,
                        1.0,
                        0.0,
                        SpriteId::OverlayIce,
                        [1.0, 1.0, 1.0, 0.65],
                        false,
                    ));
                }
            }
            TileOverlayKind::Oil => {
                if on_water {
                    self.bb_blend.push(make_flat_xz(
                        cx,
                        y,
                        cz,
                        1.0,
                        1.0,
                        0.0,
                        SpriteId::OverlayOil,
                        [1.0, 1.0, 1.0, 0.78],
                        false,
                    ));
                }
            }
            TileOverlayKind::Electrified => {
                let esp = if anim_fast == 0 {
                    SpriteId::OverlayElectric0
                } else {
                    SpriteId::OverlayElectric1
                };
                self.bb_blend.push(make_flat_xz(
                    cx,
                    y,
                    cz,
                    1.0,
                    1.0,
                    0.0,
                    esp,
                    [1.0, 1.0, 1.0, 0.92],
                    true,
                ));
            }
            TileOverlayKind::Fire => {
                let fsp = if (anim_fast ^ ((tx + ty) as u32 & 1)) == 0 {
                    SpriteId::OverlayFire0
                } else {
                    SpriteId::OverlayFire1
                };
                // Ground fire bed + upright licking flame billboard for genuine 3D volume!
                self.bb_blend.push(make_flat_xz(
                    cx,
                    y,
                    cz,
                    1.0,
                    1.0,
                    0.0,
                    fsp,
                    [1.0, 1.0, 1.0, 0.88],
                    true,
                ));
                self.bb_blend.push(make_upright(
                    cx,
                    y,
                    cz,
                    0.82,
                    0.72,
                    fsp,
                    [1.0, 0.92, 0.78, 0.82],
                    true,
                    true,
                    0.08,
                ));
            }
            TileOverlayKind::Steam => {
                let ssp = if anim_med == 0 {
                    SpriteId::OverlaySteam0
                } else {
                    SpriteId::OverlaySteam1
                };
                self.bb_blend.push(make_upright(
                    cx,
                    y + 0.08,
                    cz,
                    1.05,
                    0.95,
                    ssp,
                    [0.92, 0.96, 1.0, 0.65],
                    false,
                    false,
                    0.06,
                ));
            }
            TileOverlayKind::GlassShards => {
                self.bb_blend.push(make_flat_xz(
                    cx,
                    y,
                    cz,
                    1.0,
                    1.0,
                    0.0,
                    SpriteId::OverlayGlassShards,
                    [1.0, 1.0, 1.0, 0.92],
                    true,
                ));
            }
            TileOverlayKind::None => {}
        }
    }

    fn push_prop_3d(&mut self, prop: &PropSnapshot, focus_xz: Vec2, t: f32, anim_fast: u32) {
        let cull = 18.0 + prop.radius;
        if (prop.x - focus_xz.x).abs() > cull || (prop.y - focus_xz.y).abs() > cull {
            return;
        }

        match prop.kind {
            PropKind::StoneBoulder => {
                let rot = self.boulder_rot.get(&prop.id).copied().unwrap_or(Vec3::ZERO);
                let rad_scale = (prop.radius / 0.45).clamp(0.75, 1.5);
                self.bb_blend.push(make_shadow(
                    prop.x,
                    prop.y,
                    1.08 * rad_scale,
                    0.96 * rad_scale,
                    0.82,
                ));
                self.boulder_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.45 * rad_scale, prop.y, rad_scale],
                    rot_emissive: [rot.x, rot.y, rot.z, 0.0],
                    tint: [1.0, 1.0, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::OilCask => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.88, 0.78, 0.78));
                self.cask_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.7, 0.0, 0.0],
                    tint: [1.0, 1.0, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
            }
            PropKind::GlassPrism => {
                let bob = (t * 3.2 + prop.id as f32).sin() * 0.08;
                let spin = t * 1.35 + prop.id as f32 * 0.9;
                let glow = if prop.charge > 0.1 {
                    0.72 + 0.25 * (t * 10.0).sin()
                } else {
                    0.35
                };
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.72, 0.62, 0.62));
                self.prism_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.62 + bob, prop.y, 1.05],
                    rot_emissive: [0.14, spin, 0.0, glow],
                    tint: [0.82, 0.98, 1.0, 0.84],
                    scale_xyz: [1.0, 1.15, 1.0, 0.0],
                });
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    0.66 + bob,
                    prop.y,
                    1.65 + prop.charge.clamp(0.0, 1.5) * 0.75,
                    [0.42, 0.94, 1.0, 0.28 + prop.charge.clamp(0.0, 1.5) * 0.26],
                    0.60,
                    0.45,
                ));
            }
            PropKind::ShieldMonolith => {
                if prop.heat > 0.5 {
                    // Heated Magma Landmine (Shield + Fire)! Pulsing fiery mine crystal + floor warning ring!
                    let pulse = 0.82 + 0.18 * (t * 10.0 + prop.id as f32).sin();
                    self.bb_blend.push(make_shadow(prop.x, prop.y, 0.82, 0.68, 0.82));
                    self.bb_blend.push(make_flat_xz(
                        prop.x,
                        0.036,
                        prop.y,
                        2.35,
                        2.35,
                        t * 1.8,
                        SpriteId::RingCircle,
                        [1.0, 0.36, 0.12, 0.76 * pulse],
                        true,
                    ));
                    self.pillar_opaque_insts.push(PropInstance {
                        pos_scale: [prop.x, 0.0, prop.y, 1.0],
                        rot_emissive: [0.0, (prop.id as f32) * 0.7 + t * 0.8, 0.0, 0.95],
                        tint: [1.0, 0.38, 0.12, 1.0],
                        scale_xyz: [0.90, 0.62 * (0.94 + 0.08 * pulse), 0.90, 0.0],
                    });
                    self.glow_insts.push(make_glow_torch(
                        prop.x,
                        0.55,
                        prop.y,
                        2.1 * pulse,
                        [1.0, 0.44, 0.12, 0.62 * pulse],
                    ));
                    self.glow_insts.push(make_glow_pool(
                        prop.x,
                        0.038,
                        prop.y,
                        2.6,
                        [1.0, 0.36, 0.10, 0.32 * pulse],
                        0.8,
                    ));
                } else if prop.charge > 0.5 {
                    // Tesla Storm Turret (Shield + Shock)! Hovering spinning electric spire + crackling halo!
                    let bob = 0.28 + 0.10 * (t * 4.8 + prop.id as f32).sin();
                    let pulse = 0.84 + 0.16 * (t * 14.0).sin();
                    self.bb_blend.push(make_shadow(prop.x, prop.y, 0.84, 0.68, 0.74));
                    self.bb_blend.push(make_flat_xz(
                        prop.x,
                        0.038,
                        prop.y,
                        1.75,
                        1.75,
                        -t * 2.4,
                        SpriteId::RingCircle,
                        [0.44, 0.94, 1.0, 0.82 * pulse],
                        true,
                    ));
                    self.pillar_opaque_insts.push(PropInstance {
                        pos_scale: [prop.x, bob, prop.y, 0.92],
                        rot_emissive: [0.0, t * 3.8 + prop.id as f32, 0.0, 0.96],
                        tint: [0.46, 0.94, 1.0, 1.0],
                        scale_xyz: [0.85, 0.95, 0.85, 0.0],
                    });
                    self.bb_blend.push(make_upright(
                        prop.x,
                        bob + 1.05,
                        prop.y,
                        0.64 * pulse,
                        0.64 * pulse,
                        SpriteId::SparkStar,
                        [1.0, 0.96, 0.42, 0.96],
                        true,
                        true,
                        0.04,
                    ));
                    self.glow_insts.push(make_glow_halo(
                        prop.x,
                        bob + 0.88,
                        prop.y,
                        2.35,
                        [0.44, 0.94, 1.0, 0.58 * pulse],
                        0.85,
                        0.55,
                    ));
                } else {
                    self.bb_blend.push(make_shadow(prop.x, prop.y, 0.94, 0.84, 0.80));
                    self.pillar_opaque_insts.push(PropInstance {
                        pos_scale: [prop.x, 0.0, prop.y, 1.0],
                        rot_emissive: [0.0, (prop.id as f32) * 0.5, 0.0, 0.45],
                        tint: [0.76, 0.46, 1.0, 1.0],
                        scale_xyz: [1.0, 1.05, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_halo(
                        prop.x,
                        0.95,
                        prop.y,
                        1.65,
                        [0.78, 0.42, 1.0, 0.28],
                        0.45,
                        0.3,
                    ));
                }
            }
            PropKind::IceWall => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.94, 0.82, 0.68));
                self.pillar_alpha_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, (prop.id as f32) * 0.8, 0.0, 0.35],
                    tint: [0.58, 0.94, 1.0, 0.76],
                    scale_xyz: [1.05, 0.95, 1.05, 0.0],
                });
            }
            PropKind::Torch => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.68, 0.58, 0.76));
                self.brazier_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, 0.0, 0.0, 0.15],
                    tint: [1.0, 1.0, 1.0, 1.0],
                    scale_xyz: [1.0, 1.0, 1.0, 0.0],
                });
                // Animated flickering pixel flame perched in the 3D brazier bowl + volumetric golden halo!
                let fsp = if (anim_fast ^ (prop.id & 1)) == 0 {
                    SpriteId::OverlayFire0
                } else {
                    SpriteId::OverlayFire1
                };
                let flicker = torch_flicker(t, prop.id);
                let pulse = 0.92 + 0.14 * flicker;
                self.bb_blend.push(make_upright(
                    prop.x,
                    0.60,
                    prop.y,
                    0.50 * pulse,
                    0.58 * pulse,
                    fsp,
                    [1.0, 0.88, 0.56, 0.96],
                    true,
                    true,
                    0.08,
                ));
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    0.92,
                    prop.y,
                    2.15 * (0.94 + 0.08 * flicker),
                    [1.0, 0.56, 0.16, 0.46 + 0.08 * flicker],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.028,
                    prop.y,
                    3.6 * (0.95 + 0.06 * flicker),
                    [1.0, 0.48, 0.14, 0.22 + 0.04 * flicker],
                    0.0,
                ));
            }
            PropKind::ShieldDome => {
                let r = prop.radius.max(1.0);
                let pulse = 0.88 + 0.12 * (t * 6.0).sin();
                let is_tesla = prop.charge > 0.5;
                let ring_col = if is_tesla {
                    [0.44, 0.94, 1.0, 0.94 * pulse]
                } else {
                    [0.86, 0.56, 1.0, 0.90 * pulse]
                };
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.035,
                    prop.y,
                    r * 2.04,
                    r * 2.04,
                    t * if is_tesla { 2.0 } else { 0.6 },
                    SpriteId::RingCircle,
                    ring_col,
                    true,
                ));
                self.dome_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, t * if is_tesla { 1.6 } else { 0.4 }, 0.0, if is_tesla { 0.95 } else { 0.85 }],
                    tint: if is_tesla {
                        [0.42, 0.92, 1.0, 0.34 * pulse]
                    } else {
                        [0.72, 0.36, 1.0, 0.34 * pulse]
                    },
                    scale_xyz: [r, r * 0.78, r, 0.0],
                });
                if is_tesla {
                    // Hovering spinning Tesla storm crystal inside the charged dome!
                    let bob = 0.65 + 0.12 * (t * 5.0 + prop.id as f32).sin();
                    self.prism_insts.push(PropInstance {
                        pos_scale: [prop.x, bob, prop.y, 1.15],
                        rot_emissive: [0.18, t * 4.2, 0.0, 0.98],
                        tint: [1.0, 0.96, 0.42, 0.92],
                        scale_xyz: [1.0, 1.35, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_halo(
                        prop.x,
                        bob,
                        prop.y,
                        2.5,
                        [0.44, 0.94, 1.0, 0.62 * pulse],
                        0.88,
                        0.60,
                    ));
                }
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.038,
                    prop.y,
                    r * 2.6,
                    if is_tesla {
                        [0.42, 0.94, 1.0, 0.34 * pulse]
                    } else {
                        [0.76, 0.38, 1.0, 0.26 * pulse]
                    },
                    0.75,
                ));
            }
            PropKind::MoltenBell => {
                let r = prop.radius.max(1.0);
                let heat = prop.heat.clamp(0.2, 1.5);
                let pulse = 0.84 + 0.16 * (t * (8.0 + heat * 6.0)).sin();
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.035,
                    prop.y,
                    r * 2.05,
                    r * 2.05,
                    -t * 0.8,
                    SpriteId::RingCircle,
                    [1.0, 0.78, 0.24, 0.92 * pulse],
                    true,
                ));
                self.dome_insts.push(PropInstance {
                    pos_scale: [prop.x, 0.0, prop.y, 1.0],
                    rot_emissive: [0.0, -t * 0.5, 0.0, 0.95],
                    tint: [1.0, 0.48, 0.14, 0.42 * pulse],
                    scale_xyz: [r, r * 0.86, r, 0.0],
                });
                self.bb_cutout.push(make_upright(
                    prop.x,
                    0.0,
                    prop.y,
                    1.05,
                    1.05,
                    SpriteId::PropMoltenBell,
                    [1.0, 0.96, 0.88, 1.0],
                    true,
                    false,
                    0.25,
                ));
                self.glow_insts.push(make_glow_torch(
                    prop.x,
                    0.75,
                    prop.y,
                    r * 2.5,
                    [1.0, 0.50, 0.14, 0.52 * pulse],
                ));
                self.glow_insts.push(make_glow_pool(
                    prop.x,
                    0.038,
                    prop.y,
                    r * 3.1,
                    [1.0, 0.44, 0.10, 0.30 * pulse],
                    0.45,
                ));
            }
            PropKind::BonePile => {
                self.bb_cutout.push(make_upright(
                    prop.x,
                    0.0,
                    prop.y,
                    0.95,
                    0.95,
                    SpriteId::PropBonePile,
                    [1.0; 4],
                    false,
                    false,
                    0.25,
                ));
            }
            PropKind::RelicPickup => {
                let bob = 0.16 + (t * 4.0 + prop.id as f32).sin() * 0.10;
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.70, 0.56, 0.65));
                self.bb_blend.push(make_flat_xz(
                    prop.x,
                    0.03,
                    prop.y,
                    1.15,
                    1.15,
                    t * 1.2,
                    SpriteId::SoftGlow,
                    [1.0, 0.84, 0.36, 0.45],
                    true,
                ));
                self.bb_cutout.push(make_upright(
                    prop.x,
                    bob,
                    prop.y,
                    0.95,
                    0.95,
                    SpriteId::PropRelicPickup,
                    [1.0; 4],
                    true,
                    false,
                    0.25,
                ));
                self.glow_insts.push(make_glow_halo(
                    prop.x,
                    bob + 0.45,
                    prop.y,
                    1.75,
                    [1.0, 0.84, 0.34, 0.42],
                    0.65,
                    0.45,
                ));
            }
            PropKind::CursedAltarProp => {
                self.bb_blend.push(make_shadow(prop.x, prop.y, 0.96, 0.80, 0.80));
                self.bb_cutout.push(make_upright(
                    prop.x,
                    0.0,
                    prop.y,
                    1.12,
                    1.12,
                    SpriteId::PropCursedAltar,
                    [1.0; 4],
                    false,
                    false,
                    0.25,
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_player_3d(
        &mut self,
        p: &PlayerSnapshot,
        is_local: bool,
        focus_xz: Vec2,
        virt_w: f32,
        virt_h: f32,
        t: f32,
        dt: f32,
    ) {
        if (p.x - focus_xz.x).abs() > 19.0 || (p.y - focus_xz.y).abs() > 19.0 {
            return;
        }

        // Smooth 360-degree yaw facing `atan2(aim_x, aim_y)` (or velocity fallback)
        let aim_len_sq = p.aim_x * p.aim_x + p.aim_y * p.aim_y;
        let vel_len_sq = p.vx * p.vx + p.vy * p.vy;
        let target_yaw = if aim_len_sq > 0.02 {
            p.aim_x.atan2(p.aim_y)
        } else if vel_len_sq > 0.04 {
            p.vx.atan2(p.vy)
        } else if p.facing_left {
            -std::f32::consts::FRAC_PI_2
        } else {
            std::f32::consts::FRAC_PI_2
        };
        let yaw_alpha = 1.0 - (-20.0 * dt).exp();
        let yaw = match self.player_yaw.get_mut(&p.id) {
            Some(cur) => {
                *cur = lerp_angle(*cur, target_yaw, yaw_alpha);
                *cur
            }
            None => {
                self.player_yaw.insert(p.id, target_yaw);
                target_yaw
            }
        };

        let (pri_u8, _) = p.robe.palette();
        let mut status_mul = [1.0_f32, 1.0, 1.0];
        if p.status_frozen > 0.05 {
            status_mul = [0.68, 0.94, 1.0];
        } else if p.status_burn > 0.05 {
            status_mul = [1.0, 0.74, 0.54];
        } else if p.status_wet > 0.05 {
            status_mul = [0.78, 0.90, 1.0];
        }
        let robe_tint = [
            (pri_u8[0] as f32 / 255.0) * status_mul[0],
            (pri_u8[1] as f32 / 255.0) * status_mul[1],
            (pri_u8[2] as f32 / 255.0) * status_mul[2],
            1.0,
        ];
        let detail_tint = [status_mul[0], status_mul[1], status_mul[2], 1.0];
        let hit_flash = p.hit_flash.clamp(0.0, 1.0);

        // Articulated 3D stride (NO goofy waddling `rot_z = 0`, YES crisp Magicka/Tunic striding boots & counter-swinging staff!)
        let speed_sq = vel_len_sq;
        let moving = p.alive && p.self_frozen <= 0.05 && speed_sq > 0.06;
        let stride_phase = t * 11.0 + p.id as f32 * 1.7;
        let stride_s = if moving { stride_phase.sin() } else { 0.0 };
        let stride_bob = if moving {
            (2.0 * stride_phase).sin().abs() * 0.042
        } else {
            0.0
        };
        let pitch_x = if !p.alive {
            std::f32::consts::FRAC_PI_2
        } else if hit_flash > 0.05 {
            -0.14 * hit_flash
        } else if p.channeling.is_some() {
            0.08
        } else if moving {
            0.10
        } else {
            0.0
        };
        let base_y = if !p.alive { 0.16 } else { stride_bob };

        // Forward & left world XZ basis vectors matching `WORLD_3D_WGSL::rotate_euler_yxz`!
        let fwd_x = yaw.sin();
        let fwd_z = yaw.cos();
        let left_x = yaw.cos();
        let left_z = -yaw.sin();

        // Pure unlit deep contact shadow glued directly under the 3D wizard!
        self.bb_blend.push(make_shadow(
            p.x,
            p.y,
            if p.alive { 0.80 } else { 1.05 },
            if p.alive { 0.62 } else { 0.85 },
            0.88,
        ));

        // Elemental Self-Ward glowing ring
        if let Some(ward_el) = p.ward_element {
            let [wr, wg, wb] = ward_el.rgb();
            let pulse = 0.75 + 0.25 * (t * 8.0).sin();
            self.bb_blend.push(make_flat_xz(
                p.x,
                0.04,
                p.y,
                1.35,
                1.35,
                t * 1.4,
                SpriteId::RingCircle,
                [
                    wr as f32 / 255.0,
                    wg as f32 / 255.0,
                    wb as f32 / 255.0,
                    0.78 * pulse,
                ],
                true,
            ));
        }

        // Push 3D Wizard Robe + Details + Equipped 3D Hat + Articulated Left/Right Boots + Counter-Swinging 3D Staff!
        let (hat_model, hat_uses_robe, hat_emissive) = match p.hat {
            WizardHat::PointedHood => (CharModel::HatPointedHood, true, 0.0),
            WizardHat::TinBucket => (CharModel::HatTinBucket, false, 0.0),
            WizardHat::SparkCrown => (CharModel::HatSparkCrown, false, 0.45),
            WizardHat::PlagueBeak => (CharModel::HatPlagueBeak, false, 0.0),
            WizardHat::JesterCowl => (CharModel::HatJesterCowl, true, 0.0),
        };
        let wiz_scale = if p.self_frozen > 0.05 { 0.90 } else { 1.02 };

        self.char_batches[CharModel::WizardRobe as usize].insts.push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, yaw, 0.0, 0.0],
            tint: robe_tint,
            scale_xyz: [1.0, 1.0, 1.0, hit_flash],
        });
        self.char_batches[CharModel::WizardDetails as usize].insts.push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, yaw, 0.0, 0.0],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, hit_flash],
        });
        self.char_batches[hat_model as usize].insts.push(PropInstance {
            pos_scale: [p.x, base_y, p.y, wiz_scale],
            rot_emissive: [pitch_x, yaw, 0.0, hat_emissive],
            tint: if hat_uses_robe { robe_tint } else { detail_tint },
            scale_xyz: [1.0, 1.0, 1.0, hit_flash],
        });

        // Articulated Left & Right 3D Boots striding cleanly beneath the cloak!
        if p.alive {
            let side_off = 0.13 * wiz_scale;
            let stride_len = 0.19 * wiz_scale;
            let idle_fwd = 0.04 * wiz_scale;
            for &(side_sign, s_val) in &[(1.0_f32, stride_s), (-1.0_f32, -stride_s)] {
                let fwd_disp = if moving { stride_len * s_val } else { idle_fwd };
                let bx = p.x + left_x * (side_sign * side_off) + fwd_x * fwd_disp;
                let bz = p.y + left_z * (side_sign * side_off) + fwd_z * fwd_disp;
                let by = if moving {
                    0.095 * s_val.max(0.0) + 0.045 * (-s_val).max(0.0)
                } else {
                    0.0
                };
                let bpitch = if moving { -0.36 * s_val } else { 0.0 };
                self.char_batches[CharModel::WizardBoot as usize].insts.push(PropInstance {
                    pos_scale: [bx, by, bz, wiz_scale],
                    rot_emissive: [bpitch, yaw, 0.0, 0.0],
                    tint: detail_tint,
                    scale_xyz: [1.0, 1.0, 1.0, hit_flash],
                });
            }
        }

        // Articulated Counter-Swinging 3D Oak Staff pivoted at the wizard's right hand (`-0.31, 0.50, 0.22`)!
        let staff_pitch = if !p.alive {
            std::f32::consts::FRAC_PI_2
        } else if p.channeling.is_some() {
            0.46
        } else if moving {
            0.24 * stride_s + 0.14
        } else {
            0.08
        };
        let (hx_off, hz_off) = rotate_xz_yaw(-0.31 * wiz_scale, 0.22 * wiz_scale, yaw);
        let hand_x = p.x + hx_off;
        let hand_y = if !p.alive { 0.14 } else { base_y + 0.50 * wiz_scale };
        let hand_z = p.y + hz_off;
        self.char_batches[CharModel::WizardStaff as usize].insts.push(PropInstance {
            pos_scale: [hand_x, hand_y, hand_z, wiz_scale],
            rot_emissive: [staff_pitch, yaw, 0.0, 0.0],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, hit_flash],
        });

        if p.self_frozen > 0.05 {
            // Encase the 3D wizard inside our translucent 3D cyan ice cube!
            self.ice_cube_insts.push(PropInstance {
                pos_scale: [p.x, 0.0, p.y, 1.04],
                rot_emissive: [0.0, yaw, 0.0, 0.45],
                tint: [0.74, 0.96, 1.0, 0.56],
                scale_xyz: [1.0, 1.15, 1.0, 0.0],
            });
        } else if p.alive {
            // Live queued-element volumetric glow locked directly onto the swinging/thrusting 3D staff orb tip `(0, 0.55, 0.12)`!
            let tip_ly = 0.55 * wiz_scale;
            let tip_lz = 0.12 * wiz_scale;
            let tip_y1 = tip_ly * staff_pitch.cos() - tip_lz * staff_pitch.sin();
            let tip_z1 = tip_ly * staff_pitch.sin() + tip_lz * staff_pitch.cos();
            let (tx_off, tz_off) = rotate_xz_yaw(0.0, tip_z1, yaw);
            let staff_x = hand_x + tx_off;
            let staff_y = hand_y + tip_y1;
            let staff_z = hand_z + tz_off;
            let pulse = 0.92 + 0.08 * (t * 8.5 + p.id as f32).sin();
            if let Some((col, boost)) = wizard_magic_glow(&p.queue, p.channeling) {
                let q_sz = 1.05 + boost * 0.45;
                self.glow_insts.push(make_glow_halo(
                    staff_x,
                    staff_y,
                    staff_z,
                    q_sz * pulse,
                    [col[0], col[1], col[2], (0.42 + boost * 0.16) * pulse],
                    0.85,
                    0.25,
                ));
                self.glow_insts.push(make_glow_pool(
                    p.x,
                    0.032,
                    p.y,
                    2.3 + boost * 0.65,
                    [col[0], col[1], col[2], (0.18 + boost * 0.08) * pulse],
                    0.0,
                ));
            } else {
                // Subtle warm personal lantern aura at the 3D staff crystal tip
                self.glow_insts.push(make_glow_halo(
                    staff_x,
                    staff_y,
                    staff_z,
                    0.95,
                    [0.72, 0.94, 1.0, 0.22 * pulse],
                    0.55,
                    0.0,
                ));
            }
        }

        // Pass 3: Projected 2D HUD overlays (overhead 3-element pips, ABOVE-head micro HP bar, aim reticle, names)
        if p.alive {
            if !p.queue.is_empty() {
                if let Some((hx, hy)) =
                    self.project_world_to_hud(Vec3::new(p.x, 1.56, p.y), virt_w, virt_h)
                {
                    let n = p.queue.len().min(3);
                    let spacing = 9.0;
                    let start_x = hx - ((n as f32 - 1.0) * spacing) * 0.5 - 4.0;
                    for (i, &el) in p.queue.iter().take(3).enumerate() {
                        let pip_sp = match el {
                            Element::Fire => SpriteId::PipFire,
                            Element::Ice => SpriteId::PipIce,
                            Element::Shock => SpriteId::PipShock,
                            Element::Shield => SpriteId::PipShield,
                        };
                        let bob = (t * 6.0 + i as f32 * 1.1).sin() * 1.0;
                        self.hud_insts.push(make_hud(
                            (start_x + i as f32 * spacing).round(),
                            (hy - 8.0 + bob).round(),
                            8.0,
                            8.0,
                            pip_sp,
                            [1.0; 4],
                        ));
                    }
                }
            }

            // Sleek micro HP bar ABOVE the wizard's head (below pips, NEVER underneath boots!)
            let is_damaged = p.hp < p.max_hp - 0.5;
            let has_ward = p.ward_hp > 0.5;
            if (is_damaged || has_ward) && p.max_hp > 0.0 {
                if let Some((hx, hy)) =
                    self.project_world_to_hud(Vec3::new(p.x, 1.32, p.y), virt_w, virt_h)
                {
                    let ratio = (p.hp / p.max_hp).clamp(0.0, 1.0);
                    let hp_col = if ratio > 0.60 {
                        [0.24, 0.90, 0.52, 1.0]
                    } else if ratio > 0.30 {
                        [0.98, 0.78, 0.24, 1.0]
                    } else {
                        [0.96, 0.26, 0.34, 1.0]
                    };
                    let bw = 20.0;
                    let bx = (hx - bw * 0.5).round();
                    let by = (hy - 3.0).round();
                    push_micro_hp_bar(&mut self.hud_insts, bx, by, bw, 3.0, ratio, hp_col);

                    if has_ward {
                        let ward_w = (bw * (p.ward_hp / 50.0).clamp(0.15, 1.0)).ceil();
                        let pulse = 0.84 + 0.16 * (t * 8.0).sin();
                        self.hud_insts.push(make_hud(
                            bx,
                            by - 2.0,
                            ward_w,
                            1.5,
                            SpriteId::WhitePixel,
                            [0.78, 0.44, 1.0, 0.96 * pulse],
                        ));
                    }
                }
            }

            if p.status_burn > 0.05 || p.status_wet > 0.05 || p.status_frozen > 0.05 {
                if let Some((hx, hy)) =
                    self.project_world_to_hud(Vec3::new(p.x + 0.52, 0.95, p.y), virt_w, virt_h)
                {
                    let mut st_x = hx.round();
                    let st_y = hy.round();
                    if p.status_burn > 0.05 {
                        self.hud_insts
                            .push(make_hud(st_x, st_y, 7.0, 7.0, SpriteId::StatusBurn, [1.0; 4]));
                        st_x += 7.0;
                    }
                    if p.status_wet > 0.05 {
                        self.hud_insts
                            .push(make_hud(st_x, st_y, 7.0, 7.0, SpriteId::StatusWet, [1.0; 4]));
                        st_x += 7.0;
                    }
                    if p.status_frozen > 0.05 {
                        self.hud_insts.push(make_hud(
                            st_x,
                            st_y,
                            7.0,
                            7.0,
                            SpriteId::StatusFrozen,
                            [1.0; 4],
                        ));
                    }
                }
            }

            if is_local {
                let aim = Vec2::new(p.aim_x, p.aim_y).normalize_or_zero();
                if aim.length_squared() > 0.1 {
                    // Subtle aim guide dots at 1.1 and 1.8 tiles along aim vector
                    for (dist, alpha) in [(1.10_f32, 0.42_f32), (1.80_f32, 0.62_f32)] {
                        let dot_w = Vec3::new(p.x + aim.x * dist, 0.12, p.y + aim.y * dist);
                        if let Some((dx, dy)) = self.project_world_to_hud(dot_w, virt_w, virt_h) {
                            if dx >= 6.0 && dx <= virt_w - 6.0 && dy >= 6.0 && dy <= virt_h - 6.0 {
                                self.hud_insts.push(make_hud(
                                    dx.round(),
                                    dy.round(),
                                    1.5,
                                    1.5,
                                    SpriteId::WhitePixel,
                                    [1.0, 0.92, 0.60, alpha],
                                ));
                            }
                        }
                    }

                    // Crisp outer aim crosshair pushed out to 2.55 tiles (clamped cleanly inside screen bounds)
                    let ret_world = Vec3::new(p.x + aim.x * 2.55, 0.12, p.y + aim.y * 2.55);
                    if let Some((rx, ry)) = self.project_world_to_hud(ret_world, virt_w, virt_h) {
                        let rx = rx.clamp(8.0, (virt_w - 8.0).max(8.0)).round();
                        let ry = ry.clamp(8.0, (virt_h - 8.0).max(8.0)).round();
                        let ret_col = [1.0, 0.92, 0.56, 0.88];
                        self.hud_insts
                            .push(make_hud(rx - 3.0, ry, 2.0, 1.0, SpriteId::WhitePixel, ret_col));
                        self.hud_insts
                            .push(make_hud(rx + 2.0, ry, 2.0, 1.0, SpriteId::WhitePixel, ret_col));
                        self.hud_insts
                            .push(make_hud(rx, ry - 3.0, 1.0, 2.0, SpriteId::WhitePixel, ret_col));
                        self.hud_insts
                            .push(make_hud(rx, ry + 2.0, 1.0, 2.0, SpriteId::WhitePixel, ret_col));
                    }
                }
            } else if !p.name.is_empty() {
                if let Some((hx, hy)) =
                    self.project_world_to_hud(Vec3::new(p.x, 1.72, p.y), virt_w, virt_h)
                {
                    push_pixel_text_centered(
                        &mut self.hud_insts,
                        &p.name,
                        hx.round(),
                        hy.round(),
                        0.75,
                        [0.86, 0.88, 0.96, 0.88],
                    );
                }
            }
        } else if let Some((hx, hy)) =
            self.project_world_to_hud(Vec3::new(p.x, 1.0, p.y), virt_w, virt_h)
        {
            push_pixel_text_centered(
                &mut self.hud_insts,
                "DOWN!",
                hx.round(),
                hy.round(),
                0.85,
                [1.0, 0.42, 0.48, 0.96],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_enemy_3d(
        &mut self,
        e: &EnemySnapshot,
        snap: &WorldSnapshot,
        focus_xz: Vec2,
        virt_w: f32,
        virt_h: f32,
        t: f32,
        dt: f32,
    ) {
        if e.hp <= 0.0 && e.kind != EnemyKind::TrainingDummy {
            return;
        }
        if (e.x - focus_xz.x).abs() > 19.0 || (e.y - focus_xz.y).abs() > 19.0 {
            return;
        }

        // Smooth 360-degree yaw facing `atan2(facing_x, facing_y)` (or velocity fallback; TrainingDummy faces camera!)
        let vel_len_sq = e.vx * e.vx + e.vy * e.vy;
        let face_len_sq = e.facing_x * e.facing_x + e.facing_y * e.facing_y;
        let target_yaw = if e.kind == EnemyKind::TrainingDummy {
            0.18 // subtly angled toward camera so bullseye reads clearly!
        } else if face_len_sq > 0.02 {
            e.facing_x.atan2(e.facing_y)
        } else if vel_len_sq > 0.04 {
            e.vx.atan2(e.vy)
        } else {
            0.0
        };
        let yaw_alpha = 1.0 - (-14.0 * dt).exp();
        let yaw = match self.enemy_yaw.get_mut(&e.id) {
            Some(cur) => {
                *cur = lerp_angle(*cur, target_yaw, yaw_alpha);
                *cur
            }
            None => {
                self.enemy_yaw.insert(e.id, target_yaw);
                target_yaw
            }
        };

        let moving = vel_len_sq > 0.08;
        let phase_seed = e.id as f32 * 1.73;
        let is_boss = e.kind == EnemyKind::ReliquaryLich;
        let hit_flash = e.hit_flash.clamp(0.0, 1.0);

        let (model, scale, y_lift, pitch_x, sh_w, sh_h, stride_hz) = match e.kind {
            EnemyKind::Skeleton => {
                let ph = t * 10.5 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.035 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.15 * hit_flash } else if moving { 0.08 } else { 0.0 };
                (CharModel::Skeleton, 1.04, step, p_x, 0.80, 0.60, 10.5_f32)
            }
            EnemyKind::OilGoblin => {
                let ph = t * 13.0 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.04 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.15 * hit_flash } else if moving { 0.10 } else { 0.0 };
                (CharModel::OilGoblin, 0.96, step, p_x, 0.76, 0.58, 13.0_f32)
            }
            EnemyKind::DreadKnight => {
                let ph = t * 6.5 + phase_seed;
                let step = if moving { (2.0 * ph).sin().abs() * 0.03 } else { 0.0 };
                let p_x = if hit_flash > 0.05 { -0.10 * hit_flash } else if moving { 0.07 } else { 0.0 };
                (CharModel::DreadKnight, 1.18, step, p_x, 1.06, 0.80, 6.5_f32)
            }
            EnemyKind::Necromancer => {
                let hover = 0.06 + 0.045 * (t * 2.8 + phase_seed).sin();
                let p_x = if hit_flash > 0.05 { -0.12 * hit_flash } else if e.channeling_raise.is_some() { 0.08 } else { 0.0 };
                (CharModel::Necromancer, 1.06, hover, p_x, 0.82, 0.62, 0.0)
            }
            EnemyKind::FrostWraith => {
                let hover = 0.22 + 0.08 * (t * 3.5 + phase_seed).sin();
                let p_x = if hit_flash > 0.05 { -0.12 * hit_flash } else if moving { 0.10 } else { 0.0 };
                (CharModel::FrostWraith, 1.08, hover, p_x, 0.74, 0.56, 0.0)
            }
            EnemyKind::ReliquaryLich => {
                let hover = 0.20 + 0.08 * (t * 2.4).sin();
                let p_x = if hit_flash > 0.05 { -0.12 * hit_flash } else { 0.0 };
                (CharModel::ReliquaryLich, 1.68, hover, p_x, 1.48, 1.12, 0.0)
            }
            EnemyKind::TrainingDummy => {
                let wobble = if hit_flash > 0.01 { -(t * 36.0).sin() * 0.22 * hit_flash } else { 0.0 };
                (CharModel::TrainingDummy, 1.02, 0.0, wobble, 0.78, 0.60, 0.0)
            }
            EnemyKind::FriendlySkull => {
                let hover = 0.36 + 0.08 * (t * 5.0 + phase_seed).sin();
                (CharModel::FriendlySkull, 0.92, hover, 0.0, 0.56, 0.44, 0.0)
            }
        };

        // Pure unlit dark ground contact shadow glued directly beneath every 3D mob!
        self.bb_blend.push(make_shadow(e.x, e.y, sh_w, sh_h, 0.88));

        // Necromancer glowing ritual circle & bone-staff violet glow!
        if e.kind == EnemyKind::Necromancer {
            let (ox, oz) = rotate_xz_yaw(-0.33 * scale, 0.25 * scale, yaw);
            let pulse = 0.82 + 0.18 * (t * 7.5 + phase_seed).sin();
            self.glow_insts.push(make_glow_halo(
                e.x + ox,
                y_lift + 1.34 * scale,
                e.y + oz,
                if e.channeling_raise.is_some() { 1.85 } else { 1.15 },
                [0.82, 0.40, 1.0, (if e.channeling_raise.is_some() { 0.68 } else { 0.38 }) * pulse],
                0.80,
                0.25,
            ));
            if e.channeling_raise.is_some() {
                self.bb_blend.push(make_flat_xz(
                    e.x,
                    0.036,
                    e.y,
                    1.45,
                    1.45,
                    t * 2.2,
                    SpriteId::RingCircle,
                    [0.34, 0.98, 0.58, 0.85 * pulse],
                    true,
                ));
                self.glow_insts.push(make_glow_pool(
                    e.x,
                    0.038,
                    e.y,
                    2.0,
                    [0.32, 0.96, 0.56, 0.28 * pulse],
                    0.65,
                ));
            }
        }

        // Oil-Pot Goblin live flickering flame + warm halo perched directly on its rotated 3D oil jug wick!
        if e.kind == EnemyKind::OilGoblin {
            let (jx, jz) = rotate_xz_yaw(0.0, 0.29 * scale, yaw);
            let fsp = if (((t * 10.0) as u32) ^ e.id) & 1 == 0 {
                SpriteId::OverlayFire0
            } else {
                SpriteId::OverlayFire1
            };
            self.bb_blend.push(make_upright(
                e.x + jx,
                y_lift + 0.64 * scale,
                e.y + jz,
                0.34,
                0.38,
                fsp,
                [1.0, 0.86, 0.44, 0.95],
                true,
                true,
                0.08,
            ));
            self.glow_insts.push(make_glow_torch(
                e.x + jx,
                y_lift + 0.78 * scale,
                e.y + jz,
                1.15,
                [1.0, 0.56, 0.16, 0.44],
            ));
        }

        // Friendly Skull live flame wreath + golden glow!
        if e.kind == EnemyKind::FriendlySkull {
            let fsp = if (((t * 12.0) as u32) ^ e.id) & 1 == 0 {
                SpriteId::OverlayFire0
            } else {
                SpriteId::OverlayFire1
            };
            self.bb_blend.push(make_upright(
                e.x,
                y_lift + 0.22,
                e.y - 0.04,
                0.56,
                0.62,
                fsp,
                [1.0, 0.80, 0.36, 0.82],
                true,
                true,
                0.08,
            ));
            self.glow_insts.push(make_glow_torch(
                e.x,
                y_lift + 0.36,
                e.y,
                1.35,
                [1.0, 0.62, 0.20, 0.42],
            ));
        }

        if e.ward_active {
            let pulse = 0.78 + 0.22 * (t * 7.5).sin();
            self.bb_blend.push(make_flat_xz(
                e.x,
                0.04,
                e.y,
                scale * 1.45,
                scale * 1.45,
                t * 1.2,
                SpriteId::RingCircle,
                [0.72, 0.36, 1.0, 0.88 * pulse],
                true,
            ));

            // Colossal Reliquary Lich: 3 orbiting glowing 3D crystal phylacteries while its ward is active!
            if is_boss {
                for k in 0..3 {
                    let ang = t * 1.85 + k as f32 * (std::f32::consts::TAU / 3.0);
                    let orbit_r = 1.18;
                    let px = e.x + ang.cos() * orbit_r;
                    let pz = e.y + ang.sin() * orbit_r;
                    let py = 1.42 + (t * 3.6 + k as f32 * 2.1).sin() * 0.14;
                    self.prism_insts.push(PropInstance {
                        pos_scale: [px, py, pz, 0.68],
                        rot_emissive: [0.20, -ang * 2.0, 0.0, 0.96],
                        tint: [0.46, 1.0, 0.74, 0.90],
                        scale_xyz: [1.0, 1.35, 1.0, 0.0],
                    });
                    self.glow_insts.push(make_glow_halo(
                        px,
                        py,
                        pz,
                        1.25,
                        [0.42, 0.98, 0.72, 0.52 * pulse],
                        0.82,
                        0.30,
                    ));
                }
            }
        }

        if let Some(bone_id) = e.channeling_raise {
            if let Some(bone) = snap.props.iter().find(|pr| pr.id == bone_id) {
                self.tethers.push((
                    Vec3::new(e.x, 0.95, e.y),
                    Vec3::new(bone.x, 0.18, bone.y),
                ));
            }
        }

        let mut tint = [1.0f32; 4];
        if e.status_frozen > 0.05 {
            tint = [0.64, 0.92, 1.0, 1.0];
        } else if e.status_burn > 0.05 {
            tint = [1.0, 0.72, 0.52, 1.0];
        } else if e.status_wet > 0.05 {
            tint = [0.76, 0.88, 1.0, 1.0];
        }

        let extra_emissive = match e.kind {
            EnemyKind::FrostWraith => 0.16,
            EnemyKind::FriendlySkull => 0.22,
            EnemyKind::ReliquaryLich => 0.10,
            _ => 0.0,
        };

        // Push the sculpted True 3D Mob / Boss miniature!
        self.char_batches[model as usize].insts.push(PropInstance {
            pos_scale: [e.x, y_lift, e.y, scale],
            rot_emissive: [pitch_x, yaw, 0.0, extra_emissive],
            tint,
            scale_xyz: [1.0, 1.0, 1.0, hit_flash],
        });

        // Articulated hip-pivoted 3D striding legs for walking mobs (Skeleton, OilGoblin, DreadKnight)!
        if let Some((hip_y, hip_sep, leg_scale_xz, leg_scale_y, leg_col)) = match e.kind {
            EnemyKind::Skeleton => Some((0.36, 0.10, 0.72, 1.0, [0.92, 0.89, 0.82])),
            EnemyKind::OilGoblin => Some((0.28, 0.11, 0.92, 0.78, [0.38, 0.62, 0.24])),
            EnemyKind::DreadKnight => Some((0.38, 0.14, 1.24, 1.06, [0.38, 0.42, 0.54])),
            _ => None,
        } {
            let leg_s = if moving { (t * stride_hz + phase_seed).sin() } else { 0.0 };
            let leg_tint = [
                leg_col[0] * tint[0],
                leg_col[1] * tint[1],
                leg_col[2] * tint[2],
                1.0,
            ];
            let left_x = yaw.cos();
            let left_z = -yaw.sin();
            for &(side_sign, swing) in &[(1.0_f32, -0.58 * leg_s), (-1.0_f32, 0.58 * leg_s)] {
                let lx = e.x + left_x * (side_sign * hip_sep * scale);
                let lz = e.y + left_z * (side_sign * hip_sep * scale);
                self.char_batches[CharModel::MobLeg as usize].insts.push(PropInstance {
                    pos_scale: [lx, y_lift + hip_y * scale, lz, scale],
                    rot_emissive: [swing, yaw, 0.0, 0.0],
                    tint: leg_tint,
                    scale_xyz: [leg_scale_xz, leg_scale_y, leg_scale_xz, hit_flash],
                });
            }
        }

        if is_boss {
            let pulse = 0.88 + 0.12 * (t * 5.0).sin();
            self.glow_insts.push(make_glow_halo(
                e.x,
                1.35 + y_lift,
                e.y,
                3.2,
                [0.42, 0.96, 0.72, 0.36 * pulse],
                0.45,
                0.55,
            ));
        }

        if !is_boss && e.max_hp > 0.0 && e.hp < e.max_hp {
            let bar_y = match e.kind {
                EnemyKind::DreadKnight => 1.62,
                EnemyKind::Necromancer | EnemyKind::FrostWraith => 1.52,
                _ => 1.34,
            };
            if let Some((hx, hy)) =
                self.project_world_to_hud(Vec3::new(e.x, bar_y + y_lift, e.y), virt_w, virt_h)
            {
                let ratio = (e.hp / e.max_hp).clamp(0.0, 1.0);
                let col = if e.kind == EnemyKind::FriendlySkull {
                    [1.0, 0.72, 0.28, 1.0]
                } else {
                    [0.94, 0.28, 0.34, 1.0]
                };
                push_micro_hp_bar(
                    &mut self.hud_insts,
                    (hx - 8.0).round(),
                    (hy - 4.0).round(),
                    16.0,
                    2.0,
                    ratio,
                    col,
                );
            }
        }
    }

    fn push_beam_3d(&mut self, beam: &BeamSegment, focus_xz: Vec2, t: f32) {
        if (beam.x1 - focus_xz.x).abs() > 22.0
            && (beam.x2 - focus_xz.x).abs() > 22.0
            && (beam.y1 - focus_xz.y).abs() > 22.0
            && (beam.y2 - focus_xz.y).abs() > 22.0
        {
            return;
        }
        let p1 = Vec3::new(beam.x1, 0.56, beam.y1);
        let p2 = Vec3::new(beam.x2, 0.56, beam.y2);
        let delta = p2 - p1;
        let len = delta.length();
        if len < 0.08 {
            return;
        }
        let dir = delta / len;
        let perp = Vec3::new(-dir.z, 0.0, dir.x);
        let base_w = beam.width.clamp(0.18, 0.65);

        match beam.kind {
            ChannelKind::ShockBeam => {
                // Multi-segment jagged 24Hz crackling lightning + secondary dancing forked arc!
                let segs = ((len / 0.55).ceil() as usize).clamp(4, 20);
                let step_seed = (t * 24.0).floor();
                let mut prev = p1;
                let mut prev_fork = p1;
                for i in 1..=segs {
                    let frac = i as f32 / segs as f32;
                    let base_pt = p1.lerp(p2, frac);
                    let mut pt = base_pt;
                    let mut fork_pt = base_pt;
                    if i < segs {
                        let jitter = ((i as f32 * 19.7 + step_seed * 7.3).sin()) * 0.34;
                        let jitter2 = ((i as f32 * 31.3 + step_seed * 11.1).cos()) * 0.46;
                        pt += perp * jitter;
                        fork_pt += perp * jitter2;
                    }
                    // Main crackling bolt: cyan halo -> bright gold -> white-hot plasma core
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, base_w * 1.45, [0.38, 0.90, 1.0, 0.62]);
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, base_w * 0.72, [1.0, 0.94, 0.34, 0.96]);
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, 0.11, [1.0, 1.0, 0.98, 1.0]);
                    // Secondary forked arc dancing alongside main bolt!
                    push_beam_segment_3d(&mut self.bb_blend, prev_fork, fork_pt, base_w * 0.42, [0.56, 0.96, 1.0, 0.78]);
                    push_beam_segment_3d(&mut self.bb_blend, prev_fork, fork_pt, 0.06, [1.0, 1.0, 0.95, 0.92]);
                    prev = pt;
                    prev_fork = fork_pt;
                }
                for pt in [p1, p2] {
                    self.bb_blend.push(make_upright(
                        pt.x,
                        pt.y - 0.38,
                        pt.z,
                        0.78,
                        0.78,
                        SpriteId::SparkStar,
                        [1.0, 0.96, 0.45, 0.98],
                        true,
                        true,
                        0.04,
                    ));
                    self.glow_insts.push(make_glow_halo(
                        pt.x,
                        pt.y,
                        pt.z,
                        2.15,
                        [1.0, 0.95, 0.38, 0.64],
                        0.90,
                        0.38,
                    ));
                }
                let mid = (p1 + p2) * 0.5;
                self.glow_insts.push(make_glow_pool(
                    mid.x,
                    0.04,
                    mid.z,
                    3.0,
                    [0.48, 0.92, 1.0, 0.28],
                    0.0,
                ));
            }
            ChannelKind::CryoBeam => {
                // Shimmering crystalline frost beam + 24Hz icy zig-zag filament + orbiting frost stars
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, base_w * 1.65, [0.30, 0.84, 1.0, 0.52]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, base_w * 0.80, [0.74, 0.97, 1.0, 0.94]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, 0.12, [0.98, 1.0, 1.0, 1.0]);
                let segs = ((len / 0.75).ceil() as usize).clamp(3, 14);
                let step_seed = (t * 24.0).floor();
                let mut prev = p1;
                for i in 1..=segs {
                    let frac = i as f32 / segs as f32;
                    let mut pt = p1.lerp(p2, frac);
                    if i < segs {
                        pt += perp * ((i as f32 * 13.1 + step_seed * 4.7).sin() * 0.18);
                    }
                    push_beam_segment_3d(&mut self.bb_blend, prev, pt, 0.08, [0.90, 0.99, 1.0, 0.85]);
                    prev = pt;
                }
                for pt in [p1, (p1 + p2) * 0.5, p2] {
                    self.glow_insts.push(make_glow_halo(
                        pt.x,
                        pt.y,
                        pt.z,
                        1.75,
                        [0.42, 0.94, 1.0, 0.48],
                        0.76,
                        0.25,
                    ));
                }
                let glints = ((len / 0.95) as usize).clamp(2, 12);
                for i in 0..glints {
                    let frac = ((i as f32 / glints as f32) + (t * 2.2).fract()).fract();
                    let pt = p1.lerp(p2, frac);
                    self.bb_blend.push(make_upright(
                        pt.x,
                        pt.y - 0.24,
                        pt.z,
                        0.50,
                        0.50,
                        SpriteId::SparkStar,
                        [0.88, 0.99, 1.0, 0.95],
                        true,
                        true,
                        0.04,
                    ));
                }
            }
            ChannelKind::Flamethrower => {
                // Roaring wide expanding 3D volumetric flamethrower cone!
                // 1. Hot yellow-white plasma core ribbon shooting from staff tip
                push_beam_segment_3d(&mut self.bb_blend, p1, p1.lerp(p2, 0.65), 0.24, [1.0, 0.96, 0.56, 0.82]);
                push_beam_segment_3d(&mut self.bb_blend, p1, p2, 0.52, [1.0, 0.54, 0.14, 0.42]);

                // 2. Dense fanning volumetric fire sprites across expanding cone width
                let puffs = ((len / 0.38).ceil() as usize).clamp(6, 20);
                for i in 0..puffs {
                    let frac = i as f32 / puffs.max(1) as f32;
                    let cone_w = 0.12 + frac * 0.85;
                    let wave = (t * 20.0 + i as f32 * 1.9).sin() * cone_w * 0.55;
                    let pt = p1.lerp(p2, frac) + perp * wave;
                    let d = 0.48 + frac * 1.38;
                    let col = if frac < 0.30 {
                        [1.0, 0.96, 0.48, 0.95]
                    } else if frac < 0.68 {
                        [1.0, 0.58, 0.16, 0.88]
                    } else {
                        [0.92, 0.24, 0.10, 0.72]
                    };
                    let sp = if (i + ((t * 14.0) as usize)) & 1 == 0 {
                        SpriteId::OverlayFire0
                    } else {
                        SpriteId::SoftCircle
                    };
                    self.bb_blend.push(make_upright(
                        pt.x,
                        (pt.y - d * 0.38).max(0.05),
                        pt.z,
                        d,
                        d,
                        sp,
                        col,
                        true,
                        true,
                        0.04,
                    ));
                }

                // 3. Expanding layered additive volumetric fire halos + warm ground bloom along cone!
                for k in 0..6 {
                    let frac = (k as f32 + 0.35) / 6.0;
                    let pt = p1.lerp(p2, frac);
                    let halo_sz = 1.05 + frac * 2.15;
                    let col = if frac < 0.4 {
                        [1.0, 0.72, 0.22, 0.56]
                    } else {
                        [1.0, 0.42, 0.12, 0.48]
                    };
                    self.glow_insts.push(make_glow_torch(pt.x, 0.56 + frac * 0.18, pt.z, halo_sz, col));
                }
                let mid = p1.lerp(p2, 0.55);
                self.glow_insts.push(make_glow_pool(
                    mid.x,
                    0.04,
                    mid.z,
                    3.6,
                    [1.0, 0.46, 0.12, 0.34],
                    0.0,
                ));
            }
        }
    }

    /// Binding-of-Isaac style crisp top-right corner minimap with strict Fog-of-War
    /// (ONLY `discovered == true` rooms are drawn; respecting iOS standalone safe-area insets!).
    fn push_corner_minimap(&mut self, snap: &WorldSnapshot, virt_w: f32, virt_h: f32, t: f32) {
        if snap.map.rooms.is_empty() {
            return;
        }

        // Strict Fog-of-War: compute bounds and draw ONLY rooms with `discovered == true`
        // (never leaking undiscovered wings or `RoomKind::SecretRoom` before discovery!).
        let Some((view_min_x, view_min_y, span_x, span_y)) =
            minimap_discovered_bounds(&snap.map.rooms)
        else {
            return;
        };

        let (safe_top_hud, safe_right_hud) =
            safe_top_right_hud(self.safe_insets, self.config.width, self.config.height, virt_w, virt_h);
        let panel_w = if virt_w < 260.0 { 52.0 } else { 64.0 };
        let panel_h = if virt_w < 260.0 { 38.0 } else { 44.0 };
        let px = (virt_w - safe_right_hud - panel_w - 6.0).max(4.0).round();
        let py = (safe_top_hud + 6.0).round();

        self.hud_insts.push(make_hud(
            px - 1.0,
            py - 1.0,
            panel_w + 2.0,
            panel_h + 2.0,
            SpriteId::WhitePixel,
            [0.32, 0.26, 0.48, 0.92],
        ));
        self.hud_insts.push(make_hud(
            px,
            py,
            panel_w,
            panel_h,
            SpriteId::WhitePixel,
            [0.06, 0.05, 0.12, 0.84],
        ));

        let pad = 4.0;
        let scale = ((panel_w - pad * 2.0) / span_x).min((panel_h - pad * 2.0) / span_y);
        let used_w = span_x * scale;
        let used_h = span_y * scale;
        let ox = px + (panel_w - used_w) * 0.5;
        let oy = py + (panel_h - used_h) * 0.5;

        let active_pulse = 0.72 + 0.28 * (t * 6.0).sin();

        for r in &snap.map.rooms {
            if !minimap_room_visible(r) {
                continue;
            }
            let is_active = r.id == snap.map.active_room_id;

            let rx = (ox + (r.x as f32 - view_min_x) * scale).round();
            let ry = (oy + (r.y as f32 - view_min_y) * scale).round();
            let rw = (r.w as f32 * scale - 1.0).max(4.0).round();
            let rh = (r.h as f32 * scale - 1.0).max(4.0).round();

            let fill = match r.kind {
                RoomKind::Hub => [0.46, 0.42, 0.62, 0.92],
                RoomKind::Combat => {
                    if r.cleared {
                        [0.30, 0.34, 0.52, 0.90]
                    } else {
                        [0.52, 0.30, 0.44, 0.92]
                    }
                }
                RoomKind::Puzzle => [0.24, 0.56, 0.68, 0.92],
                RoomKind::RelicSide => [0.84, 0.64, 0.24, 0.94],
                RoomKind::SecretRoom => [0.76, 0.44, 0.96, 0.94],
                RoomKind::BossSanctum => [0.74, 0.20, 0.34, 0.96],
            };

            if is_active {
                self.hud_insts.push(make_hud(
                    rx - 1.0,
                    ry - 1.0,
                    rw + 2.0,
                    rh + 2.0,
                    SpriteId::WhitePixel,
                    [1.0, 0.92, 0.58, active_pulse],
                ));
            }
            self.hud_insts
                .push(make_hud(rx, ry, rw, rh, SpriteId::WhitePixel, fill));

            if r.kind == RoomKind::BossSanctum && rw >= 6.0 && rh >= 6.0 {
                self.hud_insts.push(make_hud(
                    (rx + rw * 0.5 - 3.0).round(),
                    (ry + rh * 0.5 - 3.0).round(),
                    6.0,
                    6.0,
                    SpriteId::IconCrown,
                    [1.0; 4],
                ));
            }
        }

        for p in &snap.players {
            if !p.alive {
                continue;
            }
            let (pri, _) = p.robe.palette();
            let mx = (ox + (p.x - view_min_x) * scale)
                .round()
                .clamp(px + 1.0, px + panel_w - 3.0);
            let my = (oy + (p.y - view_min_y) * scale)
                .round()
                .clamp(py + 1.0, py + panel_h - 3.0);
            self.hud_insts.push(make_hud(
                mx,
                my,
                2.0,
                2.0,
                SpriteId::WhitePixel,
                [
                    (pri[0] as f32 / 255.0).max(0.35),
                    (pri[1] as f32 / 255.0).max(0.35),
                    (pri[2] as f32 / 255.0).max(0.35),
                    1.0,
                ],
            ));
        }

        if let Some(active) = snap
            .map
            .rooms
            .iter()
            .find(|r| r.id == snap.map.active_room_id && minimap_room_visible(r))
        {
            if !active.label.is_empty() {
                let scale = 0.70_f32;
                let char_count = active.label.chars().count();
                let glyph_w = (5.0 * scale).max(3.0);
                let advance = (6.0 * scale).max(4.0);
                let text_w = char_count as f32 * advance - (advance - glyph_w);
                let max_cx = (virt_w - safe_right_hud - 4.0 - text_w * 0.5).max(text_w * 0.5 + 4.0);
                let label_cx = (px + panel_w * 0.5).min(max_cx).round();
                push_pixel_text_centered(
                    &mut self.hud_insts,
                    &active.label,
                    label_cx,
                    py + panel_h + 3.0,
                    scale,
                    [0.86, 0.84, 0.96, 0.92],
                );
            }
        }
    }

    /// Collect up to 12 dynamic 3D point lights (linear RGB + smooth cap fade-in, max 4 shadow-casting)
    /// & 24 XZ occluders for both main HDR and planar-reflection `Scene3DUniform`s, smoothly blending
    /// per-chamber atmospheric mood!
    #[allow(clippy::too_many_arguments)]
    fn build_scene_uniforms(
        &mut self,
        snap: &WorldSnapshot,
        cam_pos: Vec3,
        cam_fwd: Vec3,
        focus_xz: Vec2,
        main_vp: Mat4,
        refl_vp: Mat4,
        t: f32,
        dt: f32,
    ) -> (Scene3DUniform, Scene3DUniform) {
        self.light_candidates.clear();
        let light_candidates = &mut self.light_candidates;

        let mut push_light = |x: f32,
                              y: f32,
                              z: f32,
                              radius: f32,
                              intensity: f32,
                              color_srgb: [f32; 3],
                              casts_shadows: bool,
                              priority_bias: f32| {
            let d = Vec2::new(x, z).distance(focus_xz);
            let max_d = radius + 16.0;
            if d >= max_d {
                return;
            }
            // Smooth continuous distance fade near culling boundary (prevents pop-in on camera pan)
            let edge_t = ((max_d - d) / 3.5).clamp(0.0, 1.0);
            let dist_fade = edge_t * edge_t * (3.0 - 2.0 * edge_t);
            // Convert sRGB jewel light color to linear radiance (calibrated for Khronos PBR Neutral)
            let lin = srgb_to_linear_rgb(color_srgb);
            let lin_gain = intensity * 1.65 * dist_fade;
            light_candidates.push((
                d + priority_bias,
                GpuLight3D {
                    pos_radius: [x, y, z, radius],
                    color_kind: [
                        lin[0] * lin_gain,
                        lin[1] * lin_gain,
                        lin[2] * lin_gain,
                        if casts_shadows { 1.0 } else { 0.0 },
                    ],
                },
            ));
        };

        for p in &snap.players {
            if !p.alive {
                continue;
            }
            let (col, rad, inten) = if let Some((mcol, boost)) =
                wizard_magic_glow(&p.queue, p.channeling)
            {
                let hum = 1.0 + 0.05 * (t * 9.0 + p.id as f32).sin();
                (mcol, (7.6 + boost * 0.85) * hum, (1.35 + boost * 0.24) * hum)
            } else {
                ([0.96, 0.84, 0.66], 6.8, 1.10)
            };
            push_light(p.x, 1.18, p.y, rad, inten, col, true, -20.0);
        }

        for prop in &snap.props {
            match prop.kind {
                PropKind::Torch => {
                    let flick = torch_flicker(t, prop.id);
                    let r_mod = 1.0 + 0.11 * flick;
                    let i_mod = 1.0 + 0.15 * flick;
                    push_light(
                        prop.x,
                        1.18,
                        prop.y,
                        8.9 * r_mod,
                        1.58 * i_mod,
                        [1.0, 0.62, 0.22],
                        true,
                        -12.0,
                    );
                }
                PropKind::MoltenBell => {
                    let pulse = 1.0 + 0.15 * (t * 11.0).sin();
                    push_light(
                        prop.x,
                        1.15,
                        prop.y,
                        9.6 * pulse,
                        1.72,
                        [1.0, 0.48, 0.14],
                        true,
                        -15.0,
                    );
                }
                PropKind::GlassPrism => {
                    let boost = 0.86 + prop.charge.clamp(0.0, 1.5) * 0.78;
                    push_light(
                        prop.x,
                        0.88,
                        prop.y,
                        5.6 + prop.charge * 2.6,
                        boost,
                        [0.42, 0.94, 1.0],
                        false,
                        -4.0,
                    );
                }
                PropKind::ShieldDome => {
                    if prop.charge > 0.5 {
                        push_light(prop.x, 1.05, prop.y, 7.6, 1.42, [0.42, 0.94, 1.0], false, -8.0);
                    } else {
                        push_light(prop.x, 0.95, prop.y, 6.5, 1.15, [0.76, 0.40, 1.0], false, -5.0);
                    }
                }
                PropKind::ShieldMonolith => {
                    if prop.heat > 0.5 {
                        let pulse = 0.9 + 0.15 * (t * 10.0 + prop.id as f32).sin();
                        push_light(prop.x, 0.75, prop.y, 5.8 * pulse, 1.38, [1.0, 0.42, 0.12], false, -7.0);
                    } else if prop.charge > 0.5 {
                        push_light(prop.x, 1.15, prop.y, 7.4, 1.42, [0.44, 0.94, 1.0], false, -8.0);
                    }
                }
                PropKind::RelicPickup => {
                    push_light(prop.x, 0.85, prop.y, 5.8, 1.24, [1.0, 0.84, 0.34], false, -6.0);
                }
                _ => {}
            }
        }

        for proj in &snap.projectiles {
            match proj.kind {
                ProjectileKind::MeteorShadow => {
                    let meteor_y = (proj.ttl / 0.85).clamp(0.0, 1.25) * 11.5;
                    push_light(proj.x, (meteor_y + 0.8).min(5.0), proj.y, 9.5, 1.75, [1.0, 0.48, 0.14], true, -16.0);
                }
                ProjectileKind::Fireball => {
                    push_light(proj.x, 0.75, proj.y, 6.4, 1.35, [1.0, 0.50, 0.16], true, -8.0);
                }
                ProjectileKind::StormShard => {
                    push_light(proj.x, 0.75, proj.y, 5.0, 1.10, [1.0, 0.94, 0.38], false, -6.0);
                }
                ProjectileKind::Icicle => {
                    push_light(proj.x, 0.75, proj.y, 4.0, 0.78, [0.42, 0.90, 1.0], false, 0.0);
                }
                ProjectileKind::LichOrb => {
                    push_light(proj.x, 0.80, proj.y, 5.4, 1.10, [0.44, 0.96, 0.62], false, -7.0);
                }
                _ => {}
            }
        }

        for beam in &snap.beams {
            let mx = (beam.x1 + beam.x2) * 0.5;
            let mz = (beam.y1 + beam.y2) * 0.5;
            let (col, rad) = match beam.kind {
                ChannelKind::ShockBeam => ([1.0, 0.94, 0.42], 7.4),
                ChannelKind::CryoBeam => ([0.44, 0.92, 1.0], 6.6),
                ChannelKind::Flamethrower => ([1.0, 0.54, 0.18], 7.8),
            };
            push_light(mx, 0.85, mz, rad, 1.25, col, false, -10.0);
        }

        for sing in &snap.singularities {
            push_light(sing.x, 0.75, sing.y, 6.6, 1.15, [0.72, 0.34, 1.0], false, -9.0);
        }

        for e in &snap.enemies {
            if e.hp <= 0.0 {
                continue;
            }
            if e.kind == EnemyKind::ReliquaryLich {
                push_light(e.x, 1.25, e.y, 8.6, 1.22, [0.58, 0.92, 0.76], true, -14.0);
            } else if e.kind == EnemyKind::FriendlySkull {
                push_light(e.x, 0.85, e.y, 4.2, 0.88, [1.0, 0.62, 0.24], false, -1.0);
            }
        }

        self.light_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut lights = [GpuLight3D {
            pos_radius: [0.0; 4],
            color_kind: [0.0; 4],
        }; MAX_LIGHTS];
        let light_count = self.light_candidates.len().min(MAX_LIGHTS);
        // Smooth fade-in/out near the 12-light cutoff so torches & spells NEVER abruptly pop!
        let cutoff_score = self.light_candidates.get(MAX_LIGHTS).map(|c| c.0);
        let mut shadow_casters = 0usize;
        for (i, &(score, mut l)) in self.light_candidates.iter().take(light_count).enumerate() {
            let cap_fade = compute_light_cap_fade(score, cutoff_score);
            l.color_kind[0] *= cap_fade;
            l.color_kind[1] *= cap_fade;
            l.color_kind[2] *= cap_fade;
            if l.color_kind[3] > 0.5 {
                if shadow_casters < MAX_SHADOW_LIGHTS {
                    shadow_casters += 1;
                } else {
                    l.color_kind[3] = 0.0;
                }
            }
            lights[i] = l;
        }

        // Gather up to 24 nearest XZ shadow occluders (dynamic boulders/pillars + cached walls)
        self.occ_candidates.clear();
        let occ_rad = 15.0_f32;
        for prop in &snap.props {
            if !matches!(
                prop.kind,
                PropKind::StoneBoulder
                    | PropKind::GlassPrism
                    | PropKind::ShieldMonolith
                    | PropKind::IceWall
            ) {
                continue;
            }
            let d = Vec2::new(prop.x, prop.y).distance(focus_xz);
            if d > occ_rad {
                continue;
            }
            let half = (prop.radius * 0.80).clamp(0.28, 0.45);
            self.occ_candidates
                .push((d - 12.0, [prop.x - half, prop.y, prop.x + half, prop.y]));
            self.occ_candidates
                .push((d - 11.9, [prop.x, prop.y - half, prop.x, prop.y + half]));
        }

        for &seg in &self.cached_wall_occluders {
            let mid = Vec2::new((seg[0] + seg[2]) * 0.5, (seg[1] + seg[3]) * 0.5);
            let d = mid.distance(focus_xz);
            if d > occ_rad + 6.0 {
                continue;
            }
            self.occ_candidates.push((d, seg));
        }

        self.occ_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut occluders = [[0.0f32; 4]; MAX_OCCLUDERS];
        let occ_count = self.occ_candidates.len().min(MAX_OCCLUDERS);
        for (i, &(_, seg)) in self.occ_candidates.iter().take(occ_count).enumerate() {
            occluders[i] = seg;
        }

        // Smooth per-chamber atmospheric color mood (converted to calibrated linear ambient!)
        let target_ambient = room_ambient_mood(snap);
        let amb_alpha = 1.0 - (-3.0 * dt).exp();
        self.current_ambient = self.current_ambient.lerp(target_ambient, amb_alpha);
        let amb_lin = srgb_to_linear_rgb([
            self.current_ambient.x,
            self.current_ambient.y,
            self.current_ambient.z,
        ]);
        let ambient_hdr = [
            amb_lin[0] * 3.8 + 0.045,
            amb_lin[1] * 3.8 + 0.040,
            amb_lin[2] * 3.8 + 0.065,
            self.hdr_scale,
        ];

        let main_uni = Scene3DUniform {
            view_proj: main_vp.to_cols_array_2d(),
            camera_pos_time: [cam_pos.x, cam_pos.y, cam_pos.z, t],
            ambient_hdr,
            cam_fwd_inv_hdr: [cam_fwd.x, cam_fwd.y, cam_fwd.z, self.inv_hdr_scale],
            counts_flags: [
                light_count as f32,
                occ_count as f32,
                self.particles.impact_flash,
                0.0,
            ],
            lights,
            occluders,
        };

        let mut refl_uni = main_uni;
        refl_uni.view_proj = refl_vp.to_cols_array_2d();
        refl_uni.counts_flags[3] = 1.0; // clip geometry below water surface & output coverage in `.a`

        (main_uni, refl_uni)
    }
}

#[inline]
fn draw_instanced_mesh<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    mesh: &'a GpuMesh,
    inst_buf: &'a wgpu::Buffer,
    count: u32,
) {
    if count == 0 || mesh.index_count == 0 {
        return;
    }
    pass.set_vertex_buffer(0, mesh.vb.slice(..));
    pass.set_vertex_buffer(1, inst_buf.slice(..));
    pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..mesh.index_count, 0, 0..count);
}

/// Fixed pixel-budget (`~96,000` virtual pixels) aspect-matched virtual HUD resolution!
/// Preserves crisp square pixels on BOTH iPhone portrait (~`212x456`) and desktop landscape (~`412x232`).
pub fn compute_virtual_size(width: u32, height: u32) -> (u32, u32) {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let raw_w = (TARGET_VIRTUAL_PIXELS * aspect).sqrt();
    let raw_h = (TARGET_VIRTUAL_PIXELS / aspect).sqrt();
    let vw = (((raw_w / 4.0).round() as u32) * 4).clamp(160, 640);
    let vh = (((raw_h / 4.0).round() as u32) * 4).clamp(160, 640);
    (vw, vh)
}

/// Low internal 3D HDR resolution (t3ssel8r texel-density unification):
/// targets `~320–400px` vertical height scaled by aspect ratio (`640×360` at 16:9, `640×296` on
/// iPhone landscape, `184×400` on iPhone portrait), strictly within `240..=480` vertical height
/// (when swapchain permits) and clamped safely to swapchain dimensions.
pub fn compute_hdr_size(swap_w: u32, swap_h: u32) -> (u32, u32) {
    let sw = swap_w.max(1);
    let sh = swap_h.max(1);
    let aspect = sw as f32 / sh as f32;
    let (raw_w, raw_h) = if aspect >= 1.0 {
        let mut h = 360.0_f32;
        let mut w = (h * aspect).round();
        if w > 640.0 {
            w = 640.0;
            h = (w / aspect).clamp(240.0, 480.0);
        }
        (w, h)
    } else {
        let h = 400.0_f32;
        let w = (h * aspect).max(160.0);
        (w, h)
    };
    let even = |v: f32| -> u32 { (((v / 2.0).round() as u32) * 2).max(2) };
    let max_h = sh.min(480);
    let min_h = sh.min(240);
    let hdr_h = even(raw_h).clamp(min_h, max_h).max(1);
    let hdr_w = even(raw_w).min(sw).max(1);
    (hdr_w, hdr_h)
}

#[allow(clippy::too_many_arguments)]
fn create_render_targets(
    device: &wgpu::Device,
    swap_w: u32,
    swap_h: u32,
    hdr_format: wgpu::TextureFormat,
    hdr_scale: f32,
    inv_hdr_scale: f32,
    atlas_view: &wgpu::TextureView,
    nearest_sampler: &wgpu::Sampler,
    linear_sampler: &wgpu::Sampler,
    uniform_bgl: &wgpu::BindGroupLayout,
    single_tex_bgl: &wgpu::BindGroupLayout,
    dual_tex_bgl: &wgpu::BindGroupLayout,
    composite_tex_bgl: &wgpu::BindGroupLayout,
) -> RenderTargets {
    let sw = swap_w.max(1);
    let sh = swap_h.max(1);
    let (virt_w, virt_h) = compute_virtual_size(sw, sh);
    let (hdr_w, hdr_h) = compute_hdr_size(sw, sh);
    let rw = (hdr_w / 2).max(1);
    let rh = (hdr_h / 2).max(1);

    let make_depth = |label: &str, w: u32, h: u32| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };

    let make_hdr_tex = |label: &str, w: u32, h: u32| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: hdr_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };

    let make_single_bg = |label: &str, view: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: single_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
            ],
        })
    };

    let make_dual_bg = |label: &str, v0: &wgpu::TextureView, v1: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: dual_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(v0),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(v1),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
            ],
        })
    };

    let make_uni_bg = |label: &str, bytes: &[u8]| {
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            }],
        });
        (buf, bg)
    };

    let (hdr_tex, hdr_view) = make_hdr_tex("gaem-hdr-scene", hdr_w, hdr_h);
    let (hdr_depth_tex, hdr_depth_view) = make_depth("gaem-hdr-depth", hdr_w, hdr_h);
    let (refl_tex, refl_view) = make_hdr_tex("gaem-refl-hdr", rw, rh);
    let (refl_depth_tex, refl_depth_view) = make_depth("gaem-refl-depth", rw, rh);

    let water_tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaem-water-tex-bg"),
        layout: dual_tex_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(atlas_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(nearest_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&refl_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });

    let hdr_single_bg = make_single_bg("gaem-hdr-single-bg", &hdr_view);

    let extract_uni = PostUniform {
        texel_hdr: [1.0 / hdr_w as f32, 1.0 / hdr_h as f32, hdr_scale, inv_hdr_scale],
        params: [1.0, 0.35, 1.0, 0.0],
    };
    let (extract_uni_buf, extract_uni_bg) =
        make_uni_bg("gaem-bloom-extract-uni", bytemuck::bytes_of(&extract_uni));

    let dof_uni = PostUniform {
        texel_hdr: [1.0 / hdr_w as f32, 1.0 / hdr_h as f32, hdr_scale, inv_hdr_scale],
        params: [0.0, 0.0, 1.20, 0.0],
    };
    let (dof_uni_buf, dof_uni_bg) =
        make_uni_bg("gaem-dof-blur-uni", bytemuck::bytes_of(&dof_uni));

    let (dof_blur_tex, dof_blur_view) = make_hdr_tex("gaem-dof-blur", rw, rh);

    // 4-level Kawase Downsample Pyramid: 1/2, 1/4, 1/8, 1/16
    let d_dims = [
        ((hdr_w / 2).max(1), (hdr_h / 2).max(1)),
        ((hdr_w / 4).max(1), (hdr_h / 4).max(1)),
        ((hdr_w / 8).max(1), (hdr_h / 8).max(1)),
        ((hdr_w / 16).max(1), (hdr_h / 16).max(1)),
    ];
    let (bd0, bdv0) = make_hdr_tex("gaem-bloom-down-0", d_dims[0].0, d_dims[0].1);
    let (bd1, bdv1) = make_hdr_tex("gaem-bloom-down-1", d_dims[1].0, d_dims[1].1);
    let (bd2, bdv2) = make_hdr_tex("gaem-bloom-down-2", d_dims[2].0, d_dims[2].1);
    let (bd3, bdv3) = make_hdr_tex("gaem-bloom-down-3", d_dims[3].0, d_dims[3].1);
    let bloom_down_tex = [bd0, bd1, bd2, bd3];
    let bloom_down_view = [bdv0, bdv1, bdv2, bdv3];

    // 4-level Kawase Upsample Pyramid: 1/8 (+down2), 1/4 (+down1), 1/2 (+down0), 1/1 (final tent)
    let (bu0, buv0) = make_hdr_tex("gaem-bloom-up-0", d_dims[2].0, d_dims[2].1);
    let (bu1, buv1) = make_hdr_tex("gaem-bloom-up-1", d_dims[1].0, d_dims[1].1);
    let (bu2, buv2) = make_hdr_tex("gaem-bloom-up-2", d_dims[0].0, d_dims[0].1);
    let (bu3, buv3) = make_hdr_tex("gaem-bloom-up-3", hdr_w, hdr_h);
    let bloom_up_tex = [bu0, bu1, bu2, bu3];
    let bloom_up_view = [buv0, buv1, buv2, buv3];

    let (du0, dubg0) = make_uni_bg(
        "gaem-kawase-down-uni-0",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[0].0 as f32, 0.5 / d_dims[0].1 as f32, 1.0, 0.0],
        }),
    );
    let (du1, dubg1) = make_uni_bg(
        "gaem-kawase-down-uni-1",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[1].0 as f32, 0.5 / d_dims[1].1 as f32, 1.0, 0.0],
        }),
    );
    let (du2, dubg2) = make_uni_bg(
        "gaem-kawase-down-uni-2",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[2].0 as f32, 0.5 / d_dims[2].1 as f32, 1.0, 0.0],
        }),
    );
    let down_uni_buf = [du0, du1, du2];
    let down_uni_bg = [dubg0, dubg1, dubg2];
    let down_tex_bg = [
        make_dual_bg("gaem-kawase-down-bg-0", &bloom_down_view[0], &bloom_down_view[0]),
        make_dual_bg("gaem-kawase-down-bg-1", &bloom_down_view[1], &bloom_down_view[1]),
        make_dual_bg("gaem-kawase-down-bg-2", &bloom_down_view[2], &bloom_down_view[2]),
    ];

    let (uu0, uubg0) = make_uni_bg(
        "gaem-kawase-up-uni-0",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[3].0 as f32, 0.5 / d_dims[3].1 as f32, 1.0, 0.85],
        }),
    );
    let (uu1, uubg1) = make_uni_bg(
        "gaem-kawase-up-uni-1",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[2].0 as f32, 0.5 / d_dims[2].1 as f32, 1.0, 0.85],
        }),
    );
    let (uu2, uubg2) = make_uni_bg(
        "gaem-kawase-up-uni-2",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[1].0 as f32, 0.5 / d_dims[1].1 as f32, 1.0, 0.85],
        }),
    );
    let (uu3, uubg3) = make_uni_bg(
        "gaem-kawase-up-uni-3",
        bytemuck::bytes_of(&KawaseUniform {
            step_params: [0.5 / d_dims[0].0 as f32, 0.5 / d_dims[0].1 as f32, 1.0, 0.0],
        }),
    );
    let up_uni_buf = [uu0, uu1, uu2, uu3];
    let up_uni_bg = [uubg0, uubg1, uubg2, uubg3];
    let up_tex_bg = [
        make_dual_bg("gaem-kawase-up-bg-0", &bloom_down_view[3], &bloom_down_view[2]),
        make_dual_bg("gaem-kawase-up-bg-1", &bloom_up_view[0], &bloom_down_view[1]),
        make_dual_bg("gaem-kawase-up-bg-2", &bloom_up_view[1], &bloom_down_view[0]),
        make_dual_bg("gaem-kawase-up-bg-3", &bloom_up_view[2], &bloom_up_view[2]),
    ];

    let composite_tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaem-composite-tex-bg"),
        layout: composite_tex_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&bloom_up_view[3]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&dof_blur_view),
            },
        ],
    });

    RenderTargets {
        swap_w: sw,
        swap_h: sh,
        virt_w,
        virt_h,
        hdr_w,
        hdr_h,
        _hdr_tex: hdr_tex,
        hdr_view,
        _hdr_depth_tex: hdr_depth_tex,
        hdr_depth_view,
        _refl_tex: refl_tex,
        refl_view,
        _refl_depth_tex: refl_depth_tex,
        refl_depth_view,
        water_tex_bg,
        hdr_single_bg,
        _extract_uni_buf: extract_uni_buf,
        extract_uni_bg,
        _dof_uni_buf: dof_uni_buf,
        dof_uni_bg,
        _dof_blur_tex: dof_blur_tex,
        dof_blur_view,
        _bloom_down_tex: bloom_down_tex,
        bloom_down_view,
        _bloom_up_tex: bloom_up_tex,
        bloom_up_view,
        _down_uni_buf: down_uni_buf,
        down_uni_bg,
        down_tex_bg,
        _up_uni_buf: up_uni_buf,
        up_uni_bg,
        up_tex_bg,
        composite_tex_bg,
    }
}

/// Piecewise-accurate sRGB -> linear decode for CPU-side light & ambient colors.
#[inline]
fn srgb_to_linear_ch(c: f32) -> f32 {
    let clamped = c.max(0.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_to_linear_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear_ch(rgb[0]),
        srgb_to_linear_ch(rgb[1]),
        srgb_to_linear_ch(rgb[2]),
    ]
}

/// Continuous smoothstep weight fading lights smoothly toward `0.0` as their priority score
/// approaches the first excluded light (`cutoff_score`), eliminating 12-light cap popping.
#[inline]
fn compute_light_cap_fade(score: f32, cutoff_score: Option<f32>) -> f32 {
    if score < -18.0 {
        return 1.0; // Wizard's own personal/spell light never dims
    }
    match cutoff_score {
        Some(cut) => {
            let t = ((cut - score) / 2.4).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        None => 1.0,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn make_upright(
    x: f32,
    y_base: f32,
    z: f32,
    w: f32,
    h: f32,
    sprite: SpriteId,
    tint: [f32; 4],
    emissive: bool,
    unlit: bool,
    cutoff: f32,
) -> BillboardInstance {
    let mut flags = 0.0;
    if emissive {
        flags += FLAG_EMISSIVE;
    }
    if unlit {
        flags += FLAG_UNLIT;
    }
    BillboardInstance {
        pos_rot: [x, y_base, z, 0.0],
        size_flip: [w, h, 0.0, flags],
        uv_rect: sprite.uv_rect(),
        tint,
        fx_params: [0.0, cutoff, 0.0, 0.0],
    }
}

/// Shortest-arc angular interpolation for silky 360-degree 3D character/mob turning.
#[inline]
fn lerp_angle(cur: f32, target: f32, alpha: f32) -> f32 {
    let mut diff = (target - cur).rem_euclid(std::f32::consts::TAU);
    if diff > std::f32::consts::PI {
        diff -= std::f32::consts::TAU;
    }
    cur + diff * alpha
}

/// Rotate local `(lx, lz)` around `+Y` by `yaw` matching `WORLD_3D_WGSL::rotate_euler_yxz`.
#[inline]
fn rotate_xz_yaw(lx: f32, lz: f32, yaw: f32) -> (f32, f32) {
    let cy = yaw.cos();
    let sy = yaw.sin();
    (lx * cy + lz * sy, -lx * sy + lz * cy)
}

/// Fog-of-War predicate: ONLY `discovered == true` rooms appear on the corner minimap
/// (guarantees undiscovered procedural wings & `RoomKind::SecretRoom` are never leaked).
#[inline]
fn minimap_room_visible(r: &RoomInfo) -> bool {
    r.discovered
}

/// Computes the minimap framing `(view_min_x, view_min_y, span_x, span_y)` strictly from
/// discovered rooms (never leaking undiscovered room coordinates). Multi-room floors enforce a
/// crisp minimum span so a single starting chamber stays well-proportioned and expands smoothly
/// as players discover adjacent rooms.
fn minimap_discovered_bounds(rooms: &[RoomInfo]) -> Option<(f32, f32, f32, f32)> {
    let mut min_x = f32::MAX;
    let mut min_y = f32::MAX;
    let mut max_x = f32::MIN;
    let mut max_y = f32::MIN;
    let mut visible_count = 0usize;
    for r in rooms {
        if !minimap_room_visible(r) {
            continue;
        }
        visible_count += 1;
        min_x = min_x.min(r.x as f32);
        min_y = min_y.min(r.y as f32);
        max_x = max_x.max((r.x + r.w) as f32);
        max_y = max_y.max((r.y + r.h) as f32);
    }
    if visible_count == 0 {
        return None;
    }
    let (min_span_x, min_span_y) = if rooms.len() > 1 {
        (34.0_f32, 26.0_f32)
    } else {
        (1.0_f32, 1.0_f32)
    };
    let span_x = (max_x - min_x).max(min_span_x);
    let span_y = (max_y - min_y).max(min_span_y);
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    Some((cx - span_x * 0.5, cy - span_y * 0.5, span_x, span_y))
}

/// Per-chamber atmospheric Midnight Crypt ambient color mood for procedural rooms & puzzles.
fn room_mood_for(kind: RoomKind, label: &str, id: u8) -> Vec3 {
    let lower = label.to_ascii_lowercase();
    match kind {
        RoomKind::BossSanctum => Vec3::new(0.24, 0.12, 0.22), // Crimson-obsidian cathedral
        RoomKind::SecretRoom => Vec3::new(0.16, 0.25, 0.21),  // Eerie emerald-gold secret vault
        RoomKind::RelicSide => Vec3::new(0.25, 0.20, 0.31),   // Warm mystical gold-purple reliquary
        RoomKind::Puzzle => {
            if lower.contains("volt")
                || lower.contains("sluice")
                || lower.contains("conduit")
                || lower.contains("shock")
                || lower.contains("tesla")
            {
                Vec3::new(0.12, 0.26, 0.35) // Volt Sluice: crisp arcane electric-teal
            } else if lower.contains("frost")
                || lower.contains("ice")
                || lower.contains("glacial")
                || lower.contains("boulder")
            {
                Vec3::new(0.15, 0.24, 0.38) // Frostweight Gate: glacial blue
            } else {
                Vec3::new(0.19, 0.17, 0.39) // Prism Cloister: sapphire-violet
            }
        }
        RoomKind::Combat => {
            if lower.contains("boss") || lower.contains("sanctum") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if lower.contains("secret") {
                Vec3::new(0.16, 0.25, 0.21)
            } else if lower.contains("relic") || lower.contains("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if lower.contains("volt") || lower.contains("sluice") {
                Vec3::new(0.12, 0.26, 0.35)
            } else if lower.contains("frost") || lower.contains("ice") || lower.contains("rink") {
                Vec3::new(0.15, 0.24, 0.37) // Frost Rink / glacial combat chamber
            } else if lower.contains("cistern")
                || lower.contains("flood")
                || lower.contains("basin")
                || lower.contains("bridge")
                || lower.contains("aqueduct")
            {
                Vec3::new(0.14, 0.22, 0.33) // Flooded Cistern: cool deep teal-slate
            } else if lower.contains("oil")
                || lower.contains("brazier")
                || lower.contains("pyre")
                || lower.contains("ember")
                || lower.contains("forge")
            {
                Vec3::new(0.24, 0.16, 0.24) // Brazier / Oil hall: warm ember-plum
            } else if lower.contains("chasm") || lower.contains("pit") || lower.contains("abyss") {
                Vec3::new(0.15, 0.16, 0.31) // Chasm pit-ring: deep abyssal indigo
            } else {
                match id % 3 {
                    1 => Vec3::new(0.14, 0.22, 0.33), // Cool teal-slate catacomb
                    2 => Vec3::new(0.18, 0.16, 0.31), // Deep indigo nave
                    _ => Vec3::new(0.16, 0.19, 0.28), // Moody violet-emerald charnel nave
                }
            }
        }
        RoomKind::Hub => {
            if lower.contains("boss") {
                Vec3::new(0.24, 0.12, 0.22)
            } else if lower.contains("relic") || lower.contains("altar") {
                Vec3::new(0.25, 0.20, 0.31)
            } else if lower.contains("secret") {
                Vec3::new(0.16, 0.25, 0.21)
            } else {
                Vec3::new(0.20, 0.17, 0.33) // Hub / Start Vestibule: warm torchlit crypt violet
            }
        }
    }
}

/// Per-chamber atmospheric Midnight Crypt ambient color mood.
#[inline]
fn room_ambient_mood(snap: &WorldSnapshot) -> Vec3 {
    let active = snap
        .map
        .rooms
        .iter()
        .find(|r| r.id == snap.map.active_room_id);
    match active {
        Some(r) => room_mood_for(r.kind, &r.label, r.id),
        None => Vec3::new(0.18, 0.16, 0.32),
    }
}

/// Pure unlit deep dark contact shadow glued directly to the floor (`Y = 0.015`).
#[inline]
fn make_shadow(x: f32, z: f32, w: f32, h: f32, alpha: f32) -> BillboardInstance {
    BillboardInstance {
        pos_rot: [x, 0.015, z, 0.0],
        size_flip: [w, h, 0.0, FLAG_FLAT_XZ + FLAG_SHADOW],
        uv_rect: SpriteId::ShadowOval.uv_rect(),
        tint: [1.0, 1.0, 1.0, alpha],
        fx_params: [0.0, 0.04, 0.0, 0.0],
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn make_flat_xz(
    x: f32,
    y: f32,
    z: f32,
    w: f32,
    h: f32,
    yaw: f32,
    sprite: SpriteId,
    tint: [f32; 4],
    emissive: bool,
) -> BillboardInstance {
    let flags = FLAG_FLAT_XZ + if emissive { FLAG_EMISSIVE } else { 0.0 };
    BillboardInstance {
        pos_rot: [x, y, z, yaw],
        size_flip: [w, h, 0.0, flags],
        uv_rect: sprite.uv_rect(),
        tint,
        fx_params: [0.0, 0.04, 0.0, 0.0],
    }
}

fn push_beam_segment_3d(
    out: &mut Vec<BillboardInstance>,
    p1: Vec3,
    p2: Vec3,
    width: f32,
    color: [f32; 4],
) {
    let dx = p2.x - p1.x;
    let dz = p2.z - p1.z;
    let len = (dx * dx + dz * dz).sqrt();
    if len < 0.04 {
        return;
    }
    let mid = (p1 + p2) * 0.5;
    let rot = dz.atan2(dx);
    out.push(BillboardInstance {
        pos_rot: [mid.x, mid.y, mid.z, rot],
        size_flip: [len, width, 0.0, FLAG_FLAT_XZ + FLAG_EMISSIVE + FLAG_UNLIT],
        uv_rect: SpriteId::WhitePixel.uv_rect(),
        tint: color,
        fx_params: [0.0, 0.04, 0.0, 0.0],
    });
}

#[inline]
fn torch_flicker(t: f32, id: u32) -> f32 {
    let seed = id as f32 * 2.37;
    0.55 * (t * 11.3 + seed).sin()
        + 0.30 * (t * 23.7 + seed * 1.9).cos()
        + 0.15 * (t * 39.1 + seed * 0.7).sin()
}

/// Blend all queued wizard elements (or active channel) into a vivid dynamic 3D magic light color
/// + intensity boost `(0.4..1.5)` so loading Fire / Ice / Shock / Shield lights up the dungeon live!
#[inline]
fn wizard_magic_glow(queue: &[Element], channeling: Option<ChannelKind>) -> Option<([f32; 3], f32)> {
    if let Some(ch) = channeling {
        let col = match ch {
            ChannelKind::Flamethrower => [1.0, 0.50, 0.16],
            ChannelKind::CryoBeam => [0.34, 0.92, 1.0],
            ChannelKind::ShockBeam => [1.0, 0.95, 0.36],
        };
        return Some((col, 1.45));
    }
    if queue.is_empty() {
        return None;
    }
    let mut r = 0.0_f32;
    let mut g = 0.0_f32;
    let mut b = 0.0_f32;
    let n = queue.len().min(3);
    for &el in queue.iter().take(n) {
        let c = match el {
            Element::Fire => [1.0, 0.46, 0.14],
            Element::Ice => [0.32, 0.92, 1.0],
            Element::Shock => [1.0, 0.95, 0.34],
            Element::Shield => [0.78, 0.38, 1.0],
        };
        r += c[0];
        g += c[1];
        b += c[2];
    }
    let inv = 1.0 / n as f32;
    r *= inv;
    g *= inv;
    b *= inv;
    // Keep mixed colors luminous & saturated
    let max_c = r.max(g).max(b).max(0.01);
    let lift = (1.0 / max_c).min(1.25);
    Some(([ (r * lift).min(1.0), (g * lift).min(1.0), (b * lift).min(1.0) ], 0.35 + n as f32 * 0.34))
}

#[inline]
fn make_glow_halo(
    x: f32,
    y: f32,
    z: f32,
    size: f32,
    color_alpha: [f32; 4],
    core: f32,
    ring: f32,
) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 0.0],
        size_core: [size, size, core, ring],
        color_alpha,
    }
}

#[inline]
fn make_glow_pool(
    x: f32,
    y: f32,
    z: f32,
    size: f32,
    color_alpha: [f32; 4],
    ring: f32,
) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 1.0],
        size_core: [size, size, 0.25, ring],
        color_alpha,
    }
}

#[inline]
fn make_glow_torch(x: f32, y: f32, z: f32, size: f32, color_alpha: [f32; 4]) -> GlowInstance {
    GlowInstance {
        pos_mode: [x, y, z, 2.0],
        size_core: [size, size * 1.08, 0.72, 0.0],
        color_alpha,
    }
}

/// Convert physical swapchain safe-area `[top, right, bottom, left]` pixels into virtual HUD `(top, right)` offsets.
#[inline]
fn safe_top_right_hud(
    safe_insets: [f32; 4],
    swap_w: u32,
    swap_h: u32,
    virt_w: f32,
    virt_h: f32,
) -> (f32, f32) {
    let top_hud = ((safe_insets[0] / swap_h.max(1) as f32) * virt_h).clamp(0.0, virt_h * 0.35);
    let right_hud = ((safe_insets[1] / swap_w.max(1) as f32) * virt_w).clamp(0.0, virt_w * 0.35);
    (top_hud, right_hud)
}

#[inline]
fn make_hud(x: f32, y: f32, w: f32, h: f32, sprite: SpriteId, tint: [f32; 4]) -> HudInstance {
    HudInstance {
        pos_size: [x, y, w, h],
        uv_rect: sprite.uv_rect(),
        tint,
    }
}

fn push_micro_hp_bar(
    out: &mut Vec<HudInstance>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    ratio: f32,
    fill_color: [f32; 4],
) {
    out.push(make_hud(
        x - 1.0,
        y - 1.0,
        w + 2.0,
        h + 2.0,
        SpriteId::WhitePixel,
        [0.06, 0.04, 0.12, 0.92],
    ));
    out.push(make_hud(
        x,
        y,
        w,
        h,
        SpriteId::WhitePixel,
        [0.20, 0.14, 0.28, 0.95],
    ));
    let fw = (w * ratio.clamp(0.0, 1.0)).ceil();
    if fw > 0.0 {
        out.push(make_hud(x, y, fw, h, SpriteId::WhitePixel, fill_color));
    }
}

/// Zero-allocation centered 5x7 pixel-art text helper with crisp 1px midnight drop-shadow.
fn push_pixel_text_centered(
    out: &mut Vec<HudInstance>,
    text: &str,
    center_x: f32,
    y: f32,
    scale: f32,
    color: [f32; 4],
) {
    let char_count = text.chars().count();
    if char_count == 0 {
        return;
    }
    let glyph_w = (5.0 * scale).max(3.0);
    let glyph_h = (7.0 * scale).max(5.0);
    let advance = (6.0 * scale).max(4.0);
    let total_w = char_count as f32 * advance - (advance - glyph_w);
    let start_x = (center_x - total_w * 0.5).round();
    let shadow_col = [0.05, 0.03, 0.10, color[3] * 0.92];

    for (i, ch) in text.chars().enumerate() {
        if ch == ' ' {
            continue;
        }
        let gx = (start_x + i as f32 * advance).round();
        let uv = font_glyph_uv(ch);
        out.push(HudInstance {
            pos_size: [gx + 1.0, y + 1.0, glyph_w, glyph_h],
            uv_rect: uv,
            tint: shadow_col,
        });
        out.push(HudInstance {
            pos_size: [gx, y, glyph_w, glyph_h],
            uv_rect: uv,
            tint: color,
        });
    }
}

/// Compute backend-appropriate `wgpu::Limits` guaranteed to be accepted by `request_device`
/// on Safari WebGPU, iOS WebGL2, and native desktops.
fn safe_limits_for_adapter(backend: wgpu::Backend, a: &wgpu::Limits) -> wgpu::Limits {
    let clamp_nonzero = |want: u32, avail: u32| -> u32 {
        if avail == 0 {
            want
        } else {
            want.min(avail)
        }
    };
    let align_min = |want: u32, avail: u32| -> u32 {
        if avail == 0 {
            want
        } else {
            want.max(avail)
        }
    };

    if backend == wgpu::Backend::BrowserWebGpu {
        let base = wgpu::Limits::default();
        wgpu::Limits {
            max_texture_dimension_1d: clamp_nonzero(base.max_texture_dimension_1d, a.max_texture_dimension_1d),
            max_texture_dimension_2d: clamp_nonzero(base.max_texture_dimension_2d, a.max_texture_dimension_2d),
            max_texture_dimension_3d: clamp_nonzero(base.max_texture_dimension_3d, a.max_texture_dimension_3d),
            max_texture_array_layers: clamp_nonzero(base.max_texture_array_layers, a.max_texture_array_layers),
            max_bind_groups: clamp_nonzero(base.max_bind_groups, a.max_bind_groups),
            max_bindings_per_bind_group: clamp_nonzero(base.max_bindings_per_bind_group, a.max_bindings_per_bind_group),
            max_dynamic_uniform_buffers_per_pipeline_layout: clamp_nonzero(
                base.max_dynamic_uniform_buffers_per_pipeline_layout,
                a.max_dynamic_uniform_buffers_per_pipeline_layout,
            ),
            max_dynamic_storage_buffers_per_pipeline_layout: clamp_nonzero(
                base.max_dynamic_storage_buffers_per_pipeline_layout,
                a.max_dynamic_storage_buffers_per_pipeline_layout,
            ),
            max_sampled_textures_per_shader_stage: clamp_nonzero(
                base.max_sampled_textures_per_shader_stage,
                a.max_sampled_textures_per_shader_stage,
            ),
            max_samplers_per_shader_stage: clamp_nonzero(
                base.max_samplers_per_shader_stage,
                a.max_samplers_per_shader_stage,
            ),
            max_storage_buffers_per_shader_stage: clamp_nonzero(
                base.max_storage_buffers_per_shader_stage,
                a.max_storage_buffers_per_shader_stage,
            ),
            max_storage_textures_per_shader_stage: clamp_nonzero(
                base.max_storage_textures_per_shader_stage,
                a.max_storage_textures_per_shader_stage,
            ),
            max_uniform_buffers_per_shader_stage: clamp_nonzero(
                base.max_uniform_buffers_per_shader_stage,
                a.max_uniform_buffers_per_shader_stage,
            ),
            max_uniform_buffer_binding_size: clamp_nonzero(
                base.max_uniform_buffer_binding_size,
                a.max_uniform_buffer_binding_size,
            ),
            max_storage_buffer_binding_size: clamp_nonzero(
                base.max_storage_buffer_binding_size,
                a.max_storage_buffer_binding_size,
            ),
            max_vertex_buffers: clamp_nonzero(base.max_vertex_buffers, a.max_vertex_buffers),
            max_buffer_size: if a.max_buffer_size == 0 {
                base.max_buffer_size
            } else {
                base.max_buffer_size.min(a.max_buffer_size)
            },
            max_vertex_attributes: clamp_nonzero(base.max_vertex_attributes, a.max_vertex_attributes),
            max_vertex_buffer_array_stride: clamp_nonzero(
                base.max_vertex_buffer_array_stride,
                a.max_vertex_buffer_array_stride,
            ) & !3,
            min_uniform_buffer_offset_alignment: align_min(
                base.min_uniform_buffer_offset_alignment,
                a.min_uniform_buffer_offset_alignment,
            ),
            min_storage_buffer_offset_alignment: align_min(
                base.min_storage_buffer_offset_alignment,
                a.min_storage_buffer_offset_alignment,
            ),
            max_color_attachments: clamp_nonzero(base.max_color_attachments, a.max_color_attachments),
            max_color_attachment_bytes_per_sample: clamp_nonzero(
                base.max_color_attachment_bytes_per_sample,
                a.max_color_attachment_bytes_per_sample,
            ),
            max_compute_workgroup_storage_size: clamp_nonzero(
                base.max_compute_workgroup_storage_size,
                a.max_compute_workgroup_storage_size,
            ),
            max_compute_invocations_per_workgroup: clamp_nonzero(
                base.max_compute_invocations_per_workgroup,
                a.max_compute_invocations_per_workgroup,
            ),
            max_compute_workgroup_size_x: clamp_nonzero(
                base.max_compute_workgroup_size_x,
                a.max_compute_workgroup_size_x,
            ),
            max_compute_workgroup_size_y: clamp_nonzero(
                base.max_compute_workgroup_size_y,
                a.max_compute_workgroup_size_y,
            ),
            max_compute_workgroup_size_z: clamp_nonzero(
                base.max_compute_workgroup_size_z,
                a.max_compute_workgroup_size_z,
            ),
            max_compute_workgroups_per_dimension: clamp_nonzero(
                base.max_compute_workgroups_per_dimension,
                a.max_compute_workgroups_per_dimension,
            ),
            ..base
        }
    } else {
        let base = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(a.clone());
        wgpu::Limits {
            max_texture_dimension_1d: base.max_texture_dimension_1d.min(a.max_texture_dimension_1d),
            max_texture_dimension_2d: base.max_texture_dimension_2d.min(a.max_texture_dimension_2d),
            max_texture_dimension_3d: base.max_texture_dimension_3d.min(a.max_texture_dimension_3d),
            max_texture_array_layers: base.max_texture_array_layers.min(a.max_texture_array_layers),
            max_bind_groups: base.max_bind_groups.min(a.max_bind_groups),
            max_bindings_per_bind_group: base.max_bindings_per_bind_group.min(a.max_bindings_per_bind_group),
            max_dynamic_uniform_buffers_per_pipeline_layout: base
                .max_dynamic_uniform_buffers_per_pipeline_layout
                .min(a.max_dynamic_uniform_buffers_per_pipeline_layout),
            max_sampled_textures_per_shader_stage: base
                .max_sampled_textures_per_shader_stage
                .min(a.max_sampled_textures_per_shader_stage),
            max_samplers_per_shader_stage: base
                .max_samplers_per_shader_stage
                .min(a.max_samplers_per_shader_stage),
            max_uniform_buffers_per_shader_stage: base
                .max_uniform_buffers_per_shader_stage
                .min(a.max_uniform_buffers_per_shader_stage),
            max_uniform_buffer_binding_size: base
                .max_uniform_buffer_binding_size
                .min(a.max_uniform_buffer_binding_size),
            max_vertex_buffers: base.max_vertex_buffers.min(a.max_vertex_buffers),
            max_buffer_size: base.max_buffer_size.min(a.max_buffer_size),
            max_vertex_attributes: base.max_vertex_attributes.min(a.max_vertex_attributes),
            max_vertex_buffer_array_stride: base
                .max_vertex_buffer_array_stride
                .min(a.max_vertex_buffer_array_stride),
            min_uniform_buffer_offset_alignment: align_min(
                base.min_uniform_buffer_offset_alignment,
                a.min_uniform_buffer_offset_alignment,
            ),
            min_storage_buffer_offset_alignment: align_min(
                base.min_storage_buffer_offset_alignment,
                a.min_storage_buffer_offset_alignment,
            ),
            max_inter_stage_shader_components: base
                .max_inter_stage_shader_components
                .min(a.max_inter_stage_shader_components),
            max_color_attachments: base.max_color_attachments.min(a.max_color_attachments),
            max_color_attachment_bytes_per_sample: base
                .max_color_attachment_bytes_per_sample
                .min(a.max_color_attachment_bytes_per_sample),
            ..base
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_limits_are_aligned_and_clamped_for_safari_webgpu_and_webgl2() {
        let mut safari_gpu = wgpu::Limits::default();
        safari_gpu.max_bindings_per_bind_group = 640;
        safari_gpu.max_storage_buffer_binding_size = 0;
        let out_gpu = safe_limits_for_adapter(wgpu::Backend::BrowserWebGpu, &safari_gpu);
        assert_eq!(out_gpu.max_vertex_buffer_array_stride % 4, 0);
        assert!(out_gpu.max_vertex_buffer_array_stride >= 2048);
        assert_eq!(out_gpu.max_bindings_per_bind_group, 640);
        assert!(out_gpu.max_storage_buffer_binding_size >= 128 << 20);

        let mut ios_gl = wgpu::Limits::downlevel_webgl2_defaults();
        ios_gl.max_color_attachments = 4;
        ios_gl.max_texture_dimension_2d = 4096;
        let out_gl = safe_limits_for_adapter(wgpu::Backend::Gl, &ios_gl);
        assert_eq!(out_gl.max_color_attachments, 4);
        assert_eq!(out_gl.max_texture_dimension_2d, 4096);
    }

    #[test]
    fn shaders_validate_wgsl_glsl_es300_and_msl() {
        let all = [
            ("WORLD_3D_WGSL", shaders::WORLD_3D_WGSL),
            ("BILLBOARD_3D_WGSL", shaders::BILLBOARD_3D_WGSL),
            ("WATER_3D_WGSL", shaders::WATER_3D_WGSL),
            ("GLOW_3D_WGSL", shaders::GLOW_3D_WGSL),
            ("BLOOM_EXTRACT_WGSL", shaders::BLOOM_EXTRACT_WGSL),
            ("KAWASE_WGSL", shaders::KAWASE_WGSL),
            ("COMPOSITE_WGSL", shaders::COMPOSITE_WGSL),
            ("HUD_2D_WGSL", shaders::HUD_2D_WGSL),
        ];

        for (name, src) in all {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} WGSL parse failed:\n{}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} WGSL validation failed:\n{}", e.emit_to_string(src)));

            // Verify MSL lowering (Safari WebGPU / macOS Metal)
            let mut msl_out = String::new();
            let msl_opts = naga::back::msl::Options::default();
            let msl_pipe = naga::back::msl::PipelineOptions::default();
            let mut msl_writer = naga::back::msl::Writer::new(&mut msl_out);
            msl_writer
                .write(&module, &info, &msl_opts, &msl_pipe)
                .unwrap_or_else(|e| panic!("{name} MSL lowering failed: {e:?}"));

            // Verify GLSL ES 3.00 lowering for every entry point (WebGL2 fallback!)
            for ep in &module.entry_points {
                let mut glsl_out = String::new();
                let glsl_opts = naga::back::glsl::Options {
                    version: naga::back::glsl::Version::Embedded {
                        version: 300,
                        is_webgl: true,
                    },
                    writer_flags: naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
                    ..Default::default()
                };
                let glsl_pipe = naga::back::glsl::PipelineOptions {
                    shader_stage: ep.stage,
                    entry_point: ep.name.clone(),
                    multiview: None,
                };
                let mut glsl_writer = naga::back::glsl::Writer::new(
                    &mut glsl_out,
                    &module,
                    &info,
                    &glsl_opts,
                    &glsl_pipe,
                    naga::proc::BoundsCheckPolicies::default(),
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "{name}::{ep_name} GLSL ES 300 init failed: {e:?}",
                        ep_name = ep.name
                    )
                });
                glsl_writer.write().unwrap_or_else(|e| {
                    panic!(
                        "{name}::{ep_name} GLSL ES 300 write failed: {e:?}",
                        ep_name = ep.name
                    )
                });
            }
        }
    }

    #[test]
    fn uniform_and_vertex_layouts_match_webgl2_limits() {
        assert_eq!(std::mem::size_of::<GpuLight3D>(), 32);
        assert_eq!(std::mem::size_of::<Scene3DUniform>(), 896);
        assert_eq!(std::mem::size_of::<Scene3DUniform>() % 16, 0);
        assert!(std::mem::size_of::<Scene3DUniform>() <= 16384);
        assert_eq!(std::mem::size_of::<PostUniform>(), 32);
        assert_eq!(std::mem::size_of::<KawaseUniform>(), 16);
        assert_eq!(std::mem::size_of::<CompositeUniform>(), 48);
        assert_eq!(std::mem::size_of::<HudUniform>(), 16);

        assert_eq!(std::mem::size_of::<WorldVertex>(), 48);
        assert_eq!(std::mem::size_of::<PropInstance>(), 64);
        assert_eq!(std::mem::size_of::<BillboardInstance>(), 80);
        assert_eq!(std::mem::size_of::<Water3DInstance>(), 48);
        assert_eq!(std::mem::size_of::<GlowInstance>(), 48);
        assert_eq!(std::mem::size_of::<HudInstance>(), 48);

        for stride in [
            std::mem::size_of::<WorldVertex>(),
            std::mem::size_of::<PropInstance>(),
            std::mem::size_of::<BillboardInstance>(),
            std::mem::size_of::<Water3DInstance>(),
            std::mem::size_of::<GlowInstance>(),
            std::mem::size_of::<HudInstance>(),
        ] {
            assert!(stride <= 255);
            assert_eq!(stride % 4, 0);
        }
    }

    #[test]
    fn orthogonal_projection_and_virtual_aspect_are_exact() {
        let (wx, wy) = screen_vec_to_world_dir(0.0, -1.0);
        assert!(wx.abs() < 1e-5 && (wy + 1.0).abs() < 1e-5);

        let (wx, wy) = screen_vec_to_world_dir(1.0, 0.0);
        assert!((wx - 1.0).abs() < 1e-5 && wy.abs() < 1e-5);

        let (wx, wy) = screen_vec_to_world_dir(1.0, 1.0);
        assert!(((wx * wx + wy * wy) - 1.0).abs() < 1e-5);

        let (pw, ph) = compute_virtual_size(390, 844);
        let target_aspect = 390.0 / 844.0;
        let virt_aspect = pw as f32 / ph as f32;
        assert!(
            (virt_aspect - target_aspect).abs() < 0.02,
            "portrait aspect mismatch: {pw}x{ph} ({virt_aspect}) vs {target_aspect}"
        );
        assert_eq!(pw % 4, 0);
        assert_eq!(ph % 4, 0);

        let (dw, dh) = compute_virtual_size(1920, 1080);
        let d_aspect = dw as f32 / dh as f32;
        assert!((d_aspect - (16.0 / 9.0)).abs() < 0.03);
    }

    #[test]
    fn atlas_has_valid_dimensions_and_art() {
        let pixels = atlas::build_atlas();
        assert_eq!(pixels.len(), (ATLAS_SIZE * ATLAS_SIZE * 4) as usize);

        let check_sprite = |sp: SpriteId| {
            let (x, y, w, h) = sp.pixel_rect();
            assert!(x + w <= ATLAS_SIZE && y + h <= ATLAS_SIZE);
            let mut opaque = 0usize;
            for dy in 0..h {
                for dx in 0..w {
                    let idx = (((y + dy) * ATLAS_SIZE + (x + dx)) * 4) as usize;
                    if pixels[idx + 3] > 0 {
                        opaque += 1;
                    }
                }
            }
            assert!(opaque > 0, "Sprite {:?} had no visible pixels", sp);
        };

        for sp in [
            SpriteId::Floor0,
            SpriteId::Floor1,
            SpriteId::Floor2,
            SpriteId::Wall,
            SpriteId::WallTop,
            SpriteId::CrackedWall,
            SpriteId::PortcullisClosed,
            SpriteId::Water,
            SpriteId::OverlayIce,
            SpriteId::OverlayFire0,
            SpriteId::OverlayOil,
            SpriteId::OverlayElectric0,
            SpriteId::ProjFireball,
            SpriteId::ProjIcicle,
            SpriteId::ProjStormShard,
            SpriteId::ProjOilPot,
            SpriteId::ProjLichOrb,
            SpriteId::ProjGlassShard,
            SpriteId::ShadowOval,
            SpriteId::PropBonePile,
            SpriteId::PropRelicPickup,
            SpriteId::PropCursedAltar,
            SpriteId::PropMoltenBell,
            SpriteId::PipFire,
            SpriteId::PipShield,
            SpriteId::CarpetMid,
            SpriteId::CarpetEdge,
            SpriteId::FloorTrim,
            SpriteId::FloorMoss,
            SpriteId::FloorOssuary,
            SpriteId::FloorConduit,
            SpriteId::BannerCrimson,
            SpriteId::BannerViolet,
            SpriteId::PillarStone,
            SpriteId::SarcophagusTop,
        ] {
            check_sprite(sp);
        }

        for ch in "SCROMZORPATE! 100/100 scromzorpate".chars() {
            let uv = font_glyph_uv(ch);
            assert!(uv[0] < uv[2] && uv[1] < uv[3]);
            assert!(uv[0] >= 0.0 && uv[2] <= 1.0 && uv[1] >= 0.0 && uv[3] <= 1.0);
        }
        assert_eq!(font_glyph_uv('a'), font_glyph_uv('A'));
        assert_eq!(font_glyph_uv('z'), font_glyph_uv('Z'));

        // Verify iOS standalone safe-area inset conversion to virtual HUD coords
        let (pw, ph) = compute_virtual_size(780, 1688);
        let (top_hud, right_hud) = safe_top_right_hud([118.0, 0.0, 68.0, 0.0], 780, 1688, pw as f32, ph as f32);
        assert!(top_hud > 28.0 && top_hud < 36.0, "unexpected top_hud={top_hud}");
        assert!(right_hud.abs() < 1e-4);
    }

    #[test]
    fn hdr_resolution_and_light_cap_fade_behave_cleanly() {
        assert_eq!(compute_hdr_size(1280, 720), (640, 360));
        assert_eq!(compute_hdr_size(1920, 1080), (640, 360));
        let (lw, lh) = compute_hdr_size(1688, 780);
        assert_eq!(lw, 640);
        assert!((280..=310).contains(&lh), "expected ~296px on iPhone landscape, got {lw}x{lh}");
        let (pw, ph) = compute_hdr_size(780, 1688);
        assert_eq!(ph, 400);
        assert!((176..=192).contains(&pw), "expected ~184x400 on iPhone portrait, got {pw}x{ph}");
        // Clamped safely to small swapchains
        assert_eq!(compute_hdr_size(320, 200), (320, 200));

        // Smooth light fade-in near 12-light cutoff
        assert_eq!(compute_light_cap_fade(-20.0, Some(-19.5)), 1.0); // Wizard light stays full
        assert_eq!(compute_light_cap_fade(5.0, None), 1.0);
        let f_far = compute_light_cap_fade(0.0, Some(6.0));
        let f_mid = compute_light_cap_fade(4.8, Some(6.0));
        let f_edge = compute_light_cap_fade(6.0, Some(6.0));
        assert!((f_far - 1.0).abs() < 1e-4);
        assert!(f_mid > 0.1 && f_mid < 0.9, "expected smooth mid fade, got {f_mid}");
        assert!(f_edge.abs() < 1e-4);
    }

    #[test]
    fn procedural_3d_meshes_are_nonempty_and_valid() {
        let meshes = [
            ("boulder", mesh::build_boulder_mesh()),
            ("oil_cask", mesh::build_oil_cask_mesh()),
            ("prism", mesh::build_prism_mesh()),
            ("crystal_pillar", mesh::build_crystal_pillar_mesh()),
            ("brazier", mesh::build_brazier_mesh()),
            ("dome", mesh::build_dome_mesh()),
            ("ice_cube", mesh::build_ice_cube_mesh()),
        ];

        for (name, m) in meshes {
            models::assert_mesh_valid(name, &m);
        }

        // Validate ALL 15 sculpted 3D character, hat, mob & Reliquary Lich boss models!
        let char_meshes = [
            ("wizard_robe", models::build_wizard_robe_mesh()),
            ("wizard_details", models::build_wizard_details_mesh()),
            ("hat_pointed_hood", models::build_hat_pointed_hood()),
            ("hat_tin_bucket", models::build_hat_tin_bucket()),
            ("hat_spark_crown", models::build_hat_spark_crown()),
            ("hat_plague_beak", models::build_hat_plague_beak()),
            ("hat_jester_cowl", models::build_hat_jester_cowl()),
            ("skeleton", models::build_skeleton_mesh()),
            ("oil_goblin", models::build_oil_goblin_mesh()),
            ("dread_knight", models::build_dread_knight_mesh()),
            ("necromancer", models::build_necromancer_mesh()),
            ("frost_wraith", models::build_frost_wraith_mesh()),
            ("reliquary_lich", models::build_reliquary_lich_mesh()),
            ("training_dummy", models::build_training_dummy_mesh()),
            ("friendly_skull", models::build_friendly_skull_mesh()),
            ("wizard_boot", models::build_wizard_boot_mesh()),
            ("wizard_staff", models::build_wizard_staff_mesh()),
            ("mob_leg", models::build_mob_leg_mesh()),
        ];
        for (name, m) in char_meshes {
            models::assert_mesh_valid(name, &m);
        }

        // Also verify `build_dungeon_mesh` (walls, floors, columns, archways, chasms, water curbs) is 100% outward CCW!
        let mut tiles = vec![TileKind::Wall; 10 * 10];
        for y in 1..9 {
            for x in 1..9 {
                tiles[y * 10 + x] = TileKind::Floor;
            }
        }
        tiles[3 * 10 + 3] = TileKind::Wall; // isolated 3-tier pillar
        tiles[5 * 10 + 5] = TileKind::Water;
        tiles[5 * 10 + 6] = TileKind::Pit;
        tiles[1 * 10 + 5] = TileKind::DoorOpen;
        tiles[8 * 10 + 5] = TileKind::PortcullisClosed;
        let snap = WorldSnapshot {
            tick: 0,
            time: 0.0,
            friendly_fire: true,
            phase: gaem_proto::GamePhase::Hub,
            map: gaem_proto::TileMapSnapshot {
                width: 10,
                height: 10,
                tiles_rev: 1,
                tiles,
                overlays: vec![TileOverlayKind::None; 100],
                rooms: vec![RoomInfo {
                    id: 0,
                    kind: RoomKind::Hub,
                    x: 1,
                    y: 1,
                    w: 8,
                    h: 8,
                    discovered: true,
                    cleared: true,
                    label: "Test".into(),
                }],
                active_room_id: 0,
            },
            players: vec![],
            enemies: vec![],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };
        let mut dungeon_mesh = CpuMesh::new();
        mesh::build_dungeon_mesh(&snap, &mut dungeon_mesh);
        models::assert_mesh_valid("dungeon", &dungeon_mesh);
    }

    #[test]
    fn minimap_fog_of_war_only_reveals_discovered_rooms() {
        let rooms = vec![
            RoomInfo {
                id: 0,
                kind: RoomKind::Hub,
                x: 2,
                y: 2,
                w: 12,
                h: 9,
                discovered: true,
                cleared: true,
                label: "Start Vestibule".into(),
            },
            RoomInfo {
                id: 1,
                kind: RoomKind::Combat,
                x: 18,
                y: 2,
                w: 12,
                h: 9,
                discovered: false,
                cleared: false,
                label: "Charnel Nave".into(),
            },
            RoomInfo {
                id: 2,
                kind: RoomKind::SecretRoom,
                x: 64,
                y: 48,
                w: 12,
                h: 9,
                discovered: false,
                cleared: false,
                label: "Hidden Vault".into(),
            },
            RoomInfo {
                id: 3,
                kind: RoomKind::BossSanctum,
                x: 64,
                y: 2,
                w: 12,
                h: 9,
                discovered: false,
                cleared: false,
                label: "Boss Sanctum".into(),
            },
        ];

        // Strictly ONLY `discovered == true` rooms are visible
        let visible_ids: Vec<u8> = rooms
            .iter()
            .filter(|r| minimap_room_visible(r))
            .map(|r| r.id)
            .collect();
        assert_eq!(visible_ids, vec![0]);

        // Bounding box must reflect ONLY the discovered Start Vestibule (never leaking x=64..76!)
        let (vx, vy, sx, sy) = minimap_discovered_bounds(&rooms).expect("1 discovered room");
        assert!((sx - 34.0).abs() < 1e-4, "expected min multi-room span_x=34, got {sx}");
        assert!((sy - 26.0).abs() < 1e-4, "expected min multi-room span_y=26, got {sy}");
        let center_x = vx + sx * 0.5;
        let center_y = vy + sy * 0.5;
        assert!((center_x - 8.0).abs() < 1e-4, "center_x should match room 0 midpoint (8.0), got {center_x}");
        assert!((center_y - 6.5).abs() < 1e-4, "center_y should match room 0 midpoint (6.5), got {center_y}");

        // Once the secret room IS discovered, it becomes visible and expands the bounds
        let mut rooms_revealed = rooms;
        rooms_revealed[2].discovered = true;
        let visible_after: Vec<u8> = rooms_revealed
            .iter()
            .filter(|r| minimap_room_visible(r))
            .map(|r| r.id)
            .collect();
        assert_eq!(visible_after, vec![0, 2]);
        let (_, _, sx2, sy2) = minimap_discovered_bounds(&rooms_revealed).expect("2 discovered rooms");
        assert!(sx2 >= 74.0 && sy2 >= 55.0);
    }

    #[test]
    fn procedural_chamber_moods_match_all_room_types_and_puzzles() {
        let volt = room_mood_for(RoomKind::Puzzle, "Volt Sluice", 2);
        let frost = room_mood_for(RoomKind::Puzzle, "Frostweight Gate", 2);
        let prism = room_mood_for(RoomKind::Puzzle, "Prism Cloister", 4);
        let relic = room_mood_for(RoomKind::RelicSide, "Cursed Altar", 6);
        let secret = room_mood_for(RoomKind::SecretRoom, "Secret Vault", 7);
        let boss = room_mood_for(RoomKind::BossSanctum, "Reliquary Sanctum", 5);

        // Distinct electric-teal vs glacial-blue vs sapphire-violet puzzle moods
        assert!(volt.y > volt.x * 1.8 && volt.z > volt.y, "Volt Sluice should be crisp electric-teal: {volt:?}");
        assert!(frost.z > frost.y && frost.y > frost.x, "Frostweight Gate should be glacial blue: {frost:?}");
        assert!(prism.z > prism.x && prism.x > prism.y, "Prism Cloister should be sapphire-violet: {prism:?}");
        assert_ne!(volt, frost);
        assert_ne!(volt, prism);
        assert_ne!(frost, prism);

        // Distinct warm gold-purple Relic/Altar, eerie emerald Secret, and crimson-obsidian Boss
        assert!(relic.x > relic.y && relic.z > relic.x, "Relic/Altar should be warm mystical gold-purple: {relic:?}");
        assert!(secret.y > secret.x && secret.y > secret.z, "Secret room should be eerie emerald-gold: {secret:?}");
        assert!(boss.x > boss.z && boss.x > boss.y * 1.8, "Boss sanctum should be crimson-obsidian: {boss:?}");
    }
}
