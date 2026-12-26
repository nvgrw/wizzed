//! WIZZED True 3D HD-2D Renderer (`wgpu 24`, WebGPU + WebGL2 + Native portable).
//!
//! Architecture:
//! - [`atlas`]: 256×256 RGBA8 sRGB procedural Wizzed pixel-art sprite sheet & 5×7 font.
//! - [`mesh`]: Procedural outward-CCW 3D gothic dungeon & dynamic prop mesh builders.
//! - [`models`]: Sculpted low-poly 3D Wizard, 5 Hats, articulated Boots/Staff/Legs, 7 Mobs & Lich.
//! - [`particles`]: Stateful 3D pixel particles, expanding shockwave rings & sky-light pillars.
//! - [`shaders`]: External `.wgsl` shader composer sharing `shaders/prelude.wgsl` + Rust consts.
//! - [`camera`]: Smooth 3D camera, t3ssel8r sub-pixel texel grid snapping & floor-plane picking.
//! - [`lighting`]: 12-light linear gathering, smooth cap fade, 2D XZ occluders & chamber moods.
//! - [`scene`]: Pure CPU `FrameLists` scene builder & back-to-front translucent sorter (headless-testable).
//! - [`hud`]: Native-res 2D pixel HUD, overhead pips, micro HP bars & strict Fog-of-War minimap.
//! - [`targets`]: Low-res offscreen HDR target, planar reflections, DOF blur & 4-level Kawase pyramid.
//! - [`pipelines`]: GPU POD structs, dynamic buffers, bind group layouts & all 19 render pipelines.

pub mod atlas;
pub mod camera;
pub mod hud;
pub mod lighting;
pub mod mesh;
pub mod models;
pub mod particles;
pub mod pipelines;
pub mod preview;
pub mod scene;
pub mod shaders;
pub mod targets;
pub mod ui;

pub use camera::screen_vec_to_world_dir;
pub use preview::WizardPreviewRequest;
pub use targets::{compute_hdr_size, compute_virtual_size};
pub use ui::{HostPrefs, KeymapPreset, TouchInputOut, UiCommand, UiState, UiViewModel};

use atlas::ATLAS_SIZE;
use camera::CameraState;
use wizzed_proto::{PlayerId, WorldSnapshot};
use glam::Mat4;
use lighting::{build_fow_mask, fow_discovery_signature, LightingState};
use mesh::{chunk_visible_in_bounds, CpuMesh, DungeonChunk, WorldVertex};
#[cfg(test)]
use mesh::chunk_visible_from_focus;
use particles::ParticleSystem;
use pipelines::{
    draw_instanced_mesh, safe_limits_for_adapter, BillboardInstance, CharMeshBatch,
    CompositeUniform, DynamicBuffer, GlowInstance, GpuLight3D, GpuMesh, HudInstance, HudUniform,
    Pipelines, PropInstance, Scene3DUniform, Water3DInstance, CHAR_MODEL_COUNT, QUAD_INDICES,
    QUAD_VERTICES,
};
use preview::WizardPreviewTarget;
use scene::FrameLists;
use shaders::{MAX_LIGHTS, MAX_OCCLUDERS};
use targets::{create_fow_target, create_render_targets, FowTarget, RenderTargets};
use wgpu::util::DeviceExt;

pub const TILE_PX: f32 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveBackend {
    WebGpu,
    WebGl2,
    Native,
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

    // Pipelines, offscreen targets & animated per-tile Fog-of-War discovery mask
    pipelines: Pipelines,
    targets: RenderTargets,
    fow: FowTarget,
    fow_cpu: Vec<u8>,
    fow_display: Vec<f32>,
    fow_upload: Vec<u8>,
    fow_animating: bool,
    fow_wave_origin: glam::Vec2,
    fow_wave_elapsed: f32,
    fow_floor_key: (u16, u16, u32),
    cached_fow_sig: (u16, u16, u32, u64),

    // Cached 16×16-chunked static 3D dungeon mesh (rebuilt ONLY on `tiles_rev`, new room biome discovery, or floor change!)
    dungeon_cpu: CpuMesh,
    dungeon_chunks: Vec<DungeonChunk>,
    dungeon_vb: DynamicBuffer<WorldVertex>,
    dungeon_ib: DynamicBuffer<u32>,
    dungeon_index_count: u32,
    cached_tiles_rev: u32,
    cached_map_w: u16,
    cached_map_h: u16,
    cached_rooms_biome_sig: u64,
    cached_biome_seed: u32,

    // Pre-built procedural 3D prop & character meshes
    mesh_boulder: GpuMesh,
    mesh_cask: GpuMesh,
    mesh_prism: GpuMesh,
    mesh_pillar: GpuMesh,
    mesh_brazier: GpuMesh,
    mesh_dome: GpuMesh,
    mesh_ice_cube: GpuMesh,
    mesh_steam_puff: GpuMesh,
    char_batches: [CharMeshBatch; CHAR_MODEL_COUNT],

    // Dynamic GPU instance buffers
    inst_boulder_buf: DynamicBuffer<PropInstance>,
    inst_cask_buf: DynamicBuffer<PropInstance>,
    inst_brazier_buf: DynamicBuffer<PropInstance>,
    inst_pillar_opaque_buf: DynamicBuffer<PropInstance>,
    inst_pillar_alpha_buf: DynamicBuffer<PropInstance>,
    inst_prism_buf: DynamicBuffer<PropInstance>,
    inst_dome_buf: DynamicBuffer<PropInstance>,
    inst_ice_cube_buf: DynamicBuffer<PropInstance>,
    inst_steam_puff_buf: DynamicBuffer<PropInstance>,
    water_buf: DynamicBuffer<Water3DInstance>,
    bb_cutout_buf: DynamicBuffer<BillboardInstance>,
    bb_blend_buf: DynamicBuffer<BillboardInstance>,
    glow_buf: DynamicBuffer<GlowInstance>,
    hud_buf: DynamicBuffer<HudInstance>,

    // Pure CPU modular subsystems (headless-testable without `wgpu`)
    camera: CameraState,
    lighting: LightingState,
    frame_lists: FrameLists,
    hud_insts: Vec<HudInstance>,
    particles: ParticleSystem,
    /// Dedicated 256×256 3D Wizard Preview offscreen target + registered `egui` texture ID.
    preview: WizardPreviewTarget,
    egui_renderer: egui_wgpu::Renderer,
    preview_tex_id: egui::TextureId,
    /// Safe-area insets `[top, right, bottom, left]` in physical swapchain pixels (iOS standalone).
    safe_insets: [f32; 4],
    local_time: f32,
}

impl Renderer {
    /// Explicit single-backend browser entry point (`use_webgpu = true` for WebGPU, `false` for WebGL2).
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
        log::info!("wizzed-render: initialized True 3D HD-2D renderer on {tag}");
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
                log::warn!("wizzed-render: WebGPU unavailable ({webgpu_err}); trying WebGL2");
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
                    label: Some("wizzed-render-device"),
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
            "wizzed-render: HDR format {:?} (scale={}, inv={}) on {tag}",
            hdr_format,
            hdr_scale,
            inv_hdr_scale
        );

        // Upload 256x256 Wizzed crisp pixel-art atlas as hardware sRGB (`Rgba8UnormSrgb`)!
        let atlas_bytes = atlas::build_atlas();
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wizzed-atlas-tex"),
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
            label: Some("wizzed-nearest-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("wizzed-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wizzed-quad-vb"),
            contents: bytemuck::cast_slice(&QUAD_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wizzed-quad-ib"),
            contents: bytemuck::cast_slice(&QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        let pipelines = Pipelines::new(&device, format, hdr_format);

        let default_scene_uni = Scene3DUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos_time: [0.0, 10.0, 10.0, 0.0],
            ambient_hdr: [0.18, 0.14, 0.36, hdr_scale],
            cam_fwd_inv_hdr: [0.0, -0.75, -0.66, inv_hdr_scale],
            counts_flags: [0.0; 4],
            sun_dir_strength: [-0.42, 0.78, 0.46, 0.72],
            sun_color_mist: [0.40, 0.68, 1.0, 1.0],
            mist_color_params: [0.004, 0.012, 0.025, 0.0],
            map_inv_size: [1.0 / 32.0, 1.0 / 32.0, 32.0, 32.0],
            lights: [GpuLight3D {
                pos_radius: [0.0; 4],
                color_kind: [0.0; 4],
            }; MAX_LIGHTS],
            occluders: [[0.0; 4]; MAX_OCCLUDERS],
        };

        let make_uni = |label: &str, bytes: &[u8]| {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.uniform_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg)
        };

        let (main_scene_uni_buf, main_scene_uni_bg) =
            make_uni("wizzed-main-scene-uni", bytemuck::bytes_of(&default_scene_uni));
        let (refl_scene_uni_buf, refl_scene_uni_bg) =
            make_uni("wizzed-refl-scene-uni", bytemuck::bytes_of(&default_scene_uni));
        let (composite_uni_buf, composite_uni_bg) = make_uni(
            "wizzed-composite-uni",
            bytemuck::bytes_of(&CompositeUniform {
                subpixel_hdr_size: [0.0, 0.0, 640.0, 360.0],
                hdr_bloom_dof: [inv_hdr_scale, 0.34, 0.32, 1.0],
                surface_params: [if surface_is_srgb { 1.0 } else { 0.0 }, 0.68, 0.085, 0.0],
            }),
        );
        let (hud_uni_buf, hud_uni_bg) = make_uni(
            "wizzed-hud-uni",
            bytemuck::bytes_of(&HudUniform {
                screen_srgb: [412.0, 232.0, 0.0, 0.0],
            }),
        );

        let atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wizzed-atlas-bg"),
            layout: &pipelines.single_tex_bgl,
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
            &pipelines.uniform_bgl,
            &pipelines.single_tex_bgl,
            &pipelines.dual_tex_bgl,
            &pipelines.composite_tex_bgl,
        );
        let fow = create_fow_target(
            &device,
            &queue,
            32,
            32,
            &atlas_view,
            &nearest_sampler,
            &linear_sampler,
            &pipelines.dual_tex_bgl,
        );

        let mesh_boulder = GpuMesh::from_cpu(&device, "wizzed-mesh-boulder", &mesh::build_boulder_mesh());
        let mesh_cask = GpuMesh::from_cpu(&device, "wizzed-mesh-cask", &mesh::build_oil_cask_mesh());
        let mesh_prism = GpuMesh::from_cpu(&device, "wizzed-mesh-prism", &mesh::build_prism_mesh());
        let mesh_pillar = GpuMesh::from_cpu(
            &device,
            "wizzed-mesh-pillar",
            &mesh::build_crystal_pillar_mesh(),
        );
        let mesh_brazier =
            GpuMesh::from_cpu(&device, "wizzed-mesh-brazier", &mesh::build_brazier_mesh());
        let mesh_dome = GpuMesh::from_cpu(&device, "wizzed-mesh-dome", &mesh::build_dome_mesh());
        let mesh_ice_cube =
            GpuMesh::from_cpu(&device, "wizzed-mesh-ice-cube", &mesh::build_ice_cube_mesh());
        let mesh_steam_puff =
            GpuMesh::from_cpu(&device, "wizzed-mesh-steam-puff", &models::build_steam_puff_mesh());

        let char_batches = [
            CharMeshBatch::new(&device, "wizzed-char-wiz-robe", &models::build_wizard_robe_mesh(), 8),
            CharMeshBatch::new(&device, "wizzed-char-wiz-details", &models::build_wizard_details_mesh(), 8),
            CharMeshBatch::new(&device, "wizzed-char-hat-hood", &models::build_hat_pointed_hood(), 8),
            CharMeshBatch::new(&device, "wizzed-char-hat-bucket", &models::build_hat_tin_bucket(), 8),
            CharMeshBatch::new(&device, "wizzed-char-hat-crown", &models::build_hat_spark_crown(), 8),
            CharMeshBatch::new(&device, "wizzed-char-hat-beak", &models::build_hat_plague_beak(), 8),
            CharMeshBatch::new(&device, "wizzed-char-hat-jester", &models::build_hat_jester_cowl(), 8),
            CharMeshBatch::new(&device, "wizzed-char-skeleton", &models::build_skeleton_mesh(), 32),
            CharMeshBatch::new(&device, "wizzed-char-oil-goblin", &models::build_oil_goblin_mesh(), 24),
            CharMeshBatch::new(&device, "wizzed-char-dread-knight", &models::build_dread_knight_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-necromancer", &models::build_necromancer_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-frost-wraith", &models::build_frost_wraith_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-reliquary-lich", &models::build_reliquary_lich_mesh(), 4),
            CharMeshBatch::new(&device, "wizzed-char-training-dummy", &models::build_training_dummy_mesh(), 8),
            CharMeshBatch::new(&device, "wizzed-char-friendly-skull", &models::build_friendly_skull_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-wizard-boot", &models::build_wizard_boot_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-wizard-staff", &models::build_wizard_staff_mesh(), 8),
            CharMeshBatch::new(&device, "wizzed-char-mob-leg", &models::build_mob_leg_mesh(), 96),
            CharMeshBatch::new(&device, "wizzed-char-magma-mine", &models::build_magma_mine_mesh(), 24),
            CharMeshBatch::new(&device, "wizzed-char-tesla-turret", &models::build_tesla_turret_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-outdoor-tree", &models::build_outdoor_tree_mesh(), 64),
            CharMeshBatch::new(&device, "wizzed-char-stone-lantern", &models::build_stone_lantern_mesh(), 48),
            CharMeshBatch::new(&device, "wizzed-char-standing-stone", &models::build_standing_stone_mesh(), 32),
            CharMeshBatch::new(&device, "wizzed-char-cursed-altar", &models::build_cursed_altar_mesh(), 8),
            CharMeshBatch::new(&device, "wizzed-char-bone-pile", &models::build_bone_pile_mesh(), 24),
            CharMeshBatch::new(&device, "wizzed-char-flame-plume", &models::build_flame_plume_mesh(), 96),
            CharMeshBatch::new(&device, "wizzed-char-relic-orb", &models::build_relic_orb_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-desert-palm", &models::build_desert_palm_mesh(), 48),
            CharMeshBatch::new(&device, "wizzed-char-ice-spire", &models::build_ice_spire_mesh(), 32),
            CharMeshBatch::new(&device, "wizzed-char-campfire", &models::build_campfire_mesh(), 48),
            CharMeshBatch::new(&device, "wizzed-char-conduit-grate", &models::build_conduit_grate_mesh(), 16),
            CharMeshBatch::new(&device, "wizzed-char-rock-outcrop", &models::build_rock_outcrop_mesh(), 48),
            CharMeshBatch::new(&device, "wizzed-char-vine-coil", &models::build_vine_coil_mesh(), 96),
            CharMeshBatch::new(&device, "wizzed-char-spider-web", &models::build_spider_web_mesh(), 64),
        ];

        let dungeon_vb = DynamicBuffer::new(
            &device,
            "wizzed-dungeon-vb",
            wgpu::BufferUsages::VERTEX,
            4096,
        );
        let dungeon_ib = DynamicBuffer::new(
            &device,
            "wizzed-dungeon-ib",
            wgpu::BufferUsages::INDEX,
            6144,
        );

        let inst_boulder_buf = DynamicBuffer::new(&device, "wizzed-inst-boulder", wgpu::BufferUsages::VERTEX, 32);
        let inst_cask_buf = DynamicBuffer::new(&device, "wizzed-inst-cask", wgpu::BufferUsages::VERTEX, 32);
        let inst_brazier_buf = DynamicBuffer::new(&device, "wizzed-inst-brazier", wgpu::BufferUsages::VERTEX, 64);
        let inst_pillar_opaque_buf = DynamicBuffer::new(&device, "wizzed-inst-pillar-op", wgpu::BufferUsages::VERTEX, 32);
        let inst_pillar_alpha_buf = DynamicBuffer::new(&device, "wizzed-inst-pillar-al", wgpu::BufferUsages::VERTEX, 32);
        let inst_prism_buf = DynamicBuffer::new(&device, "wizzed-inst-prism", wgpu::BufferUsages::VERTEX, 32);
        let inst_dome_buf = DynamicBuffer::new(&device, "wizzed-inst-dome", wgpu::BufferUsages::VERTEX, 16);
        let inst_ice_cube_buf = DynamicBuffer::new(&device, "wizzed-inst-ice-cube", wgpu::BufferUsages::VERTEX, 16);
        let inst_steam_puff_buf = DynamicBuffer::new(&device, "wizzed-inst-steam-puff", wgpu::BufferUsages::VERTEX, 96);
        let water_buf = DynamicBuffer::new(&device, "wizzed-water-ibuf", wgpu::BufferUsages::VERTEX, 256);
        let bb_cutout_buf = DynamicBuffer::new(&device, "wizzed-bb-cutout-ibuf", wgpu::BufferUsages::VERTEX, 512);
        let bb_blend_buf = DynamicBuffer::new(&device, "wizzed-bb-blend-ibuf", wgpu::BufferUsages::VERTEX, 2048);
        let glow_buf = DynamicBuffer::new(&device, "wizzed-glow-ibuf", wgpu::BufferUsages::VERTEX, 256);
        let hud_buf = DynamicBuffer::new(&device, "wizzed-hud-ibuf", wgpu::BufferUsages::VERTEX, 512);

        let preview = WizardPreviewTarget::new(&device, &pipelines.uniform_bgl);
        let mut egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let preview_tex_id = egui_renderer.register_native_texture(
            &device,
            &preview.color_view,
            wgpu::FilterMode::Linear,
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
            atlas_bg,
            main_scene_uni_buf,
            main_scene_uni_bg,
            refl_scene_uni_buf,
            refl_scene_uni_bg,
            composite_uni_buf,
            composite_uni_bg,
            hud_uni_buf,
            hud_uni_bg,
            pipelines,
            targets,
            fow,
            fow_cpu: Vec::with_capacity(120 * 90),
            fow_display: Vec::with_capacity(120 * 90),
            fow_upload: Vec::with_capacity(120 * 90),
            fow_animating: false,
            fow_wave_origin: glam::Vec2::ZERO,
            fow_wave_elapsed: 0.0,
            fow_floor_key: (0, 0, u32::MAX),
            cached_fow_sig: (0, 0, u32::MAX, u64::MAX),
            dungeon_cpu: CpuMesh::with_capacity(4096, 6144),
            dungeon_chunks: Vec::with_capacity(64),
            dungeon_vb,
            dungeon_ib,
            dungeon_index_count: 0,
            cached_tiles_rev: u32::MAX,
            cached_map_w: 0,
            cached_map_h: 0,
            cached_rooms_biome_sig: u64::MAX,
            cached_biome_seed: u32::MAX,
            mesh_boulder,
            mesh_cask,
            mesh_prism,
            mesh_pillar,
            mesh_brazier,
            mesh_dome,
            mesh_ice_cube,
            mesh_steam_puff,
            char_batches,
            inst_boulder_buf,
            inst_cask_buf,
            inst_brazier_buf,
            inst_pillar_opaque_buf,
            inst_pillar_alpha_buf,
            inst_prism_buf,
            inst_dome_buf,
            inst_ice_cube_buf,
            inst_steam_puff_buf,
            water_buf,
            bb_cutout_buf,
            bb_blend_buf,
            glow_buf,
            hud_buf,
            camera: CameraState::new(),
            lighting: LightingState::new(),
            frame_lists: FrameLists::new(),
            hud_insts: Vec::with_capacity(512),
            particles: ParticleSystem::new(),
            preview,
            egui_renderer,
            preview_tex_id,
            safe_insets: [0.0; 4],
            local_time: 0.0,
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
    /// so top-right minimap and top-center Boss HUD stay clear of iOS status bar / Dynamic Island.
    pub fn set_safe_insets(&mut self, top: f32, right: f32, bottom: f32, left: f32) {
        let clean = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        self.safe_insets = [clean(top), clean(right), clean(bottom), clean(left)];
    }

    /// Raycast physical canvas/window pixel `(px, py)` onto the `Y = 0.0` dungeon floor plane,
    /// returning exact continuous world tile `(wx, wy)` for crisp 3D mouse aiming!
    pub fn screen_to_world(&self, px: f32, py: f32) -> (f32, f32) {
        self.camera
            .screen_to_world(px, py, self.config.width, self.config.height)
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
                &self.pipelines.uniform_bgl,
                &self.pipelines.single_tex_bgl,
                &self.pipelines.dual_tex_bgl,
                &self.pipelines.composite_tex_bgl,
            );
        }
    }

    pub fn preview_texture_id(&self) -> egui::TextureId {
        self.preview_tex_id
    }

    pub fn swap_size(&self) -> (u32, u32) {
        (self.config.width.max(1), self.config.height.max(1))
    }

    /// Update particles/camera juice and render the complete 3D HD-2D frame plus pure-Rust UI & 3D Wizard Preview.
    #[allow(clippy::too_many_arguments)]
    pub fn update_and_render_with_ui(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        dt: f32,
        ui_output: egui::FullOutput,
        ui_ctx: &egui::Context,
        pixels_per_point: f32,
        preview_req: WizardPreviewRequest,
        preview_animate: bool,
    ) {
        if let Err(err) = self.render_inner(
            snap,
            local_player_id,
            dt,
            Some((ui_output, ui_ctx, pixels_per_point, preview_req, preview_animate)),
        ) {
            match err {
                wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated => {
                    self.surface.configure(&self.device, &self.config);
                }
                wgpu::SurfaceError::Timeout => {}
                other => {
                    log::error!("wizzed-render: swapchain error: {other}");
                }
            }
        }
    }

    /// Update particles/camera juice and render the complete 5-pass True 3D HD-2D frame.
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
                    log::error!("wizzed-render: swapchain error: {other}");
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
        self.render_inner(snap, local_player_id, dt, None)
    }

    fn render_inner(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        dt: f32,
        mut ui_pass: Option<(
            egui::FullOutput,
            &egui::Context,
            f32,
            WizardPreviewRequest,
            bool,
        )>,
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

        // 1. Update smooth t3ssel8r sub-pixel stabilized 3D camera
        let cam = self.camera.update_3d(
            snap,
            local_player_id,
            &self.particles,
            t,
            clamped_dt,
            aspect,
            hdr_w,
            hdr_h,
        );

        // 1b. Refresh & smoothly dissolve Fog-of-War discovery mask BEFORE particles/scene/lighting so
        // water, ice, oil, fire, steam, props & lights are airtightly gated while mist wisps away!
        self.ensure_fow_cached(snap, cam.focus_xz, clamped_dt);

        // Update 3D particles & rolling boulder spin
        self.particles.update(snap, &self.fow_upload, cam.focus_xz, clamped_dt);
        self.frame_lists.update_boulder_spins(snap, clamped_dt);

        // 2. Acquire swapchain texture BEFORE uploading uniforms/instance buffers!
        let frame = self.surface.get_current_texture()?;
        let swap_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // 3. Rebuild static 16×16-chunked 3D dungeon mesh & wall occluders ONLY on change!
        self.ensure_dungeon_cached(snap);

        // Always use smooth unsnapped camera (PIXEL mode removed) for crisp motion on all displays
        let active_cam_pos = cam.smooth_cam_pos;
        let active_main_vp = cam.smooth_main_vp;
        let active_refl_vp = cam.smooth_refl_vp;
        let active_subpixel = glam::Vec2::ZERO;

        // 4. Populate pure CPU 3D scene lists & native-res 2D HUD overlays
        self.frame_lists.build_scene_3d(
            snap,
            &self.particles,
            &self.fow_upload,
            active_cam_pos,
            cam.cam_fwd,
            cam.focus_xz,
            t,
            clamped_dt,
        );
        self.hud_insts.clear();
        hud::build_hud_overlay(
            &mut self.hud_insts,
            snap,
            &self.camera,
            local_player_id,
            cam.focus_xz,
            self.safe_insets,
            self.config.width,
            self.config.height,
            virt_w,
            virt_h,
            t,
        );

        let (main_scene_uni, refl_scene_uni) = self.lighting.build_scene_uniforms(
            snap,
            &self.fow_upload,
            active_cam_pos,
            cam.cam_fwd,
            cam.focus_xz,
            active_main_vp,
            active_refl_vp,
            self.particles.impact_flash,
            self.hdr_scale,
            self.inv_hdr_scale,
            t,
            clamped_dt,
        );

        // 5. Upload uniforms & instance buffers (skip reflection uniform upload when no water is visible!)
        self.queue
            .write_buffer(&self.main_scene_uni_buf, 0, bytemuck::bytes_of(&main_scene_uni));
        if self.frame_lists.has_visible_water {
            self.queue
                .write_buffer(&self.refl_scene_uni_buf, 0, bytemuck::bytes_of(&refl_scene_uni));
        }
        let sharp_band = if aspect < 0.8 { 0.125 } else { 0.105 };
        self.queue.write_buffer(
            &self.composite_uni_buf,
            0,
            bytemuck::bytes_of(&CompositeUniform {
                subpixel_hdr_size: [active_subpixel.x, active_subpixel.y, hdr_w, hdr_h],
                hdr_bloom_dof: [
                    self.inv_hdr_scale,
                    0.24,
                    cam.focus_depth,
                    if self.dof_enabled { 1.0 } else { 0.0 },
                ],
                surface_params: [
                    if self.surface_is_srgb { 1.0 } else { 0.0 },
                    0.40,
                    sharp_band,
                    1.0,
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

        let fl = &self.frame_lists;
        let n_boulder = self.inst_boulder_buf.upload(&self.device, &self.queue, &fl.boulder_insts);
        let n_cask = self.inst_cask_buf.upload(&self.device, &self.queue, &fl.cask_insts);
        let n_brazier = self.inst_brazier_buf.upload(&self.device, &self.queue, &fl.brazier_insts);
        let n_pillar_op = self
            .inst_pillar_opaque_buf
            .upload(&self.device, &self.queue, &fl.pillar_opaque_insts);
        let n_pillar_al = self
            .inst_pillar_alpha_buf
            .upload(&self.device, &self.queue, &fl.pillar_alpha_insts);
        let n_prism = self.inst_prism_buf.upload(&self.device, &self.queue, &fl.prism_insts);
        let n_dome = self.inst_dome_buf.upload(&self.device, &self.queue, &fl.dome_insts);
        let n_ice_cube = self
            .inst_ice_cube_buf
            .upload(&self.device, &self.queue, &fl.ice_cube_insts);
        let n_steam_puff = self
            .inst_steam_puff_buf
            .upload(&self.device, &self.queue, &fl.steam_puff_insts);
        for (i, batch) in self.char_batches.iter_mut().enumerate() {
            batch.uploaded = batch.buf.upload(&self.device, &self.queue, &fl.char_insts[i]);
        }
        let n_water = self.water_buf.upload(&self.device, &self.queue, &fl.water_tiles);
        let n_bb_cutout = self.bb_cutout_buf.upload(&self.device, &self.queue, &fl.bb_cutout);
        let n_bb_blend = self.bb_blend_buf.upload(&self.device, &self.queue, &fl.bb_blend);
        let n_glow = self.glow_buf.upload(&self.device, &self.queue, &fl.glow_insts);
        let n_hud = self.hud_buf.upload(&self.device, &self.queue, &self.hud_insts);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wizzed-3d-frame-encoder"),
            });

        // PASS 1: Half-resolution 3D Planar Reflection Pass (strictly gated on visible `TileKind::Water`!)
        if self.frame_lists.has_visible_water {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wizzed-pass-3d-reflection"),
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
                rpass.set_pipeline(&self.pipelines.world_refl);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
                rpass.set_vertex_buffer(0, self.dungeon_vb.buffer.slice(..));
                rpass.set_index_buffer(self.dungeon_ib.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for chunk in &self.dungeon_chunks {
                    if chunk_visible_in_bounds(chunk, cam.visible_xz) {
                        rpass.draw_indexed(
                            chunk.index_start..(chunk.index_start + chunk.index_count),
                            0,
                            0..1,
                        );
                    }
                }
            }

            rpass.set_pipeline(&self.pipelines.prop_opaque_refl);
            rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
            rpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
            draw_instanced_mesh(&mut rpass, &self.mesh_boulder, &self.inst_boulder_buf.buffer, n_boulder);
            draw_instanced_mesh(&mut rpass, &self.mesh_cask, &self.inst_cask_buf.buffer, n_cask);
            draw_instanced_mesh(&mut rpass, &self.mesh_brazier, &self.inst_brazier_buf.buffer, n_brazier);
            draw_instanced_mesh(&mut rpass, &self.mesh_pillar, &self.inst_pillar_opaque_buf.buffer, n_pillar_op);
            // Skip ground-clinging tiny meshes (`WizardBoot`, `MobLeg`, `BonePile`, `Campfire`, `FlamePlume`) in planar reflection!
            for (i, batch) in self.char_batches.iter().enumerate() {
                let skip_refl = matches!(
                    i,
                    x if x == pipelines::CharModel::WizardBoot as usize
                        || x == pipelines::CharModel::MobLeg as usize
                        || x == pipelines::CharModel::BonePile as usize
                        || x == pipelines::CharModel::Campfire as usize
                        || x == pipelines::CharModel::FlamePlume as usize
                        || x == pipelines::CharModel::VineCoil as usize
                        || x == pipelines::CharModel::SpiderWeb as usize
                );
                if !skip_refl {
                    draw_instanced_mesh(&mut rpass, &batch.mesh, &batch.buf.buffer, batch.uploaded);
                }
            }

            if n_bb_cutout > 0 {
                rpass.set_pipeline(&self.pipelines.bb_cutout_refl);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.atlas_bg, &[]);
                rpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                rpass.set_vertex_buffer(1, self.bb_cutout_buf.buffer.slice(..));
                rpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..6, 0, 0..n_bb_cutout);
            }

            // Skip heavy `SteamPuff` & `bb_blend` (particles/contact shadows) in planar water reflection!
            if n_prism > 0 || n_pillar_al > 0 || n_dome > 0 || n_ice_cube > 0 {
                rpass.set_pipeline(&self.pipelines.prop_alpha_refl);
                rpass.set_bind_group(0, &self.refl_scene_uni_bg, &[]);
                rpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
                draw_instanced_mesh(&mut rpass, &self.mesh_prism, &self.inst_prism_buf.buffer, n_prism);
                draw_instanced_mesh(&mut rpass, &self.mesh_pillar, &self.inst_pillar_alpha_buf.buffer, n_pillar_al);
                draw_instanced_mesh(&mut rpass, &self.mesh_ice_cube, &self.inst_ice_cube_buf.buffer, n_ice_cube);
                draw_instanced_mesh(&mut rpass, &self.mesh_dome, &self.inst_dome_buf.buffer, n_dome);
            }

            if n_glow > 0 {
                rpass.set_pipeline(&self.pipelines.glow_refl);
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
                r: (main_scene_uni.mist_color_params[0] * self.hdr_scale) as f64,
                g: (main_scene_uni.mist_color_params[1] * self.hdr_scale) as f64,
                b: (main_scene_uni.mist_color_params[2] * self.hdr_scale) as f64,
                a: 1.0,
            };
            let mut mpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wizzed-pass-3d-hdr-main"),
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

            if self.dungeon_index_count > 0 {
                mpass.set_pipeline(&self.pipelines.world_main);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
                mpass.set_vertex_buffer(0, self.dungeon_vb.buffer.slice(..));
                mpass.set_index_buffer(self.dungeon_ib.buffer.slice(..), wgpu::IndexFormat::Uint32);
                for chunk in &self.dungeon_chunks {
                    if chunk_visible_in_bounds(chunk, cam.visible_xz) {
                        mpass.draw_indexed(
                            chunk.index_start..(chunk.index_start + chunk.index_count),
                            0,
                            0..1,
                        );
                    }
                }
            }

            mpass.set_pipeline(&self.pipelines.prop_opaque_main);
            mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
            mpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
            draw_instanced_mesh(&mut mpass, &self.mesh_boulder, &self.inst_boulder_buf.buffer, n_boulder);
            draw_instanced_mesh(&mut mpass, &self.mesh_cask, &self.inst_cask_buf.buffer, n_cask);
            draw_instanced_mesh(&mut mpass, &self.mesh_brazier, &self.inst_brazier_buf.buffer, n_brazier);
            draw_instanced_mesh(&mut mpass, &self.mesh_pillar, &self.inst_pillar_opaque_buf.buffer, n_pillar_op);
            for batch in &self.char_batches {
                draw_instanced_mesh(&mut mpass, &batch.mesh, &batch.buf.buffer, batch.uploaded);
            }

            if n_water > 0 {
                mpass.set_pipeline(&self.pipelines.water);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.targets.water_tex_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.water_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_water);
            }

            if n_bb_cutout > 0 {
                mpass.set_pipeline(&self.pipelines.bb_cutout_main);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.bb_cutout_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_bb_cutout);
            }

            if n_prism > 0 || n_pillar_al > 0 || n_dome > 0 || n_ice_cube > 0 || n_steam_puff > 0 {
                mpass.set_pipeline(&self.pipelines.prop_alpha_main);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.fow.world_tex_bg, &[]);
                draw_instanced_mesh(&mut mpass, &self.mesh_prism, &self.inst_prism_buf.buffer, n_prism);
                draw_instanced_mesh(&mut mpass, &self.mesh_pillar, &self.inst_pillar_alpha_buf.buffer, n_pillar_al);
                draw_instanced_mesh(&mut mpass, &self.mesh_ice_cube, &self.inst_ice_cube_buf.buffer, n_ice_cube);
                draw_instanced_mesh(&mut mpass, &self.mesh_dome, &self.inst_dome_buf.buffer, n_dome);
                draw_instanced_mesh(&mut mpass, &self.mesh_steam_puff, &self.inst_steam_puff_buf.buffer, n_steam_puff);
            }

            if n_bb_blend > 0 {
                mpass.set_pipeline(&self.pipelines.bb_blend_main);
                mpass.set_bind_group(0, &self.main_scene_uni_bg, &[]);
                mpass.set_bind_group(1, &self.atlas_bg, &[]);
                mpass.set_vertex_buffer(0, self.quad_vb.slice(..));
                mpass.set_vertex_buffer(1, self.bb_blend_buf.buffer.slice(..));
                mpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
                mpass.draw_indexed(0..6, 0, 0..n_bb_blend);
            }

            if n_glow > 0 {
                mpass.set_pipeline(&self.pipelines.glow_main);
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

            run_fs(
                &mut encoder,
                "wizzed-pass-bloom-extract",
                &self.targets.bloom_down_view[0],
                &self.pipelines.bloom_extract,
                &self.targets.extract_uni_bg,
                &self.targets.hdr_single_bg,
            );
            for i in 0..3 {
                run_fs(
                    &mut encoder,
                    "wizzed-pass-kawase-down",
                    &self.targets.bloom_down_view[i + 1],
                    &self.pipelines.kawase_down,
                    &self.targets.down_uni_bg[i],
                    &self.targets.down_tex_bg[i],
                );
            }
            for i in 0..4 {
                run_fs(
                    &mut encoder,
                    "wizzed-pass-kawase-up",
                    &self.targets.bloom_up_view[i],
                    &self.pipelines.kawase_up,
                    &self.targets.up_uni_bg[i],
                    &self.targets.up_tex_bg[i],
                );
            }
            if self.dof_enabled {
                run_fs(
                    &mut encoder,
                    "wizzed-pass-dof-blur",
                    &self.targets.dof_blur_view,
                    &self.pipelines.dof_blur,
                    &self.targets.dof_uni_bg,
                    &self.targets.hdr_single_bg,
                );
            }
        }

        // PASS 4: Native-Resolution Composite Pass (t3ssel8r sub-pixel upscale + DOF + Bloom + Khronos PBR Neutral)
        {
            let mut cpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wizzed-pass-composite"),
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
            cpass.set_pipeline(&self.pipelines.composite);
            cpass.set_bind_group(0, &self.composite_uni_bg, &[]);
            cpass.set_bind_group(1, &self.targets.composite_tex_bg, &[]);
            cpass.draw(0..3, 0..1);
        }

        // PASS 5: Crisp Native-Resolution 2D Unlit Pixel HUD & Fog-of-War Minimap (AFTER composite!)
        if n_hud > 0 {
            let mut hpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("wizzed-pass-2d-hud"),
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
            hpass.set_pipeline(&self.pipelines.hud);
            hpass.set_bind_group(0, &self.hud_uni_bg, &[]);
            hpass.set_bind_group(1, &self.atlas_bg, &[]);
            hpass.set_vertex_buffer(0, self.quad_vb.slice(..));
            hpass.set_vertex_buffer(1, self.hud_buf.buffer.slice(..));
            hpass.set_index_buffer(self.quad_ib.slice(..), wgpu::IndexFormat::Uint16);
            hpass.draw_indexed(0..6, 0, 0..n_hud);
        }

        // PASS 0b & PASS 6: Live 3D Wizard Preview offscreen pass + Pure-Rust `egui-wgpu` UI overlay!
        let mut extra_cmd_bufs: Vec<wgpu::CommandBuffer> = Vec::new();
        if let Some((ui_output, ui_ctx, pixels_per_point, preview_req, preview_animate)) = ui_pass.take() {
            self.preview.render_if_needed(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.pipelines.prop_preview,
                &self.fow.world_tex_bg,
                &self.char_batches,
                preview_req,
                preview_animate,
            );

            for (id, delta) in &ui_output.textures_delta.set {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, delta);
            }
            let screen_desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [self.config.width.max(1), self.config.height.max(1)],
                pixels_per_point: pixels_per_point.max(0.5),
            };
            let paint_jobs = ui_ctx.tessellate(ui_output.shapes, ui_output.pixels_per_point);
            let ui_cbs = self.egui_renderer.update_buffers(
                &self.device,
                &self.queue,
                &mut encoder,
                &paint_jobs,
                &screen_desc,
            );
            extra_cmd_bufs.extend(ui_cbs);

            {
                let mut ui_rpass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("wizzed-pass-egui-ui"),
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
                    })
                    .forget_lifetime();
                self.egui_renderer
                    .render(&mut ui_rpass, &paint_jobs, &screen_desc);
            }

            for id in &ui_output.textures_delta.free {
                self.egui_renderer.free_texture(id);
            }
        }

        extra_cmd_bufs.push(encoder.finish());
        self.queue.submit(extra_cmd_bufs);
        frame.present();
        Ok(())
    }

    /// Rebuild static 16×16-chunked 3D dungeon GPU mesh AND cached 2D XZ wall occluders ONLY when
    /// `snap.map.tiles_rev`, map dimensions, discovered room biome layout, or `biome_seed` change.
    /// Walking back and forth between already-discovered biome rooms never triggers a mesh rebuild!
    fn ensure_dungeon_cached(&mut self, snap: &WorldSnapshot) {
        let mut rooms_biome_sig: u64 = 0xcbf2_9ce4_8422_2325;
        if snap.map.rooms.is_empty() {
            rooms_biome_sig ^= snap.map.biome.index() as u64;
            rooms_biome_sig = rooms_biome_sig.wrapping_mul(0x0000_0100_0000_01b3);
        } else {
            for r in &snap.map.rooms {
                let pack = ((r.id as u64) << 56)
                    | ((r.biome.index() as u64) << 48)
                    | ((r.x as u64) << 36)
                    | ((r.y as u64) << 24)
                    | ((r.w as u64) << 12)
                    | (r.h as u64);
                rooms_biome_sig ^= pack;
                rooms_biome_sig = rooms_biome_sig.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        if self.cached_tiles_rev == snap.map.tiles_rev
            && self.cached_map_w == snap.map.width
            && self.cached_map_h == snap.map.height
            && self.cached_rooms_biome_sig == rooms_biome_sig
            && self.cached_biome_seed == snap.map.biome_seed
            && self.dungeon_index_count > 0
        {
            return;
        }
        self.cached_tiles_rev = snap.map.tiles_rev;
        self.cached_map_w = snap.map.width;
        self.cached_map_h = snap.map.height;
        self.cached_rooms_biome_sig = rooms_biome_sig;
        self.cached_biome_seed = snap.map.biome_seed;

        mesh::build_dungeon_chunks(snap, &mut self.dungeon_cpu, &mut self.dungeon_chunks);
        let _ = self
            .dungeon_vb
            .upload(&self.device, &self.queue, &self.dungeon_cpu.vertices);
        self.dungeon_index_count =
            self.dungeon_ib
                .upload(&self.device, &self.queue, &self.dungeon_cpu.indices);

        self.lighting.rebuild_wall_occluders(snap);
    }

    /// Smoothly animate & upload the per-tile `R8Unorm` Fog-of-War discovery mask.
    /// - Floor/Hub switches snap immediately so new floors start cleanly shrouded.
    /// - Discovering a new room (even with a different biome!) on the same floor triggers a rolling
    ///   radial wispy wavefront from `focus_xz` (~0.85s dissolve), stopping GPU uploads once converged!
    fn ensure_fow_cached(&mut self, snap: &WorldSnapshot, focus_xz: glam::Vec2, dt: f32) {
        let sig = fow_discovery_signature(snap);
        let w = (snap.map.width as u32).max(1);
        let h = (snap.map.height as u32).max(1);
        let total = (w * h) as usize;
        let floor_key = (snap.map.width, snap.map.height, snap.map.biome_seed);
        let floor_changed = self.fow_floor_key != floor_key || self.fow_display.len() != total;
        let mut needs_upload = false;

        if self.cached_fow_sig != sig || floor_changed {
            self.cached_fow_sig = sig;
            if self.fow.width != w || self.fow.height != h {
                self.fow = create_fow_target(
                    &self.device,
                    &self.queue,
                    w,
                    h,
                    &self.atlas_view,
                    &self.nearest_sampler,
                    &self.linear_sampler,
                    &self.pipelines.dual_tex_bgl,
                );
            }
            build_fow_mask(snap, &mut self.fow_cpu);
            if floor_changed {
                self.fow_floor_key = floor_key;
                self.fow_display.resize(total, 0.0);
                self.fow_upload.resize(total, 0);
                for i in 0..total {
                    let v = self.fow_cpu.get(i).copied().unwrap_or(255);
                    self.fow_display[i] = v as f32;
                    self.fow_upload[i] = v;
                }
                self.fow_animating = false;
                needs_upload = true;
            } else {
                // New room discovered on the same floor -> wisp away along a rolling radial wavefront!
                self.fow_wave_origin = focus_xz;
                self.fow_wave_elapsed = 0.0;
                self.fow_animating = true;
            }
        }

        if self.fow_animating && self.fow_cpu.len() == total && self.fow_display.len() == total {
            self.fow_wave_elapsed += dt;
            let wave_r = self.fow_wave_elapsed * 20.0 + 2.5;
            let ease = 1.0 - (-4.2 * dt).exp();
            let min_step = 260.0 * dt;
            let mut still_moving = false;
            let wi = w as usize;

            for i in 0..total {
                let target = self.fow_cpu[i] as f32;
                let cur = self.fow_display[i];
                let diff = target - cur;
                if diff.abs() < 0.5 {
                    if cur != target {
                        self.fow_display[i] = target;
                        self.fow_upload[i] = self.fow_cpu[i];
                        needs_upload = true;
                    }
                    continue;
                }
                still_moving = true;
                if diff > 0.0 {
                    let tx = (i % wi) as f32 + 0.5;
                    let ty = (i / wi) as f32 + 0.5;
                    let dist = ((tx - self.fow_wave_origin.x).powi(2)
                        + (ty - self.fow_wave_origin.y).powi(2))
                    .sqrt();
                    let jitter = (((i.wrapping_mul(2654435761)) >> 24) as f32 / 255.0) * 3.2;
                    if dist <= wave_r + jitter {
                        let step = (diff * ease).max(min_step * 0.45).min(diff);
                        let next = (cur + step).min(target);
                        self.fow_display[i] = next;
                        self.fow_upload[i] = next.round().clamp(0.0, 255.0) as u8;
                        needs_upload = true;
                    }
                } else {
                    let step = ((-diff) * ease).max(min_step).min(-diff);
                    let next = (cur - step).max(target);
                    self.fow_display[i] = next;
                    self.fow_upload[i] = next.round().clamp(0.0, 255.0) as u8;
                    needs_upload = true;
                }
            }
            if !still_moving {
                self.fow_animating = false;
            }
        }

        if needs_upload && self.fow_upload.len() == total {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.fow.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &self.fow_upload,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::{font_glyph_uv, SpriteId};
    use crate::hud::{minimap_discovered_bounds, minimap_room_visible, safe_top_right_hud};
    use crate::lighting::{compute_light_cap_fade, room_mood_for};
    use crate::pipelines::{CharModel, KawaseUniform, PostUniform};
    use wizzed_proto::{
        BiomeKind, Element, EnemyKind, EnemySnapshot, GamePhase, PlayerSnapshot, PropKind,
        PropSnapshot, RobeColor, RoomInfo, RoomKind, SpawnTelegraph, TileKind, TileMapSnapshot,
        TileOverlayKind, WizardHat,
    };
    use glam::Vec2;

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
        for (name, src) in shaders::all_composed_shaders() {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{name} WGSL parse failed:\n{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} WGSL validation failed:\n{}", e.emit_to_string(&src)));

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

    /// Naga reflected struct-span contract test:
    /// Parses our composed WGSL modules with Naga + `naga::proc::Layouter` and asserts every
    /// Rust `#[repr(C)]` uniform and vertex/instance POD struct matches WGSL's exact reflected
    /// byte span (catching std140/WebGL2 UBO padding & vertex stride drift at test time!).
    #[test]
    fn naga_reflected_struct_spans_match_rust_pod_layouts() {
        let parse_with_layout = |src: &str| {
            let module = naga::front::wgsl::parse_str(src).expect("WGSL parse");
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).expect("Naga layouter");
            (module, layouter)
        };

        let find_struct_span =
            |module: &naga::Module, layouter: &naga::proc::Layouter, name: &str| -> usize {
                let (handle, _) = module
                    .types
                    .iter()
                    .find(|(_, ty)| ty.name.as_deref() == Some(name))
                    .unwrap_or_else(|| panic!("WGSL struct `{name}` not found in module"));
                layouter[handle].size as usize
            };

        let packed_attr_bytes =
            |module: &naga::Module, struct_name: &str, loc_range: std::ops::RangeInclusive<u32>| -> usize {
                let (_, ty) = module
                    .types
                    .iter()
                    .find(|(_, t)| t.name.as_deref() == Some(struct_name))
                    .unwrap_or_else(|| panic!("WGSL vertex struct `{struct_name}` not found"));
                let naga::TypeInner::Struct { ref members, .. } = ty.inner else {
                    panic!("`{struct_name}` is not a struct");
                };
                let mut total = 0usize;
                for m in members {
                    if let Some(naga::Binding::Location { location, .. }) = m.binding {
                        if loc_range.contains(&location) {
                            let bytes = match module.types[m.ty].inner {
                                naga::TypeInner::Scalar(s) => s.width as usize,
                                naga::TypeInner::Vector { size, scalar } => {
                                    (size as usize) * (scalar.width as usize)
                                }
                                _ => panic!("Unexpected vertex attribute type in `{struct_name}`"),
                            };
                            total += bytes;
                        }
                    }
                }
                total
            };

        // 1. Uniform structs (std140 / WebGL2 UBO spans)
        let (world_mod, world_lay) = parse_with_layout(&shaders::world_3d_wgsl());
        assert_eq!(
            find_struct_span(&world_mod, &world_lay, "Light3D"),
            std::mem::size_of::<GpuLight3D>()
        );
        assert_eq!(
            find_struct_span(&world_mod, &world_lay, "Scene3DUniform"),
            std::mem::size_of::<Scene3DUniform>()
        );
        // Assert exact reflected WGSL member byte offsets on `Scene3DUniform`!
        let find_member_offset = |module: &naga::Module, struct_name: &str, field: &str| -> usize {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(struct_name))
                .unwrap_or_else(|| panic!("WGSL struct `{struct_name}` not found"));
            let naga::TypeInner::Struct { ref members, .. } = ty.inner else {
                panic!("`{struct_name}` is not a struct");
            };
            members
                .iter()
                .find(|m| m.name.as_deref() == Some(field))
                .unwrap_or_else(|| panic!("field `{field}` not found on `{struct_name}`"))
                .offset as usize
        };
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "sun_dir_strength"),
            std::mem::offset_of!(Scene3DUniform, sun_dir_strength)
        );
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "sun_color_mist"),
            std::mem::offset_of!(Scene3DUniform, sun_color_mist)
        );
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "mist_color_params"),
            std::mem::offset_of!(Scene3DUniform, mist_color_params)
        );
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "map_inv_size"),
            std::mem::offset_of!(Scene3DUniform, map_inv_size)
        );
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "lights"),
            std::mem::offset_of!(Scene3DUniform, lights)
        );
        assert_eq!(
            find_member_offset(&world_mod, "Scene3DUniform", "occluders"),
            std::mem::offset_of!(Scene3DUniform, occluders)
        );

        let (bloom_mod, bloom_lay) = parse_with_layout(&shaders::bloom_extract_wgsl());
        assert_eq!(
            find_struct_span(&bloom_mod, &bloom_lay, "PostUniform"),
            std::mem::size_of::<PostUniform>()
        );

        let (kawase_mod, kawase_lay) = parse_with_layout(&shaders::kawase_wgsl());
        assert_eq!(
            find_struct_span(&kawase_mod, &kawase_lay, "KawaseUniform"),
            std::mem::size_of::<KawaseUniform>()
        );

        let (comp_mod, comp_lay) = parse_with_layout(&shaders::composite_wgsl());
        assert_eq!(
            find_struct_span(&comp_mod, &comp_lay, "CompositeUniform"),
            std::mem::size_of::<CompositeUniform>()
        );

        let (hud_mod, hud_lay) = parse_with_layout(&shaders::hud_2d_wgsl());
        assert_eq!(
            find_struct_span(&hud_mod, &hud_lay, "HudUniform"),
            std::mem::size_of::<HudUniform>()
        );

        // 2. Vertex & Instance attribute buffers (packed location byte sums)
        assert_eq!(
            packed_attr_bytes(&world_mod, "StaticVertexIn", 0..=3),
            std::mem::size_of::<WorldVertex>()
        );
        assert_eq!(
            packed_attr_bytes(&world_mod, "PropVertexIn", 4..=7),
            std::mem::size_of::<PropInstance>()
        );

        let (bb_mod, _) = parse_with_layout(&shaders::billboard_3d_wgsl());
        assert_eq!(
            packed_attr_bytes(&bb_mod, "BillboardIn", 1..=5),
            std::mem::size_of::<BillboardInstance>()
        );

        let (water_mod, _) = parse_with_layout(&shaders::water_3d_wgsl());
        assert_eq!(
            packed_attr_bytes(&water_mod, "WaterIn", 1..=3),
            std::mem::size_of::<Water3DInstance>()
        );

        let (glow_mod, _) = parse_with_layout(&shaders::glow_3d_wgsl());
        assert_eq!(
            packed_attr_bytes(&glow_mod, "GlowIn", 1..=3),
            std::mem::size_of::<GlowInstance>()
        );

        assert_eq!(
            packed_attr_bytes(&hud_mod, "HudIn", 1..=3),
            std::mem::size_of::<HudInstance>()
        );
    }

    #[test]
    fn uniform_and_vertex_layouts_match_webgl2_limits() {
        assert_eq!(std::mem::size_of::<GpuLight3D>(), 32);
        assert_eq!(std::mem::size_of::<Scene3DUniform>(), 960);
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
        assert_eq!(390 / pw, 844 / ph);

        let (dw, dh) = compute_virtual_size(1920, 1080);
        let d_aspect = dw as f32 / dh as f32;
        assert!((d_aspect - (16.0 / 9.0)).abs() < 0.02);
        assert_eq!(1920 % dw, 0);
        assert_eq!(1080 % dh, 0);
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
            SpriteId::FloorMeadow,
            SpriteId::FloorMeadowFlower,
            SpriteId::FloorAutumn,
            SpriteId::FloorAutumnLeaves,
            SpriteId::FloorDesert,
            SpriteId::FloorDesertDune,
            SpriteId::FloorTundra,
            SpriteId::FloorTundraSnow,
            SpriteId::OutdoorWallTop,
            SpriteId::OutdoorWallSide,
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

        let (pw, ph) = compute_virtual_size(780, 1688);
        let (top_hud, right_hud) =
            safe_top_right_hud([118.0, 0.0, 68.0, 0.0], 780, 1688, pw as f32, ph as f32);
        assert!(top_hud > 28.0 && top_hud < 42.0, "unexpected top_hud={top_hud}");
        assert!(right_hud.abs() < 1e-4);
    }

    #[test]
    fn hdr_resolution_and_light_cap_fade_behave_cleanly() {
        assert_eq!(compute_hdr_size(1280, 720), (1280, 720));
        assert_eq!(compute_hdr_size(1920, 1080), (1920, 1080));
        assert_eq!(compute_hdr_size(1320, 1818), (1320, 1818)); // <= 2.4M pixel budget stays exact 1:1
        assert_eq!(compute_hdr_size(1688, 780), (1688, 780));
        assert_eq!(compute_hdr_size(780, 1688), (780, 1688));
        assert_eq!(compute_hdr_size(320, 200), (320, 200));
        let (uw, uh) = compute_hdr_size(3840, 2160);
        assert!((uw as u64) * (uh as u64) <= 2_400_000);
        assert!(uw >= 2000 && uh >= 1120);

        assert_eq!(compute_light_cap_fade(-20.0, Some(-19.5)), 1.0);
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
            ("magma_mine", models::build_magma_mine_mesh()),
            ("tesla_turret", models::build_tesla_turret_mesh()),
            ("outdoor_tree", models::build_outdoor_tree_mesh()),
            ("stone_lantern", models::build_stone_lantern_mesh()),
            ("standing_stone", models::build_standing_stone_mesh()),
            ("cursed_altar", models::build_cursed_altar_mesh()),
            ("bone_pile", models::build_bone_pile_mesh()),
            ("flame_plume", models::build_flame_plume_mesh()),
            ("steam_puff", models::build_steam_puff_mesh()),
            ("relic_orb", models::build_relic_orb_mesh()),
            ("desert_palm", models::build_desert_palm_mesh()),
            ("ice_spire", models::build_ice_spire_mesh()),
            ("campfire", models::build_campfire_mesh()),
            ("conduit_grate", models::build_conduit_grate_mesh()),
            ("rock_outcrop", models::build_rock_outcrop_mesh()),
            ("vine_coil", models::build_vine_coil_mesh()),
            ("spider_web", models::build_spider_web_mesh()),
        ];
        for (name, m) in char_meshes {
            models::assert_mesh_valid(name, &m);
        }

        let mut tiles = vec![TileKind::Wall; 10 * 10];
        for y in 1..9 {
            for x in 1..9 {
                tiles[y * 10 + x] = TileKind::Floor;
            }
        }
        tiles[3 * 10 + 3] = TileKind::Wall;
        tiles[5 * 10 + 5] = TileKind::Water;
        tiles[5 * 10 + 6] = TileKind::Pit;
        tiles[1 * 10 + 5] = TileKind::DoorOpen;
        tiles[8 * 10 + 5] = TileKind::PortcullisClosed;
        let snap = WorldSnapshot {
            tick: 0,
            time: 0.0,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 10,
                height: 10,
                tiles_rev: 1,
                tiles,
                overlays: vec![TileOverlayKind::None; 100],
                rooms: vec![RoomInfo {
                    id: 0,
                    kind: RoomKind::Hub,
                    biome: BiomeKind::HighlandRuins,
                    x: 1,
                    y: 1,
                    w: 8,
                    h: 8,
                    discovered: true,
                    cleared: true,
                    label: "Test".into(),
                }],
                active_room_id: 0,
                biome: BiomeKind::HighlandRuins,
                biome_seed: 42,
            },
            players: vec![],
            enemies: vec![],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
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
                biome: BiomeKind::HighlandRuins,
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
                biome: BiomeKind::AutumnSanctuary,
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
                biome: BiomeKind::Catacombs,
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
                biome: BiomeKind::ObsidianCitadel,
                x: 64,
                y: 2,
                w: 12,
                h: 9,
                discovered: false,
                cleared: false,
                label: "Boss Sanctum".into(),
            },
        ];

        let visible_ids: Vec<u8> = rooms
            .iter()
            .filter(|r| minimap_room_visible(r))
            .map(|r| r.id)
            .collect();
        assert_eq!(visible_ids, vec![0]);

        let (vx, vy, sx, sy) = minimap_discovered_bounds(&rooms).expect("1 discovered room");
        assert!((sx - 34.0).abs() < 1e-4);
        assert!((sy - 26.0).abs() < 1e-4);
        assert!((vx + sx * 0.5 - 8.0).abs() < 1e-4);
        assert!((vy + sy * 0.5 - 6.5).abs() < 1e-4);

        let mut rooms_revealed = rooms;
        rooms_revealed[2].discovered = true;
        let visible_after: Vec<u8> = rooms_revealed
            .iter()
            .filter(|r| minimap_room_visible(r))
            .map(|r| r.id)
            .collect();
        assert_eq!(visible_after, vec![0, 2]);
        let (_, _, sx2, sy2) =
            minimap_discovered_bounds(&rooms_revealed).expect("2 discovered rooms");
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

        assert!(volt.y > volt.x * 1.8 && volt.z > volt.y);
        assert!(frost.z > frost.y && frost.y > frost.x);
        assert!(prism.z > prism.x && prism.x > prism.y);
        assert_ne!(volt, frost);
        assert_ne!(volt, prism);
        assert_ne!(frost, prism);
        assert!(relic.x > relic.y && relic.z > relic.x);
        assert!(secret.y > secret.x && secret.y > secret.z);
        assert!(boss.x > boss.z && boss.x > boss.y * 1.8);
    }

    #[test]
    fn headless_scene_frame_lists_build_and_sort_without_wgpu() {
        let mut tiles = vec![TileKind::Floor; 12 * 12];
        let mut overlays = vec![TileOverlayKind::None; 12 * 12];
        overlays[5 * 12 + 5] = TileOverlayKind::Oil; // dry-floor oil without TileKind::Water!
        tiles[0] = TileKind::Wall;

        let snap = WorldSnapshot {
            tick: 10,
            time: 1.5,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 12,
                height: 12,
                tiles_rev: 1,
                tiles,
                overlays,
                rooms: vec![RoomInfo {
                    id: 0,
                    kind: RoomKind::Hub,
                    biome: BiomeKind::HighlandRuins,
                    x: 1,
                    y: 1,
                    w: 10,
                    h: 10,
                    discovered: true,
                    cleared: true,
                    label: "Hub".into(),
                }],
                active_room_id: 0,
                biome: BiomeKind::HighlandRuins,
                biome_seed: 42,
            },
            players: vec![PlayerSnapshot {
                id: 1,
                public_id: "p1".into(),
                name: "Merlin".into(),
                last_acked_seq: 0,
                x: 6.0,
                y: 6.0,
                vx: 3.0,
                vy: 0.0,
                aim_x: 1.0,
                aim_y: 0.0,
                hp: 100.0,
                max_hp: 100.0,
                alive: true,
                second_wind_ready: true,
                heal_cd: 0.0,
                heal_max_cd: 4.5,
                speed_boost: false,
                invuln_timer: 0.0,
                robe: RobeColor::Cobalt,
                hat: WizardHat::PointedHood,
                queue: vec![Element::Fire, Element::Shock],
                channeling: None,
                ward_element: None,
                ward_hp: 0.0,
                self_frozen: 0.0,
                status_wet: 0.0,
                status_burn: 0.0,
                status_frozen: 0.0,
                hit_flash: 0.0,
                anim_frame: 0,
                facing_left: false,
                relics: vec![],
            }],
            enemies: vec![EnemySnapshot {
                id: 10,
                kind: EnemyKind::Skeleton,
                x: 8.0,
                y: 5.0,
                vx: -1.5,
                vy: 0.0,
                facing_x: -1.0,
                facing_y: 0.0,
                hp: 20.0,
                max_hp: 40.0,
                radius: 0.45,
                ward_active: false,
                ward_hp: 0.0,
                boss_phase: 0,
                status_wet: 0.0,
                status_burn: 0.0,
                status_frozen: 0.0,
                hit_flash: 0.0,
                anim_frame: 0,
                channeling_raise: None,
                melee_windup: 0.0,
            }],
            props: vec![
                PropSnapshot {
                    id: 20,
                    kind: PropKind::GlassPrism,
                    x: 6.0,
                    y: 8.5, // closer to camera (+Z)
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.4,
                    hp: 50.0,
                    max_hp: 50.0,
                    charge: 0.0,
                    heat: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 21,
                    kind: PropKind::GlassPrism,
                    x: 6.0,
                    y: 3.5, // farther from camera (-Z)
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.4,
                    hp: 50.0,
                    max_hp: 50.0,
                    charge: 0.0,
                    heat: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 22,
                    kind: PropKind::MagmaMine,
                    x: 4.5,
                    y: 5.5,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.35,
                    hp: 20.0,
                    max_hp: 20.0,
                    charge: 0.0,
                    heat: 1.0,
                    angle: 0.0,
                    active: true,
                    owner: Some(1),
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 23,
                    kind: PropKind::TeslaTurret,
                    x: 7.5,
                    y: 5.5,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.4,
                    hp: 40.0,
                    max_hp: 40.0,
                    charge: 1.0,
                    heat: 0.0,
                    angle: 0.5,
                    active: true,
                    owner: Some(1),
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 24,
                    kind: PropKind::ShieldMonolith,
                    x: 5.5,
                    y: 7.0,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.45,
                    hp: 60.0,
                    max_hp: 60.0,
                    charge: 0.0,
                    heat: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: Some(1),
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
            ],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        let mut camera = CameraState::new();
        let particles = ParticleSystem::new();
        let cam = camera.update_3d(&snap, Some(1), &particles, 1.5, 0.016, 16.0 / 9.0, 640.0, 360.0);

        let mut fl = FrameLists::new();
        fl.build_scene_3d(&snap, &particles, &[], cam.cam_pos, cam.cam_fwd, cam.focus_xz, 1.5, 0.016);

        // No TileKind::Water visible -> reflection pass skipped & dry-floor oil refl_strength zeroed!
        assert!(!fl.has_visible_water);
        assert_eq!(fl.water_tiles.len(), 1);
        assert_eq!(fl.water_tiles[0].state[3], 0.0);

        // Articulated 3D wizard (robe + 2 boots + staff), skeleton (body + 2 legs), and dedicated MagmaMine / TeslaTurret / ShieldMonolith!
        assert_eq!(fl.char_insts[CharModel::WizardRobe as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::WizardBoot as usize].len(), 2);
        assert_eq!(fl.char_insts[CharModel::WizardStaff as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::Skeleton as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::MobLeg as usize].len(), 2);
        assert_eq!(fl.char_insts[CharModel::MagmaMine as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::TeslaTurret as usize].len(), 1);
        assert_eq!(fl.pillar_opaque_insts.len(), 1); // pure ShieldMonolith only!

        // Lighting emits point lights for MagmaMine, TeslaTurret & ShieldMonolith
        let mut lighting = crate::lighting::LightingState::new();
        let (scene_uni, _) = lighting.build_scene_uniforms(
            &snap,
            &[],
            cam.cam_pos,
            cam.cam_fwd,
            cam.focus_xz,
            cam.snapped_main_vp,
            cam.snapped_refl_vp,
            0.0,
            1.0,
            1.0,
            1.5,
            0.016,
        );
        assert!(scene_uni.counts_flags[0] as usize >= 3);

        // Corner minimap renders discovered-room tactical pips for MagmaMine (orange) & TeslaTurret (cyan)
        let mut hud_out = Vec::new();
        crate::hud::push_corner_minimap(&mut hud_out, &snap, [0.0; 4], 1280, 720, 412.0, 232.0, 1.5);
        assert!(hud_out.iter().any(|h| h.tint == [1.0, 0.48, 0.16, 0.96]));
        assert!(hud_out.iter().any(|h| h.tint == [0.42, 0.95, 1.0, 0.96]));

        // Translucent prisms sorted strictly back-to-front (farther z=3.5 drawn BEFORE nearer z=8.5!)
        assert_eq!(fl.prism_insts.len(), 2);
        assert!(
            fl.prism_insts[0].pos_scale[2] < fl.prism_insts[1].pos_scale[2],
            "expected back-to-front translucent sort: {:?}",
            fl.prism_insts.iter().map(|p| p.pos_scale[2]).collect::<Vec<_>>()
        );

        // Headless HUD overlay builds pips, reticle, enemy HP bar & minimap without wgpu!
        let mut hud_out = Vec::new();
        hud::build_hud_overlay(
            &mut hud_out,
            &snap,
            &camera,
            Some(1),
            cam.focus_xz,
            [0.0; 4],
            1280,
            720,
            412.0,
            232.0,
            1.5,
        );
        assert!(!hud_out.is_empty());
        assert_ne!(cam.focus_xz, Vec2::ZERO);
    }

    #[test]
    fn v3_walk_vs_aim_legs_windup_invuln_and_heal_vfx() {
        let mut snap = WorldSnapshot {
            tick: 1,
            time: 1.0,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 12,
                height: 12,
                tiles_rev: 1,
                tiles: vec![TileKind::Floor; 12 * 12],
                overlays: vec![TileOverlayKind::None; 12 * 12],
                rooms: vec![RoomInfo {
                    id: 0,
                    kind: RoomKind::Hub,
                    biome: BiomeKind::HighlandRuins,
                    x: 1,
                    y: 1,
                    w: 10,
                    h: 10,
                    discovered: true,
                    cleared: true,
                    label: "Hub".into(),
                }],
                active_room_id: 0,
                biome: BiomeKind::HighlandRuins,
                biome_seed: 42,
            },
            players: vec![PlayerSnapshot {
                id: 1,
                public_id: "p1".into(),
                name: "Merlin".into(),
                last_acked_seq: 0,
                x: 6.0,
                y: 6.0,
                vx: 4.5, // walking +X (east, yaw = +pi/2)
                vy: 0.0,
                aim_x: 0.0, // aiming +Z (south, yaw = 0) -> 90° strafe!
                aim_y: 1.0,
                hp: 60.0,
                max_hp: 100.0,
                alive: true,
                second_wind_ready: true,
                heal_cd: 0.0,
                heal_max_cd: 4.5,
                speed_boost: false,
                invuln_timer: 0.35,
                robe: RobeColor::Cobalt,
                hat: WizardHat::PointedHood,
                queue: vec![],
                channeling: None,
                ward_element: None,
                ward_hp: 0.0,
                self_frozen: 0.0,
                status_wet: 0.0,
                status_burn: 0.0,
                status_frozen: 0.0,
                hit_flash: 0.0,
                anim_frame: 0,
                facing_left: false,
                relics: vec![],
            }],
            enemies: vec![EnemySnapshot {
                id: 10,
                kind: EnemyKind::Skeleton,
                x: 7.5,
                y: 6.0,
                vx: 0.0,
                vy: 0.0,
                facing_x: -1.0,
                facing_y: 0.0,
                hp: 40.0,
                max_hp: 40.0,
                radius: 0.45,
                ward_active: false,
                ward_hp: 0.0,
                boss_phase: 0,
                status_wet: 0.0,
                status_burn: 0.0,
                status_frozen: 0.0,
                hit_flash: 0.0,
                anim_frame: 0,
                channeling_raise: None,
                melee_windup: 0.85,
            }],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        let mut camera = CameraState::new();
        let mut particles = ParticleSystem::new();
        let mut fl = FrameLists::new();

        // Tick 1: 90° strafe + enemy windup + player invuln
        let cam = camera.update_3d(&snap, Some(1), &particles, 1.0, 0.016, 16.0 / 9.0, 640.0, 360.0);
        particles.update(&snap, &[], cam.focus_xz, 0.016);
        fl.build_scene_3d(&snap, &particles, &[], cam.cam_pos, cam.cam_fwd, cam.focus_xz, 1.0, 0.016);

        let robe = fl.char_insts[CharModel::WizardRobe as usize][0];
        let boot = fl.char_insts[CharModel::WizardBoot as usize][0];
        // Upper robe aims south (~0.0), boots orient east (~+pi/2) along walk direction!
        assert!(robe.rot_emissive[1].abs() < 0.05);
        assert!((boot.rot_emissive[1] - std::f32::consts::FRAC_PI_2).abs() < 0.05);
        // Invuln flicker emits elevated flash or protective shimmer
        assert!(robe.scale_xyz[3] > 0.0 || robe.rot_emissive[3] > 0.0);

        // Enemy melee windup swells scale & boosts amber-crimson emissive
        let skel = fl.char_insts[CharModel::Skeleton as usize][0];
        assert!(skel.scale_xyz[0] > 1.05);
        assert!(skel.rot_emissive[3] > 0.25);

        // Tick 2: Backpedal (walking -Z while aiming +Z) -> legs clamp within ±100° of upper torso (zero owl-neck!)
        // AND CastHeal (`heal_cd` jumps 0.0 -> 4.5) triggers emerald sparkles + shockwave + glow!
        snap.tick = 2;
        snap.players[0].vx = 0.0;
        snap.players[0].vy = -4.5;
        snap.players[0].heal_cd = 4.5;
        let prev_parts = particles.particles.len();
        particles.update(&snap, &[], cam.focus_xz, 0.016);
        assert!(particles.particles.len() > prev_parts + 10);
        assert!(!particles.shockwaves.is_empty());

        fl.build_scene_3d(&snap, &particles, &[], cam.cam_pos, cam.cam_fwd, cam.focus_xz, 1.05, 0.016);
        let robe2 = fl.char_insts[CharModel::WizardRobe as usize][0];
        let boot2 = fl.char_insts[CharModel::WizardBoot as usize][0];
        let mut twist = (boot2.rot_emissive[1] - robe2.rot_emissive[1]).rem_euclid(std::f32::consts::TAU);
        if twist > std::f32::consts::PI {
            twist -= std::f32::consts::TAU;
        }
        assert!(twist.abs() <= 100.5_f32.to_radians(), "owl-neck twist exceeded ±100°: {twist}");
        // Emerald heal glow emitted
        assert!(fl.glow_insts.iter().any(|g| g.color_alpha[1] > 0.9 && g.color_alpha[0] < 0.35));
    }

    #[test]
    fn v3_biomes_chunk_culling_fow_mask_and_spawn_telegraphs() {
        // 1. Validate all 4 biomes build outward-CCW chunked meshes + lower outdoor perimeter walls
        let mut tiles = vec![TileKind::Void; 12 * 12];
        for y in 1..11 {
            for x in 1..11 {
                tiles[y * 12 + x] = if x == 1 || x == 10 || y == 1 || y == 10 {
                    TileKind::Wall
                } else {
                    TileKind::Floor
                };
            }
        }
        tiles[5 * 12 + 5] = TileKind::Water;
        let base_snap = |biome: BiomeKind| WorldSnapshot {
            tick: 1,
            time: 1.0,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 12,
                height: 12,
                tiles_rev: 1,
                tiles: tiles.clone(),
                overlays: vec![TileOverlayKind::None; 12 * 12],
                rooms: vec![RoomInfo {
                    id: 0,
                    kind: RoomKind::Hub,
                    biome,
                    x: 1,
                    y: 1,
                    w: 10,
                    h: 10,
                    discovered: true,
                    cleared: true,
                    label: "Moonlit Camp".into(),
                }],
                active_room_id: 0,
                biome,
                biome_seed: 1337,
            },
            players: vec![],
            enemies: vec![],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        let mut max_y_highland = 0.0_f32;
        let mut max_y_crypt = 0.0_f32;
        for biome in BiomeKind::ALL {
            let s = base_snap(biome);
            let mut m = CpuMesh::new();
            let mut chunks = Vec::new();
            mesh::build_dungeon_chunks(&s, &mut m, &mut chunks);
            models::assert_mesh_valid(biome.display_name(), &m);
            assert!(!chunks.is_empty());
            let my = m.vertices.iter().map(|v| v.pos[1]).fold(0.0_f32, f32::max);
            if biome == BiomeKind::HighlandRuins {
                max_y_highland = my;
            } else if biome == BiomeKind::Catacombs {
                max_y_crypt = my;
            }
            let prof = crate::lighting::biome_visual_profile(biome, 1337);
            assert_eq!(prof.is_outdoor, biome.is_outdoor());
            if biome.is_outdoor() {
                assert!(prof.sun_strength >= 0.65);
            }
        }
        assert!(
            max_y_highland < 1.0 && max_y_crypt > 1.5,
            "expected outdoor perimeter parapets (<1.0) vs indoor walls (>1.5), got {max_y_highland} vs {max_y_crypt}"
        );

        // 2. Spacious 120×90 map splits into 16×16 chunks & culls >70% outside focus radius
        let big_w = 120usize;
        let big_h = 90usize;
        let mut big_tiles = vec![TileKind::Floor; big_w * big_h];
        for x in 0..big_w {
            big_tiles[x] = TileKind::Wall;
            big_tiles[(big_h - 1) * big_w + x] = TileKind::Wall;
        }
        let mut big_snap = base_snap(BiomeKind::AutumnSanctuary);
        big_snap.map.width = big_w as u16;
        big_snap.map.height = big_h as u16;
        big_snap.map.tiles = big_tiles;
        big_snap.map.overlays = vec![TileOverlayKind::None; big_w * big_h];
        big_snap.map.rooms = vec![
            RoomInfo {
                id: 0,
                kind: RoomKind::Hub,
                biome: BiomeKind::AutumnSanctuary,
                x: 2,
                y: 2,
                w: 18,
                h: 12,
                discovered: true,
                cleared: true,
                label: "Vestibule".into(),
            },
            RoomInfo {
                id: 1,
                kind: RoomKind::Combat,
                biome: BiomeKind::AutumnSanctuary,
                x: 26,
                y: 2,
                w: 18,
                h: 12,
                discovered: false,
                cleared: false,
                label: "Hidden Courtyard".into(),
            },
        ];
        big_snap.spawn_telegraphs = vec![
            SpawnTelegraph { x: 10.0, y: 8.0, progress: 0.65, is_boss: false },
            SpawnTelegraph { x: 14.0, y: 8.0, progress: 0.80, is_boss: true },
        ];

        let mut big_mesh = CpuMesh::new();
        let mut big_chunks = Vec::new();
        mesh::build_dungeon_chunks(&big_snap, &mut big_mesh, &mut big_chunks);
        assert!(big_chunks.len() >= 40, "expected >=40 chunks on 120x90 map, got {}", big_chunks.len());
        let visible_chunks = big_chunks
            .iter()
            .filter(|c| chunk_visible_from_focus(c, Vec2::new(10.0, 8.0), 24.0))
            .count();
        assert!(visible_chunks > 0 && visible_chunks * 4 < big_chunks.len());

        // 3. Per-tile Fog-of-War discovery mask reveals discovered room (`255`) and shrouds undiscovered interior (`0`)
        let mut fow_mask = Vec::new();
        build_fow_mask(&big_snap, &mut fow_mask);
        assert_eq!(fow_mask.len(), big_w * big_h);
        assert_eq!(fow_mask[8 * big_w + 10], 255); // inside discovered Vestibule
        assert_eq!(fow_mask[8 * big_w + 35], 0); // deep inside undiscovered Courtyard -> strictly shrouded!

        // 4. Spawn telegraphs emit portal rings, glow halos, particles & dynamic point lights!
        let mut camera = CameraState::new();
        let mut particles = ParticleSystem::new();
        let mut fl = FrameLists::new();
        let mut lighting = crate::lighting::LightingState::new();
        let cam = camera.update_3d(&big_snap, None, &particles, 1.0, 0.016, 16.0 / 9.0, 640.0, 360.0);
        // Step ambient particle timer past 0.033s so telegraph sparks emit
        particles.update(&big_snap, &fow_mask, Vec2::new(11.0, 8.0), 0.04);
        assert!(!particles.particles.is_empty());

        fl.build_scene_3d(&big_snap, &particles, &fow_mask, cam.cam_pos, cam.cam_fwd, Vec2::new(11.0, 8.0), 1.0, 0.016);
        assert!(fl.bb_blend.len() >= 6); // rings + vertical beams for 2 telegraphs
        assert!(fl.glow_insts.len() >= 4);

        let (uni, _) = lighting.build_scene_uniforms(
            &big_snap,
            &fow_mask,
            cam.cam_pos,
            cam.cam_fwd,
            Vec2::new(11.0, 8.0),
            cam.snapped_main_vp,
            cam.snapped_refl_vp,
            0.0,
            1.0,
            1.0,
            1.0,
            0.016,
        );
        assert!(uni.counts_flags[0] as usize >= 2); // dynamic lights for both telegraphs
        assert_eq!(uni.mist_color_params[3], 1.0); // FoW mist enabled while undiscovered rooms exist

        // 5. Honest PropKind::Campfire emits sculpted 3D Campfire + FlamePlume (lit) & OutdoorTrees on discovered perimeter walls
        let mut outdoor = base_snap(BiomeKind::HighlandRuins);
        outdoor.props.push(PropSnapshot {
            id: 99,
            kind: PropKind::Campfire,
            x: 5.0,
            y: 5.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.38,
            hp: 100.0,
            max_hp: 100.0,
            heat: 1.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
            vine_bound: false,
            anchor_x: 0.0,
            anchor_y: 0.0,
        });
        fl.build_scene_3d(&outdoor, &particles, &[], cam.cam_pos, cam.cam_fwd, Vec2::new(6.0, 6.0), 1.0, 0.016);
        assert_eq!(fl.char_insts[CharModel::Campfire as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::FlamePlume as usize].len(), 1);
        assert!(fl.brazier_insts.is_empty());
        assert!(!fl.char_insts[CharModel::OutdoorTree as usize].is_empty());

        // Point-to-segment distance accurately ranks a long wall passing right next to focus!
        let d_long_wall = crate::lighting::point_to_seg_dist(Vec2::new(10.0, 5.0), [0.0, 4.0, 40.0, 4.0]);
        assert!((d_long_wall - 1.0).abs() < 1e-4);
    }

    #[test]
    fn v31_airtight_fow_culling_3d_overlays_and_six_biomes() {
        // Two rooms separated by solid wall: Room 0 discovered (x=2..12), Room 1 UNDISCOVERED (x=16..26)
        let w = 32usize;
        let h = 16usize;
        let mut tiles = vec![TileKind::Wall; w * h];
        let mut overlays = vec![TileOverlayKind::None; w * h];
        for y in 2..12 {
            for x in 2..12 {
                tiles[y * w + x] = TileKind::Floor;
            }
            for x in 16..26 {
                tiles[y * w + x] = TileKind::Floor;
            }
        }
        // Populate UNDISCOVERED Room 1 with Water, Ice, Oil, Fire, Steam & Electrified overlays!
        tiles[5 * w + 20] = TileKind::Water;
        overlays[5 * w + 21] = TileOverlayKind::Ice;
        overlays[5 * w + 22] = TileOverlayKind::Oil;
        overlays[6 * w + 20] = TileOverlayKind::Fire;
        overlays[6 * w + 21] = TileOverlayKind::Steam;
        overlays[6 * w + 22] = TileOverlayKind::Electrified;

        let mut snap = WorldSnapshot {
            tick: 1,
            time: 1.0,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::ActiveRun {
                floor: 1,
                seed: 77,
                elapsed_secs: 5.0,
                rooms_cleared: 0,
                total_combat_rooms: 1,
            },
            map: TileMapSnapshot {
                width: w as u16,
                height: h as u16,
                tiles_rev: 1,
                tiles,
                overlays,
                rooms: vec![
                    RoomInfo {
                        id: 0,
                        kind: RoomKind::Hub,
                        biome: BiomeKind::DesertOasis,
                        x: 2,
                        y: 2,
                        w: 10,
                        h: 10,
                        discovered: true,
                        cleared: true,
                        label: "Start".into(),
                    },
                    RoomInfo {
                        id: 1,
                        kind: RoomKind::Combat,
                        biome: BiomeKind::DesertOasis,
                        x: 16,
                        y: 2,
                        w: 10,
                        h: 10,
                        discovered: false,
                        cleared: false,
                        label: "Hidden Basin".into(),
                    },
                ],
                active_room_id: 0,
                biome: BiomeKind::DesertOasis,
                biome_seed: 99,
            },
            players: vec![],
            enemies: vec![],
            props: vec![
                PropSnapshot {
                    id: 1,
                    kind: PropKind::BonePile,
                    x: 6.0,
                    y: 6.0,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.4,
                    hp: 20.0,
                    max_hp: 20.0,
                    heat: 0.0,
                    charge: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 2,
                    kind: PropKind::RelicPickup,
                    x: 8.0,
                    y: 6.0,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.4,
                    hp: 20.0,
                    max_hp: 20.0,
                    heat: 0.0,
                    charge: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
            ],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        let mut fow = Vec::new();
        build_fow_mask(&snap, &mut fow);
        let mut camera = CameraState::new();
        let particles = ParticleSystem::new();
        let mut fl = FrameLists::new();
        let mut lighting = crate::lighting::LightingState::new();

        // Focus right near the divider so Room 1 is well inside the 17-tile cull radius!
        let focus = Vec2::new(14.0, 6.0);
        let cam = camera.update_3d(&snap, None, &particles, 1.0, 0.016, 16.0 / 9.0, 640.0, 360.0);
        fl.build_scene_3d(&snap, &particles, &fow, cam.cam_pos, cam.cam_fwd, focus, 1.0, 0.016);

        // ZERO water/ice/oil tiles, ZERO 3D flames, ZERO 3D steam puffs leak from undiscovered Room 1!
        assert!(fl.water_tiles.is_empty(), "undiscovered water/ice/oil leaked!");
        assert!(!fl.has_visible_water);
        assert!(fl.char_insts[CharModel::FlamePlume as usize].is_empty(), "undiscovered Fire leaked!");
        assert!(fl.steam_puff_insts.is_empty(), "undiscovered Steam leaked!");

        // Discovered Room 0 emits sculpted 3D BonePile, RelicOrb, and DesertPalm scenery (zero 2D PropBonePile/PropRelicPickup)!
        assert_eq!(fl.char_insts[CharModel::BonePile as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::RelicOrb as usize].len(), 1);
        assert!(fl.bb_cutout.is_empty());
        assert!(!fl.char_insts[CharModel::DesertPalm as usize].is_empty());

        // ZERO overlay lights from undiscovered Room 1!
        let (uni_hidden, _) = lighting.build_scene_uniforms(
            &snap, &fow, cam.cam_pos, cam.cam_fwd, focus, cam.snapped_main_vp, cam.snapped_refl_vp,
            0.0, 1.0, 1.0, 1.0, 0.016,
        );
        // Only the 1 discovered RelicPickup light in Room 0 should exist (0 Fire/Electric overlay lights from Room 1!)
        assert_eq!(uni_hidden.counts_flags[0] as usize, 1);

        // Now discover Room 1 -> water, ice, oil, 3D FlamePlume, translucent 3D SteamPuff & overlay lights appear!
        snap.map.rooms[1].discovered = true;
        build_fow_mask(&snap, &mut fow);
        fl.build_scene_3d(&snap, &particles, &fow, cam.cam_pos, cam.cam_fwd, focus, 1.0, 0.016);
        assert!(fl.has_visible_water);
        assert_eq!(fl.water_tiles.len(), 4); // Water + Ice + Oil + Electrified
        assert!(!fl.char_insts[CharModel::FlamePlume as usize].is_empty());
        assert_eq!(fl.steam_puff_insts.len(), 1);

        let (uni_vis, _) = lighting.build_scene_uniforms(
            &snap, &fow, cam.cam_pos, cam.cam_fwd, focus, cam.snapped_main_vp, cam.snapped_refl_vp,
            0.0, 1.0, 1.0, 1.0, 0.016,
        );
        assert!(uni_vis.counts_flags[0] as usize >= 2);

        // Switch biome to FrostTundra -> emits sculpted 3D IceSpires!
        snap.map.biome = BiomeKind::FrostTundra;
        for r in &mut snap.map.rooms {
            r.biome = BiomeKind::FrostTundra;
        }
        fl.build_scene_3d(&snap, &particles, &fow, cam.cam_pos, cam.cam_fwd, focus, 1.0, 0.016);
        assert!(!fl.char_insts[CharModel::IceSpire as usize].is_empty());

        // Honest, purpose-built props verification:
        // Campfire (lit vs doused), LanternPost, Brazier, and ConduitGrate render their own true 3D models!
        snap.props.push(PropSnapshot {
            id: 3,
            kind: PropKind::Campfire,
            x: 7.0,
            y: 6.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.38,
            hp: 100.0,
            max_hp: 100.0,
            heat: 1.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
            vine_bound: false,
            anchor_x: 0.0,
            anchor_y: 0.0,
        });
        snap.props.push(PropSnapshot {
            id: 4,
            kind: PropKind::LanternPost,
            x: 8.0,
            y: 6.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.28,
            hp: 100.0,
            max_hp: 100.0,
            heat: 0.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
            vine_bound: false,
            anchor_x: 0.0,
            anchor_y: 0.0,
        });
        snap.props.push(PropSnapshot {
            id: 5,
            kind: PropKind::Brazier,
            x: 9.0,
            y: 6.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.30,
            hp: 100.0,
            max_hp: 100.0,
            heat: 1.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
            vine_bound: false,
            anchor_x: 0.0,
            anchor_y: 0.0,
        });
        snap.props.push(PropSnapshot {
            id: 6,
            kind: PropKind::ConduitGrate,
            x: 10.0,
            y: 6.0,
            vx: 0.0,
            vy: 0.0,
            radius: 0.42,
            hp: 100.0,
            max_hp: 100.0,
            heat: 0.0,
            charge: 0.0,
            angle: 0.0,
            active: true,
            owner: None,
            relic_kind: None,
            vine_bound: false,
            anchor_x: 0.0,
            anchor_y: 0.0,
        });

        fl.build_scene_3d(&snap, &particles, &fow, cam.cam_pos, cam.cam_fwd, focus, 1.0, 0.016);
        assert_eq!(fl.char_insts[CharModel::Campfire as usize].len(), 1);
        assert_eq!(fl.char_insts[CharModel::StoneLantern as usize].len(), 1);
        assert_eq!(fl.brazier_insts.len(), 1);
        assert_eq!(fl.char_insts[CharModel::ConduitGrate as usize].len(), 1);
    }

    #[test]
    fn per_room_biomes_render_distinct_scenery_wall_heights_and_smooth_crossfade() {
        // Two discovered rooms on the SAME floor: Room 0 = DesertOasis (outdoor, low walls + palms),
        // Room 1 = Catacombs (indoor, tall walls + iron braziers, zero trees).
        let w = 32usize;
        let h = 16usize;
        let mut tiles = vec![TileKind::Wall; w * h];
        for y in 2..12 {
            for x in 2..12 {
                tiles[y * w + x] = TileKind::Floor;
            }
            for x in 18..28 {
                tiles[y * w + x] = TileKind::Floor;
            }
        }
        let mut snap = WorldSnapshot {
            tick: 1,
            time: 1.0,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::ActiveRun {
                floor: 1,
                seed: 101,
                elapsed_secs: 2.0,
                rooms_cleared: 0,
                total_combat_rooms: 1,
            },
            map: TileMapSnapshot {
                width: w as u16,
                height: h as u16,
                tiles_rev: 1,
                tiles,
                overlays: vec![TileOverlayKind::None; w * h],
                rooms: vec![
                    RoomInfo {
                        id: 0,
                        kind: RoomKind::Hub,
                        biome: BiomeKind::DesertOasis,
                        x: 2,
                        y: 2,
                        w: 10,
                        h: 10,
                        discovered: true,
                        cleared: true,
                        label: "Dune Gate".into(),
                    },
                    RoomInfo {
                        id: 1,
                        kind: RoomKind::Combat,
                        biome: BiomeKind::Catacombs,
                        x: 18,
                        y: 2,
                        w: 10,
                        h: 10,
                        discovered: true,
                        cleared: false,
                        label: "Crypt Hall".into(),
                    },
                ],
                active_room_id: 0,
                biome: BiomeKind::DesertOasis,
                biome_seed: 101,
            },
            players: vec![],
            enemies: vec![],
            props: vec![
                PropSnapshot {
                    id: 10,
                    kind: PropKind::Brazier,
                    x: 6.0,
                    y: 6.0,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.30,
                    hp: 100.0,
                    max_hp: 100.0,
                    heat: 1.0,
                    charge: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
                PropSnapshot {
                    id: 11,
                    kind: PropKind::Brazier,
                    x: 22.0,
                    y: 6.0,
                    vx: 0.0,
                    vy: 0.0,
                    radius: 0.30,
                    hp: 100.0,
                    max_hp: 100.0,
                    heat: 1.0,
                    charge: 0.0,
                    angle: 0.0,
                    active: true,
                    owner: None,
                    relic_kind: None,
                    vine_bound: false,
                    anchor_x: 0.0,
                    anchor_y: 0.0,
                },
            ],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            spawn_telegraphs: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.0,
            players_on_summon: 0,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        // 1. Static chunk mesh produces BOTH low outdoor walls (<1.0) in Room 0 AND tall crypt walls (>1.5) in Room 1!
        let mut cpu_mesh = CpuMesh::new();
        let mut chunks = Vec::new();
        mesh::build_dungeon_chunks(&snap, &mut cpu_mesh, &mut chunks);
        models::assert_mesh_valid("multi_biome_floor", &cpu_mesh);
        let max_y_left = cpu_mesh
            .vertices
            .iter()
            .filter(|v| v.pos[0] < 13.0)
            .map(|v| v.pos[1])
            .fold(0.0_f32, f32::max);
        let max_y_right = cpu_mesh
            .vertices
            .iter()
            .filter(|v| v.pos[0] > 17.0)
            .map(|v| v.pos[1])
            .fold(0.0_f32, f32::max);
        assert!(
            max_y_left < 1.0 && max_y_right > 1.5,
            "expected outdoor Desert wall (<1.0) vs indoor Crypt wall (>1.5), got {max_y_left} vs {max_y_right}"
        );

        // 2. Outdoor palms appear ONLY around Room 0 (x < 15), NEVER around indoor Crypt Room 1!
        let mut fl = FrameLists::new();
        let particles = ParticleSystem::new();
        let mut camera = CameraState::new();
        let focus = Vec2::new(15.0, 7.0);
        let cam = camera.update_3d(&snap, None, &particles, 1.0, 0.016, 16.0 / 9.0, 640.0, 360.0);
        fl.build_scene_3d(&snap, &particles, &[], cam.cam_pos, cam.cam_fwd, focus, 1.0, 0.016);
        assert!(!fl.char_insts[CharModel::DesertPalm as usize].is_empty());
        assert!(fl
            .char_insts[CharModel::DesertPalm as usize]
            .iter()
            .all(|p| p.pos_scale[0] < 15.5));

        // 3. Smooth atmospheric lighting cross-fade when crossing from DesertOasis (Room 0) to Catacombs (Room 1)
        let mut lighting = crate::lighting::LightingState::new();
        let (u_desert, _) = lighting.build_scene_uniforms(
            &snap, &[], cam.cam_pos, cam.cam_fwd, focus, cam.snapped_main_vp, cam.snapped_refl_vp,
            0.0, 1.0, 1.0, 1.0, 0.016,
        );
        assert!(u_desert.sun_dir_strength[3] > 0.7);
        assert!((u_desert.sun_color_mist[3] - 1.0).abs() < 1e-4);

        // Step into Room 1 (Catacombs): after 1 frame, lighting blends partway instead of snapping!
        snap.map.active_room_id = 1;
        snap.map.biome = BiomeKind::Catacombs;
        let (u_mid, _) = lighting.build_scene_uniforms(
            &snap, &[], cam.cam_pos, cam.cam_fwd, focus, cam.snapped_main_vp, cam.snapped_refl_vp,
            0.0, 1.0, 1.0, 1.1, 0.1,
        );
        assert!(
            u_mid.sun_dir_strength[3] < u_desert.sun_dir_strength[3]
                && u_mid.sun_dir_strength[3] > 0.25,
            "expected smooth cross-fade on sun strength, got {}",
            u_mid.sun_dir_strength[3]
        );
        assert!(u_mid.sun_color_mist[3] < 0.9 && u_mid.sun_color_mist[3] > 0.1);
    }

    #[test]
    fn pure_rust_ui_renders_all_screens_and_preview_requests_headlessly() {
        use wizzed_proto::{
            BiomeKind, Element, GamePhase, PlayerSnapshot, RelicKind, RobeColor, TileKind,
            TileMapSnapshot, WizardHat, WorldSnapshot,
        };

        let mut snap = WorldSnapshot {
            tick: 10,
            time: 1.5,
            friendly_fire: true,
            paused: false,
            phase: GamePhase::Hub,
            map: TileMapSnapshot {
                width: 8,
                height: 8,
                tiles_rev: 1,
                biome: BiomeKind::HighlandRuins,
                biome_seed: 7,
                tiles: vec![TileKind::Floor; 64],
                overlays: vec![wizzed_proto::TileOverlayKind::None; 64],
                rooms: vec![],
                active_room_id: 0,
            },
            players: vec![PlayerSnapshot {
                id: 1,
                public_id: "p1".into(),
                name: "N".into(),
                last_acked_seq: 1,
                x: 4.0,
                y: 4.0,
                vx: 0.0,
                vy: 0.0,
                aim_x: 1.0,
                aim_y: 0.0,
                hp: 82.0,
                max_hp: 100.0,
                alive: true,
                second_wind_ready: true,
                robe: RobeColor::Amethyst,
                hat: WizardHat::SparkCrown,
                relics: vec![RelicKind::SteamDetonator, RelicKind::FrostSkates],
                queue: vec![Element::Fire],
                status_wet: 0.0,
                status_burn: 0.0,
                status_frozen: 0.0,
                self_frozen: 0.0,
                ward_element: Some(Element::Shield),
                ward_hp: 40.0,
                channeling: None,
                anim_frame: 0,
                facing_left: false,
                hit_flash: 0.0,
                heal_cd: 0.0,
                heal_max_cd: 4.5,
                speed_boost: false,
                invuln_timer: 0.0,
            }],
            enemies: vec![],
            spawn_telegraphs: vec![],
            props: vec![],
            projectiles: vec![],
            beams: vec![],
            singularities: vec![],
            floating_texts: vec![],
            events: vec![],
            summon_progress: 0.4,
            players_on_summon: 1,
            hitstop_secs: 0.0,
            shake_intensity: 0.0,
        };

        let mut ui = UiState::new();
        let mut prefs = HostPrefs::default();

        // 1. Hub HUD + Desktop bar
        let vm = UiViewModel {
            snapshot: Some(&snap),
            local_player_id: Some(1),
            room_label: "Camp",
            backend_fps_label: "WebGPU 60fps",
            screen_w_pts: 1280.0,
            screen_h_pts: 720.0,
            pixels_per_point: 2.0,
            safe_insets_pts: [0.0; 4],
            time_secs: 1.0,
            prefs: &prefs,
            leaderboard: &[],
            leaderboard_loaded: true,
            connection_toast: None,
        };
        let (out1, _) = ui.run(&vm, None, 0.016);
        assert!(!out1.shapes.is_empty(), "Hub HUD must emit egui shapes");
        assert!((out1.pixels_per_point - 2.0).abs() < 1e-4, "expected exact 2x PPP, got {}", out1.pixels_per_point);
        assert_eq!(ui.draft_robe, RobeColor::Amethyst);
        assert_eq!(ui.draft_hat, WizardHat::SparkCrown);

        // 2. Open Loadout modal -> 3D preview animates rotation!
        ui.show_loadout = true;
        let (req_a, anim_a) = ui.preview_request();
        assert!(anim_a);
        let (out2, _) = ui.run(&vm, None, 0.1);
        assert!(!out2.shapes.is_empty());
        let (req_b, _) = ui.preview_request();
        assert!(req_b.yaw != req_a.yaw, "Loadout 3D wizard preview must rotate smoothly");

        // 3. Spell Guide modal
        ui.show_loadout = false;
        ui.toggle_guide();
        assert!(ui.is_modal_open(Some(&snap), Some(1)));
        let (out3, _) = ui.run(&vm, None, 0.016);
        assert!(!out3.shapes.is_empty());
        ui.close_all_modals();

        // 4. Relic Draft, Victory, GameOver + TouchOverlay on compact iPhone viewport
        prefs.touch_enabled = true;
        prefs.is_coarse_pointer = true;
        for phase in [
            GamePhase::RelicDraft {
                floor: 1,
                choices: [
                    RelicKind::SteamDetonator,
                    RelicKind::FrostSkates,
                    RelicKind::HeavyShove,
                ],
                time_left: 9.0,
                picked_by: vec![],
            },
            GamePhase::Victory {
                floor: 1,
                clear_secs: 18.4,
                seed: 42,
            },
            GamePhase::GameOver {
                floor: 2,
                rooms_cleared: 3,
                seed: 99,
            },
        ] {
            snap.phase = phase;
            let vm_mob = UiViewModel {
                snapshot: Some(&snap),
                local_player_id: Some(1),
                room_label: "F1 Meadow",
                backend_fps_label: "WebGPU 60fps",
                screen_w_pts: 844.0,
                screen_h_pts: 390.0,
                pixels_per_point: 3.0,
                safe_insets_pts: [0.0, 47.0, 21.0, 47.0],
                time_secs: 2.0,
                prefs: &prefs,
                leaderboard: &[],
                leaderboard_loaded: true,
                connection_toast: None,
            };
            let (out, _) = ui.run(&vm_mob, None, 0.016);
            assert!(!out.shapes.is_empty());
            // Ensure crisp 3x PPP AND NO modal shape overflows horizontally outside the iPhone screen!
            let (out2, _) = ui.run(&vm_mob, None, 0.016);
            assert!(
                (out2.pixels_per_point - 3.0).abs() < 1e-4,
                "expected exact 3x PPP without zoom_factor drift, got {}",
                out2.pixels_per_point
            );
            for cs in &out2.shapes {
                let r = cs.shape.visual_bounding_rect();
                if r.is_positive() && r.width() < vm_mob.screen_w_pts - 1.0 {
                    assert!(
                        r.min.x >= -2.0 && r.max.x <= vm_mob.screen_w_pts + 2.0,
                        "Modal shape overflowed mobile screen width ({}pt): {:?}",
                        vm_mob.screen_w_pts,
                        r
                    );
                }
            }
        }

        // 5. Verify mobile `= MENU` button sits inside `hud_rects` (so TouchOverlay never steals it)
        //    and responds to a single-frame fast touch tap (down + up without same-frame PointerGone)!
        snap.phase = GamePhase::Hub;
        let vm_hub_mob = UiViewModel {
            snapshot: Some(&snap),
            local_player_id: Some(1),
            room_label: "Camp",
            backend_fps_label: "WebGPU 60fps",
            screen_w_pts: 844.0,
            screen_h_pts: 390.0,
            pixels_per_point: 3.0,
            safe_insets_pts: [0.0, 47.0, 21.0, 47.0],
            time_secs: 3.0,
            prefs: &prefs,
            leaderboard: &[],
            leaderboard_loaded: true,
            connection_toast: None,
        };
        assert!(!ui.toolbar_open);
        let _ = ui.run(&vm_hub_mob, None, 0.016);
        assert!(
            !ui.hud_rects.is_empty(),
            "top-left HUD + MENU area must register in hud_rects"
        );
        let hud_rect = ui.hud_rects[0];
        // The `= MENU` button lives at the bottom-left of the top-left HUD area
        let menu_x = hud_rect.min.x + 28.0;
        let menu_y = hud_rect.max.y - 10.0;
        assert!(
            ui.is_pos_over_hud(menu_x, menu_y),
            "MENU tap ({menu_x}, {menu_y}) must be guarded by is_pos_over_hud so TouchOverlay yields"
        );
        // Simulate a fast 1-frame iOS touch tap (press + release, PointerGone deferred to next frame)
        ui.push_pointer_button(menu_x, menu_y, 0, true);
        ui.push_pointer_button(menu_x, menu_y, 0, false);
        let _ = ui.run(&vm_hub_mob, None, 0.016);
        assert!(
            ui.toolbar_open,
            "Fast mobile touch tap on `= MENU` at ({menu_x}, {menu_y}) inside {hud_rect:?} must open toolbar!"
        );
        ui.push_pointer_gone();
        let _ = ui.run(&vm_hub_mob, None, 0.016);

        // 6. Verify RoomCleared celebration banner (including coalesced-tick & state-diff resilience)
        //    and Paused modal on mobile screen bounds
        snap.phase = GamePhase::ActiveRun {
            floor: 1,
            seed: 7,
            elapsed_secs: 12.0,
            rooms_cleared: 1,
            total_combat_rooms: 3,
        };
        snap.tick = 42;
        snap.events = vec![wizzed_proto::SimEvent::RoomCleared {
            x: 4.0,
            y: 4.0,
            room_label: "Meadow".into(),
            rooms_cleared: 1,
            total_combat_rooms: 3,
        }];
        // Simulate 2 WebSocket snapshots arriving before a single `rAF` frame (tick 42 observed,
        // then tick 43 overwrites `snap.events` with `[]` before `ui.run()` executes!).
        ui.observe_snapshot(&snap);
        snap.tick = 43;
        snap.events.clear();
        snap.paused = true;
        let vm_paused = UiViewModel {
            snapshot: Some(&snap),
            local_player_id: Some(1),
            room_label: "F1 Meadow",
            backend_fps_label: "WebGPU 60fps",
            screen_w_pts: 844.0,
            screen_h_pts: 390.0,
            pixels_per_point: 3.0,
            safe_insets_pts: [0.0, 47.0, 21.0, 47.0],
            time_secs: 4.0,
            prefs: &prefs,
            leaderboard: &[],
            leaderboard_loaded: true,
            connection_toast: None,
        };
        assert!(ui.is_modal_open(Some(&snap), Some(1)));
        let _ = ui.run(&vm_paused, None, 0.016);
        let (out_paused, _) = ui.run(&vm_paused, None, 0.016);
        assert!(
            ui.room_banner
                .as_ref()
                .map(|b| b.title == "ROOM CLEARED!" && b.subtitle.contains("Meadow"))
                .unwrap_or(false),
            "RoomCleared event must display the dedicated ROOM CLEARED! banner even when a later tick overwrites snap.events before frame()"
        );
        for cs in &out_paused.shapes {
            let r = cs.shape.visual_bounding_rect();
            if r.is_positive() && r.width() < vm_paused.screen_w_pts - 1.0 {
                assert!(
                    r.min.x >= -2.0 && r.max.x <= vm_paused.screen_w_pts + 2.0,
                    "Paused modal / banner shape overflowed mobile screen: {:?}",
                    r
                );
            }
        }

        // 7. Verify state-diff fallback: combat room flipping `cleared = true` with empty events
        //    still triggers the ROOM CLEARED! banner, and never double-fires on subsequent ticks.
        ui.room_banner = None;
        snap.paused = false;
        snap.tick = 44;
        snap.map.rooms.push(wizzed_proto::RoomInfo {
            id: 3,
            kind: RoomKind::Combat,
            x: 10,
            y: 10,
            w: 18,
            h: 12,
            discovered: true,
            cleared: true,
            label: "Brambles".into(),
            biome: BiomeKind::HighlandRuins,
        });
        snap.phase = GamePhase::ActiveRun {
            floor: 1,
            seed: 7,
            elapsed_secs: 25.0,
            rooms_cleared: 2,
            total_combat_rooms: 3,
        };
        ui.observe_snapshot(&snap);
        assert!(
            ui.room_banner
                .as_ref()
                .map(|b| b.title == "ROOM CLEARED!" && b.subtitle.contains("Brambles"))
                .unwrap_or(false),
            "Combat room transitioning to cleared=true must trigger ROOM CLEARED! banner even without SimEvent"
        );
        ui.room_banner = None;
        snap.tick = 45;
        ui.observe_snapshot(&snap);
        assert!(
            ui.room_banner.is_none(),
            "Already-announced cleared room must not re-trigger banner on subsequent ticks"
        );
    }

    #[test]
    fn touch_overlay_handles_simultaneous_stick_and_buttons_cleanly() {
        use crate::ui::TouchOverlay;
        use wizzed_proto::{CastMode, InputAction};

        let mut touch = TouchOverlay::new();
        let (w, h) = (844.0_f32, 390.0_f32);
        let safe = [0.0, 20.0, 16.0, 20.0];

        // Left thumb touches down on left half -> starts floating stick
        let (c_move, act_move, _) = touch.on_pointer_down(1, TouchOverlay::pos(140.0, 260.0), w, h, safe);
        assert!(c_move && act_move.is_none());
        assert!(touch.on_pointer_move(1, TouchOverlay::pos(184.0, 260.0)));
        let st = touch.current_input();
        assert!(st.move_x > 0.9 && st.aim_x > 0.9);

        // Simultaneously right thumb taps CAST orb -> cast_down true, release fires Forward cast!
        let cast_x = w - safe[1] - 16.0 - 38.0;
        let cast_y = h - safe[2] - 16.0 - 38.0;
        let (c_cast, _, _) = touch.on_pointer_down(2, TouchOverlay::pos(cast_x, cast_y), w, h, safe);
        assert!(c_cast);
        assert!(touch.current_input().cast_down);
        let (c_up, cast_act) = touch.on_pointer_up(2, false);
        assert!(c_up);
        assert_eq!(cast_act, Some(InputAction::Cast(CastMode::Forward)));
        assert!(!touch.current_input().cast_down);
        // Left stick must still be active!
        assert!(touch.current_input().move_x > 0.9);

        // Verify ZERO touch control buttons overlap on iPhone landscape & portrait!
        for (tw, th, tsafe) in [
            (844.0_f32, 390.0_f32, [0.0, 47.0, 21.0, 47.0]),
            (932.0_f32, 430.0_f32, [0.0, 59.0, 21.0, 59.0]),
            (390.0_f32, 844.0_f32, [47.0, 0.0, 34.0, 0.0]),
        ] {
            let rects = touch.debug_layout_rects(tw, th, tsafe);
            for i in 0..rects.len() {
                for j in (i + 1)..rects.len() {
                    let inter = rects[i].intersect(rects[j]);
                    assert!(
                        !inter.is_positive(),
                        "Touch buttons {i} and {j} overlapped on {tw}x{th}: {:?} vs {:?}",
                        rects[i],
                        rects[j]
                    );
                }
            }
        }

        touch.reset();
        assert_eq!(touch.current_input().move_x, 0.0);
        assert!(!touch.current_input().active);
    }
}
