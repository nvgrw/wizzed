//! GPU vertex/instance/uniform POD structs, dynamic buffers, bind group layouts,
//! render pipelines, and Safari WebGPU / iOS WebGL2 adapter limit clamping.

use crate::mesh::{CpuMesh, WorldVertex};
use crate::shaders::{self, MAX_LIGHTS, MAX_OCCLUDERS};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct QuadVertex {
    pub corner: [f32; 2],
}

pub const QUAD_VERTICES: [QuadVertex; 4] = [
    QuadVertex { corner: [0.0, 0.0] },
    QuadVertex { corner: [1.0, 0.0] },
    QuadVertex { corner: [1.0, 1.0] },
    QuadVertex { corner: [0.0, 1.0] },
];

pub const QUAD_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuLight3D {
    /// `xyz` = 3D world position in tiles, `w` = radius in tiles.
    pub pos_radius: [f32; 4],
    /// `rgb` = linear light color * intensity, `w` = casts_shadows (> 0.5).
    pub color_kind: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Scene3DUniform {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos_time: [f32; 4],
    /// `rgb` = linear biome ambient, `w` = `hdr_scale` (1.0 on f16, 0.25 on sRGB fallback).
    pub ambient_hdr: [f32; 4],
    /// `xyz` = unit camera forward vector, `w` = `inv_hdr_scale` (1.0 on f16, 4.0 on sRGB fallback).
    pub cam_fwd_inv_hdr: [f32; 4],
    pub counts_flags: [f32; 4],
    /// `xyz` = unit directional sun/moon light direction, `w` = directional strength.
    pub sun_dir_strength: [f32; 4],
    /// `rgb` = linear directional sun/moon color, `w` = `outdoor_flag` (> 0.5).
    pub sun_color_mist: [f32; 4],
    /// `rgb` = linear biome atmospheric mist/clear color, `w` = `fow_mist_enabled` (> 0.5).
    pub mist_color_params: [f32; 4],
    /// `xy` = `1.0 / map_size`, `zw` = `map_size` (for Fog-of-War discovery mask UV).
    pub map_inv_size: [f32; 4],
    pub lights: [GpuLight3D; MAX_LIGHTS],
    pub occluders: [[f32; 4]; MAX_OCCLUDERS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PropInstance {
    /// `xyz` = world pos, `w` = uniform scale.
    pub pos_scale: [f32; 4],
    /// `xyz` = Euler radians `(rot_x, rot_y, rot_z)`, `w` = extra emissive lift (0..1).
    pub rot_emissive: [f32; 4],
    /// `rgba` sRGB tint (decoded to linear in vertex shader).
    pub tint: [f32; 4],
    /// `xyz` = non-uniform scale `(sx, sy, sz)`, `w` = entity hit flash (0..1).
    pub scale_xyz: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BillboardInstance {
    /// `xyz` = world anchor, `w` = rot radians.
    pub pos_rot: [f32; 4],
    /// `xy` = width/height in tiles, `z` = flip_x (> 0.5), `w` = flags bitmask.
    pub size_flip: [f32; 4],
    pub uv_rect: [f32; 4],
    pub tint: [f32; 4],
    /// `x` = hit flash (0..1), `y` = alpha cutoff (0.04 blend / 0.25 cutout), `zw` = reserved.
    pub fx_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PostUniform {
    /// `xy` = source texel size `(1/w, 1/h)`, `z` = `hdr_scale`, `w` = `inv_hdr_scale`.
    pub texel_hdr: [f32; 4],
    /// `x` = bloom threshold, `y` = soft knee, `z` = filter radius scale, `w` = unused.
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct KawaseUniform {
    /// `xy` = half-texel step `(0.5/src_w, 0.5/src_h)`, `z` = radius scale, `w` = add-base weight.
    pub step_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CompositeUniform {
    /// `xy` = subpixel UV offset, `zw` = HDR target size `(hdr_w, hdr_h)`.
    pub subpixel_hdr_size: [f32; 4],
    /// `x` = `inv_hdr_scale`, `y` = bloom intensity, `z` = focus depth `(0..1)`, `w` = dof_enabled (`>0.5`).
    pub hdr_bloom_dof: [f32; 4],
    /// `x` = `surface_is_srgb` (`>0.5`), `y` = dof strength, `z` = sharp center depth band, `w` = unused.
    pub surface_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Water3DInstance {
    /// `x` = tile_x, `y` = water_y, `z` = tile_z, `w` = tile_size (1.0).
    pub pos_y_size: [f32; 4],
    pub uv_rect: [f32; 4],
    /// `x` = mode (0 water, 1 oil, 2 ice), `y` = electrified, `z` = oil_gloss, `w` = refl_strength.
    pub state: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GlowInstance {
    /// `xyz` = 3D world center, `w` = mode (`0` = camera-facing halo, `1` = flat XZ pool, `2` = torch aura).
    pub pos_mode: [f32; 4],
    /// `xy` = width/height in tiles, `z` = hot-core boost (`0..1`), `w` = ring accent (`0..1`).
    pub size_core: [f32; 4],
    /// `rgb` = jewel light color, `a` = alpha intensity.
    pub color_alpha: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct HudUniform {
    /// `xy` = virtual HUD width/height, `z` = surface_is_srgb (> 0.5), `w` = 0.
    pub screen_srgb: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct HudInstance {
    pub pos_size: [f32; 4],
    pub uv_rect: [f32; 4],
    pub tint: [f32; 4],
}

pub struct DynamicBuffer<T: Pod> {
    pub buffer: wgpu::Buffer,
    pub capacity: usize,
    usage: wgpu::BufferUsages,
    label: &'static str,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Pod> DynamicBuffer<T> {
    pub fn new(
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

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) -> u32 {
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

pub struct GpuMesh {
    pub vb: wgpu::Buffer,
    pub ib: wgpu::Buffer,
    pub index_count: u32,
}

impl GpuMesh {
    pub fn from_cpu(device: &wgpu::Device, label: &str, cpu: &CpuMesh) -> Self {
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
pub enum CharModel {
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
    MagmaMine = 18,
    TeslaTurret = 19,
    OutdoorTree = 20,
    StoneLantern = 21,
    StandingStone = 22,
    CursedAltar = 23,
    BonePile = 24,
    FlamePlume = 25,
    RelicOrb = 26,
    DesertPalm = 27,
    IceSpire = 28,
    Campfire = 29,
    ConduitGrate = 30,
    RockOutcrop = 31,
    VineCoil = 32,
    SpiderWeb = 33,
}

pub const CHAR_MODEL_COUNT: usize = 34;

pub struct CharMeshBatch {
    pub mesh: GpuMesh,
    pub buf: DynamicBuffer<PropInstance>,
    pub uploaded: u32,
}

impl CharMeshBatch {
    pub fn new(device: &wgpu::Device, label: &'static str, cpu: &CpuMesh, cap: usize) -> Self {
        Self {
            mesh: GpuMesh::from_cpu(device, label, cpu),
            buf: DynamicBuffer::new(device, label, wgpu::BufferUsages::VERTEX, cap),
            uploaded: 0,
        }
    }
}

#[inline]
pub fn draw_instanced_mesh<'a>(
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

pub struct Pipelines {
    pub uniform_bgl: wgpu::BindGroupLayout,
    pub single_tex_bgl: wgpu::BindGroupLayout,
    pub dual_tex_bgl: wgpu::BindGroupLayout,
    pub composite_tex_bgl: wgpu::BindGroupLayout,

    // Offscreen low-res HDR 3D scene pipelines
    pub world_main: wgpu::RenderPipeline,
    pub prop_opaque_main: wgpu::RenderPipeline,
    pub prop_alpha_main: wgpu::RenderPipeline,
    pub water: wgpu::RenderPipeline,
    pub bb_cutout_main: wgpu::RenderPipeline,
    pub bb_blend_main: wgpu::RenderPipeline,
    pub glow_main: wgpu::RenderPipeline,

    // Pass 1 half-res planar reflection pipelines (flipped `FrontFace::Cw` culling!)
    pub world_refl: wgpu::RenderPipeline,
    pub prop_opaque_refl: wgpu::RenderPipeline,
    pub prop_alpha_refl: wgpu::RenderPipeline,
    pub bb_cutout_refl: wgpu::RenderPipeline,
    pub bb_blend_refl: wgpu::RenderPipeline,
    pub glow_refl: wgpu::RenderPipeline,

    // Post-processing & native-resolution composite + HUD pipelines
    pub bloom_extract: wgpu::RenderPipeline,
    pub dof_blur: wgpu::RenderPipeline,
    pub kawase_down: wgpu::RenderPipeline,
    pub kawase_up: wgpu::RenderPipeline,
    pub composite: wgpu::RenderPipeline,
    pub hud: wgpu::RenderPipeline,
    pub prop_preview: wgpu::RenderPipeline,
}

impl Pipelines {
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        hdr_format: wgpu::TextureFormat,
    ) -> Self {
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wizzed-uniform-bgl"),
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
            label: Some("wizzed-single-tex-bgl"),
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
            label: Some("wizzed-dual-tex-bgl"),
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
            label: Some("wizzed-composite-tex-bgl"),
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

        let make_shader = |label: &str, src: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(src)),
            })
        };

        let world_shader = make_shader("wizzed-world-3d-shader", shaders::world_3d_wgsl());
        let bb_shader = make_shader("wizzed-billboard-3d-shader", shaders::billboard_3d_wgsl());
        let water_shader = make_shader("wizzed-water-3d-shader", shaders::water_3d_wgsl());
        let glow_shader = make_shader("wizzed-glow-3d-shader", shaders::glow_3d_wgsl());
        let bloom_extract_shader =
            make_shader("wizzed-bloom-extract-shader", shaders::bloom_extract_wgsl());
        let kawase_shader = make_shader("wizzed-kawase-shader", shaders::kawase_wgsl());
        let composite_shader = make_shader("wizzed-composite-shader", shaders::composite_wgsl());
        let hud_shader = make_shader("wizzed-hud-2d-shader", shaders::hud_2d_wgsl());

        let uniform_only_pl_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wizzed-uniform-only-pl-layout"),
                bind_group_layouts: &[&uniform_bgl],
                push_constant_ranges: &[],
            });
        let single_tex_pl_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wizzed-single-tex-pl-layout"),
                bind_group_layouts: &[&uniform_bgl, &single_tex_bgl],
                push_constant_ranges: &[],
            });
        let dual_tex_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wizzed-dual-tex-pl-layout"),
            bind_group_layouts: &[&uniform_bgl, &dual_tex_bgl],
            push_constant_ranges: &[],
        });
        let composite_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wizzed-composite-pl-layout"),
            bind_group_layouts: &[&uniform_bgl, &composite_tex_bgl],
            push_constant_ranges: &[],
        });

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
                    layout: Some(&dual_tex_pl_layout),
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
                layout: Some(&dual_tex_pl_layout),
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
                    cull_mode: Some(wgpu::Face::Back),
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

        let world_main = make_world_pipeline("wizzed-world-main", hdr_format, wgpu::FrontFace::Ccw);
        let world_refl = make_world_pipeline("wizzed-world-refl", hdr_format, wgpu::FrontFace::Cw);
        let prop_opaque_main = make_prop_pipeline(
            "wizzed-prop-opaque-main",
            hdr_format,
            false,
            wgpu::FrontFace::Ccw,
            false,
        );
        let prop_opaque_refl = make_prop_pipeline(
            "wizzed-prop-opaque-refl",
            hdr_format,
            false,
            wgpu::FrontFace::Cw,
            false,
        );
        let prop_alpha_main = make_prop_pipeline(
            "wizzed-prop-alpha-main",
            hdr_format,
            true,
            wgpu::FrontFace::Ccw,
            true,
        );
        let prop_alpha_refl = make_prop_pipeline(
            "wizzed-prop-alpha-refl",
            hdr_format,
            true,
            wgpu::FrontFace::Cw,
            false,
        );
        let bb_cutout_main = make_bb_pipeline("wizzed-bb-cutout-main", hdr_format, true, false);
        let bb_cutout_refl = make_bb_pipeline("wizzed-bb-cutout-refl", hdr_format, true, false);
        let bb_blend_main = make_bb_pipeline("wizzed-bb-blend-main", hdr_format, false, true);
        let bb_blend_refl = make_bb_pipeline("wizzed-bb-blend-refl", hdr_format, false, false);
        let glow_main = make_glow_pipeline("wizzed-glow-main", hdr_format, true);
        let glow_refl = make_glow_pipeline("wizzed-glow-refl", hdr_format, false);

        let water = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wizzed-water-3d-pipeline"),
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
            depth_stencil: depth_write.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bloom_extract = make_fullscreen_pipeline(
            "wizzed-bloom-extract-pipeline",
            &single_tex_pl_layout,
            &bloom_extract_shader,
            "fs_extract",
            hdr_format,
        );
        let dof_blur = make_fullscreen_pipeline(
            "wizzed-dof-blur-pipeline",
            &single_tex_pl_layout,
            &bloom_extract_shader,
            "fs_dof_blur",
            hdr_format,
        );
        let kawase_down = make_fullscreen_pipeline(
            "wizzed-kawase-down-pipeline",
            &dual_tex_pl_layout,
            &kawase_shader,
            "fs_down",
            hdr_format,
        );
        let kawase_up = make_fullscreen_pipeline(
            "wizzed-kawase-up-pipeline",
            &dual_tex_pl_layout,
            &kawase_shader,
            "fs_up",
            hdr_format,
        );
        let composite = make_fullscreen_pipeline(
            "wizzed-composite-pipeline",
            &composite_pl_layout,
            &composite_shader,
            "fs_main",
            surface_format,
        );

        let hud = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wizzed-hud-2d-pipeline"),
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
                    format: surface_format,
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

        let prop_preview = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wizzed-prop-preview-pipeline"),
            layout: Some(&dual_tex_pl_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_prop"),
                buffers: &[world_vb_layout.clone(), prop_inst_layout.clone()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_preview"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_write.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            uniform_bgl,
            single_tex_bgl,
            dual_tex_bgl,
            composite_tex_bgl,
            world_main,
            prop_opaque_main,
            prop_alpha_main,
            water,
            bb_cutout_main,
            bb_blend_main,
            glow_main,
            world_refl,
            prop_opaque_refl,
            prop_alpha_refl,
            bb_cutout_refl,
            bb_blend_refl,
            glow_refl,
            bloom_extract,
            dof_blur,
            kawase_down,
            kawase_up,
            composite,
            hud,
            prop_preview,
        }
    }
}

/// Compute backend-appropriate `wgpu::Limits` guaranteed to be accepted by `request_device`
/// on Safari WebGPU, iOS WebGL2, and native desktops.
pub fn safe_limits_for_adapter(backend: wgpu::Backend, a: &wgpu::Limits) -> wgpu::Limits {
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
