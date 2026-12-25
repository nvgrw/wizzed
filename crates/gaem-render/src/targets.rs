//! Offscreen HDR scene target, planar reflection target, DOF blur target,
//! and 4-level Dual-Filter Kawase bloom pyramid allocation & sizing helpers.

use crate::pipelines::{KawaseUniform, PostUniform};
use wgpu::util::DeviceExt;

const TARGET_VIRTUAL_PIXELS: f32 = 115_000.0;
const MAX_SHARP_HDR_PIXELS: f32 = 2_400_000.0;

/// Integer-divisor virtual HUD resolution (`virt = swap / k`, targeting ~96k–140k virtual pixels)
/// so crisp 2D pixel text, icons, and the corner minimap scale by an exact uniform integer factor!
pub fn compute_virtual_size(width: u32, height: u32) -> (u32, u32) {
    let sw = width.max(1);
    let sh = height.max(1);
    let area = (sw as f32) * (sh as f32);
    let k = ((area / TARGET_VIRTUAL_PIXELS).sqrt().round() as u32).max(1);
    let vw = (sw / k).max(160).min(640);
    let vh = (sh / k).max(120).min(640);
    (vw, vh)
}

/// Crisp native-resolution `SHARP` 3D HDR target size using a 2,400,000-pixel area budget:
/// `1920×1080` (`2.07M`) and `1320×1818` (`2.40M`) render exact 1:1 native swapchain,
/// while 4K/5K monitors scale both axes proportionally with zero harsh single-axis clipping.
pub fn compute_hdr_size(swap_w: u32, swap_h: u32) -> (u32, u32) {
    compute_hdr_size_for_mode(swap_w, swap_h, false)
}

/// Mode-aware 3D HDR target size:
/// - `pixel_mode == false` (`SHARP`): 1:1 native swapchain up to 2.4M pixel-area budget.
/// - `pixel_mode == true` (`PIXEL`): exact integer `swap / 2` for razor-sharp integer pixel-3D!
pub fn compute_hdr_size_for_mode(swap_w: u32, swap_h: u32, pixel_mode: bool) -> (u32, u32) {
    let sw = swap_w.max(1);
    let sh = swap_h.max(1);
    if pixel_mode {
        return ((sw / 2).max(1), (sh / 2).max(1));
    }
    let area = (sw as f32) * (sh as f32);
    if area <= MAX_SHARP_HDR_PIXELS {
        return (sw, sh);
    }
    let scale = (MAX_SHARP_HDR_PIXELS / area).sqrt();
    let even_floor = |v: f32| -> u32 { (((v / 2.0).floor() as u32) * 2).max(2) };
    let hdr_w = even_floor(sw as f32 * scale).min(sw).max(1);
    let hdr_h = even_floor(sh as f32 * scale).min(sh).max(1);
    (hdr_w, hdr_h)
}

/// Bounded post-process / reflection base size (max 640px on the long edge) so Kawase bloom halo
/// width, subtle DOF blur, and planar water reflections remain fast and DPR-consistent on Retina screens.
fn compute_post_base_size(hdr_w: u32, hdr_h: u32) -> (u32, u32) {
    let half_w = (hdr_w / 2).max(1);
    let half_h = (hdr_h / 2).max(1);
    let max_edge = half_w.max(half_h);
    if max_edge <= 640 {
        return (half_w, half_h);
    }
    let scale = 640.0 / max_edge as f32;
    let pw = ((half_w as f32 * scale).round() as u32).max(1);
    let ph = ((half_h as f32 * scale).round() as u32).max(1);
    (pw, ph)
}

pub struct RenderTargets {
    pub swap_w: u32,
    pub swap_h: u32,
    pub virt_w: u32,
    pub virt_h: u32,
    pub hdr_w: u32,
    pub hdr_h: u32,
    _hdr_tex: wgpu::Texture,
    pub hdr_view: wgpu::TextureView,
    _hdr_depth_tex: wgpu::Texture,
    pub hdr_depth_view: wgpu::TextureView,
    _refl_tex: wgpu::Texture,
    pub refl_view: wgpu::TextureView,
    _refl_depth_tex: wgpu::Texture,
    pub refl_depth_view: wgpu::TextureView,
    pub water_tex_bg: wgpu::BindGroup,
    pub hdr_single_bg: wgpu::BindGroup,
    _extract_uni_buf: wgpu::Buffer,
    pub extract_uni_bg: wgpu::BindGroup,
    _dof_uni_buf: wgpu::Buffer,
    pub dof_uni_bg: wgpu::BindGroup,
    _dof_blur_tex: wgpu::Texture,
    pub dof_blur_view: wgpu::TextureView,
    _bloom_down_tex: [wgpu::Texture; 4],
    pub bloom_down_view: [wgpu::TextureView; 4],
    _bloom_up_tex: [wgpu::Texture; 4],
    pub bloom_up_view: [wgpu::TextureView; 4],
    _down_uni_buf: [wgpu::Buffer; 3],
    pub down_uni_bg: [wgpu::BindGroup; 3],
    pub down_tex_bg: [wgpu::BindGroup; 3],
    _up_uni_buf: [wgpu::Buffer; 4],
    pub up_uni_bg: [wgpu::BindGroup; 4],
    pub up_tex_bg: [wgpu::BindGroup; 4],
    pub composite_tex_bg: wgpu::BindGroup,
}

/// Per-tile `R8Unorm` Fog-of-War discovery mask texture + combined `(atlas, fow)` bind group
/// for `world.wgsl` (recreated ONLY when map dimensions change; updated in-place via `write_texture`).
pub struct FowTarget {
    pub width: u32,
    pub height: u32,
    pub tex: wgpu::Texture,
    pub world_tex_bg: wgpu::BindGroup,
}

pub fn create_fow_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    atlas_view: &wgpu::TextureView,
    nearest_sampler: &wgpu::Sampler,
    linear_sampler: &wgpu::Sampler,
    dual_tex_bgl: &wgpu::BindGroupLayout,
) -> FowTarget {
    let w = width.max(1);
    let h = height.max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gaem-fow-mask-tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let init_white = vec![255u8; (w * h) as usize];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &init_white,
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let world_tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaem-world-atlas-fow-bg"),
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
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(linear_sampler),
            },
        ],
    });
    FowTarget {
        width: w,
        height: h,
        tex,
        world_tex_bg,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn create_render_targets(
    device: &wgpu::Device,
    swap_w: u32,
    swap_h: u32,
    pixel_mode: bool,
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
    let (hdr_w, hdr_h) = compute_hdr_size_for_mode(sw, sh, pixel_mode);
    let (rw, rh) = compute_post_base_size(hdr_w, hdr_h);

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

    // Scale bloom extract & DOF tap strides by actual `hdr_size / post_size` downsample ratio
    // so high-DPR 2x/3x Retina buffers never alias or sparkle during bright-pass extraction!
    let ratio_x = (hdr_w as f32 / rw as f32).max(1.0);
    let ratio_y = (hdr_h as f32 / rh as f32).max(1.0);
    let extract_stride = (0.5 * ratio_x.max(ratio_y)).max(0.5);
    let extract_uni = PostUniform {
        texel_hdr: [1.0 / hdr_w as f32, 1.0 / hdr_h as f32, hdr_scale, inv_hdr_scale],
        params: [1.15, 0.25, extract_stride, 0.0],
    };
    let (extract_uni_buf, extract_uni_bg) =
        make_uni_bg("gaem-bloom-extract-uni", bytemuck::bytes_of(&extract_uni));

    let dof_stride = (0.60 * ratio_x.max(ratio_y)).max(1.0);
    let dof_uni = PostUniform {
        texel_hdr: [1.0 / hdr_w as f32, 1.0 / hdr_h as f32, hdr_scale, inv_hdr_scale],
        params: [0.0, 0.0, dof_stride, 0.0],
    };
    let (dof_uni_buf, dof_uni_bg) =
        make_uni_bg("gaem-dof-blur-uni", bytemuck::bytes_of(&dof_uni));

    let (dof_blur_tex, dof_blur_view) = make_hdr_tex("gaem-dof-blur", rw, rh);

    // 4-level Kawase Downsample Pyramid starting from DPR-normalized `post_base_size` (rw×rh)
    let d_dims = [
        (rw, rh),
        ((rw / 2).max(1), (rh / 2).max(1)),
        ((rw / 4).max(1), (rh / 4).max(1)),
        ((rw / 8).max(1), (rh / 8).max(1)),
    ];
    let (bd0, bdv0) = make_hdr_tex("gaem-bloom-down-0", d_dims[0].0, d_dims[0].1);
    let (bd1, bdv1) = make_hdr_tex("gaem-bloom-down-1", d_dims[1].0, d_dims[1].1);
    let (bd2, bdv2) = make_hdr_tex("gaem-bloom-down-2", d_dims[2].0, d_dims[2].1);
    let (bd3, bdv3) = make_hdr_tex("gaem-bloom-down-3", d_dims[3].0, d_dims[3].1);
    let bloom_down_tex = [bd0, bd1, bd2, bd3];
    let bloom_down_view = [bdv0, bdv1, bdv2, bdv3];

    // 4-level Kawase Upsample Pyramid: 1/4 (+down2), 1/2 (+down1), 1/1 (+down0), final smooth tent
    let (bu0, buv0) = make_hdr_tex("gaem-bloom-up-0", d_dims[2].0, d_dims[2].1);
    let (bu1, buv1) = make_hdr_tex("gaem-bloom-up-1", d_dims[1].0, d_dims[1].1);
    let (bu2, buv2) = make_hdr_tex("gaem-bloom-up-2", d_dims[0].0, d_dims[0].1);
    let (bu3, buv3) = make_hdr_tex("gaem-bloom-up-3", d_dims[0].0, d_dims[0].1);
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
