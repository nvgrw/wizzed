//! Offscreen live 3D Wizard Preview renderer (`256×256` `Rgba8UnormSrgb`).
//!
//! Renders the actual sculpted 3D wizard meshes (robe, details, selected hat, boots, staff)
//! on a studio-lit transparent background directly into a `wgpu::TextureView` registered
//! with `egui_wgpu::Renderer` for both the toolbar `WIZARD` button and the interactive
//! drag-to-spin Loadout customization stage.

use crate::pipelines::{
    draw_instanced_mesh, CharMeshBatch, CharModel, DynamicBuffer, GpuLight3D, PropInstance,
    Scene3DUniform,
};
use crate::shaders::{MAX_LIGHTS, MAX_OCCLUDERS};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use wizzed_proto::{RobeColor, WizardHat};

pub const PREVIEW_SIZE: u32 = 256;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WizardPreviewRequest {
    pub robe: RobeColor,
    pub hat: WizardHat,
    pub yaw: f32,
    pub bob_time: f32,
}

impl Default for WizardPreviewRequest {
    fn default() -> Self {
        Self {
            robe: RobeColor::Amethyst,
            hat: WizardHat::PointedHood,
            yaw: 0.35,
            bob_time: 0.0,
        }
    }
}

pub struct WizardPreviewTarget {
    _color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    uni_buf: wgpu::Buffer,
    uni_bg: wgpu::BindGroup,
    robe_buf: DynamicBuffer<PropInstance>,
    details_buf: DynamicBuffer<PropInstance>,
    hat_buf: DynamicBuffer<PropInstance>,
    boots_buf: DynamicBuffer<PropInstance>,
    staff_buf: DynamicBuffer<PropInstance>,
    last_rendered: Option<(RobeColor, WizardHat, i32)>,
}

impl WizardPreviewTarget {
    pub fn new(device: &wgpu::Device, uniform_bgl: &wgpu::BindGroupLayout) -> Self {
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wizzed-wizard-preview-color"),
            size: wgpu::Extent3d {
                width: PREVIEW_SIZE,
                height: PREVIEW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wizzed-wizard-preview-depth"),
            size: wgpu::Extent3d {
                width: PREVIEW_SIZE,
                height: PREVIEW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let uni = build_preview_scene_uniform(0.0);
        let uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wizzed-wizard-preview-uni"),
            contents: bytemuck::bytes_of(&uni),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wizzed-wizard-preview-uni-bg"),
            layout: uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uni_buf.as_entire_binding(),
            }],
        });

        Self {
            _color_tex: color_tex,
            color_view,
            _depth_tex: depth_tex,
            depth_view,
            uni_buf,
            uni_bg,
            robe_buf: DynamicBuffer::new(device, "wizzed-prev-robe", wgpu::BufferUsages::VERTEX, 2),
            details_buf: DynamicBuffer::new(device, "wizzed-prev-det", wgpu::BufferUsages::VERTEX, 2),
            hat_buf: DynamicBuffer::new(device, "wizzed-prev-hat", wgpu::BufferUsages::VERTEX, 2),
            boots_buf: DynamicBuffer::new(device, "wizzed-prev-boots", wgpu::BufferUsages::VERTEX, 4),
            staff_buf: DynamicBuffer::new(device, "wizzed-prev-staff", wgpu::BufferUsages::VERTEX, 2),
            last_rendered: None,
        }
    }

    /// Re-render the 3D wizard preview when `force_animate` is true (Loadout modal open) or
    /// whenever the player's `(robe, hat, quantized_yaw)` changed since the last draw.
    #[allow(clippy::too_many_arguments)]
    pub fn render_if_needed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        world_tex_bg: &wgpu::BindGroup,
        char_batches: &[CharMeshBatch],
        req: WizardPreviewRequest,
        force_animate: bool,
    ) {
        let q_yaw = (req.yaw * 100.0).round() as i32;
        let key = (req.robe, req.hat, q_yaw);
        if !force_animate && self.last_rendered == Some(key) {
            return;
        }
        self.last_rendered = Some(key);

        let uni = build_preview_scene_uniform(req.bob_time);
        queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&uni));

        let (pri_u8, _) = req.robe.palette();
        let robe_tint = [
            pri_u8[0] as f32 / 255.0,
            pri_u8[1] as f32 / 255.0,
            pri_u8[2] as f32 / 255.0,
            1.0,
        ];
        let detail_tint = [1.0, 1.0, 1.0, 1.0];
        let yaw = req.yaw;
        let idle_bob = if force_animate {
            (req.bob_time * 2.4).sin() * 0.025
        } else {
            0.0
        };
        let wiz_scale = 1.05;

        let (hat_model, hat_uses_robe, hat_emissive) = match req.hat {
            WizardHat::PointedHood => (CharModel::HatPointedHood, true, 0.0),
            WizardHat::TinBucket => (CharModel::HatTinBucket, false, 0.0),
            WizardHat::SparkCrown => (CharModel::HatSparkCrown, false, 0.45),
            WizardHat::PlagueBeak => (CharModel::HatPlagueBeak, false, 0.0),
            WizardHat::JesterCowl => (CharModel::HatJesterCowl, true, 0.0),
        };

        let robe_inst = PropInstance {
            pos_scale: [0.0, idle_bob, 0.0, wiz_scale],
            rot_emissive: [0.0, yaw, 0.0, 0.0],
            tint: robe_tint,
            scale_xyz: [1.0, 1.0, 1.0, 0.0],
        };
        let detail_inst = PropInstance {
            pos_scale: [0.0, idle_bob, 0.0, wiz_scale],
            rot_emissive: [0.0, yaw, 0.0, 0.0],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, 0.0],
        };
        let hat_inst = PropInstance {
            pos_scale: [0.0, idle_bob, 0.0, wiz_scale],
            rot_emissive: [0.0, yaw, 0.0, hat_emissive],
            tint: if hat_uses_robe { robe_tint } else { detail_tint },
            scale_xyz: [1.0, 1.0, 1.0, 0.0],
        };

        let fwd_x = yaw.sin();
        let fwd_z = yaw.cos();
        let left_x = yaw.cos();
        let left_z = -yaw.sin();
        let side_off = 0.13 * wiz_scale;
        let idle_fwd = 0.04 * wiz_scale;
        let boots = [
            PropInstance {
                pos_scale: [left_x * side_off + fwd_x * idle_fwd, 0.0, left_z * side_off + fwd_z * idle_fwd, wiz_scale],
                rot_emissive: [0.0, yaw, 0.0, 0.0],
                tint: detail_tint,
                scale_xyz: [1.0, 1.0, 1.0, 0.0],
            },
            PropInstance {
                pos_scale: [-left_x * side_off + fwd_x * idle_fwd, 0.0, -left_z * side_off + fwd_z * idle_fwd, wiz_scale],
                rot_emissive: [0.0, yaw, 0.0, 0.0],
                tint: detail_tint,
                scale_xyz: [1.0, 1.0, 1.0, 0.0],
            },
        ];

        // Right-hand staff transform matching `scene.rs::push_player_3d`
        let lx = -0.31 * wiz_scale;
        let lz = 0.22 * wiz_scale;
        let hx = lx * yaw.cos() + lz * yaw.sin();
        let hz = -lx * yaw.sin() + lz * yaw.cos();
        let staff_inst = PropInstance {
            pos_scale: [hx, idle_bob + 0.50 * wiz_scale, hz, wiz_scale],
            rot_emissive: [0.08, yaw, 0.0, 0.0],
            tint: detail_tint,
            scale_xyz: [1.0, 1.0, 1.0, 0.0],
        };

        self.robe_buf.upload(device, queue, &[robe_inst]);
        self.details_buf.upload(device, queue, &[detail_inst]);
        self.hat_buf.upload(device, queue, &[hat_inst]);
        self.boots_buf.upload(device, queue, &boots);
        self.staff_buf.upload(device, queue, &[staff_inst]);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("wizzed-pass-wizard-preview"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uni_bg, &[]);
        pass.set_bind_group(1, world_tex_bg, &[]);

        draw_instanced_mesh(
            &mut pass,
            &char_batches[CharModel::WizardRobe as usize].mesh,
            &self.robe_buf.buffer,
            1,
        );
        draw_instanced_mesh(
            &mut pass,
            &char_batches[CharModel::WizardDetails as usize].mesh,
            &self.details_buf.buffer,
            1,
        );
        draw_instanced_mesh(
            &mut pass,
            &char_batches[hat_model as usize].mesh,
            &self.hat_buf.buffer,
            1,
        );
        draw_instanced_mesh(
            &mut pass,
            &char_batches[CharModel::WizardBoot as usize].mesh,
            &self.boots_buf.buffer,
            2,
        );
        draw_instanced_mesh(
            &mut pass,
            &char_batches[CharModel::WizardStaff as usize].mesh,
            &self.staff_buf.buffer,
            1,
        );
    }
}

fn build_preview_scene_uniform(time: f32) -> Scene3DUniform {
    // Portrait camera framing the full 3D wizard (boots at Y=0 up to tall pointed hat at Y~1.65)
    let eye = Vec3::new(0.0, 1.38, 2.72);
    let target = Vec3::new(0.0, 0.78, 0.0);
    let fwd = (target - eye).normalize();
    let view = Mat4::look_at_rh(eye, target, Vec3::Y);
    let proj = Mat4::perspective_rh(34.0_f32.to_radians(), 1.0, 0.2, 20.0);
    let view_proj = proj * view;

    let mut lights = [GpuLight3D {
        pos_radius: [0.0; 4],
        color_kind: [0.0; 4],
    }; MAX_LIGHTS];
    // Warm key light front-left
    lights[0] = GpuLight3D {
        pos_radius: [-1.8, 2.3, 2.4, 9.0],
        color_kind: [1.15, 1.02, 0.88, 0.0],
    };
    // Crisp arcane cyan-violet rim light back-right
    lights[1] = GpuLight3D {
        pos_radius: [2.0, 1.9, -1.6, 8.5],
        color_kind: [0.55, 0.72, 1.25, 0.0],
    };

    Scene3DUniform {
        view_proj: view_proj.to_cols_array_2d(),
        camera_pos_time: [eye.x, eye.y, eye.z, time],
        ambient_hdr: [0.34, 0.30, 0.44, 1.0],
        cam_fwd_inv_hdr: [fwd.x, fwd.y, fwd.z, 1.0],
        counts_flags: [2.0, 0.0, 0.0, 0.0],
        sun_dir_strength: [0.38, 0.78, 0.50, 0.72],
        sun_color_mist: [1.0, 0.96, 0.90, 1.0],
        mist_color_params: [0.05, 0.04, 0.11, 0.0],
        map_inv_size: [1.0, 1.0, 1.0, 1.0],
        lights,
        occluders: [[0.0; 4]; MAX_OCCLUDERS],
    }
}
