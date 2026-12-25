//! Smooth 3D HD-2D camera state, t3ssel8r sub-pixel texel grid snapping,
//! world-to-HUD projection, and continuous floor-plane mouse raycasting.

use crate::mesh::WATER_Y;
use crate::particles::ParticleSystem;
use wizzed_proto::{PlayerId, WorldSnapshot};
use glam::{Mat4, Vec2, Vec3};

/// Map a normalized screen-space direction `(sx, sy)` (`+y` down) onto world `(x, y)`
/// for our north-up 3D HD-2D camera.
pub fn screen_vec_to_world_dir(sx: f32, sy: f32) -> (f32, f32) {
    let len = (sx * sx + sy * sy).sqrt();
    if len > 1e-4 {
        (sx / len, sy / len)
    } else {
        (0.0, 0.0)
    }
}

/// Per-frame outputs of `CameraState::update_3d`.
pub struct CameraFrame {
    pub cam_pos: Vec3,
    pub cam_fwd: Vec3,
    pub snapped_main_vp: Mat4,
    pub smooth_main_vp: Mat4,
    pub snapped_refl_vp: Mat4,
    pub smooth_refl_vp: Mat4,
    pub smooth_cam_pos: Vec3,
    pub subpixel_uv: Vec2,
    pub focus_depth: f32,
    pub focus_xz: Vec2,
    /// Conservative world-space XZ AABB `[min_x, max_x, min_z, max_z]` covered by the camera frustum + margin!
    pub visible_xz: [f32; 4],
}

/// Persistent smooth camera tracking state (zero wgpu dependency, 100% headless-testable).
pub struct CameraState {
    pub camera_focus: Vec2,
    pub smooth_aim: Vec2,
    pub initialized: bool,
    pub last_view_proj: Mat4,
    pub last_inv_view_proj: Mat4,
}

impl Default for CameraState {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraState {
    pub fn new() -> Self {
        Self {
            camera_focus: Vec2::ZERO,
            smooth_aim: Vec2::ZERO,
            initialized: false,
            last_view_proj: Mat4::IDENTITY,
            last_inv_view_proj: Mat4::IDENTITY,
        }
    }

    /// Update smooth camera follow, compute t3ssel8r sub-pixel texel-grid snapped projection
    /// (`snapped_main_vp`) + exact fractional UV remainder (`subpixel_uv`) for the native-res
    /// composite pass, while retaining unsnapped `last_view_proj` for HUD & mouse picking.
    #[allow(clippy::too_many_arguments)]
    pub fn update_3d(
        &mut self,
        snap: &WorldSnapshot,
        local_player_id: Option<PlayerId>,
        particles: &ParticleSystem,
        local_time: f32,
        dt: f32,
        aspect: f32,
        hdr_w: f32,
        hdr_h: f32,
    ) -> CameraFrame {
        let focus_player = local_player_id
            .and_then(|pid| snap.players.iter().find(|p| p.id == pid))
            .or_else(|| snap.players.iter().find(|p| p.alive))
            .or_else(|| snap.players.first());

        let look_ahead_tiles = if aspect < 0.72 { 0.35 } else { 0.65 };
        let (target, wizard_world_xz) = if let Some(p) = focus_player {
            let raw_aim = Vec2::new(p.aim_x, p.aim_y).normalize_or_zero();
            if !self.initialized {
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

        if !self.initialized {
            self.camera_focus = target;
            self.initialized = true;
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

        let shake = particles.shake_offset_3d(local_time);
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
        let smooth_refl_vp = smooth_main_vp * mirror;

        // Wizard's normalized linear camera depth for tilt-shift DOF focus plane!
        let wizard_world = Vec3::new(wizard_world_xz.x, 0.45, wizard_world_xz.y);
        let focus_depth = ((wizard_world - snapped_cam_pos).dot(cam_fwd) / 42.0).clamp(0.05, 0.95);

        self.last_view_proj = smooth_main_vp;
        self.last_inv_view_proj = smooth_main_vp.inverse();

        // Compute tight ground-plane XZ frustum AABB (+3.5t margin for tall walls/trees/reflections)
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut min_z = f32::MAX;
        let mut max_z = f32::MIN;
        let mut hit_any = false;
        for &(nx, ny) in &[(-1.0_f32, -1.0_f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let p_near = self.last_inv_view_proj.project_point3(Vec3::new(nx, ny, 0.0));
            let p_far = self.last_inv_view_proj.project_point3(Vec3::new(nx, ny, 1.0));
            let dir = p_far - p_near;
            if dir.y.abs() > 1e-4 {
                let t_hit = -p_near.y / dir.y;
                if t_hit > 0.0 {
                    let hit = p_near + dir * t_hit;
                    if hit.x.is_finite() && hit.z.is_finite() {
                        min_x = min_x.min(hit.x);
                        max_x = max_x.max(hit.x);
                        min_z = min_z.min(hit.z);
                        max_z = max_z.max(hit.z);
                        hit_any = true;
                    }
                }
            }
        }
        let visible_xz = if hit_any {
            [min_x - 4.0, max_x + 4.0, min_z - 5.0, max_z + 4.0]
        } else {
            [
                self.camera_focus.x - 18.0,
                self.camera_focus.x + 18.0,
                self.camera_focus.y - 16.0,
                self.camera_focus.y + 16.0,
            ]
        };

        CameraFrame {
            cam_pos: snapped_cam_pos,
            cam_fwd,
            snapped_main_vp,
            smooth_main_vp,
            snapped_refl_vp,
            smooth_refl_vp,
            smooth_cam_pos,
            subpixel_uv,
            focus_depth,
            focus_xz: self.camera_focus,
            visible_xz,
        }
    }

    /// Raycast physical canvas/window pixel `(px, py)` onto the `Y = 0.0` dungeon floor plane,
    /// returning exact continuous world tile `(wx, wy)` for crisp 3D mouse aiming.
    pub fn screen_to_world(&self, px: f32, py: f32, swap_w: u32, swap_h: u32) -> (f32, f32) {
        let sw = swap_w.max(1) as f32;
        let sh = swap_h.max(1) as f32;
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

    /// Project a 3D world position into virtual HUD pixel coordinates `(hx, hy)`.
    #[inline]
    pub fn project_world_to_hud(&self, world_pos: Vec3, virt_w: f32, virt_h: f32) -> Option<(f32, f32)> {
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
}
