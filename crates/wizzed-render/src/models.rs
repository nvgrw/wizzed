//! Sculpted low-poly 3D character, wizard hat, mob & Reliquary Lich boss models
//! for WIZZED's True 3D Wizzed renderer (mini-Magicka / Tunic miniature aesthetic).
//!
//! Local coordinate convention for every 3D miniature:
//! - `+Z` = FORWARD (face, eyes, staff tip, shield front, weapon forward)
//! - `+Y` = UP (feet planted solidly on `Y = 0.0` for grounded units)
//! - `+X` = character's LEFT (`-X` = character's RIGHT)
//!
//! All geometry uses `SpriteId::WhitePixel` UVs with rich per-vertex `color_ao`
//! (baked crevice AO, metallic steel/gold sheen, and emissive eyes/crystals) so
//! every figure receives full 3D Blinn-Phong specular, Fresnel rim lighting,
//! cast shadows, crisp white hit-flash, and real 3D planar water reflections!

use crate::atlas::SpriteId;
use crate::mesh::CpuMesh;
#[cfg(test)]
use crate::mesh::WorldVertex;
use glam::{EulerRot, Mat3, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

#[inline]
fn white_uv_tri() -> ([f32; 2], [f32; 2], [f32; 2]) {
    let uv = SpriteId::WhitePixel.uv_rect();
    ([uv[0], uv[1]], [uv[2], uv[1]], [uv[2], uv[3]])
}

/// Push a tapered N-sided 3D frustum/cylinder along Y from `y0` to `y1` centered at `(cx, cz)`.
#[allow(clippy::too_many_arguments)]
fn push_frustum(
    m: &mut CpuMesh,
    cx: f32,
    cz: f32,
    y0: f32,
    y1: f32,
    rx0: f32,
    rz0: f32,
    rx1: f32,
    rz1: f32,
    sides: usize,
    col_bot: [f32; 4],
    col_top: [f32; 4],
    cap_bot: bool,
    cap_top: bool,
    pleat_contrast: f32,
) {
    let uv = SpriteId::WhitePixel.uv_rect();
    let (u0, u1, u2) = white_uv_tri();
    let dy = (y1 - y0).max(0.001);
    let slope_r = ((rx0 - rx1) + (rz0 - rz1)) * 0.5 / dy;

    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU;
        let am = (a0 + a1) * 0.5;
        let norm = Vec3::new(am.cos(), slope_r, am.sin()).normalize_or_zero();
        let n = norm.to_array();

        let pleat = if pleat_contrast > 0.0 {
            if i % 2 == 0 {
                1.0 + pleat_contrast
            } else {
                1.0 - pleat_contrast
            }
        } else {
            1.0
        };
        let c_top = [
            (col_top[0] * pleat).min(1.0),
            (col_top[1] * pleat).min(1.0),
            (col_top[2] * pleat).min(1.0),
            col_top[3],
        ];
        let c_bot = [
            (col_bot[0] * pleat).min(1.0),
            (col_bot[1] * pleat).min(1.0),
            (col_bot[2] * pleat).min(1.0),
            col_bot[3],
        ];

        let p0 = [cx + a0.cos() * rx1, y1, cz + a0.sin() * rz1];
        let p1 = [cx + a1.cos() * rx1, y1, cz + a1.sin() * rz1];
        let p2 = [cx + a1.cos() * rx0, y0, cz + a1.sin() * rz0];
        let p3 = [cx + a0.cos() * rx0, y0, cz + a0.sin() * rz0];
        m.push_quad(p0, p1, p2, p3, n, uv, c_top, c_top, c_bot, c_bot);

        if cap_top && rx1 > 0.002 && rz1 > 0.002 {
            m.push_tri(
                Vec3::new(cx, y1, cz),
                Vec3::from_array(p1),
                Vec3::from_array(p0),
                u0,
                u1,
                u2,
                col_top,
            );
        }
        if cap_bot && rx0 > 0.002 && rz0 > 0.002 {
            m.push_tri(
                Vec3::new(cx, y0, cz),
                Vec3::from_array(p3),
                Vec3::from_array(p2),
                u0,
                u1,
                u2,
                col_bot,
            );
        }
    }
}

/// Push a tilted tapered cone/cylinder segment connecting 3D point `p0` (radius `r0`) to `p1` (radius `r1`).
#[allow(clippy::too_many_arguments)]
fn push_limb(
    m: &mut CpuMesh,
    p0: Vec3,
    p1: Vec3,
    r0: f32,
    r1: f32,
    sides: usize,
    col0: [f32; 4],
    col1: [f32; 4],
    cap_top: bool,
) {
    let axis = p1 - p0;
    let len = axis.length();
    if len < 1e-4 {
        return;
    }
    let up = axis / len;
    let ref_v = if up.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let right = up.cross(ref_v).normalize_or_zero();
    let fwd = right.cross(up).normalize_or_zero();
    let uv = SpriteId::WhitePixel.uv_rect();
    let (u0, u1, u2) = white_uv_tri();

    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU;
        let am = (a0 + a1) * 0.5;
        let dir0 = right * a0.cos() + fwd * a0.sin();
        let dir1 = right * a1.cos() + fwd * a1.sin();
        let norm = (right * am.cos() + fwd * am.sin()).normalize_or_zero().to_array();

        let v0 = (p1 + dir0 * r1).to_array();
        let v1 = (p1 + dir1 * r1).to_array();
        let v2 = (p0 + dir1 * r0).to_array();
        let v3 = (p0 + dir0 * r0).to_array();
        m.push_quad(v0, v1, v2, v3, norm, uv, col1, col1, col0, col0);

        if cap_top && r1 > 0.002 {
            m.push_tri(p1, Vec3::from_array(v1), Vec3::from_array(v0), u0, u1, u2, col1);
        }
    }
}

/// Push a continuous, 100% watertight swept 3D tube along an arbitrary polyline of
/// `(center, radius, color)` rings using parallel-transported frames so adjacent segments
/// share exact ring vertices with ZERO wedge cracks or tilted seams (`CullMode::Back`-safe!).
fn push_swept_tube(
    m: &mut CpuMesh,
    rings: &[(Vec3, f32, [f32; 4])],
    sides: usize,
    cap_bot: bool,
    cap_top: bool,
    pleat_contrast: f32,
) {
    if rings.len() < 2 || sides < 3 {
        return;
    }
    let uv = SpriteId::WhitePixel.uv_rect();
    let (u0, u1, u2) = white_uv_tri();

    // Compute smooth per-ring tangents & parallel-transported (right, fwd) frames
    let n_rings = rings.len();
    let mut tangents = Vec::with_capacity(n_rings);
    for r in 0..n_rings {
        let dir = if r == 0 {
            rings[1].0 - rings[0].0
        } else if r + 1 == n_rings {
            rings[r].0 - rings[r - 1].0
        } else {
            (rings[r + 1].0 - rings[r].0).normalize_or_zero()
                + (rings[r].0 - rings[r - 1].0).normalize_or_zero()
        };
        let t = dir.normalize_or_zero();
        tangents.push(if t.length_squared() > 1e-6 { t } else { Vec3::Y });
    }

    let mut frames: Vec<(Vec3, Vec3)> = Vec::with_capacity(n_rings);
    let t0 = tangents[0];
    let ref_v = if t0.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let mut cur_right = t0.cross(ref_v).normalize_or_zero();
    let mut cur_fwd = cur_right.cross(t0).normalize_or_zero();
    frames.push((cur_right, cur_fwd));

    for r in 1..n_rings {
        let t = tangents[r];
        // Parallel-transport previous `right` onto plane orthogonal to new tangent `t`
        let proj = cur_right - t * cur_right.dot(t);
        if proj.length_squared() > 1e-6 {
            cur_right = proj.normalize();
        } else {
            let rv = if t.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
            cur_right = t.cross(rv).normalize_or_zero();
        }
        cur_fwd = cur_right.cross(t).normalize_or_zero();
        frames.push((cur_right, cur_fwd));
    }

    // Precompute exact ring vertex positions so consecutive bands share vertices seamlessly
    let mut ring_pts: Vec<Vec<Vec3>> = Vec::with_capacity(n_rings);
    for (r, &(center, radius, _)) in rings.iter().enumerate() {
        let (right, fwd) = frames[r];
        let mut pts = Vec::with_capacity(sides);
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU;
            pts.push(center + (right * a.cos() + fwd * a.sin()) * radius);
        }
        ring_pts.push(pts);
    }

    for r in 0..(n_rings - 1) {
        let (right0, fwd0) = frames[r];
        let (right1, fwd1) = frames[r + 1];
        let col_bot = rings[r].2;
        let col_top = rings[r + 1].2;

        for i in 0..sides {
            let j = (i + 1) % sides;
            let a0 = (i as f32 / sides as f32) * TAU;
            let a1 = ((i + 1) as f32 / sides as f32) * TAU;
            let am = (a0 + a1) * 0.5;
            let rad_dir = ((right0 + right1) * am.cos() + (fwd0 + fwd1) * am.sin()).normalize_or_zero();

            let p0 = ring_pts[r + 1][i];
            let p1 = ring_pts[r + 1][j];
            let p2 = ring_pts[r][j];
            let p3 = ring_pts[r][i];
            // Compute geometric outward normal aligned with radial direction
            let raw_n = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
            let face_n = if raw_n.length_squared() > 1e-10 {
                let n = raw_n.normalize();
                if n.dot(rad_dir) >= 0.0 { n } else { -n }
            } else {
                rad_dir
            };

            let pleat = if pleat_contrast > 0.0 {
                if i % 2 == 0 { 1.0 + pleat_contrast } else { 1.0 - pleat_contrast }
            } else {
                1.0
            };
            let c_top = [
                (col_top[0] * pleat).min(1.0),
                (col_top[1] * pleat).min(1.0),
                (col_top[2] * pleat).min(1.0),
                col_top[3],
            ];
            let c_bot = [
                (col_bot[0] * pleat).min(1.0),
                (col_bot[1] * pleat).min(1.0),
                (col_bot[2] * pleat).min(1.0),
                col_bot[3],
            ];
            m.push_quad(
                p0.to_array(),
                p1.to_array(),
                p2.to_array(),
                p3.to_array(),
                face_n.to_array(),
                uv,
                c_top,
                c_top,
                c_bot,
                c_bot,
            );
        }
    }

    if cap_bot && rings[0].1 > 0.002 {
        let c = rings[0].0;
        let col = rings[0].2;
        let outward = -tangents[0];
        for i in 0..sides {
            let j = (i + 1) % sides;
            let p0 = ring_pts[0][i];
            let p1 = ring_pts[0][j];
            let geo = (p0 - c).cross(p1 - c);
            if geo.dot(outward) >= 0.0 {
                m.push_tri(c, p0, p1, u0, u1, u2, col);
            } else {
                m.push_tri(c, p1, p0, u0, u1, u2, col);
            }
        }
    }
    if cap_top && rings[n_rings - 1].1 > 0.002 {
        let c = rings[n_rings - 1].0;
        let col = rings[n_rings - 1].2;
        let outward = tangents[n_rings - 1];
        for i in 0..sides {
            let j = (i + 1) % sides;
            let p0 = ring_pts[n_rings - 1][i];
            let p1 = ring_pts[n_rings - 1][j];
            let geo = (p0 - c).cross(p1 - c);
            if geo.dot(outward) >= 0.0 {
                m.push_tri(c, p0, p1, u0, u1, u2, col);
            } else {
                m.push_tri(c, p1, p0, u0, u1, u2, col);
            }
        }
    }
}

/// Push a faceted low-poly 3D ellipsoid (skulls, orbs, pauldrons, torsos) with top-to-bottom baked shading.
fn push_ellipsoid(
    m: &mut CpuMesh,
    center: Vec3,
    radii: Vec3,
    slices: usize,
    stacks: usize,
    col_hi: [f32; 4],
    col_lo: [f32; 4],
) {
    let uv = SpriteId::WhitePixel.uv_rect();
    let lerp_col = |t: f32| -> [f32; 4] {
        [
            col_lo[0] + (col_hi[0] - col_lo[0]) * t,
            col_lo[1] + (col_hi[1] - col_lo[1]) * t,
            col_lo[2] + (col_hi[2] - col_lo[2]) * t,
            col_lo[3] + (col_hi[3] - col_lo[3]) * t,
        ]
    };

    for st in 0..stacks {
        let phi0 = -FRAC_PI_2 + (st as f32 / stacks as f32) * std::f32::consts::PI;
        let phi1 = -FRAC_PI_2 + ((st + 1) as f32 / stacks as f32) * std::f32::consts::PI;
        let t0 = (phi0.sin() * 0.5 + 0.5).clamp(0.0, 1.0);
        let t1 = (phi1.sin() * 0.5 + 0.5).clamp(0.0, 1.0);
        let c0 = lerp_col(t0);
        let c1 = lerp_col(t1);

        for sl in 0..slices {
            let th0 = (sl as f32 / slices as f32) * TAU;
            let th1 = ((sl + 1) as f32 / slices as f32) * TAU;
            let pt = |phi: f32, th: f32| -> Vec3 {
                center
                    + Vec3::new(
                        phi.cos() * th.cos() * radii.x,
                        phi.sin() * radii.y,
                        phi.cos() * th.sin() * radii.z,
                    )
            };
            let v0 = pt(phi1, th0);
            let v1 = pt(phi1, th1);
            let v2 = pt(phi0, th1);
            let v3 = pt(phi0, th0);
            let mid_phi = (phi0 + phi1) * 0.5;
            let mid_th = (th0 + th1) * 0.5;
            let norm = Vec3::new(
                mid_phi.cos() * mid_th.cos(),
                mid_phi.sin(),
                mid_phi.cos() * mid_th.sin(),
            )
            .normalize_or_zero()
            .to_array();
            m.push_quad(
                v0.to_array(),
                v1.to_array(),
                v2.to_array(),
                v3.to_array(),
                norm,
                uv,
                c1,
                c1,
                c0,
                c0,
            );
        }
    }
}

/// Push an arbitrarily oriented 3D box centered at `center` with `half` extents and Euler `(rx, ry, rz)`.
fn push_angled_box(
    m: &mut CpuMesh,
    center: Vec3,
    half: Vec3,
    rot: Vec3,
    col_hi: [f32; 4],
    col_lo: [f32; 4],
) {
    let mat = Mat3::from_euler(EulerRot::YXZ, rot.y, rot.x, rot.z);
    let uv = SpriteId::WhitePixel.uv_rect();
    let xform = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        (center + mat * Vec3::new(lx * half.x, ly * half.y, lz * half.z)).to_array()
    };
    let nform = |nx: f32, ny: f32, nz: f32| -> [f32; 3] {
        (mat * Vec3::new(nx, ny, nz)).normalize_or_zero().to_array()
    };

    let side_hi = [
        (col_hi[0] * 0.92).min(1.0),
        (col_hi[1] * 0.92).min(1.0),
        (col_hi[2] * 0.94).min(1.0),
        col_hi[3],
    ];
    let back_hi = [col_hi[0] * 0.78, col_hi[1] * 0.78, col_hi[2] * 0.82, col_hi[3]];

    // +Y top
    m.push_quad(
        xform(-1.0, 1.0, -1.0),
        xform(1.0, 1.0, -1.0),
        xform(1.0, 1.0, 1.0),
        xform(-1.0, 1.0, 1.0),
        nform(0.0, 1.0, 0.0),
        uv,
        col_hi,
        col_hi,
        col_hi,
        col_hi,
    );
    // -Y bottom
    m.push_quad(
        xform(-1.0, -1.0, 1.0),
        xform(1.0, -1.0, 1.0),
        xform(1.0, -1.0, -1.0),
        xform(-1.0, -1.0, -1.0),
        nform(0.0, -1.0, 0.0),
        uv,
        col_lo,
        col_lo,
        col_lo,
        col_lo,
    );
    // +Z front
    m.push_quad(
        xform(-1.0, 1.0, 1.0),
        xform(1.0, 1.0, 1.0),
        xform(1.0, -1.0, 1.0),
        xform(-1.0, -1.0, 1.0),
        nform(0.0, 0.0, 1.0),
        uv,
        col_hi,
        col_hi,
        col_lo,
        col_lo,
    );
    // -Z back
    m.push_quad(
        xform(1.0, 1.0, -1.0),
        xform(-1.0, 1.0, -1.0),
        xform(-1.0, -1.0, -1.0),
        xform(1.0, -1.0, -1.0),
        nform(0.0, 0.0, -1.0),
        uv,
        back_hi,
        back_hi,
        col_lo,
        col_lo,
    );
    // +X left
    m.push_quad(
        xform(1.0, 1.0, 1.0),
        xform(1.0, 1.0, -1.0),
        xform(1.0, -1.0, -1.0),
        xform(1.0, -1.0, 1.0),
        nform(1.0, 0.0, 0.0),
        uv,
        side_hi,
        side_hi,
        col_lo,
        col_lo,
    );
    // -X right
    m.push_quad(
        xform(-1.0, 1.0, -1.0),
        xform(-1.0, 1.0, 1.0),
        xform(-1.0, -1.0, 1.0),
        xform(-1.0, -1.0, -1.0),
        nform(-1.0, 0.0, 0.0),
        uv,
        side_hi,
        side_hi,
        col_lo,
        col_lo,
    );
}

/// Push a flat-backed glowing eye prism (or gem) with crisp emissive luminance.
#[inline]
fn push_eye(m: &mut CpuMesh, pos: Vec3, half: Vec3, col: [f32; 4]) {
    push_angled_box(m, pos, half, Vec3::ZERO, col, col);
}

// =============================================================================
// 1. 3D PLAYER WIZARD (Modular Robe + Details/Staff + 5 3D Hats)
// =============================================================================

/// Neutral-white sculpted Magicka wizard cloak, shoulder mantle & sleeves.
/// Hem sits cleanly at `Y = 0.16` so articulated striding 3D boots read unmistakably beneath the robe!
/// Tinted at draw time via `PropInstance.tint = robe_primary` to match all 8 `RobeColor`s cleanly.
pub fn build_wizard_robe_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(340, 520);
    // Main flaring octagonal wizard robe (`Y = 0.16..0.70`) with pleated folds & solid top/bottom caps
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.16,
        0.70,
        0.34,
        0.32,
        0.21,
        0.20,
        8,
        [0.62, 0.60, 0.68, 0.0],
        [0.98, 0.98, 1.0, 0.0],
        true,
        true,
        0.08,
    );
    // Draped shoulder mantle / cowl capelet (`Y = 0.53..0.75`, solid closed underside!)
    push_frustum(
        &mut m,
        0.0,
        -0.01,
        0.53,
        0.75,
        0.295,
        0.265,
        0.205,
        0.205,
        8,
        [0.74, 0.72, 0.78, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        true,
        true,
        0.06,
    );
    // Outer hood shell wrapping sides & back of head (`Y = 0.65..0.88`, sealed solid top & bottom!)
    push_frustum(
        &mut m,
        0.0,
        -0.02,
        0.65,
        0.88,
        0.22,
        0.21,
        0.19,
        0.18,
        8,
        [0.78, 0.76, 0.84, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        true,
        true,
        0.04,
    );
    // Right robe sleeve seated deep inside the shoulder (`-X, +Z`) — watertight capped tube
    push_swept_tube(
        &mut m,
        &[
            (Vec3::new(-0.14, 0.60, 0.00), 0.105, [0.92, 0.92, 0.96, 0.0]),
            (Vec3::new(-0.22, 0.55, 0.11), 0.112, [0.85, 0.84, 0.90, 0.0]),
            (Vec3::new(-0.30, 0.50, 0.22), 0.120, [0.76, 0.74, 0.82, 0.0]),
        ],
        6,
        true,
        true,
        0.0,
    );
    // Left casting robe sleeve seated deep inside the shoulder (`+X, +Z`) — watertight capped tube
    push_swept_tube(
        &mut m,
        &[
            (Vec3::new(0.14, 0.60, 0.00), 0.105, [0.92, 0.92, 0.96, 0.0]),
            (Vec3::new(0.21, 0.55, 0.11), 0.112, [0.85, 0.84, 0.90, 0.0]),
            (Vec3::new(0.28, 0.50, 0.22), 0.120, [0.76, 0.74, 0.82, 0.0]),
        ],
        6,
        true,
        true,
        0.0,
    );
    m
}

/// Non-robe-tinted wizard head & sash details: royal gold waist sash/buckle,
/// pitch-black hood face cavity, and twin glowing golden Magicka eyes!
/// (Boots & gnarled 3D oak staff are articulated separately for true 3D stride & counter-swing!)
pub fn build_wizard_details_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(200, 300);

    // Royal gold waist sash & front buckle seated cleanly proud of the robe (zero Z-fighting!)
    let gold_hi = [1.0, 0.84, 0.30, -0.70];
    let gold_lo = [0.68, 0.48, 0.14, -0.45];
    push_frustum(&mut m, 0.0, 0.0, 0.35, 0.43, 0.302, 0.286, 0.288, 0.273, 8, gold_lo, gold_hi, true, true, 0.0);
    push_angled_box(&mut m, Vec3::new(0.0, 0.39, 0.290), Vec3::new(0.058, 0.046, 0.026), Vec3::ZERO, [1.0, 0.92, 0.46, -0.85], gold_lo);

    // Pitch-black hood face shadow cavity (`Y = 0.61..0.89`, seated seamlessly inside hood & brim)
    let void_c = [0.03, 0.02, 0.06, 0.0];
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.75, 0.05), Vec3::new(0.165, 0.145, 0.155), 8, 4, void_c, void_c);

    // Two crisp glowing golden-yellow Magicka eyes peering out of the dark hood!
    let eye_col = [1.0, 0.90, 0.24, 0.98];
    push_eye(&mut m, Vec3::new(-0.062, 0.75, 0.200), Vec3::new(0.028, 0.026, 0.022), eye_col);
    push_eye(&mut m, Vec3::new(0.062, 0.75, 0.200), Vec3::new(0.028, 0.026, 0.022), eye_col);
    m
}

/// Sculpted dark-leather articulated 3D Wizard Boot (instanced twice per wizard — Left & Right!).
/// Sole sits flat on `Y = 0.0`, pointed toe faces `+Z`, ankle cuff rises to `Y = 0.25` well inside the cloak hem.
pub fn build_wizard_boot_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(120, 180);
    let boot_hi = [0.34, 0.24, 0.38, -0.25];
    let boot_lo = [0.14, 0.10, 0.20, 0.0];
    let buckle = [0.92, 0.76, 0.28, -0.75];

    // Ankle cuff shaft (`Y = 0.06..0.25`, generously tucked inside `Y = 0.16` robe hem!)
    push_frustum(&mut m, 0.0, -0.01, 0.06, 0.25, 0.075, 0.075, 0.084, 0.084, 6, boot_lo, boot_hi, true, true, 0.0);
    // Chunky leather foot & rounded toe pointing `+Z` (`Y = 0.0..0.095`)
    push_angled_box(&mut m, Vec3::new(0.0, 0.048, 0.055), Vec3::new(0.082, 0.048, 0.135), Vec3::ZERO, boot_hi, boot_lo);
    // Subtle gold boot buckle accent on front instep
    push_angled_box(&mut m, Vec3::new(0.0, 0.098, 0.08), Vec3::new(0.042, 0.018, 0.024), Vec3::ZERO, buckle, buckle);
    m
}

/// Articulated gnarled 3D Oak Wizard Staff pivoted right at the hand grip `(0, 0, 0)`!
/// Swings naturally in counter-phase during walking and thrusts forward when channeling spells.
/// Arcane crystal orb tip sits at local `(0.0, 0.55, 0.12)`.
pub fn build_wizard_staff_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(180, 260);
    let wood_hi = [0.60, 0.40, 0.22, 0.0];
    let wood_lo = [0.34, 0.20, 0.12, 0.0];
    let gold_hi = [1.0, 0.86, 0.32, -0.75];
    let gold_lo = [0.68, 0.48, 0.14, -0.45];

    // Gnarled oak staff shaft passing through hand grip `(0, 0, 0)`
    push_limb(
        &mut m,
        Vec3::new(0.0, -0.44, -0.06),
        Vec3::new(0.0, 0.44, 0.10),
        0.036,
        0.046,
        6,
        wood_lo,
        wood_hi,
        true,
    );
    // Gold staff ferrule collar cradling the orb
    push_limb(
        &mut m,
        Vec3::new(0.0, 0.40, 0.09),
        Vec3::new(0.0, 0.48, 0.11),
        0.058,
        0.075,
        6,
        gold_lo,
        gold_hi,
        true,
    );
    // Faceted glowing arcane crystal orb at local `(0.0, 0.55, 0.12)`
    push_ellipsoid(
        &mut m,
        Vec3::new(0.0, 0.55, 0.12),
        Vec3::new(0.088, 0.098, 0.088),
        6,
        4,
        [0.84, 0.98, 1.0, 0.94],
        [0.36, 0.78, 1.0, 0.68],
    );
    m
}

/// Neutral-white hip-pivoted articulated 3D Leg & Boot (`Y = -0.36..0.0`, hip pivot at origin).
/// Instanced twice per walking mob (`Skeleton`, `OilGoblin`, `DreadKnight`) and tinted cleanly via
/// `PropInstance.tint` (ivory bone, dark moss-emerald, or dark forged steel)!
pub fn build_mob_leg_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(100, 150);
    let hi = [0.98, 0.98, 1.0, 0.0];
    let lo = [0.58, 0.56, 0.64, 0.0];
    let foot_hi = [0.82, 0.80, 0.88, 0.0];
    let foot_lo = [0.42, 0.40, 0.48, 0.0];

    // Upper-to-lower leg shaft hanging from hip `(0, 0, 0)` down to ankle `(0, -0.31, 0)`
    push_frustum(&mut m, 0.0, 0.0, -0.31, 0.0, 0.068, 0.068, 0.078, 0.078, 6, lo, hi, false, true, 0.0);
    // Grounded boot/foot planted at `Y = -0.36..-0.28`, toe pointing `+Z`
    push_angled_box(&mut m, Vec3::new(0.0, -0.32, 0.055), Vec3::new(0.078, 0.042, 0.125), Vec3::ZERO, foot_hi, foot_lo);
    m
}

/// Hat 0: Classic crooked/bent Magicka 3D pointed wizard hat (100% watertight swept spire, tinted by `robe_primary`!).
pub fn build_hat_pointed_hood() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(300, 440);
    // Wide flaring octagonal brim (`Y = 0.79..0.86`, solid closed top & bottom — zero ring hole!)
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.79,
        0.86,
        0.38,
        0.38,
        0.225,
        0.225,
        8,
        [0.64, 0.62, 0.70, 0.0],
        [0.98, 0.98, 1.0, 0.0],
        true,
        true,
        0.05,
    );
    // Subtle darker hatband collar seating the spire cleanly into the brim (`Y = 0.84..0.90`)
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.84,
        0.90,
        0.232,
        0.232,
        0.214,
        0.214,
        8,
        [0.54, 0.50, 0.62, 0.0],
        [0.72, 0.68, 0.80, 0.0],
        true,
        true,
        0.0,
    );
    // Continuous 8-sided watertight crooked Magicka wizard spire (shared rings — ZERO wedge splits!)
    push_swept_tube(
        &mut m,
        &[
            (Vec3::new(0.00, 0.82, 0.00), 0.225, [0.80, 0.78, 0.86, 0.0]),
            (Vec3::new(0.01, 0.96, -0.01), 0.180, [0.88, 0.88, 0.94, 0.0]),
            (Vec3::new(0.04, 1.10, -0.05), 0.130, [0.94, 0.94, 0.98, 0.0]),
            (Vec3::new(0.10, 1.24, -0.13), 0.072, [0.97, 0.97, 1.00, 0.0]),
            (Vec3::new(0.17, 1.35, -0.23), 0.014, [1.00, 1.00, 1.00, 0.0]),
        ],
        8,
        true,
        true,
        0.04,
    );
    m
}

/// Hat 1: Goofy dented steel 3D Tin Bucket Helm (metallic silver-grey, untinted).
pub fn build_hat_tin_bucket() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(200, 290);
    let steel_hi = [0.78, 0.82, 0.92, -0.82];
    let steel_lo = [0.36, 0.40, 0.50, -0.52];
    // Cylindrical bucket shell (`Y = 0.72..1.14`, solid bottom cap!)
    push_frustum(&mut m, 0.0, 0.02, 0.72, 1.14, 0.24, 0.24, 0.21, 0.21, 10, steel_lo, steel_hi, true, true, 0.05);
    // Rolled bottom lip
    push_frustum(&mut m, 0.0, 0.02, 0.70, 0.75, 0.265, 0.265, 0.255, 0.255, 10, steel_hi, steel_hi, true, true, 0.0);
    // Dark front eye-slit bar on `+Z`
    push_angled_box(&mut m, Vec3::new(0.0, 0.86, 0.235), Vec3::new(0.12, 0.025, 0.02), Vec3::ZERO, [0.05, 0.04, 0.09, 0.0], [0.02, 0.02, 0.04, 0.0]);
    // Wire bail ear studs
    push_angled_box(&mut m, Vec3::new(-0.24, 0.94, 0.02), Vec3::new(0.03, 0.03, 0.03), Vec3::ZERO, steel_hi, steel_lo);
    push_angled_box(&mut m, Vec3::new(0.24, 0.94, 0.02), Vec3::new(0.03, 0.03, 0.03), Vec3::ZERO, steel_hi, steel_lo);
    m
}

/// Hat 2: Radiant 5-point jagged golden 3D Spark Crown (untinted gold, emissive!).
pub fn build_hat_spark_crown() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(220, 330);
    let gold_hi = [1.0, 0.88, 0.30, -0.85];
    let gold_lo = [0.76, 0.52, 0.14, -0.55];
    let spark_base = [1.0, 0.90, 0.36, 0.65];
    // Crown band (`Y = 0.82..0.93`, solid closed top & bottom!)
    push_frustum(&mut m, 0.0, 0.0, 0.82, 0.93, 0.21, 0.21, 0.22, 0.22, 10, gold_lo, gold_hi, true, true, 0.0);
    // 5 jagged glowing lightning spires around the band
    for i in 0..5 {
        let ang = (i as f32 / 5.0) * TAU + FRAC_PI_2;
        let bx = ang.cos() * 0.19;
        let bz = ang.sin() * 0.19;
        let tip_h = if i == 0 { 1.18 } else { 1.12 };
        push_limb(
            &mut m,
            Vec3::new(bx, 0.91, bz),
            Vec3::new(bx * 1.18, tip_h, bz * 1.18),
            0.048,
            0.010,
            4,
            spark_base,
            [1.0, 0.98, 0.72, 0.98],
            true,
        );
    }
    m
}

/// Hat 3: Grim-cute 3D Plague Doctor wide-brim hat + curved aged-ivory beak mask (untinted).
pub fn build_hat_plague_beak() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(240, 360);
    let dark_hi = [0.22, 0.20, 0.28, 0.0];
    let dark_lo = [0.10, 0.09, 0.16, 0.0];
    let gold = [0.95, 0.78, 0.28, -0.75];
    // Wide flat gothic plague hat brim + crown (all closed solid!)
    push_frustum(&mut m, 0.0, 0.0, 0.84, 0.88, 0.36, 0.36, 0.34, 0.34, 10, dark_lo, dark_hi, true, true, 0.0);
    push_frustum(&mut m, 0.0, 0.0, 0.87, 1.06, 0.21, 0.21, 0.19, 0.19, 8, dark_lo, dark_hi, true, true, 0.0);
    push_frustum(&mut m, 0.0, 0.0, 0.88, 0.93, 0.22, 0.22, 0.215, 0.215, 8, gold, gold, true, true, 0.0);
    // Sculpted tapered aged-ivory beak projecting boldly forward (`+Z`)!
    let ivory_hi = [0.96, 0.92, 0.82, -0.25];
    let ivory_lo = [0.68, 0.62, 0.52, 0.0];
    push_swept_tube(
        &mut m,
        &[
            (Vec3::new(0.0, 0.74, 0.12), 0.095, ivory_hi),
            (Vec3::new(0.0, 0.71, 0.27), 0.060, ivory_hi),
            (Vec3::new(0.0, 0.66, 0.42), 0.018, ivory_lo),
        ],
        6,
        true,
        true,
        0.0,
    );
    // Gleaming round dark-amber plague lenses
    let lens = [1.0, 0.86, 0.38, 0.82];
    push_eye(&mut m, Vec3::new(-0.075, 0.76, 0.20), Vec3::new(0.032, 0.032, 0.025), lens);
    push_eye(&mut m, Vec3::new(0.075, 0.76, 0.20), Vec3::new(0.032, 0.032, 0.025), lens);
    m
}

/// Hat 4: Twin curved 3D Jester Cowl horns tipped with gleaming golden bells (`tint = robe_primary`).
pub fn build_hat_jester_cowl() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    // Snug jester cap (solid bottom & top caps)
    push_frustum(&mut m, 0.0, 0.0, 0.80, 0.94, 0.23, 0.22, 0.19, 0.19, 8, [0.76, 0.74, 0.82, 0.0], [1.0, 1.0, 1.0, 0.0], true, true, 0.06);
    // Left & right continuous watertight curved jester horns (ZERO elbow gaps!)
    for sign in [-1.0_f32, 1.0_f32] {
        push_swept_tube(
            &mut m,
            &[
                (Vec3::new(sign * 0.10, 0.88, 0.00), 0.092, [0.84, 0.84, 0.90, 0.0]),
                (Vec3::new(sign * 0.21, 1.04, -0.03), 0.074, [0.92, 0.92, 0.97, 0.0]),
                (Vec3::new(sign * 0.31, 1.11, -0.02), 0.054, [0.96, 0.96, 1.00, 0.0]),
                (Vec3::new(sign * 0.39, 1.02, 0.04), 0.024, [1.00, 1.00, 1.00, 0.0]),
            ],
            6,
            true,
            true,
            0.0,
        );
        // Gleaming shiny golden bell tip
        push_ellipsoid(
            &mut m,
            Vec3::new(sign * 0.40, 1.00, 0.05),
            Vec3::splat(0.055),
            6,
            4,
            [1.0, 0.92, 0.45, -0.88],
            [0.88, 0.72, 0.25, -0.60],
        );
    }
    m
}

// =============================================================================
// 2. ALL 7 3D MOBS & COLOSSAL RELIQUARY LICH BOSS
// =============================================================================

/// 3D Crypt Skeleton: sculpted ivory skull with blazing red eye sockets, slender ribcage & bone legs,
/// flowing tattered crimson back-cape, notched 3D iron sword & cracked buckler shield!
pub fn build_skeleton_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(420, 620);
    let bone_hi = [0.96, 0.93, 0.86, 0.0];
    let bone_lo = [0.62, 0.58, 0.52, 0.0];
    let socket = [0.04, 0.03, 0.06, 0.0];
    let cape_hi = [0.76, 0.16, 0.24, 0.0];
    let cape_lo = [0.34, 0.07, 0.14, 0.0];
    let steel_hi = [0.84, 0.88, 0.98, -0.82];
    let steel_lo = [0.40, 0.44, 0.56, -0.45];
    let bronze = [0.78, 0.58, 0.24, -0.65];

    // (Articulated bone legs are instanced via `MobLeg` at hip height `Y = 0.38`!)
    // Pelvis + spine + sculpted ribcage (`Y = 0.36..0.78`)
    push_angled_box(&mut m, Vec3::new(0.0, 0.40, 0.0), Vec3::new(0.14, 0.055, 0.08), Vec3::ZERO, bone_hi, bone_lo);
    push_limb(&mut m, Vec3::new(0.0, 0.42, -0.02), Vec3::new(0.0, 0.82, 0.03), 0.045, 0.042, 6, bone_lo, bone_hi, false);
    for &ry in &[0.52_f32, 0.62, 0.72] {
        let rw = if ry > 0.68 { 0.18 } else { 0.155 };
        push_angled_box(&mut m, Vec3::new(0.0, ry, 0.02), Vec3::new(rw, 0.032, 0.10), Vec3::ZERO, bone_hi, bone_lo);
    }

    // Sculpted faceted 3D ivory Skull (`Y = 0.84..1.10`) with jaw & blazing red eye sockets!
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.96, 0.05), Vec3::new(0.155, 0.145, 0.155), 8, 5, bone_hi, bone_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 0.84, 0.11), Vec3::new(0.085, 0.045, 0.075), Vec3::ZERO, bone_hi, bone_lo);
    push_angled_box(&mut m, Vec3::new(-0.06, 0.96, 0.185), Vec3::new(0.038, 0.034, 0.022), Vec3::ZERO, socket, socket);
    push_angled_box(&mut m, Vec3::new(0.06, 0.96, 0.185), Vec3::new(0.038, 0.034, 0.022), Vec3::ZERO, socket, socket);
    let red_eye = [1.0, 0.24, 0.16, 0.98];
    push_eye(&mut m, Vec3::new(-0.06, 0.96, 0.205), Vec3::new(0.022, 0.020, 0.015), red_eye);
    push_eye(&mut m, Vec3::new(0.06, 0.96, 0.205), Vec3::new(0.022, 0.020, 0.015), red_eye);

    // Flowing tattered crimson back-cape (`z = -0.10..-0.28`, unmistakable silhouette!)
    push_angled_box(
        &mut m,
        Vec3::new(0.0, 0.48, -0.18),
        Vec3::new(0.24, 0.34, 0.03),
        Vec3::new(0.22, 0.0, 0.0),
        cape_hi,
        cape_lo,
    );
    push_angled_box(&mut m, Vec3::new(0.0, 0.78, -0.04), Vec3::new(0.22, 0.05, 0.12), Vec3::ZERO, cape_hi, cape_lo);

    // Skeletal arms
    push_limb(&mut m, Vec3::new(-0.20, 0.74, 0.0), Vec3::new(-0.28, 0.56, 0.18), 0.035, 0.032, 5, bone_hi, bone_lo, true);
    push_limb(&mut m, Vec3::new(0.20, 0.74, 0.0), Vec3::new(0.26, 0.56, 0.16), 0.035, 0.032, 5, bone_hi, bone_lo, true);

    // Notched gleaming steel 3D sword held forward-right (`-X`, reaching forward `+Z`!)
    push_angled_box(&mut m, Vec3::new(-0.29, 0.56, 0.20), Vec3::new(0.09, 0.028, 0.03), Vec3::new(0.35, 0.0, 0.0), bronze, bronze);
    push_angled_box(&mut m, Vec3::new(-0.29, 0.68, 0.42), Vec3::new(0.035, 0.045, 0.24), Vec3::new(-0.42, 0.0, 0.0), steel_hi, steel_lo);

    // Cracked round-hex iron buckler on left arm (`+X`)
    push_angled_box(&mut m, Vec3::new(0.28, 0.54, 0.22), Vec3::new(0.04, 0.18, 0.16), Vec3::new(0.0, 0.35, 0.0), steel_hi, steel_lo);
    push_angled_box(&mut m, Vec3::new(0.30, 0.54, 0.24), Vec3::new(0.03, 0.055, 0.055), Vec3::new(0.0, 0.35, 0.0), bronze, bronze);
    m
}

/// 3D Oil-Pot Goblin: squat hunched dark-emerald gremlin, sharp angled 3D pointed ears,
/// glowing amber eyes, brown leather belt/pack, clutching a 3D iron-banded oil jug out front!
pub fn build_oil_goblin_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(380, 560);
    let skin_hi = [0.46, 0.74, 0.30, 0.0];
    let skin_lo = [0.22, 0.40, 0.16, 0.0];
    let leather_hi = [0.48, 0.30, 0.18, 0.0];
    let leather_lo = [0.26, 0.15, 0.10, 0.0];
    let jug_hi = [0.34, 0.26, 0.44, -0.70];
    let jug_lo = [0.14, 0.10, 0.22, -0.40];
    let iron = [0.54, 0.58, 0.68, -0.65];

    // (Articulated goblin legs are instanced via `MobLeg` at hip height `Y = 0.28`!)
    // Squat hunched gremlin torso + leather belt & backpack
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.44, -0.02), Vec3::new(0.22, 0.20, 0.19), 8, 4, skin_hi, skin_lo);
    push_frustum(&mut m, 0.0, -0.02, 0.30, 0.38, 0.225, 0.195, 0.225, 0.195, 8, leather_lo, leather_hi, false, false, 0.0);
    push_angled_box(&mut m, Vec3::new(0.0, 0.48, -0.22), Vec3::new(0.14, 0.14, 0.09), Vec3::ZERO, leather_hi, leather_lo);

    // Big hunched goblin head (`Y = 0.58..0.84, z = +0.08`) + sneaky nose + blazing amber eyes!
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.70, 0.08), Vec3::new(0.19, 0.145, 0.175), 8, 4, skin_hi, skin_lo);
    push_limb(&mut m, Vec3::new(0.0, 0.68, 0.22), Vec3::new(0.0, 0.64, 0.33), 0.048, 0.014, 5, skin_hi, skin_lo, true);
    let amber = [1.0, 0.86, 0.22, 0.98];
    push_eye(&mut m, Vec3::new(-0.075, 0.73, 0.24), Vec3::new(0.032, 0.026, 0.022), amber);
    push_eye(&mut m, Vec3::new(0.075, 0.73, 0.24), Vec3::new(0.032, 0.026, 0.022), amber);

    // Huge sharp angled 3D pointed goblin ears sweeping out left & right!
    for sign in [-1.0_f32, 1.0_f32] {
        push_limb(
            &mut m,
            Vec3::new(sign * 0.15, 0.72, 0.05),
            Vec3::new(sign * 0.40, 0.82, -0.04),
            0.065,
            0.012,
            4,
            skin_hi,
            [0.62, 0.88, 0.42, 0.0],
            true,
        );
    }

    // Gremlin arms clutching a big 3D iron-banded dark-glass oil jug out front (`z = +0.29`)!
    for sign in [-1.0_f32, 1.0_f32] {
        push_limb(&mut m, Vec3::new(sign * 0.20, 0.50, 0.04), Vec3::new(sign * 0.16, 0.44, 0.26), 0.05, 0.048, 5, skin_hi, skin_lo, true);
    }
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.44, 0.29), Vec3::new(0.16, 0.17, 0.15), 8, 5, jug_hi, jug_lo);
    push_frustum(&mut m, 0.0, 0.29, 0.40, 0.48, 0.168, 0.158, 0.168, 0.158, 8, iron, iron, false, false, 0.0);
    // Jug neck & glowing burning fuse wick at `(0.0, 0.68, 0.29)`
    push_frustum(&mut m, 0.0, 0.29, 0.58, 0.67, 0.065, 0.065, 0.052, 0.052, 6, leather_lo, leather_hi, false, true, 0.0);
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.70, 0.29), Vec3::new(0.055, 0.07, 0.055), 6, 3, [1.0, 0.76, 0.22, 0.98], [1.0, 0.36, 0.08, 0.95]);
    m
}

/// 3D Iron-Clad Dread Knight: broad imposing horned dark-steel armor, curved silver horns,
/// blazing crimson visor slit, huge angled silver-trimmed frontal heater shield & heavy greatsword!
pub fn build_dread_knight_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(480, 700);
    let steel_hi = [0.46, 0.50, 0.62, -0.78];
    let steel_lo = [0.18, 0.20, 0.28, -0.45];
    let silver = [0.88, 0.92, 1.0, -0.92];
    let crimson = [1.0, 0.20, 0.24, 0.98];
    let crest_red = [0.76, 0.16, 0.24, 0.0];

    // (Articulated dark-steel armored greaves are instanced via `MobLeg` at hip height `Y = 0.39`!)
    // Broad armored dark-steel cuirass & waist tassets (`Y = 0.38..0.90`)
    push_frustum(&mut m, 0.0, 0.0, 0.38, 0.90, 0.24, 0.20, 0.30, 0.24, 8, steel_lo, steel_hi, true, true, 0.04);
    // Massive rounded steel shoulder pauldrons with silver trim
    for sign in [-1.0_f32, 1.0_f32] {
        push_ellipsoid(&mut m, Vec3::new(sign * 0.32, 0.82, 0.0), Vec3::new(0.14, 0.13, 0.15), 7, 4, silver, steel_lo);
    }

    // Sculpted Knight Greathelm (`Y = 0.88..1.18`) + blazing crimson visor slit!
    push_frustum(&mut m, 0.0, 0.02, 0.88, 1.18, 0.19, 0.20, 0.16, 0.17, 8, steel_lo, steel_hi, false, true, 0.04);
    push_angled_box(&mut m, Vec3::new(0.0, 1.02, 0.20), Vec3::new(0.11, 0.024, 0.025), Vec3::ZERO, crimson, crimson);
    // Curved sweeping silver knight horns!
    for sign in [-1.0_f32, 1.0_f32] {
        push_limb(&mut m, Vec3::new(sign * 0.14, 1.08, 0.02), Vec3::new(sign * 0.30, 1.18, 0.08), 0.05, 0.032, 5, steel_hi, silver, false);
        push_limb(&mut m, Vec3::new(sign * 0.30, 1.18, 0.08), Vec3::new(sign * 0.34, 1.34, 0.16), 0.032, 0.008, 5, silver, silver, true);
    }

    // HUGE angled 3D silver-trimmed frontal Heater Shield (`z = +0.34`, unmistakably armored!)
    push_angled_box(&mut m, Vec3::new(0.14, 0.54, 0.34), Vec3::new(0.28, 0.34, 0.055), Vec3::new(-0.08, 0.18, 0.0), silver, steel_lo);
    push_angled_box(&mut m, Vec3::new(0.14, 0.54, 0.37), Vec3::new(0.22, 0.28, 0.035), Vec3::new(-0.08, 0.18, 0.0), steel_hi, steel_lo);
    push_angled_box(&mut m, Vec3::new(0.15, 0.56, 0.395), Vec3::new(0.06, 0.18, 0.02), Vec3::new(-0.08, 0.18, 0.0), crest_red, crest_red);

    // Heavy forged 3D Greatsword held on right side (`-X`)
    push_angled_box(&mut m, Vec3::new(-0.34, 0.58, 0.16), Vec3::new(0.14, 0.035, 0.04), Vec3::new(0.32, 0.0, 0.0), silver, steel_lo);
    push_angled_box(&mut m, Vec3::new(-0.34, 0.88, 0.36), Vec3::new(0.045, 0.36, 0.075), Vec3::new(0.45, 0.0, 0.0), silver, steel_hi);
    m
}

/// 3D Necromancer Acolyte: tall gaunt dark-violet draped robe, pale 3D skull mask with glowing
/// purple eyes, and tall ornate 3D bone staff crowned with a pulsing violet soul-crystal!
pub fn build_necromancer_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(380, 560);
    let robe_hi = [0.36, 0.16, 0.56, 0.0];
    let robe_lo = [0.12, 0.06, 0.22, 0.0];
    let trim_v = [0.68, 0.34, 0.98, 0.45];
    let bone_hi = [0.92, 0.89, 0.82, 0.0];
    let bone_lo = [0.56, 0.52, 0.48, 0.0];

    // Tall gaunt dark-violet draped robe (`Y = 0.04..0.92`)
    push_frustum(&mut m, 0.0, 0.0, 0.04, 0.90, 0.31, 0.29, 0.17, 0.17, 8, robe_lo, robe_hi, true, true, 0.09);
    // Pointed arcane shoulder mantle + violet rune trim
    push_frustum(&mut m, 0.0, 0.0, 0.72, 0.92, 0.28, 0.24, 0.18, 0.18, 8, robe_hi, trim_v, false, true, 0.05);

    // Tall pointed cultist hood + pale sculpted 3D skull mask + blazing purple eyes!
    push_frustum(&mut m, 0.0, -0.04, 0.88, 1.24, 0.21, 0.20, 0.06, 0.08, 7, robe_hi, robe_lo, false, true, 0.04);
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.98, 0.08), Vec3::new(0.125, 0.135, 0.125), 8, 4, bone_hi, bone_lo);
    let purp_eye = [0.88, 0.42, 1.0, 0.98];
    push_eye(&mut m, Vec3::new(-0.05, 0.99, 0.195), Vec3::new(0.026, 0.024, 0.02), purp_eye);
    push_eye(&mut m, Vec3::new(0.05, 0.99, 0.195), Vec3::new(0.026, 0.024, 0.02), purp_eye);

    // Gaunt sleeves
    push_limb(&mut m, Vec3::new(-0.18, 0.80, 0.02), Vec3::new(-0.30, 0.66, 0.20), 0.08, 0.10, 6, robe_hi, robe_lo, true);
    push_limb(&mut m, Vec3::new(0.18, 0.80, 0.02), Vec3::new(0.24, 0.68, 0.22), 0.08, 0.10, 6, robe_hi, robe_lo, true);

    // Tall ornate 3D Bone Staff (`x = -0.32, z = +0.22`, rising to `Y = 1.38`) + pulsing violet soul-crystal!
    push_limb(&mut m, Vec3::new(-0.30, 0.04, 0.18), Vec3::new(-0.33, 1.22, 0.24), 0.036, 0.042, 6, bone_lo, bone_hi, true);
    // Bone cradle prongs
    for sign in [-1.0_f32, 1.0_f32] {
        push_limb(
            &mut m,
            Vec3::new(-0.33, 1.18, 0.24),
            Vec3::new(-0.33 + sign * 0.11, 1.36, 0.26),
            0.028,
            0.012,
            4,
            bone_hi,
            bone_hi,
            true,
        );
    }
    push_ellipsoid(
        &mut m,
        Vec3::new(-0.33, 1.34, 0.25),
        Vec3::new(0.095, 0.115, 0.095),
        6,
        4,
        [0.92, 0.56, 1.0, 0.98],
        [0.48, 0.18, 0.92, 0.82],
    );
    m
}

/// 3D Frost Wraith: hovering jagged crystalline spectral torso, sharp icy-cyan crown horns,
/// glowing white-blue eyes, and twin floating jagged 3D ice-scythe blades!
pub fn build_frost_wraith_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(380, 560);
    let ice_hi = [0.68, 0.96, 1.0, -0.85];
    let ice_mid = [0.28, 0.72, 0.96, -0.65];
    let ice_lo = [0.12, 0.28, 0.58, -0.45];
    let white_ice = [0.92, 0.99, 1.0, 0.95];
    let blade_hi = [0.88, 0.98, 1.0, -0.92];

    // Jagged inverted-cone spectral tail + faceted icy torso (`Y = 0.04..0.96`)
    push_frustum(&mut m, 0.0, 0.0, 0.04, 0.48, 0.04, 0.04, 0.24, 0.22, 6, ice_lo, ice_mid, true, false, 0.10);
    push_frustum(&mut m, 0.0, 0.0, 0.48, 0.94, 0.24, 0.22, 0.18, 0.18, 6, ice_mid, ice_hi, false, true, 0.08);

    // Faceted frost-crystal skull head + blazing white-cyan eyes
    push_ellipsoid(&mut m, Vec3::new(0.0, 1.00, 0.04), Vec3::new(0.16, 0.15, 0.15), 6, 4, ice_hi, ice_mid);
    push_eye(&mut m, Vec3::new(-0.06, 1.01, 0.175), Vec3::new(0.032, 0.024, 0.022), white_ice);
    push_eye(&mut m, Vec3::new(0.06, 1.01, 0.175), Vec3::new(0.032, 0.024, 0.022), white_ice);

    // Sharp sweeping icy-cyan crystalline crown horns!
    for sign in [-1.0_f32, 1.0_f32] {
        push_limb(&mut m, Vec3::new(sign * 0.10, 1.08, 0.0), Vec3::new(sign * 0.28, 1.34, -0.06), 0.05, 0.010, 4, ice_hi, blade_hi, true);
    }
    push_limb(&mut m, Vec3::new(0.0, 1.12, -0.02), Vec3::new(0.0, 1.32, -0.08), 0.045, 0.010, 4, ice_hi, blade_hi, true);

    // Twin floating jagged 3D ice-scythe blades hovering at left & right!
    for sign in [-1.0_f32, 1.0_f32] {
        push_angled_box(
            &mut m,
            Vec3::new(sign * 0.36, 0.64, 0.20),
            Vec3::new(0.04, 0.26, 0.09),
            Vec3::new(0.45, sign * 0.25, sign * 0.35),
            blade_hi,
            ice_mid,
        );
        push_limb(
            &mut m,
            Vec3::new(sign * 0.38, 0.56, 0.26),
            Vec3::new(sign * 0.26, 0.36, 0.44),
            0.055,
            0.008,
            4,
            ice_hi,
            blade_hi,
            true,
        );
    }
    m
}

/// 3D Reliquary Lich Boss (drawn at `1.65×` colossal sovereign scale!):
/// Towering skeletal monarch in royal crimson-and-gold draped vestments, sculpted skull head with
/// multi-pronged golden crown & blazing emerald eyes, and towering golden-bone scepter!
pub fn build_reliquary_lich_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(540, 800);
    let vest_hi = [0.76, 0.14, 0.26, 0.0];
    let vest_lo = [0.24, 0.05, 0.14, 0.0];
    let violet = [0.46, 0.18, 0.72, 0.0];
    let gold_hi = [1.0, 0.86, 0.30, -0.85];
    let gold_lo = [0.68, 0.46, 0.12, -0.50];
    let bone_hi = [0.96, 0.94, 0.88, 0.0];
    let bone_lo = [0.58, 0.54, 0.50, 0.0];
    let soul_green = [0.28, 1.0, 0.62, 0.98];

    // Towering royal crimson & violet cathedral robes (`Y = 0.04..1.02`)
    push_frustum(&mut m, 0.0, 0.0, 0.04, 0.96, 0.38, 0.34, 0.24, 0.22, 8, vest_lo, vest_hi, true, true, 0.08);
    // Gold front stole & violet cathedral collar
    push_angled_box(&mut m, Vec3::new(0.0, 0.52, 0.28), Vec3::new(0.09, 0.44, 0.03), Vec3::new(-0.12, 0.0, 0.0), gold_hi, gold_lo);
    push_frustum(&mut m, 0.0, -0.02, 0.84, 1.06, 0.34, 0.30, 0.24, 0.24, 8, violet, gold_hi, false, true, 0.06);

    // Massive spiked golden royal pauldrons
    for sign in [-1.0_f32, 1.0_f32] {
        push_ellipsoid(&mut m, Vec3::new(sign * 0.34, 0.94, 0.0), Vec3::new(0.15, 0.13, 0.16), 7, 4, gold_hi, vest_lo);
        push_limb(&mut m, Vec3::new(sign * 0.38, 0.98, 0.0), Vec3::new(sign * 0.50, 1.16, 0.0), 0.045, 0.010, 4, gold_hi, gold_hi, true);
    }

    // Imposing sculpted Lich Skull (`Y = 1.02..1.32`) with blazing emerald soul eyes!
    push_ellipsoid(&mut m, Vec3::new(0.0, 1.16, 0.06), Vec3::new(0.17, 0.16, 0.17), 8, 5, bone_hi, bone_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 1.03, 0.13), Vec3::new(0.09, 0.05, 0.08), Vec3::ZERO, bone_hi, bone_lo);
    push_eye(&mut m, Vec3::new(-0.065, 1.17, 0.22), Vec3::new(0.034, 0.028, 0.024), soul_green);
    push_eye(&mut m, Vec3::new(0.065, 1.17, 0.22), Vec3::new(0.034, 0.028, 0.024), soul_green);

    // Multi-pronged 6-spike Royal Golden Crown (`Y = 1.26..1.52`)!
    push_frustum(&mut m, 0.0, 0.05, 1.26, 1.36, 0.175, 0.175, 0.19, 0.19, 8, gold_lo, gold_hi, false, true, 0.0);
    for i in 0..6 {
        let ang = (i as f32 / 6.0) * TAU;
        let bx = ang.cos() * 0.17;
        let bz = 0.05 + ang.sin() * 0.17;
        let h = if i % 2 == 0 { 1.54 } else { 1.46 };
        push_limb(&mut m, Vec3::new(bx, 1.34, bz), Vec3::new(bx * 1.12, h, bz), 0.042, 0.008, 4, gold_hi, [1.0, 0.96, 0.65, -0.92], true);
    }

    // Towering Golden-Bone Necromantic Scepter (`x = -0.40, z = +0.24`) topped with blazing emerald soul cage!
    push_limb(&mut m, Vec3::new(-0.36, 0.04, 0.18), Vec3::new(-0.42, 1.34, 0.26), 0.045, 0.052, 6, gold_lo, gold_hi, true);
    push_frustum(&mut m, -0.42, 0.26, 1.26, 1.38, 0.08, 0.08, 0.13, 0.13, 6, gold_lo, gold_hi, false, true, 0.0);
    push_ellipsoid(&mut m, Vec3::new(-0.42, 1.46, 0.26), Vec3::new(0.11, 0.13, 0.11), 6, 4, soul_green, [0.46, 0.18, 0.92, 0.90]);
    m
}

/// 3D Hub Training Dummy: oak T-post, burlap-wrapped 3D straw torso, crimson-white bullseye target & straw head!
pub fn build_training_dummy_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let wood_hi = [0.56, 0.36, 0.20, 0.0];
    let wood_lo = [0.32, 0.18, 0.10, 0.0];
    let straw_hi = [0.82, 0.68, 0.42, 0.0];
    let straw_lo = [0.52, 0.40, 0.24, 0.0];
    let red = [0.92, 0.20, 0.24, 0.0];
    let white = [0.96, 0.94, 0.90, 0.0];

    // Cross wooden base planted on `Y = 0.0` + center stake + T-arms
    push_angled_box(&mut m, Vec3::new(0.0, 0.04, 0.0), Vec3::new(0.30, 0.04, 0.07), Vec3::ZERO, wood_hi, wood_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 0.04, 0.0), Vec3::new(0.07, 0.04, 0.30), Vec3::ZERO, wood_hi, wood_lo);
    push_frustum(&mut m, 0.0, 0.0, 0.04, 0.96, 0.065, 0.065, 0.055, 0.055, 6, wood_lo, wood_hi, false, true, 0.0);
    push_angled_box(&mut m, Vec3::new(0.0, 0.68, 0.0), Vec3::new(0.38, 0.045, 0.045), Vec3::ZERO, wood_hi, wood_lo);

    // Burlap stuffed straw torso (`Y = 0.36..0.82`) + crisp 3D bullseye target on `+Z`!
    push_frustum(&mut m, 0.0, 0.0, 0.36, 0.80, 0.20, 0.17, 0.22, 0.18, 8, straw_lo, straw_hi, true, true, 0.04);
    push_angled_box(&mut m, Vec3::new(0.0, 0.58, 0.19), Vec3::new(0.14, 0.14, 0.02), Vec3::ZERO, red, red);
    push_angled_box(&mut m, Vec3::new(0.0, 0.58, 0.205), Vec3::new(0.09, 0.09, 0.015), Vec3::ZERO, white, white);
    push_angled_box(&mut m, Vec3::new(0.0, 0.58, 0.215), Vec3::new(0.045, 0.045, 0.012), Vec3::ZERO, red, red);

    // Round stuffed burlap head + button eyes
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.96, 0.0), Vec3::new(0.15, 0.15, 0.15), 8, 4, straw_hi, straw_lo);
    let btn = [0.08, 0.06, 0.12, 0.0];
    push_eye(&mut m, Vec3::new(-0.055, 0.97, 0.145), Vec3::new(0.022, 0.022, 0.015), btn);
    push_eye(&mut m, Vec3::new(0.055, 0.97, 0.145), Vec3::new(0.022, 0.022, 0.015), btn);
    m
}

/// 3D Floating Flaming Friendly Skull (summoned by BoneSpark relic!): ivory skull + blazing amber eyes!
pub fn build_friendly_skull_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(180, 260);
    let bone_hi = [1.0, 0.96, 0.86, 0.0];
    let bone_lo = [0.76, 0.62, 0.46, 0.0];
    let flame_eye = [1.0, 0.84, 0.22, 0.98];

    push_ellipsoid(&mut m, Vec3::new(0.0, 0.26, 0.0), Vec3::new(0.20, 0.19, 0.20), 8, 5, bone_hi, bone_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 0.10, 0.07), Vec3::new(0.11, 0.06, 0.10), Vec3::ZERO, bone_hi, bone_lo);
    push_eye(&mut m, Vec3::new(-0.075, 0.27, 0.19), Vec3::new(0.042, 0.036, 0.025), flame_eye);
    push_eye(&mut m, Vec3::new(0.075, 0.27, 0.19), Vec3::new(0.042, 0.036, 0.025), flame_eye);
    // Tiny flaming crest ridge on skull crown
    push_limb(&mut m, Vec3::new(0.0, 0.42, -0.02), Vec3::new(0.0, 0.62, -0.06), 0.10, 0.015, 5, [1.0, 0.52, 0.14, 0.92], [1.0, 0.92, 0.36, 0.98], true);
    m
}

/// Dedicated 3D Volcanic Obsidian Magma Landmine (`PropKind::MagmaMine`):
/// heavy beveled basalt-iron pressure casing, 6 radial blast fins, and a blazing molten core!
pub fn build_magma_mine_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let iron_lo = [0.18, 0.12, 0.15, -0.45];
    let iron_hi = [0.34, 0.22, 0.22, -0.68];
    let lava_lo = [1.0, 0.40, 0.08, 0.92];
    let lava_hi = [1.0, 0.92, 0.38, 0.98];

    // Heavy octagonal beveled volcanic-iron casing planted solidly on Y = 0.0
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.0,
        0.13,
        0.40,
        0.40,
        0.34,
        0.34,
        8,
        iron_lo,
        iron_hi,
        true,
        true,
        0.08,
    );
    // Recessed collar ring cradling the molten core
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.12,
        0.22,
        0.31,
        0.31,
        0.25,
        0.25,
        8,
        iron_hi,
        iron_lo,
        false,
        true,
        0.06,
    );
    // Blazing molten magma cauldron dome (high emissive triggers HDR Kawase bloom)
    push_ellipsoid(
        &mut m,
        Vec3::new(0.0, 0.21, 0.0),
        Vec3::new(0.22, 0.13, 0.22),
        8,
        5,
        lava_hi,
        lava_lo,
    );
    // Central glowing pressure-fuse crystal spire
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.28,
        0.46,
        0.085,
        0.085,
        0.015,
        0.015,
        6,
        lava_lo,
        lava_hi,
        false,
        true,
        0.0,
    );
    // 6 radial obsidian-iron blast spikes around the mine perimeter
    for i in 0..6 {
        let ang = (i as f32 / 6.0) * TAU;
        let dx = ang.cos();
        let dz = ang.sin();
        push_limb(
            &mut m,
            Vec3::new(dx * 0.28, 0.11, dz * 0.28),
            Vec3::new(dx * 0.48, 0.24, dz * 0.48),
            0.055,
            0.014,
            4,
            iron_hi,
            lava_lo,
            true,
        );
    }
    m
}

/// Dedicated 3D Arcane Copper-and-Iron Tesla Storm Turret (`PropKind::TeslaTurret`):
/// hexagonal iron tripod pedestal, stacked brass induction rings, 4 lightning prongs,
/// and a blazing electric cyan-gold plasma crown!
pub fn build_tesla_turret_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(380, 560);
    let steel_lo = [0.18, 0.22, 0.32, -0.55];
    let steel_hi = [0.36, 0.44, 0.58, -0.80];
    let brass_lo = [0.68, 0.48, 0.16, -0.70];
    let brass_hi = [0.98, 0.80, 0.36, -0.90];
    let arc_cyan = [0.42, 0.96, 1.0, 0.98];
    let arc_gold = [1.0, 0.98, 0.56, 0.98];

    // Heavy hexagonal iron base pedestal on Y = 0.0
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.0,
        0.16,
        0.34,
        0.34,
        0.24,
        0.24,
        6,
        steel_lo,
        steel_hi,
        true,
        true,
        0.08,
    );
    // 3 splayed iron stabilizer struts gripping the stone floor
    for i in 0..3 {
        let ang = (i as f32 / 3.0) * TAU + 0.5;
        let dx = ang.cos();
        let dz = ang.sin();
        push_limb(
            &mut m,
            Vec3::new(dx * 0.16, 0.22, dz * 0.16),
            Vec3::new(dx * 0.42, 0.02, dz * 0.42),
            0.055,
            0.040,
            5,
            steel_hi,
            steel_lo,
            true,
        );
    }
    // Slender central copper-wound induction core
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.14,
        0.84,
        0.115,
        0.115,
        0.085,
        0.085,
        8,
        steel_lo,
        brass_lo,
        false,
        true,
        0.05,
    );
    // 3 stacked metallic brass induction rings
    for &(y0, r) in &[(0.30_f32, 0.23_f32), (0.48, 0.20), (0.66, 0.17)] {
        push_frustum(
            &mut m,
            0.0,
            0.0,
            y0,
            y0 + 0.06,
            r,
            r,
            r * 0.94,
            r * 0.94,
            8,
            brass_lo,
            brass_hi,
            true,
            true,
            0.04,
        );
    }
    // 4 curved lightning-rod emitter prongs around the upper collar
    for i in 0..4 {
        let ang = (i as f32 / 4.0) * TAU + 0.785;
        let dx = ang.cos();
        let dz = ang.sin();
        push_limb(
            &mut m,
            Vec3::new(dx * 0.11, 0.72, dz * 0.11),
            Vec3::new(dx * 0.24, 1.00, dz * 0.24),
            0.032,
            0.012,
            4,
            brass_hi,
            arc_cyan,
            true,
        );
    }
    // Blazing cyan-gold plasma crown orb (`Y = 0.96`)
    push_ellipsoid(
        &mut m,
        Vec3::new(0.0, 0.96, 0.0),
        Vec3::new(0.15, 0.15, 0.15),
        8,
        5,
        arc_gold,
        arc_cyan,
    );
    m
}

/// Sculpted low-poly 3D Outdoor Tree (`CharModel::OutdoorTree`):
/// gnarled flared bark trunk + 3 layered tiered canopies in neutral light-foliage tones
/// so per-instance `tint` paints lush moonlit emerald-pine (`HighlandRuins`) OR warm
/// golden-amber/crimson foliage (`AutumnSanctuary`) cleanly!
pub fn build_outdoor_tree_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let bark_lo = [0.24, 0.16, 0.12, 0.0];
    let bark_hi = [0.42, 0.28, 0.20, 0.0];
    let leaf_lo = [0.58, 0.64, 0.58, 0.0];
    let leaf_mid = [0.84, 0.88, 0.84, 0.0];
    let leaf_hi = [1.0, 1.0, 0.98, 0.0];

    // Flared root base & gnarled trunk (`Y = 0.0..0.95`)
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.0,
        0.95,
        0.22,
        0.22,
        0.13,
        0.13,
        6,
        bark_lo,
        bark_hi,
        true,
        true,
        0.08,
    );
    // 3 sculpted tiered low-poly evergreen / highland canopy tiers (`Y = 0.72..2.52`)
    push_frustum(
        &mut m,
        0.0,
        0.0,
        0.72,
        1.48,
        0.74,
        0.74,
        0.18,
        0.18,
        7,
        leaf_lo,
        leaf_mid,
        true,
        true,
        0.10,
    );
    push_frustum(
        &mut m,
        0.0,
        0.0,
        1.26,
        2.02,
        0.58,
        0.58,
        0.12,
        0.12,
        7,
        leaf_lo,
        leaf_hi,
        true,
        true,
        0.10,
    );
    push_frustum(
        &mut m,
        0.0,
        0.0,
        1.82,
        2.54,
        0.38,
        0.38,
        0.03,
        0.03,
        6,
        leaf_mid,
        leaf_hi,
        true,
        true,
        0.08,
    );
    m
}

/// Sculpted low-poly 3D Carved Stone Lantern Post (`CharModel::StoneLantern`):
/// mossy/sandstone stepped plinth, slender carved stone pillar, glowing warm lantern core,
/// and overhanging pitched pagoda stone cap (replaces dark crypt iron braziers outdoors!).
pub fn build_stone_lantern_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(260, 390);
    let stone_lo = [0.46, 0.48, 0.50, 0.0];
    let stone_hi = [0.84, 0.86, 0.86, 0.0];
    let lantern_lo = [1.0, 0.64, 0.20, 0.94];
    let lantern_hi = [1.0, 0.94, 0.58, 0.98];

    // Stepped stone pedestal base (`Y = 0.0..0.18`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.18, 0.30, 0.30, 0.22, 0.22, 4, stone_lo, stone_hi, true, true, 0.06);
    // Slender carved stone post (`Y = 0.16..0.68`)
    push_frustum(&mut m, 0.0, 0.0, 0.16, 0.68, 0.12, 0.12, 0.10, 0.10, 6, stone_lo, stone_hi, false, true, 0.04);
    // Flared lantern gallery sill (`Y = 0.66..0.76`)
    push_frustum(&mut m, 0.0, 0.0, 0.66, 0.76, 0.16, 0.16, 0.24, 0.24, 4, stone_lo, stone_hi, true, true, 0.05);
    // Glowing warm lantern glass firebox (`Y = 0.76..1.04`, high emissive -> HDR Kawase bloom!)
    push_frustum(&mut m, 0.0, 0.0, 0.76, 1.04, 0.16, 0.16, 0.16, 0.16, 4, lantern_lo, lantern_hi, false, true, 0.0);
    // 4 delicate stone corner muntins framing the glowing glass
    for i in 0..4 {
        let ang = (i as f32 / 4.0) * TAU + std::f32::consts::FRAC_PI_4;
        let cx = ang.cos() * 0.19;
        let cz = ang.sin() * 0.19;
        push_limb(&mut m, Vec3::new(cx, 0.75, cz), Vec3::new(cx, 1.06, cz), 0.028, 0.028, 4, stone_lo, stone_hi, false);
    }
    // Overhanging pitched pagoda stone roof + finial (`Y = 1.04..1.34`)
    push_frustum(&mut m, 0.0, 0.0, 1.04, 1.24, 0.34, 0.34, 0.09, 0.09, 4, stone_lo, stone_hi, true, true, 0.08);
    push_ellipsoid(&mut m, Vec3::new(0.0, 1.29, 0.0), Vec3::new(0.07, 0.07, 0.07), 6, 4, stone_hi, stone_lo);
    m
}

/// Sculpted low-poly 3D Weathered Standing Stone / Ruin Monolith (`CharModel::StandingStone`):
/// ancient tapered highland/sanctuary stone slab with a faint luminous rune seam & companion boulder.
pub fn build_standing_stone_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(200, 300);
    let stone_lo = [0.42, 0.46, 0.48, 0.0];
    let stone_hi = [0.84, 0.88, 0.88, 0.0];
    let rune_glow = [0.58, 0.96, 1.0, 0.78];

    // Main tapered weathered monolith (`Y = 0.0..1.72`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 1.48, 0.34, 0.24, 0.22, 0.15, 6, stone_lo, stone_hi, true, true, 0.10);
    push_frustum(&mut m, 0.0, 0.0, 1.46, 1.78, 0.22, 0.15, 0.05, 0.04, 6, stone_hi, stone_hi, false, true, 0.08);
    // Faint glowing ancient carved rune inlay on +Z face
    push_angled_box(&mut m, Vec3::new(0.0, 0.92, 0.19), Vec3::new(0.045, 0.28, 0.025), Vec3::new(-0.08, 0.0, 0.0), rune_glow, rune_glow);
    // Leaning weathered companion rock at base
    push_frustum(&mut m, 0.34, 0.10, 0.0, 0.56, 0.20, 0.18, 0.11, 0.10, 5, stone_lo, stone_hi, true, true, 0.08);
    m
}

/// Sculpted low-poly 3D Bone Pile (`CharModel::BonePile`, replaces flat 2D `PropBonePile`!):
/// bleached ivory skull perched atop crossed femurs & curved rib fragments.
pub fn build_bone_pile_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(260, 390);
    let bone_hi = [0.95, 0.92, 0.84, 0.0];
    let bone_lo = [0.64, 0.58, 0.50, 0.0];
    let socket = [0.14, 0.12, 0.18, 0.0];

    // Crossed femurs resting cleanly on the ground (`Y = 0.06..0.12`)
    push_limb(&mut m, Vec3::new(-0.34, 0.06, -0.22), Vec3::new(0.32, 0.08, 0.24), 0.048, 0.048, 5, bone_lo, bone_hi, true);
    push_limb(&mut m, Vec3::new(-0.28, 0.08, 0.28), Vec3::new(0.34, 0.06, -0.20), 0.046, 0.046, 5, bone_lo, bone_hi, true);
    // Scattered rib fragments
    push_limb(&mut m, Vec3::new(-0.26, 0.10, 0.04), Vec3::new(-0.04, 0.19, -0.18), 0.032, 0.026, 4, bone_lo, bone_hi, true);
    push_limb(&mut m, Vec3::new(0.24, 0.09, 0.10), Vec3::new(0.06, 0.18, 0.26), 0.032, 0.026, 4, bone_lo, bone_hi, true);
    // Bleached 3D skull perched in center (`Y = 0.22`)
    push_ellipsoid(&mut m, Vec3::new(0.0, 0.24, 0.0), Vec3::new(0.16, 0.15, 0.16), 8, 5, bone_hi, bone_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 0.13, 0.09), Vec3::new(0.085, 0.045, 0.07), Vec3::ZERO, bone_hi, bone_lo);
    push_eye(&mut m, Vec3::new(-0.055, 0.25, 0.145), Vec3::new(0.030, 0.026, 0.018), socket);
    push_eye(&mut m, Vec3::new(0.055, 0.25, 0.145), Vec3::new(0.030, 0.026, 0.018), socket);
    m
}

/// Sculpted low-poly 3D Layered Flame Plume (`CharModel::FlamePlume`, replaces flat 2D fire billboards!):
/// dark charred soot/ember base + deep crimson-red → fiery orange outer tongues + bright gold core spire
/// so fire reads with vivid high-contrast flame silhouette even over sunlit Autumn, Desert, or Snow!
pub fn build_flame_plume_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let soot_bot = [0.10, 0.04, 0.04, 0.0];
    let soot_top = [0.34, 0.06, 0.02, 0.28];
    let core_bot = [1.0, 0.48, 0.04, 0.84];
    let core_top = [1.0, 0.90, 0.32, 0.92];
    let outer_bot = [0.82, 0.07, 0.02, 0.72];
    let outer_top = [1.0, 0.36, 0.02, 0.86];

    // Dark charred coal/soot anchor disc (`Y = 0.0..0.10`, non-emissive contrast base!)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.10, 0.34, 0.34, 0.24, 0.24, 7, soot_bot, soot_top, true, true, 0.05);

    // Hot tangerine-to-gold inner core spire (`Y = 0.06..0.82`)
    push_frustum(&mut m, 0.0, 0.0, 0.06, 0.30, 0.16, 0.16, 0.21, 0.21, 6, core_bot, core_top, true, false, 0.08);
    push_frustum(&mut m, 0.0, 0.0, 0.30, 0.82, 0.21, 0.21, 0.018, 0.018, 6, core_bot, core_top, false, true, 0.08);

    // 3 twisting deep crimson-red → fiery vermilion-orange outer flame tongues spiraling around the core
    for i in 0..3 {
        let ang = (i as f32 / 3.0) * TAU;
        let bx = ang.cos() * 0.18;
        let bz = ang.sin() * 0.18;
        let tx = (ang + 0.62).cos() * 0.09;
        let tz = (ang + 0.62).sin() * 0.09;
        let h = 0.56 + (i as f32) * 0.11;
        push_limb(&mut m, Vec3::new(bx, 0.05, bz), Vec3::new(tx, h, tz), 0.145, 0.020, 5, outer_bot, outer_top, true);
    }
    m
}

/// Sculpted multi-lobe 3D Billowing Steam Puff (`mesh_steam_puff`, rendered translucent & sorted back-to-front!):
/// 5 overlapping soft cloud spheres forming a plump 3D volumetric billowing vapor cloud.
pub fn build_steam_puff_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(320, 480);
    let hi = [0.98, 1.0, 1.0, 0.14];
    let lo = [0.76, 0.86, 0.96, 0.04];

    push_ellipsoid(&mut m, Vec3::new(0.0, 0.36, 0.0), Vec3::new(0.32, 0.28, 0.32), 7, 4, hi, lo);
    push_ellipsoid(&mut m, Vec3::new(0.24, 0.28, 0.10), Vec3::new(0.22, 0.20, 0.22), 6, 4, hi, lo);
    push_ellipsoid(&mut m, Vec3::new(-0.22, 0.30, -0.08), Vec3::new(0.23, 0.21, 0.23), 6, 4, hi, lo);
    push_ellipsoid(&mut m, Vec3::new(-0.04, 0.54, 0.12), Vec3::new(0.22, 0.20, 0.22), 6, 4, hi, lo);
    push_ellipsoid(&mut m, Vec3::new(0.08, 0.24, -0.20), Vec3::new(0.20, 0.18, 0.20), 6, 4, hi, lo);
    m
}

/// Sculpted spinning 3D Gilded Relic Crystal Orb (`CharModel::RelicOrb`, replaces flat 2D `RelicPickup`!):
/// faceted blazing golden-amber octahedral relic crystal framed by a tilted metallic brass halo ring.
pub fn build_relic_orb_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let gold_lo = [0.78, 0.52, 0.12, -0.78];
    let gold_hi = [1.0, 0.90, 0.38, -0.92];
    let gem_lo = [1.0, 0.68, 0.18, 0.92];
    let gem_hi = [1.0, 0.98, 0.64, 0.98];

    // Faceted octahedral golden relic crystal (`Y = 0.08..0.76`)
    push_frustum(&mut m, 0.0, 0.0, 0.08, 0.42, 0.03, 0.03, 0.22, 0.22, 6, gem_lo, gem_hi, true, false, 0.10);
    push_frustum(&mut m, 0.0, 0.0, 0.42, 0.76, 0.22, 0.22, 0.03, 0.03, 6, gem_hi, gem_lo, false, true, 0.10);

    // 6-segment tilted metallic brass halo ring orbiting the crystal
    let segs = 8usize;
    let ring_r = 0.34_f32;
    let tilt = 0.42_f32;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let p0 = Vec3::new(a0.cos() * ring_r, 0.42 + a0.sin() * ring_r * tilt.sin(), a0.sin() * ring_r * tilt.cos());
        let p1 = Vec3::new(a1.cos() * ring_r, 0.42 + a1.sin() * ring_r * tilt.sin(), a1.sin() * ring_r * tilt.cos());
        push_limb(&mut m, p0, p1, 0.036, 0.036, 5, gold_lo, gold_hi, false);
    }
    m
}

/// Sculpted low-poly 3D Desert Oasis Palm Tree (`CharModel::DesertPalm`):
/// gently curved segmented warm-bark palm trunk, clustered coconuts, and 5 arched emerald palm fronds!
pub fn build_desert_palm_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(340, 510);
    let trunk_lo = [0.56, 0.38, 0.22, 0.0];
    let trunk_hi = [0.78, 0.56, 0.34, 0.0];
    let nut_col = [0.42, 0.26, 0.14, 0.0];
    let frond_lo = [0.22, 0.62, 0.28, 0.0];
    let frond_hi = [0.46, 0.86, 0.38, 0.0];

    // Gently curving 3-segment palm trunk (`Y = 0.0..2.15`)
    let p0 = Vec3::new(0.0, 0.0, 0.0);
    let p1 = Vec3::new(0.10, 0.72, 0.05);
    let p2 = Vec3::new(0.24, 1.46, 0.10);
    let p3 = Vec3::new(0.32, 2.12, 0.12);
    push_limb(&mut m, p0, p1, 0.22, 0.17, 6, trunk_lo, trunk_hi, true);
    push_limb(&mut m, p1, p2, 0.17, 0.14, 6, trunk_lo, trunk_hi, true);
    push_limb(&mut m, p2, p3, 0.14, 0.11, 6, trunk_lo, trunk_hi, true);

    // 3 coconuts tucked beneath the crown
    for i in 0..3 {
        let ang = (i as f32 / 3.0) * TAU;
        push_ellipsoid(
            &mut m,
            p3 + Vec3::new(ang.cos() * 0.14, -0.06, ang.sin() * 0.14),
            Vec3::new(0.08, 0.09, 0.08),
            5,
            4,
            nut_col,
            trunk_lo,
        );
    }

    // 5 lush arched tropical palm fronds fanning out from the crown!
    for i in 0..5 {
        let ang = (i as f32 / 5.0) * TAU + 0.3;
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
        let mid = p3 + dir * 0.56 + Vec3::new(0.0, 0.28, 0.0);
        let tip = p3 + dir * 1.12 + Vec3::new(0.0, -0.08, 0.0);
        push_limb(&mut m, p3, mid, 0.12, 0.16, 4, frond_lo, frond_hi, true);
        push_limb(&mut m, mid, tip, 0.16, 0.03, 4, frond_hi, frond_lo, true);
    }
    m
}

/// Sculpted low-poly 3D Glacial Ice Spire Cluster (`CharModel::IceSpire`):
/// snow-mound base supporting 3 angled faceted cyan-white crystalline glacial spires with icy specular sheen!
pub fn build_ice_spire_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(260, 390);
    let snow_lo = [0.76, 0.88, 0.96, 0.0];
    let snow_hi = [0.96, 0.99, 1.0, 0.0];
    let ice_lo = [0.46, 0.84, 0.98, -0.82];
    let ice_hi = [0.88, 0.98, 1.0, -0.94];

    // Crisp alpine snow-mound base (`Y = 0.0..0.34`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.34, 0.52, 0.52, 0.34, 0.34, 7, snow_lo, snow_hi, true, true, 0.06);
    // Towering central faceted glacial crystal spire (`Y = 0.20..2.18`)
    push_frustum(&mut m, 0.0, 0.0, 0.20, 1.56, 0.26, 0.24, 0.18, 0.16, 5, ice_lo, ice_hi, false, false, 0.12);
    push_frustum(&mut m, 0.0, 0.0, 1.56, 2.20, 0.18, 0.16, 0.02, 0.02, 5, ice_hi, snow_hi, false, true, 0.10);
    // 2 angled flanking crystal shards
    push_limb(&mut m, Vec3::new(-0.22, 0.18, 0.12), Vec3::new(-0.46, 1.32, 0.24), 0.15, 0.02, 5, ice_lo, ice_hi, true);
    push_limb(&mut m, Vec3::new(0.24, 0.18, -0.10), Vec3::new(0.44, 1.08, -0.22), 0.13, 0.02, 5, ice_lo, ice_hi, true);
    m
}

/// Sculpted low-poly 3D Meadow/Tundra Campfire (`CharModel::Campfire`):
/// ring of 7 rounded fieldstones surrounding a glowing ember bed and crossed charred firewood logs
/// (`Y = 0.0..0.34`, outward-CCW `assert_mesh_valid` verified; pairs with central 3D `FlamePlume`).
pub fn build_campfire_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(320, 480);
    let stone_lo = [0.46, 0.48, 0.44, 0.0];
    let stone_hi = [0.78, 0.80, 0.76, 0.0];
    let log_lo = [0.22, 0.13, 0.08, 0.0];
    let log_hi = [0.44, 0.28, 0.16, 0.0];
    let ember_lo = [0.78, 0.20, 0.05, 0.65];
    let ember_hi = [1.0, 0.58, 0.14, 0.92];

    // Glowing coal/ember bed nestled at the hearth center (`Y = 0.0..0.11`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.11, 0.30, 0.30, 0.18, 0.18, 7, ember_lo, ember_hi, true, true, 0.0);

    // Ring of 7 rounded river/fieldstones around the fire pit (`Y = 0.0..0.22`)
    for i in 0..7 {
        let ang = (i as f32 / 7.0) * TAU + 0.18;
        let r = 0.37 + if i % 2 == 0 { 0.02 } else { -0.02 };
        let sx = 0.125 + if i % 3 == 0 { 0.015 } else { 0.0 };
        let sy = 0.095 + if i % 2 == 0 { 0.018 } else { 0.0 };
        let sz = 0.115 + if i % 2 == 1 { 0.015 } else { 0.0 };
        push_ellipsoid(
            &mut m,
            Vec3::new(ang.cos() * r, sy * 0.95, ang.sin() * r),
            Vec3::new(sx, sy, sz),
            6,
            4,
            stone_hi,
            stone_lo,
        );
    }

    // 4 crossed charred firewood logs teepee'd over the coals (`Y = 0.06..0.33`)
    for i in 0..4 {
        let ang = (i as f32 / 4.0) * TAU + 0.35;
        let bx = ang.cos() * 0.31;
        let bz = ang.sin() * 0.31;
        let tx = (ang + 2.45).cos() * 0.14;
        let tz = (ang + 2.45).sin() * 0.14;
        push_limb(
            &mut m,
            Vec3::new(bx, 0.07, bz),
            Vec3::new(tx, 0.29 + (i % 2) as f32 * 0.04, tz),
            0.056,
            0.042,
            5,
            log_lo,
            log_hi,
            true,
        );
    }
    m
}

/// Sculpted low-poly 3D Cursed Relic Altar (`CharModel::CursedAltar`):
/// stepped gothic obsidian-stone shrine pedestal with gilded rim, 4 upward cradle prongs,
/// and a floating faceted blood-ruby relic crystal (`Y = 0.0..1.48`, outward-CCW).
pub fn build_cursed_altar_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let stone_lo = [0.22, 0.19, 0.28, 0.0];
    let stone_hi = [0.46, 0.42, 0.56, 0.0];
    let gold_lo = [0.76, 0.58, 0.20, -0.55];
    let gold_hi = [1.0, 0.84, 0.36, -0.75];
    let ruby_lo = [0.85, 0.10, 0.24, 0.65];
    let ruby_hi = [1.0, 0.36, 0.48, 0.96];

    // Stepped octagonal shrine plinth (`Y = 0.0..0.72`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.16, 0.52, 0.52, 0.44, 0.44, 8, stone_lo, stone_hi, true, true, 0.0);
    push_frustum(&mut m, 0.0, 0.0, 0.16, 0.62, 0.34, 0.34, 0.28, 0.28, 8, stone_lo, stone_hi, false, true, 0.0);
    push_frustum(&mut m, 0.0, 0.0, 0.62, 0.76, 0.38, 0.38, 0.42, 0.42, 8, gold_lo, gold_hi, true, true, 0.0);

    // 4 curved gothic bronze cradle prongs gripping the hovering crystal
    for i in 0..4 {
        let ang = (i as f32) * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
        let cx = ang.cos();
        let cz = ang.sin();
        push_limb(
            &mut m,
            Vec3::new(cx * 0.28, 0.74, cz * 0.28),
            Vec3::new(cx * 0.22, 1.06, cz * 0.22),
            0.045,
            0.024,
            5,
            gold_lo,
            gold_hi,
            false,
        );
    }

    // Floating faceted blood-ruby relic crystal (`Y = 0.88..1.48`)
    push_frustum(&mut m, 0.0, 0.0, 0.88, 1.18, 0.02, 0.02, 0.17, 0.17, 6, ruby_lo, ruby_hi, false, false, 0.0);
    push_frustum(&mut m, 0.0, 0.0, 1.18, 1.48, 0.17, 0.17, 0.02, 0.02, 6, ruby_hi, ruby_hi, false, false, 0.0);
    m
}

/// Sculpted 3D Iron-and-Stone Storm-Grate Bollard (`CharModel::ConduitGrate`):
/// unmistakable non-flammable sluice/alley grate — heavy chamfered stone base + 4 vertical dark-iron
/// bars + bolted iron crossbar cap so bodies/boulders stop while Steam & Shock clearly pass through!
pub fn build_conduit_grate_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(280, 420);
    let stone_lo = [0.36, 0.38, 0.44, 0.0];
    let stone_hi = [0.66, 0.68, 0.74, 0.0];
    let iron_lo = [0.18, 0.20, 0.26, -0.70];
    let iron_hi = [0.46, 0.50, 0.58, -0.85];

    // Heavy beveled stone conduit curb base (`Y = 0.0..0.18`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.18, 0.44, 0.44, 0.38, 0.38, 4, stone_lo, stone_hi, true, true, 0.04);
    // 4 forged dark-iron vertical storm-grate posts (`Y = 0.16..0.94`)
    for &(bx, bz) in &[(-0.24_f32, -0.24_f32), (0.24, -0.24), (0.24, 0.24), (-0.24, 0.24)] {
        push_limb(&mut m, Vec3::new(bx, 0.16, bz), Vec3::new(bx, 0.94, bz), 0.052, 0.048, 6, iron_lo, iron_hi, true);
    }
    // 2 inner thinner grate bars for unmistakable storm-grate silhouette
    for &(bx, bz) in &[(-0.08_f32, 0.0_f32), (0.08, 0.0)] {
        push_limb(&mut m, Vec3::new(bx, 0.16, bz), Vec3::new(bx, 0.90, bz), 0.036, 0.036, 5, iron_lo, iron_hi, true);
    }
    // Bolted horizontal iron collar & top rail (`Y = 0.52` and `Y = 0.92`)
    push_angled_box(&mut m, Vec3::new(0.0, 0.54, 0.0), Vec3::new(0.32, 0.042, 0.30), Vec3::ZERO, iron_hi, iron_lo);
    push_angled_box(&mut m, Vec3::new(0.0, 0.94, 0.0), Vec3::new(0.35, 0.055, 0.34), Vec3::ZERO, iron_hi, iron_lo);
    m
}

/// Sculpted multi-lobe 3D Immovable Rock Outcrop (`CharModel::RockOutcrop`):
/// wide-based layered craggy megalith formation (~1.05 radius before cluster scaling) with mossy/snowy
/// shelf facets — clearly anchored & distinct from compact rollable `StoneBoulder`s!
pub fn build_rock_outcrop_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(420, 630);
    let rock_lo = [0.44, 0.44, 0.46, 0.0];
    let rock_mid = [0.70, 0.70, 0.72, 0.0];
    let rock_hi = [0.92, 0.92, 0.94, 0.0];

    // Broad grounded anchor crag (`Y = 0.0..0.95`)
    push_frustum(&mut m, 0.0, 0.0, 0.0, 0.52, 0.88, 0.82, 0.74, 0.68, 7, rock_lo, rock_mid, true, false, 0.12);
    push_frustum(&mut m, 0.0, 0.0, 0.52, 0.96, 0.74, 0.68, 0.34, 0.30, 7, rock_mid, rock_hi, false, true, 0.12);
    // Secondary offset peak lobe (`Y = 0.0..1.28`)
    push_frustum(&mut m, -0.28, -0.14, 0.0, 0.76, 0.58, 0.54, 0.44, 0.40, 6, rock_lo, rock_mid, true, false, 0.14);
    push_frustum(&mut m, -0.28, -0.14, 0.76, 1.24, 0.44, 0.40, 0.14, 0.12, 6, rock_mid, rock_hi, false, true, 0.14);
    // Low flanking shoulder boulder (`Y = 0.0..0.64`)
    push_frustum(&mut m, 0.44, 0.24, 0.0, 0.42, 0.48, 0.44, 0.36, 0.32, 6, rock_lo, rock_mid, true, false, 0.10);
    push_frustum(&mut m, 0.44, 0.24, 0.42, 0.66, 0.36, 0.32, 0.16, 0.14, 6, rock_mid, rock_hi, false, true, 0.10);
    // Low rear buttress crag (`Y = 0.0..0.58`)
    push_frustum(&mut m, 0.18, -0.44, 0.0, 0.56, 0.42, 0.38, 0.20, 0.18, 5, rock_lo, rock_hi, true, true, 0.12);
    m
}

/// Push a sculpted, V-folded pointed 3D ivy leaf (8 outward-CCW triangles, watertight thin blade)
/// anchored at `base` and extending along `dir` (unit-ish), with lateral axis `side` and normal `up`.
/// The folded midrib gives every leaf a crisp two-tone sunlit crease under 3D directional lighting!
#[allow(clippy::too_many_arguments)]
fn push_vine_leaf(
    m: &mut CpuMesh,
    base: Vec3,
    dir: Vec3,
    side: Vec3,
    up: Vec3,
    len: f32,
    half_w: f32,
    col_dark: [f32; 4],
    col_light: [f32; 4],
) {
    let d = dir.normalize_or_zero();
    let s = side.normalize_or_zero();
    let u = up.normalize_or_zero();
    let (u0, u1, u2) = white_uv_tri();

    let p_base = base;
    let p_mid_top = base + d * (len * 0.44) + u * 0.022;
    let p_mid_bot = base + d * (len * 0.44) - u * 0.008;
    let p_left = base + d * (len * 0.36) - s * half_w + u * 0.036;
    let p_right = base + d * (len * 0.36) + s * half_w + u * 0.036;
    let p_tip = base + d * len - u * 0.014;

    // Ensure top triangles wind outward along +u (check orientation of (p_left - p_base) x (p_mid_top - p_base))
    let flip = (p_left - p_base).cross(p_mid_top - p_base).dot(u) < 0.0;
    let mut emit = |a: Vec3, b: Vec3, c: Vec3, want_dir: Vec3, col: [f32; 4]| {
        if (b - a).cross(c - a).dot(want_dir) >= 0.0 {
            m.push_tri(a, b, c, u0, u1, u2, col);
        } else {
            m.push_tri(a, c, b, u0, u1, u2, col);
        }
    };
    let _ = flip;

    // Top V-folded leaf blade (left/right halves catch slightly different directional highlights)
    emit(p_base, p_left, p_mid_top, u, col_dark);
    emit(p_base, p_mid_top, p_right, u, col_light);
    emit(p_mid_top, p_left, p_tip, u, col_light);
    emit(p_mid_top, p_tip, p_right, u, col_dark);

    // Underside (watertight for wall-draping & boulder-wrapping vines)
    let neg_u = -u;
    emit(p_base, p_mid_bot, p_left, neg_u, col_dark);
    emit(p_base, p_right, p_mid_bot, neg_u, col_dark);
    emit(p_mid_bot, p_tip, p_left, neg_u, col_dark);
    emit(p_mid_bot, p_right, p_tip, neg_u, col_dark);
}

/// Push a continuous smooth curving vine stem with tapering thickness and an optional spiral tendril tip.
#[allow(clippy::too_many_arguments)]
fn push_vine_runner(
    m: &mut CpuMesh,
    pts: &[Vec3],
    r_start: f32,
    r_end: f32,
    sides: usize,
    bark_lo: [f32; 4],
    bark_hi: [f32; 4],
    curl_sign: f32,
) {
    if pts.len() < 2 {
        return;
    }
    let segs = pts.len() - 1;
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let r0 = r_start + (r_end - r_start) * t0;
        let r1 = r_start + (r_end - r_start) * t1;
        push_limb(m, pts[i], pts[i + 1], r0, r1, sides, bark_lo, bark_hi, true);
    }

    // Add a delicate curling spiral tendril at the runner's tip!
    if curl_sign.abs() > 0.01 {
        let last = pts[pts.len() - 1];
        let prev = pts[pts.len() - 2];
        let fwd = Vec3::new(last.x - prev.x, 0.0, last.z - prev.z).normalize_or_zero();
        if fwd.length_squared() > 0.1 {
            let right = Vec3::new(-fwd.z, 0.0, fwd.x) * curl_sign.signum();
            let mut cur = last;
            let mut dir = fwd;
            let mut r = r_end;
            let step_angles = [0.65_f32, 0.85, 1.05, 1.15];
            let step_lens = [0.085_f32, 0.068, 0.052, 0.038];
            let step_dy = [0.018_f32, 0.012, -0.008, -0.014];
            for k in 0..step_angles.len() {
                let ang = step_angles[k];
                let c = ang.cos();
                let s = ang.sin();
                let next_dir = (dir * c + right * s).normalize_or_zero();
                let next_right = Vec3::new(-next_dir.z, 0.0, next_dir.x) * curl_sign.signum();
                let next = cur + next_dir * step_lens[k] + Vec3::Y * step_dy[k];
                let r_next = (r * 0.78).max(0.006);
                push_limb(m, cur, next, r, r_next, 4, bark_hi, bark_lo, true);
                cur = next;
                dir = next_dir;
                let _ = next_right;
                r = r_next;
            }
        }
    }
}

/// Sculpted 3D Creeping Ivy Vine Cluster (`CharModel::VineCoil`):
/// slender S-curving woody vine runners that span slightly beyond tile edges to weave naturally
/// with neighbors, curled spiral tendril tips, and 18 sculpted pointed V-folded ivy leaves!
pub fn build_vine_coil_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(900, 1400);
    // Rich dark woody-olive stems & high-contrast deep-emerald/fresh-leaf ivy foliage
    let stem_lo = [0.07, 0.17, 0.06, 0.0];
    let stem_hi = [0.15, 0.30, 0.09, 0.0];
    let leaf_dark = [0.09, 0.30, 0.09, 0.0];
    let leaf_mid = [0.16, 0.48, 0.14, 0.0];
    let leaf_hi = [0.28, 0.66, 0.19, 0.02];

    // 1. Primary sweeping S-curve runner (`X: -0.60 .. +0.58`), arches gently over center
    let runner_a = [
        Vec3::new(-0.60, 0.025, -0.26),
        Vec3::new(-0.42, 0.065, -0.04),
        Vec3::new(-0.22, 0.115, 0.14),
        Vec3::new(-0.02, 0.130, 0.10),
        Vec3::new(0.18, 0.110, -0.08),
        Vec3::new(0.38, 0.075, -0.14),
        Vec3::new(0.56, 0.035, 0.02),
    ];
    push_vine_runner(&mut m, &runner_a, 0.030, 0.013, 5, stem_lo, stem_hi, 1.0);

    // 2. Secondary crossing runner (`Z: +0.54 .. -0.50`) weaving over the primary stem
    let runner_b = [
        Vec3::new(-0.36, 0.025, 0.52),
        Vec3::new(-0.24, 0.070, 0.30),
        Vec3::new(-0.08, 0.155, 0.08),
        Vec3::new(0.10, 0.145, -0.10),
        Vec3::new(0.28, 0.085, -0.26),
        Vec3::new(0.42, 0.035, -0.46),
    ];
    push_vine_runner(&mut m, &runner_b, 0.026, 0.012, 5, stem_lo, stem_hi, -1.0);

    // 3. Tertiary offshoot branching off center toward (-X, -Z) and (+X, +Z)
    let runner_c = [
        Vec3::new(-0.04, 0.105, 0.06),
        Vec3::new(-0.18, 0.080, -0.14),
        Vec3::new(-0.30, 0.055, -0.34),
        Vec3::new(-0.22, 0.032, -0.52),
    ];
    push_vine_runner(&mut m, &runner_c, 0.022, 0.010, 4, stem_lo, stem_hi, 1.0);

    let runner_d = [
        Vec3::new(0.08, 0.115, 0.02),
        Vec3::new(0.22, 0.085, 0.22),
        Vec3::new(0.32, 0.045, 0.42),
    ];
    push_vine_runner(&mut m, &runner_d, 0.020, 0.010, 4, stem_lo, stem_hi, -1.0);

    // Helper to sprout alternating pointed V-folded ivy leaves along a runner's points
    let mut sprout_leaves = |pts: &[Vec3], specs: &[(usize, f32, f32, f32, f32, bool)]| {
        for &(idx, side_sign, fan_angle, len, half_w, bright) in specs {
            if idx == 0 || idx >= pts.len() - 1 {
                continue;
            }
            let pos = pts[idx];
            let tangent = (pts[idx + 1] - pts[idx - 1]).normalize_or_zero();
            let horiz_t = Vec3::new(tangent.x, 0.0, tangent.z).normalize_or_zero();
            let right = Vec3::new(-horiz_t.z, 0.0, horiz_t.x);
            let ca = fan_angle.cos();
            let sa = fan_angle.sin() * side_sign;
            let leaf_dir = (horiz_t * ca + right * sa + Vec3::Y * 0.26).normalize_or_zero();
            let leaf_side = Vec3::Y.cross(leaf_dir).normalize_or_zero();
            let leaf_up = leaf_dir.cross(leaf_side).normalize_or_zero();
            let (c0, c1) = if bright {
                (leaf_mid, leaf_hi)
            } else {
                (leaf_dark, leaf_mid)
            };
            push_vine_leaf(&mut m, pos + Vec3::Y * 0.012, leaf_dir, leaf_side, leaf_up, len, half_w, c0, c1);
        }
    };

    // 18 alternating pointed ivy leaves fanning cleanly off all 4 sinuous vine runners
    sprout_leaves(
        &runner_a,
        &[
            (1, 1.0, 0.95, 0.19, 0.072, false),
            (1, -1.0, 1.10, 0.16, 0.062, true),
            (2, -1.0, 0.85, 0.22, 0.084, true),
            (2, 1.0, 1.15, 0.17, 0.066, false),
            (3, 1.0, 0.80, 0.23, 0.088, true),
            (4, -1.0, 0.92, 0.20, 0.076, false),
            (4, 1.0, 1.08, 0.16, 0.062, true),
            (5, 1.0, 0.88, 0.18, 0.068, true),
            (5, -1.0, 1.00, 0.15, 0.056, false),
        ],
    );
    sprout_leaves(
        &runner_b,
        &[
            (1, -1.0, 0.92, 0.19, 0.072, true),
            (1, 1.0, 1.08, 0.16, 0.060, false),
            (2, 1.0, 0.85, 0.21, 0.082, true),
            (3, -1.0, 0.88, 0.20, 0.076, false),
            (4, 1.0, 0.95, 0.18, 0.068, true),
            (4, -1.0, 1.05, 0.15, 0.056, false),
        ],
    );
    sprout_leaves(
        &runner_c,
        &[
            (1, -1.0, 0.90, 0.18, 0.068, true),
            (2, 1.0, 0.95, 0.16, 0.062, false),
        ],
    );
    sprout_leaves(
        &runner_d,
        &[
            (1, 1.0, 0.88, 0.18, 0.068, true),
        ],
    );
    m
}

/// Sculpted 3D Radial Silk Spiderweb (`CharModel::SpiderWeb`):
/// delicate pale-silver radial spokes and 2 concentric silk rings for Crypt & Citadel sticky webs!
pub fn build_spider_web_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(320, 480);
    let silk_lo = [0.72, 0.76, 0.86, 0.08];
    let silk_hi = [0.96, 0.98, 1.0, 0.18];

    let spokes = 8usize;
    let max_r = 0.54_f32;
    let y_mid = 0.075_f32;
    for i in 0..spokes {
        let ang = (i as f32 / spokes as f32) * TAU;
        let tip = Vec3::new(ang.cos() * max_r, 0.045, ang.sin() * max_r);
        push_limb(&mut m, Vec3::new(0.0, y_mid, 0.0), tip, 0.014, 0.010, 4, silk_hi, silk_lo, true);
    }
    for &ring_r in &[0.22_f32, 0.40_f32] {
        let ry = if ring_r < 0.3 { 0.068 } else { 0.056 };
        for i in 0..spokes {
            let a0 = (i as f32 / spokes as f32) * TAU;
            let a1 = ((i + 1) as f32 / spokes as f32) * TAU;
            let p0 = Vec3::new(a0.cos() * ring_r, ry, a0.sin() * ring_r);
            let p1 = Vec3::new(a1.cos() * ring_r, ry, a1.sin() * ring_r);
            push_limb(&mut m, p0, p1, 0.011, 0.011, 4, silk_lo, silk_hi, false);
        }
    }
    m
}

/// Validate that a `CpuMesh` is non-empty, triangle-aligned, has valid index bounds,
/// unit-length normals, and outward CCW winding (`CullMode::Back`-safe!).
#[cfg(test)]
pub fn assert_mesh_valid(name: &str, m: &CpuMesh) {
    assert!(!m.vertices.is_empty(), "{name} mesh had no vertices");
    assert!(!m.indices.is_empty(), "{name} mesh had no indices");
    assert_eq!(m.indices.len() % 3, 0, "{name} indices not multiple of 3");
    let vlen = m.vertices.len() as u32;
    for &idx in &m.indices {
        assert!(idx < vlen, "{name} index {idx} out of bounds {vlen}");
    }
    for (vi, WorldVertex { pos, normal, .. }) in m.vertices.iter().enumerate() {
        assert!(
            pos.iter().all(|v| v.is_finite()),
            "{name} vert {vi} non-finite pos: {pos:?}"
        );
        let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (nlen - 1.0).abs() < 0.05,
            "{name} vert {vi} normal not unit length: {normal:?} (len={nlen})"
        );
    }
    for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
        let v0 = Vec3::from_array(m.vertices[tri[0] as usize].pos);
        let v1 = Vec3::from_array(m.vertices[tri[1] as usize].pos);
        let v2 = Vec3::from_array(m.vertices[tri[2] as usize].pos);
        let geo_n = (v1 - v0).cross(v2 - v0);
        if geo_n.length_squared() < 1e-10 {
            continue;
        }
        let avg_n = Vec3::from_array(m.vertices[tri[0] as usize].normal)
            + Vec3::from_array(m.vertices[tri[1] as usize].normal)
            + Vec3::from_array(m.vertices[tri[2] as usize].normal);
        assert!(
            geo_n.dot(avg_n) >= -1e-4,
            "{name} tri {ti} is wound CW (inward-facing) relative to vertex normal! geo_n={geo_n:?} avg_n={avg_n:?}"
        );
    }
}
