//! Client-side True 3D pixel particle system, hit-stop, and screen-shake driven by
//! `SimEvent`s and live `WorldSnapshot` state.
//!
//! Coordinates are 3D world tiles: `(X = sim_x, Y = height above floor, Z = sim_y)` with
//! real 3D gravity (`-Y`) and crisp floor bounce at `Y = 0.04`!

use crate::lighting::fow_visible;
use wizzed_proto::{
    BiomeKind, CastMode, ChannelKind, Element, EnemyKind, ProjectileKind, PropKind, SimEvent,
    TileOverlayKind, WorldSnapshot,
};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

const MAX_PARTICLES: usize = 900;
const MAX_SHOCKWAVES: usize = 24;
const MAX_PILLARS: usize = 12;

#[derive(Debug, Clone, Copy)]
pub struct ShockwaveRing {
    pub x: f32,
    pub z: f32,
    pub max_radius: f32,
    pub color: [f32; 3],
    pub age: f32,
    pub lifetime: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct LightPillar {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub height: f32,
    pub color: [f32; 3],
    pub age: f32,
    pub lifetime: f32,
}

#[derive(Debug, Clone, Copy)]
pub enum ParticleShape {
    Pixel,
    Spark,
    Circle,
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    /// 3D world position `(X, Y_height, Z)` in tiles.
    pub pos: Vec3,
    /// 3D velocity in tiles / second.
    pub vel: Vec3,
    /// Linear drag factor per second.
    pub drag: f32,
    /// Vertical acceleration in tiles / second^2 (negative falls, positive rises).
    pub gravity_y: f32,
    /// World billboard size in tiles (`0.08..0.28`).
    pub size: f32,
    /// RGB color (0..1).
    pub color: [f32; 3],
    /// Secondary fade color (0..1).
    pub end_color: [f32; 3],
    pub age: f32,
    pub lifetime: f32,
    pub shape: ParticleShape,
    pub emissive: bool,
    pub bounce: bool,
}

struct FastRng(u32);

impl FastRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    #[inline]
    fn f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

pub struct ParticleSystem {
    pub particles: Vec<Particle>,
    pub shockwaves: Vec<ShockwaveRing>,
    pub pillars: Vec<LightPillar>,
    last_tick: u64,
    prev_heal_cd: HashMap<u32, f32>,
    rng: FastRng,
    ambient_accum: f32,
    pub shake_trauma: f32,
    pub hitstop_timer: f32,
    pub impact_flash: f32,
}

impl Default for ParticleSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleSystem {
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(MAX_PARTICLES),
            shockwaves: Vec::with_capacity(MAX_SHOCKWAVES),
            pillars: Vec::with_capacity(MAX_PILLARS),
            last_tick: u64::MAX,
            prev_heal_cd: HashMap::with_capacity(8),
            rng: FastRng(0x5EED_CAFE),
            ambient_accum: 0.0,
            shake_trauma: 0.0,
            hitstop_timer: 0.0,
            impact_flash: 0.0,
        }
    }

    #[inline]
    pub fn spawn_shockwave(&mut self, x: f32, z: f32, max_radius: f32, color: [f32; 3], lifetime: f32) {
        let ring = ShockwaveRing {
            x,
            z,
            max_radius,
            color,
            age: 0.0,
            lifetime: lifetime.max(0.08),
        };
        if self.shockwaves.len() < MAX_SHOCKWAVES {
            self.shockwaves.push(ring);
        } else {
            self.shockwaves[0] = ring;
        }
    }

    #[inline]
    pub fn spawn_pillar(&mut self, x: f32, z: f32, radius: f32, height: f32, color: [f32; 3], lifetime: f32) {
        let pil = LightPillar {
            x,
            z,
            radius,
            height,
            color,
            age: 0.0,
            lifetime: lifetime.max(0.12),
        };
        if self.pillars.len() < MAX_PILLARS {
            self.pillars.push(pil);
        } else {
            self.pillars[0] = pil;
        }
    }

    #[inline]
    fn in_range(wx: f32, wz: f32, focus_xz: Vec2, radius: f32) -> bool {
        (wx - focus_xz.x).abs() <= radius && (wz - focus_xz.y).abs() <= radius
    }

    #[inline]
    fn spawn_with<F: FnOnce(&mut FastRng) -> Particle>(&mut self, make: F) {
        let p = make(&mut self.rng);
        if self.particles.len() < MAX_PARTICLES {
            self.particles.push(p);
        } else {
            let idx = (self.rng.next_u32() as usize) % MAX_PARTICLES;
            self.particles[idx] = p;
        }
    }

    pub fn add_shake(&mut self, amount: f32) {
        self.shake_trauma = (self.shake_trauma + amount).min(1.0);
    }

    /// Compute smooth 3D camera shake offset in world tiles.
    pub fn shake_offset_3d(&self, time: f32) -> Vec3 {
        if self.shake_trauma <= 0.01 {
            return Vec3::ZERO;
        }
        let mag = self.shake_trauma * self.shake_trauma * 0.34;
        let ox = (time * 53.0).sin() * mag + (time * 119.0).cos() * (mag * 0.4);
        let oy = (time * 67.0).cos() * (mag * 0.6);
        let oz = (time * 97.0).sin() * mag;
        Vec3::new(ox, oy, oz)
    }

    /// Ingest new `SimEvent`s (once per server tick) and step active 3D particles,
    /// frustum-culling ambient emission around `focus_xz`.
    pub fn update(&mut self, snap: &WorldSnapshot, fow_mask: &[u8], focus_xz: Vec2, dt: f32) {
        let clamped_dt = dt.clamp(0.0, 0.05);

        if snap.tick != self.last_tick {
            self.last_tick = snap.tick;
            if snap.shake_intensity > 0.01 {
                self.add_shake((snap.shake_intensity * 0.55).min(0.85));
            }
            if snap.hitstop_secs > self.hitstop_timer {
                self.hitstop_timer = snap.hitstop_secs.min(0.14);
            }
            for ev in &snap.events {
                self.handle_event(ev, snap, focus_xz);
            }
            // Detect CastHeal / Mend activation (`heal_cd` jump) -> rising emerald sparkles & pulse ring!
            for p in &snap.players {
                let prev = self.prev_heal_cd.insert(p.id, p.heal_cd).unwrap_or(p.heal_cd);
                if p.heal_cd > prev + 0.5 && Self::in_range(p.x, p.y, focus_xz, 18.0) {
                    self.spawn_heal_burst(p.x, p.y, true);
                    for ally in &snap.players {
                        if ally.id != p.id && ally.alive {
                            let dx = ally.x - p.x;
                            let dy = ally.y - p.y;
                            if dx * dx + dy * dy <= 2.65 * 2.65 {
                                self.spawn_heal_burst(ally.x, ally.y, false);
                            }
                        }
                    }
                }
            }
        }

        self.shake_trauma = (self.shake_trauma - clamped_dt * 2.4).max(0.0);
        self.impact_flash = (self.impact_flash - clamped_dt * 4.5).max(0.0);
        if self.hitstop_timer > 0.0 {
            self.hitstop_timer = (self.hitstop_timer - clamped_dt).max(0.0);
        }

        self.ambient_accum += clamped_dt;
        if self.ambient_accum >= 0.033 {
            let steps = (self.ambient_accum / 0.033).min(2.0) as u32;
            self.ambient_accum -= steps as f32 * 0.033;
            for _ in 0..steps {
                self.emit_world_ambient(snap, fow_mask, focus_xz);
            }
        }

        let sim_dt = if self.hitstop_timer > 0.0 {
            clamped_dt * 0.18
        } else {
            clamped_dt
        };

        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.age += sim_dt;
            if p.age >= p.lifetime {
                self.particles.swap_remove(i);
                continue;
            }
            let drag_factor = (1.0 - p.drag * sim_dt).max(0.0);
            p.vel.x *= drag_factor;
            p.vel.z *= drag_factor;
            p.vel.y += p.gravity_y * sim_dt;
            p.pos += p.vel * sim_dt;
            if p.bounce && p.pos.y < 0.04 {
                p.pos.y = 0.04;
                p.vel.y = p.vel.y.abs() * 0.42;
                p.vel.x *= 0.72;
                p.vel.z *= 0.72;
            } else if p.pos.y < 0.02 {
                p.pos.y = 0.02;
            }
            i += 1;
        }

        // Advance expanding 3D shockwave rings & sky light pillars
        let mut s = 0;
        while s < self.shockwaves.len() {
            self.shockwaves[s].age += clamped_dt;
            if self.shockwaves[s].age >= self.shockwaves[s].lifetime {
                self.shockwaves.swap_remove(s);
            } else {
                s += 1;
            }
        }
        let mut p_idx = 0;
        while p_idx < self.pillars.len() {
            self.pillars[p_idx].age += clamped_dt;
            if self.pillars[p_idx].age >= self.pillars[p_idx].lifetime {
                self.pillars.swap_remove(p_idx);
            } else {
                p_idx += 1;
            }
        }
    }

    /// Spawn rising emerald Mend / Heal sparkles and (for the caster) a soft emerald aura pulse!
    pub fn spawn_heal_burst(&mut self, x: f32, z: f32, is_caster: bool) {
        let count = if is_caster { 22 } else { 12 };
        for i in 0..count {
            let is_spark = i % 3 != 0;
            self.spawn_with(|rng| {
                let angle = rng.range(0.0, std::f32::consts::TAU);
                let rad = rng.range(0.15, if is_caster { 0.85 } else { 0.55 });
                Particle {
                    pos: Vec3::new(
                        x + angle.cos() * rad,
                        rng.range(0.10, 0.85),
                        z + angle.sin() * rad,
                    ),
                    vel: Vec3::new(
                        angle.cos() * rng.range(0.25, 0.95),
                        rng.range(1.4, 2.9),
                        angle.sin() * rng.range(0.25, 0.95),
                    ),
                    drag: 1.8,
                    gravity_y: 1.1,
                    size: if is_spark {
                        rng.range(0.11, 0.18)
                    } else {
                        rng.range(0.08, 0.14)
                    },
                    color: [0.22, 1.0, 0.56],
                    end_color: [0.84, 1.0, 0.92],
                    age: 0.0,
                    lifetime: rng.range(0.36, 0.72),
                    shape: if is_spark {
                        ParticleShape::Spark
                    } else {
                        ParticleShape::Circle
                    },
                    emissive: true,
                    bounce: false,
                }
            });
        }
        if is_caster {
            self.spawn_shockwave(x, z, 2.75, [0.24, 1.0, 0.56], 0.46);
            self.spawn_pillar(x, z, 0.85, 4.2, [0.24, 1.0, 0.58], 0.40);
        }
    }

    fn elem_color(el: Element) -> [f32; 3] {
        let [r, g, b] = el.rgb();
        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
    }

    fn handle_event(&mut self, ev: &SimEvent, snap: &WorldSnapshot, focus_xz: Vec2) {
        let ev_rad = 18.0;
        match ev {
            SimEvent::SpellCast {
                x, y, elements, mode, ..
            } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.60, *y);
                let count = (6 + elements.len() * 3).min(18);
                for i in 0..count {
                    let el = elements
                        .get(i % elements.len().max(1))
                        .copied()
                        .unwrap_or(Element::Shield);
                    let col = Self::elem_color(el);
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.2, 3.6);
                        Particle {
                            pos: origin + Vec3::new(rng.range(-0.2, 0.2), rng.range(-0.1, 0.2), rng.range(-0.2, 0.2)),
                            vel: Vec3::new(angle.cos() * speed, rng.range(0.8, 2.4), angle.sin() * speed),
                            drag: 4.0,
                            gravity_y: 1.0,
                            size: rng.range(0.11, 0.18),
                            color: col,
                            end_color: [1.0, 0.96, 0.9],
                            age: 0.0,
                            lifetime: rng.range(0.18, 0.42),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        }
                    });
                }

                // Expanding 3D Shockwave Ring on AoE casts!
                if *mode == CastMode::AoE {
                    let col = elements
                        .first()
                        .copied()
                        .map(Self::elem_color)
                        .unwrap_or([0.78, 0.42, 1.0]);
                    self.spawn_shockwave(*x, *y, 3.3, col, 0.36);
                }

                // Blazing golden-violet Sky Light Pillar on Shield+Shock+Fire (Revive!)
                let has_s = elements.contains(&Element::Shield);
                let has_z = elements.contains(&Element::Shock);
                let has_f = elements.contains(&Element::Fire);
                if has_s && has_z && has_f {
                    self.spawn_pillar(*x, *y, 1.25, 8.5, [1.0, 0.84, 0.42], 0.65);
                    self.spawn_shockwave(*x, *y, 3.8, [1.0, 0.86, 0.46], 0.45);
                }
            }
            SimEvent::Explosion {
                x,
                y,
                radius,
                element,
            } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad + *radius) {
                    return;
                }
                let origin = Vec3::new(*x, 0.45, *y);
                let col = Self::elem_color(*element);
                let end_col = match element {
                    Element::Fire => [0.35, 0.10, 0.08],
                    Element::Ice => [0.78, 0.98, 1.0],
                    Element::Shock => [0.55, 0.92, 1.0],
                    Element::Shield => [0.42, 0.18, 0.65],
                };
                let count = ((*radius * 14.0) as usize).clamp(18, 48);
                let rad = *radius;
                let grav = if *element == Element::Fire { 1.8 } else { -8.5 };
                let bounce = *element != Element::Fire;
                for _ in 0..count {
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.8, 4.6 + rad * 1.1);
                        let shape = if rng.f32() > 0.65 {
                            ParticleShape::Spark
                        } else {
                            ParticleShape::Pixel
                        };
                        Particle {
                            pos: origin + Vec3::new(rng.range(-0.25, 0.25), rng.range(0.0, 0.25), rng.range(-0.25, 0.25)),
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.6, 4.8), angle.sin() * speed),
                            drag: 2.8,
                            gravity_y: grav,
                            size: rng.range(0.12, 0.25),
                            color: col,
                            end_color: end_col,
                            age: 0.0,
                            lifetime: rng.range(0.26, 0.65),
                            shape,
                            emissive: true,
                            bounce,
                        }
                    });
                }
                self.add_shake((0.28 + rad * 0.12).min(0.85));
                self.impact_flash = (self.impact_flash + 0.25).min(0.45);
                // Rapidly expanding 3D shockwave ring + sky pillar on mega-blasts (Meteor / Hellfire)!
                self.spawn_shockwave(*x, *y, (rad * 1.45).max(1.9), col, 0.36);
                if rad >= 2.1 {
                    self.spawn_shockwave(*x, *y, rad * 0.95, [1.0, 0.96, 0.78], 0.24);
                    self.spawn_pillar(*x, *y, 1.15, 7.8, col, 0.44);
                }
            }
            SimEvent::PrismShatter { x, y, thermal } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.65, *y);
                let rainbow: [[f32; 3]; 6] = [
                    [0.45, 0.96, 1.00],
                    [1.00, 0.98, 1.00],
                    [0.98, 0.45, 0.95],
                    [1.00, 0.90, 0.35],
                    [0.52, 0.62, 1.00],
                    [1.00, 0.55, 0.30],
                ];
                let count = if *thermal { 40 } else { 26 };
                for i in 0..count {
                    let col = rainbow[i % rainbow.len()];
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(2.2, 6.4);
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(2.4, 5.8), angle.sin() * speed),
                            drag: 1.8,
                            gravity_y: -12.0,
                            size: rng.range(0.13, 0.22),
                            color: col,
                            end_color: [1.0, 1.0, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.36, 0.78),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: true,
                        }
                    });
                }
                self.add_shake(if *thermal { 0.62 } else { 0.42 });
                self.hitstop_timer = self.hitstop_timer.max(0.045);
                self.impact_flash = (self.impact_flash + 0.30).min(0.5);
                self.spawn_shockwave(*x, *y, 2.8, [0.55, 0.96, 1.0], 0.32);
            }
            SimEvent::BoneCremate { x, y, sabotage } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.22, *y);
                let sab = *sabotage;
                for i in 0..20 {
                    let is_ember = i % 2 == 0;
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(0.8, 2.8);
                        Particle {
                            pos: origin + Vec3::new(rng.range(-0.25, 0.25), 0.0, rng.range(-0.25, 0.25)),
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.6, 3.8), angle.sin() * speed),
                            drag: 2.2,
                            gravity_y: if is_ember { 1.6 } else { -8.0 },
                            size: if is_ember { 0.12 } else { 0.16 },
                            color: if is_ember {
                                [1.0, 0.52, 0.16]
                            } else if sab {
                                [0.85, 0.82, 0.75]
                            } else {
                                [0.92, 0.88, 0.78]
                            },
                            end_color: [0.22, 0.18, 0.28],
                            age: 0.0,
                            lifetime: rng.range(0.35, 0.75),
                            shape: ParticleShape::Pixel,
                            emissive: is_ember,
                            bounce: !is_ember,
                        }
                    });
                }
            }
            SimEvent::HitImpact {
                x,
                y,
                friendly_fire,
                heavy,
                ..
            } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.55, *y);
                let col = if *friendly_fire {
                    [1.0, 0.35, 0.55]
                } else if *heavy {
                    [1.0, 0.88, 0.42]
                } else {
                    [0.98, 0.94, 0.88]
                };
                let is_heavy = *heavy;
                let count = if is_heavy { 16 } else { 8 };
                for _ in 0..count {
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.5, if is_heavy { 4.8 } else { 2.8 });
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.2, 3.6), angle.sin() * speed),
                            drag: 3.5,
                            gravity_y: -9.5,
                            size: if is_heavy { 0.14 } else { 0.09 },
                            color: col,
                            end_color: [0.65, 0.25, 0.35],
                            age: 0.0,
                            lifetime: rng.range(0.16, 0.36),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: true,
                        }
                    });
                }
                if is_heavy {
                    self.add_shake(0.36);
                    self.hitstop_timer = self.hitstop_timer.max(0.04);
                }
            }
            SimEvent::BeamCross { x, y } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.58, *y);
                for i in 0..24 {
                    let col = match i % 3 {
                        0 => [1.0, 0.96, 0.45],
                        1 => [0.55, 0.95, 1.0],
                        _ => [0.85, 0.52, 1.0],
                    };
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.8, 5.6);
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(-0.6, 3.2), angle.sin() * speed),
                            drag: 3.0,
                            gravity_y: -4.0,
                            size: 0.14,
                            color: col,
                            end_color: [1.0, 1.0, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.18, 0.42),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        }
                    });
                }
                self.add_shake(0.38);
            }
            SimEvent::SelfFreezeBowl { x, y } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.48, *y);
                for _ in 0..26 {
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.8, 5.4);
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.8, 4.6), angle.sin() * speed),
                            drag: 2.4,
                            gravity_y: -11.0,
                            size: rng.range(0.13, 0.24),
                            color: [0.42, 0.92, 1.0],
                            end_color: [0.88, 0.98, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.28, 0.60),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: true,
                        }
                    });
                }
                self.add_shake(0.55);
                self.hitstop_timer = self.hitstop_timer.max(0.055);
                self.spawn_shockwave(*x, *y, 2.5, [0.42, 0.94, 1.0], 0.30);
            }
            SimEvent::BoulderCrush { x, y } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.25, *y);
                for i in 0..24 {
                    let is_dust = i % 2 == 0;
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.2, 4.2);
                        Particle {
                            pos: origin + Vec3::new(rng.range(-0.3, 0.3), 0.0, rng.range(-0.3, 0.3)),
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.4, 4.2), angle.sin() * speed),
                            drag: 3.0,
                            gravity_y: if is_dust { 0.4 } else { -12.0 },
                            size: if is_dust { 0.20 } else { 0.13 },
                            color: if is_dust {
                                [0.46, 0.42, 0.56]
                            } else {
                                [0.64, 0.60, 0.72]
                            },
                            end_color: [0.20, 0.18, 0.28],
                            age: 0.0,
                            lifetime: rng.range(0.30, 0.64),
                            shape: ParticleShape::Pixel,
                            emissive: false,
                            bounce: !is_dust,
                        }
                    });
                }
                self.add_shake(0.68);
                self.hitstop_timer = self.hitstop_timer.max(0.06);
                self.spawn_shockwave(*x, *y, 2.6, [0.76, 0.72, 0.88], 0.30);
            }
            SimEvent::DoorOpened { x, y }
            | SimEvent::SecretFound { x, y }
            | SimEvent::RoomCleared { x, y, .. } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad) {
                    return;
                }
                let origin = Vec3::new(*x, 0.55, *y);
                for _ in 0..22 {
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(1.0, 3.2);
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(1.4, 3.2), angle.sin() * speed),
                            drag: 2.2,
                            gravity_y: 0.6,
                            size: 0.14,
                            color: [1.0, 0.86, 0.36],
                            end_color: [0.76, 0.42, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.35, 0.78),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        }
                    });
                }
                self.add_shake(0.22);
            }
            SimEvent::BossWardBreak { x, y, .. } => {
                if !Self::in_range(*x, *y, focus_xz, ev_rad * 1.4) {
                    return;
                }
                let origin = Vec3::new(*x, 0.90, *y);
                for i in 0..44 {
                    let col = if i % 2 == 0 {
                        [0.82, 0.42, 1.0]
                    } else {
                        [0.32, 1.0, 0.68]
                    };
                    self.spawn_with(|rng| {
                        let angle = rng.range(0.0, std::f32::consts::TAU);
                        let speed = rng.range(2.4, 7.2);
                        Particle {
                            pos: origin,
                            vel: Vec3::new(angle.cos() * speed, rng.range(0.8, 4.4), angle.sin() * speed),
                            drag: 2.2,
                            gravity_y: -6.0,
                            size: rng.range(0.14, 0.25),
                            color: col,
                            end_color: [1.0, 1.0, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.35, 0.85),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: true,
                        }
                    });
                }
                self.add_shake(0.85);
                self.hitstop_timer = self.hitstop_timer.max(0.08);
                self.impact_flash = 0.45;
                self.spawn_shockwave(*x, *y, 4.6, [0.82, 0.42, 1.0], 0.48);
                self.spawn_pillar(*x, *y, 1.4, 9.0, [0.42, 1.0, 0.72], 0.55);
            }
            SimEvent::PlayerRevived { player_id } => {
                if let Some(p) = snap.players.iter().find(|pl| pl.id == *player_id) {
                    if Self::in_range(p.x, p.y, focus_xz, ev_rad) {
                        self.spawn_pillar(p.x, p.y, 1.25, 8.8, [1.0, 0.88, 0.44], 0.72);
                        self.spawn_shockwave(p.x, p.y, 3.6, [0.86, 0.54, 1.0], 0.46);
                    }
                }
            }
            SimEvent::PlayerDown { .. }
            | SimEvent::RelicPicked { .. }
            | SimEvent::RunStarted { .. }
            | SimEvent::RunVictory { .. } => {}
        }
    }

    fn emit_world_ambient(&mut self, snap: &WorldSnapshot, fow_mask: &[u8], focus_xz: Vec2) {
        let amb_rad = 14.0;
        let map_w_u16 = snap.map.width;
        let map_h_u16 = snap.map.height;

        for prop in &snap.props {
            if !Self::in_range(prop.x, prop.y, focus_xz, amb_rad) {
                continue;
            }
            if !fow_visible(fow_mask, map_w_u16, map_h_u16, prop.x.floor() as i32, prop.y.floor() as i32) {
                continue;
            }
            match prop.kind {
                PropKind::Brazier | PropKind::Campfire => {
                    let is_lit = prop.kind == PropKind::Brazier || prop.heat > 0.1;
                    if is_lit {
                        // Rising curling warm embers from lit braziers & campfires!
                        if self.rng.f32() < 0.52 {
                            let is_high_ember = self.rng.f32() < 0.45;
                            let base_y = if prop.kind == PropKind::Campfire { 0.42 } else { 0.78 };
                            self.spawn_with(|rng| Particle {
                                pos: Vec3::new(
                                    prop.x + rng.range(-0.16, 0.16),
                                    base_y + rng.range(0.0, 0.14),
                                    prop.y + rng.range(-0.16, 0.16),
                                ),
                                vel: Vec3::new(
                                    rng.range(-0.48, 0.48),
                                    if is_high_ember {
                                        rng.range(0.75, 1.45)
                                    } else {
                                        rng.range(1.1, 1.9)
                                    },
                                    rng.range(-0.48, 0.48),
                                ),
                                drag: if is_high_ember { 0.85 } else { 1.4 },
                                gravity_y: if is_high_ember { 0.42 } else { 0.65 },
                                size: if is_high_ember {
                                    rng.range(0.06, 0.10)
                                } else {
                                    rng.range(0.08, 0.12)
                                },
                                color: if is_high_ember {
                                    [1.0, 0.88, 0.42]
                                } else {
                                    [1.0, 0.74, 0.24]
                                },
                                end_color: [0.95, 0.24, 0.06],
                                age: 0.0,
                                lifetime: if is_high_ember {
                                    rng.range(0.65, 1.30)
                                } else {
                                    rng.range(0.32, 0.65)
                                },
                                shape: if is_high_ember {
                                    ParticleShape::Spark
                                } else {
                                    ParticleShape::Pixel
                                },
                                emissive: true,
                                bounce: false,
                            });
                        }
                    } else if self.rng.f32() < 0.22 {
                        // Gentle wisps of pale smoke rising from a doused Campfire!
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.14, 0.14),
                                0.30,
                                prop.y + rng.range(-0.14, 0.14),
                            ),
                            vel: Vec3::new(rng.range(-0.15, 0.15), rng.range(0.55, 0.95), rng.range(-0.15, 0.15)),
                            drag: 0.6,
                            gravity_y: 0.0,
                            size: rng.range(0.14, 0.22),
                            color: [0.72, 0.78, 0.84],
                            end_color: [0.42, 0.46, 0.52],
                            age: 0.0,
                            lifetime: rng.range(0.8, 1.4),
                            shape: ParticleShape::Circle,
                            emissive: false,
                            bounce: false,
                        });
                    }
                }
                PropKind::LanternPost | PropKind::ConduitGrate => {}
                PropKind::MoltenBell => {
                    if self.rng.f32() < 0.65 {
                        let r = prop.radius;
                        self.spawn_with(|rng| {
                            let angle = rng.range(0.0, std::f32::consts::TAU);
                            Particle {
                                pos: Vec3::new(
                                    prop.x + angle.cos() * r,
                                    rng.range(0.15, 0.85),
                                    prop.y + angle.sin() * r,
                                ),
                                vel: Vec3::new(rng.range(-0.5, 0.5), rng.range(0.9, 1.9), rng.range(-0.5, 0.5)),
                                drag: 1.6,
                                gravity_y: 0.8,
                                size: 0.13,
                                color: [1.0, 0.68, 0.22],
                                end_color: [1.0, 0.24, 0.08],
                                age: 0.0,
                                lifetime: rng.range(0.25, 0.52),
                                shape: ParticleShape::Spark,
                                emissive: true,
                                bounce: false,
                            }
                        });
                    }
                }
                PropKind::StoneBoulder => {
                    let speed_sq = prop.vx * prop.vx + prop.vy * prop.vy;
                    if speed_sq > 0.35 && self.rng.f32() < 0.75 {
                        let vx = prop.vx;
                        let vy = prop.vy;
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.25, 0.25),
                                0.08,
                                prop.y + rng.range(-0.25, 0.25),
                            ),
                            vel: Vec3::new(-vx * 0.2 + rng.range(-0.4, 0.4), rng.range(0.4, 1.0), -vy * 0.2 + rng.range(-0.4, 0.4)),
                            drag: 3.2,
                            gravity_y: -1.5,
                            size: 0.14,
                            color: [0.54, 0.50, 0.62],
                            end_color: [0.22, 0.20, 0.30],
                            age: 0.0,
                            lifetime: rng.range(0.22, 0.44),
                            shape: ParticleShape::Pixel,
                            emissive: false,
                            bounce: false,
                        });
                    }
                }
                PropKind::GlassPrism => {
                    if prop.charge > 0.1 && self.rng.f32() < 0.45 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.3, 0.3),
                                rng.range(0.35, 0.95),
                                prop.y + rng.range(-0.3, 0.3),
                            ),
                            vel: Vec3::new(rng.range(-0.6, 0.6), rng.range(0.3, 0.9), rng.range(-0.6, 0.6)),
                            drag: 2.0,
                            gravity_y: 0.2,
                            size: 0.10,
                            color: [0.68, 0.96, 1.0],
                            end_color: [1.0, 0.68, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.22, 0.45),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                PropKind::MagmaMine => {
                    if self.rng.f32() < 0.55 {
                        // Dedicated MagmaMine spitting fiery volcanic sparks!
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.26, 0.26),
                                rng.range(0.22, 0.55),
                                prop.y + rng.range(-0.26, 0.26),
                            ),
                            vel: Vec3::new(rng.range(-0.7, 0.7), rng.range(1.1, 2.2), rng.range(-0.7, 0.7)),
                            drag: 1.8,
                            gravity_y: 0.6,
                            size: rng.range(0.09, 0.14),
                            color: [1.0, 0.56, 0.14],
                            end_color: [0.95, 0.18, 0.06],
                            age: 0.0,
                            lifetime: rng.range(0.25, 0.55),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                PropKind::TeslaTurret => {
                    if self.rng.f32() < 0.60 {
                        // Dedicated TeslaTurret crackling electric arcs!
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.30, 0.30),
                                rng.range(0.55, 1.15),
                                prop.y + rng.range(-0.30, 0.30),
                            ),
                            vel: Vec3::new(rng.range(-1.8, 1.8), rng.range(-0.8, 1.6), rng.range(-1.8, 1.8)),
                            drag: 4.2,
                            gravity_y: 0.0,
                            size: 0.11,
                            color: [1.0, 0.96, 0.38],
                            end_color: [0.38, 0.92, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.10, 0.24),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                PropKind::ShieldDome => {
                    if prop.charge > 0.5 && self.rng.f32() < 0.55 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                prop.x + rng.range(-0.45, 0.45),
                                rng.range(0.35, 1.15),
                                prop.y + rng.range(-0.45, 0.45),
                            ),
                            vel: Vec3::new(rng.range(-1.8, 1.8), rng.range(-0.6, 1.6), rng.range(-1.8, 1.8)),
                            drag: 4.0,
                            gravity_y: 0.0,
                            size: 0.11,
                            color: [1.0, 0.95, 0.36],
                            end_color: [0.42, 0.94, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.10, 0.25),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                PropKind::OilCask
                | PropKind::BonePile
                | PropKind::ShieldMonolith
                | PropKind::IceWall
                | PropKind::RelicPickup
                | PropKind::CursedAltarProp => {}
            }
        }

        // Rich 3D trails behind active projectiles & plummeting meteors!
        for proj in &snap.projectiles {
            if !Self::in_range(proj.x, proj.y, focus_xz, amb_rad + 4.0) {
                continue;
            }
            match proj.kind {
                ProjectileKind::MeteorShadow => {
                    let meteor_y = (proj.ttl / 0.85).clamp(0.0, 1.25) * 11.5;
                    for _ in 0..3 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                proj.x + rng.range(-0.45, 0.45),
                                meteor_y + rng.range(0.2, 1.4),
                                proj.y + rng.range(-0.45, 0.45),
                            ),
                            vel: Vec3::new(rng.range(-1.2, 1.2), rng.range(2.2, 4.8), rng.range(-1.2, 1.2)),
                            drag: 1.5,
                            gravity_y: 1.0,
                            size: rng.range(0.14, 0.26),
                            color: [1.0, rng.range(0.55, 0.92), 0.18],
                            end_color: [0.45, 0.10, 0.08],
                            age: 0.0,
                            lifetime: rng.range(0.20, 0.42),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                ProjectileKind::Fireball => {
                    for _ in 0..2 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                proj.x + rng.range(-0.16, 0.16),
                                0.55 + rng.range(-0.12, 0.16),
                                proj.y + rng.range(-0.16, 0.16),
                            ),
                            vel: Vec3::new(
                                -proj.vx * 0.18 + rng.range(-0.6, 0.6),
                                rng.range(0.6, 1.6),
                                -proj.vy * 0.18 + rng.range(-0.6, 0.6),
                            ),
                            drag: 2.2,
                            gravity_y: 1.0,
                            size: rng.range(0.10, 0.18),
                            color: [1.0, rng.range(0.48, 0.88), 0.16],
                            end_color: [0.55, 0.12, 0.08],
                            age: 0.0,
                            lifetime: rng.range(0.16, 0.34),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                ProjectileKind::Icicle => {
                    if self.rng.f32() < 0.75 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                proj.x + rng.range(-0.14, 0.14),
                                0.50 + rng.range(-0.08, 0.12),
                                proj.y + rng.range(-0.14, 0.14),
                            ),
                            vel: Vec3::new(rng.range(-0.5, 0.5), rng.range(-0.4, 0.6), rng.range(-0.5, 0.5)),
                            drag: 2.8,
                            gravity_y: -1.4,
                            size: rng.range(0.08, 0.14),
                            color: [0.56, 0.96, 1.0],
                            end_color: [0.96, 1.0, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.16, 0.34),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                ProjectileKind::SteamOrb => {
                    for _ in 0..2 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                proj.x + rng.range(-0.24, 0.24),
                                0.52 + rng.range(-0.12, 0.22),
                                proj.y + rng.range(-0.24, 0.24),
                            ),
                            vel: Vec3::new(rng.range(-0.8, 0.8), rng.range(0.6, 1.5), rng.range(-0.8, 0.8)),
                            drag: 2.0,
                            gravity_y: 0.5,
                            size: rng.range(0.20, 0.34),
                            color: [0.88, 0.96, 1.0],
                            end_color: [0.46, 0.58, 0.72],
                            age: 0.0,
                            lifetime: rng.range(0.22, 0.46),
                            shape: ParticleShape::Circle,
                            emissive: false,
                            bounce: false,
                        });
                    }
                }
                ProjectileKind::StormShard => {
                    for _ in 0..2 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                proj.x + rng.range(-0.18, 0.18),
                                0.52 + rng.range(-0.10, 0.14),
                                proj.y + rng.range(-0.18, 0.18),
                            ),
                            vel: Vec3::new(rng.range(-1.4, 1.4), rng.range(-0.6, 1.2), rng.range(-1.4, 1.4)),
                            drag: 4.5,
                            gravity_y: 0.0,
                            size: rng.range(0.09, 0.14),
                            color: [1.0, 0.96, 0.36],
                            end_color: [0.38, 0.92, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.10, 0.22),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                _ => {}
            }
        }

        // Swirling rising summoning sparks from active SpawnTelegraph portals!
        for tg in &snap.spawn_telegraphs {
            if !Self::in_range(tg.x, tg.y, focus_xz, amb_rad + 4.0) {
                continue;
            }
            let count = if tg.is_boss { 3 } else { 2 };
            let (col, end_col) = if tg.is_boss {
                ([1.0, 0.86, 0.32], [1.0, 0.24, 0.18])
            } else {
                ([1.0, 0.58, 1.0], [0.58, 0.18, 1.0])
            };
            let spread = if tg.is_boss { 1.15 } else { 0.65 };
            for _ in 0..count {
                self.spawn_with(|rng| {
                    let ang = rng.range(0.0, std::f32::consts::TAU);
                    let rad = rng.range(0.15, spread);
                    Particle {
                        pos: Vec3::new(
                            tg.x + ang.cos() * rad,
                            rng.range(0.06, 0.45),
                            tg.y + ang.sin() * rad,
                        ),
                        vel: Vec3::new(
                            -ang.sin() * rng.range(0.6, 1.5),
                            rng.range(1.8, 3.6),
                            ang.cos() * rng.range(0.6, 1.5),
                        ),
                        drag: 1.6,
                        gravity_y: 1.4,
                        size: rng.range(0.10, 0.17),
                        color: col,
                        end_color: end_col,
                        age: 0.0,
                        lifetime: rng.range(0.24, 0.52),
                        shape: ParticleShape::Spark,
                        emissive: true,
                        bounce: false,
                    }
                });
            }
        }

        for beam in &snap.beams {
            if !Self::in_range(beam.x1, beam.y1, focus_xz, amb_rad + 6.0)
                && !Self::in_range(beam.x2, beam.y2, focus_xz, amb_rad + 6.0)
            {
                continue;
            }
            let p1 = Vec3::new(beam.x1, 0.56, beam.y1);
            let p2 = Vec3::new(beam.x2, 0.56, beam.y2);
            let dir = (p2 - p1).normalize_or_zero();
            let perp = Vec3::new(-dir.z, 0.0, dir.x);
            let count = match beam.kind {
                ChannelKind::Flamethrower => 7,
                ChannelKind::CryoBeam => 4,
                ChannelKind::ShockBeam => 4,
            };
            let kind = beam.kind;
            for _ in 0..count {
                self.spawn_with(|rng| {
                    let t = rng.range(0.05, 1.0);
                    let spread = match kind {
                        ChannelKind::Flamethrower => 0.18 + t * 0.85,
                        ChannelKind::CryoBeam => 0.25,
                        ChannelKind::ShockBeam => 0.35,
                    };
                    let pos = p1.lerp(p2, t) + perp * rng.range(-spread, spread) + Vec3::new(0.0, rng.range(-0.12, 0.18), 0.0);
                    match kind {
                        ChannelKind::Flamethrower => Particle {
                            pos,
                            vel: dir * rng.range(1.6, 3.8) + perp * rng.range(-1.0, 1.0) + Vec3::new(0.0, rng.range(0.4, 1.4), 0.0),
                            drag: 3.0,
                            gravity_y: 1.2,
                            size: rng.range(0.14, 0.24),
                            color: [1.0, rng.range(0.45, 0.85), 0.16],
                            end_color: [0.45, 0.12, 0.10],
                            age: 0.0,
                            lifetime: rng.range(0.16, 0.34),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: false,
                        },
                        ChannelKind::CryoBeam => Particle {
                            pos,
                            vel: dir * rng.range(1.0, 2.2) + perp * rng.range(-0.8, 0.8),
                            drag: 3.6,
                            gravity_y: -1.4,
                            size: 0.13,
                            color: [0.45, 0.94, 1.0],
                            end_color: [0.92, 0.98, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.18, 0.38),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        },
                        ChannelKind::ShockBeam => Particle {
                            pos,
                            vel: Vec3::new(rng.range(-2.4, 2.4), rng.range(-1.2, 2.2), rng.range(-2.4, 2.4)),
                            drag: 5.0,
                            gravity_y: 0.0,
                            size: 0.13,
                            color: [1.0, 0.95, 0.35],
                            end_color: [0.45, 0.92, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.08, 0.20),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        },
                    }
                });
            }
        }

        for sing in &snap.singularities {
            if !Self::in_range(sing.x, sing.y, focus_xz, amb_rad + 4.0) {
                continue;
            }
            let center = Vec3::new(sing.x, 0.45, sing.y);
            let outer_r = sing.radius.max(1.0);
            for _ in 0..4 {
                self.spawn_with(|rng| {
                    let angle = rng.range(0.0, std::f32::consts::TAU);
                    let dist = rng.range(outer_r * 0.45, outer_r * 1.15);
                    let offset = Vec3::new(angle.cos() * dist, rng.range(-0.25, 0.55), angle.sin() * dist);
                    let inward = -Vec3::new(offset.x, offset.y * 0.5, offset.z).normalize_or_zero();
                    let tangent = Vec3::new(-inward.z, 0.15, inward.x);
                    Particle {
                        pos: center + offset,
                        vel: inward * 2.6 + tangent * 2.2,
                        drag: 1.2,
                        gravity_y: 0.0,
                        size: 0.13,
                        color: [0.80, 0.42, 1.0],
                        end_color: [0.22, 0.06, 0.45],
                        age: 0.0,
                        lifetime: rng.range(0.24, 0.46),
                        shape: ParticleShape::Spark,
                        emissive: true,
                        bounce: false,
                    }
                });
            }
        }

        // Subtle footstep pixel dust puffs for walking players & stomping enemies!
        for p in &snap.players {
            if !p.alive || p.self_frozen > 0.05 || !Self::in_range(p.x, p.y, focus_xz, amb_rad) {
                continue;
            }
            let spd_sq = p.vx * p.vx + p.vy * p.vy;
            if spd_sq > 0.45 && self.rng.f32() < 0.30 {
                let vx = p.vx;
                let vy = p.vy;
                self.spawn_with(|rng| Particle {
                    pos: Vec3::new(
                        p.x + rng.range(-0.18, 0.18),
                        0.05,
                        p.y + rng.range(-0.14, 0.14),
                    ),
                    vel: Vec3::new(
                        -vx * 0.15 + rng.range(-0.35, 0.35),
                        rng.range(0.28, 0.68),
                        -vy * 0.15 + rng.range(-0.35, 0.35),
                    ),
                    drag: 3.4,
                    gravity_y: -0.6,
                    size: rng.range(0.08, 0.13),
                    color: [0.58, 0.54, 0.72],
                    end_color: [0.22, 0.20, 0.34],
                    age: 0.0,
                    lifetime: rng.range(0.20, 0.38),
                    shape: ParticleShape::Pixel,
                    emissive: false,
                    bounce: false,
                });
            }
        }

        for enemy in &snap.enemies {
            if !Self::in_range(enemy.x, enemy.y, focus_xz, amb_rad) {
                continue;
            }
            let spd_sq = enemy.vx * enemy.vx + enemy.vy * enemy.vy;
            if spd_sq > 0.35 {
                let dust_prob = match enemy.kind {
                    EnemyKind::DreadKnight => 0.34,
                    EnemyKind::Skeleton | EnemyKind::OilGoblin => 0.22,
                    _ => 0.0,
                };
                if dust_prob > 0.0 && self.rng.f32() < dust_prob {
                    let is_knight = enemy.kind == EnemyKind::DreadKnight;
                    self.spawn_with(|rng| Particle {
                        pos: Vec3::new(
                            enemy.x + rng.range(-0.22, 0.22),
                            0.05,
                            enemy.y + rng.range(-0.16, 0.16),
                        ),
                        vel: Vec3::new(
                            rng.range(-0.55, 0.55),
                            rng.range(0.30, if is_knight { 0.85 } else { 0.55 }),
                            rng.range(-0.55, 0.55),
                        ),
                        drag: 3.2,
                        gravity_y: -0.8,
                        size: if is_knight { rng.range(0.11, 0.17) } else { rng.range(0.07, 0.11) },
                        color: [0.54, 0.50, 0.66],
                        end_color: [0.20, 0.18, 0.30],
                        age: 0.0,
                        lifetime: rng.range(0.22, 0.42),
                        shape: ParticleShape::Pixel,
                        emissive: false,
                        bounce: false,
                    });
                }
            }
            if enemy.kind == EnemyKind::FrostWraith && self.rng.f32() < 0.45 {
                self.spawn_with(|rng| Particle {
                    pos: Vec3::new(enemy.x + rng.range(-0.3, 0.3), rng.range(0.35, 1.0), enemy.y + rng.range(-0.3, 0.3)),
                    vel: Vec3::new(rng.range(-0.4, 0.4), rng.range(-0.8, -0.2), rng.range(-0.4, 0.4)),
                    drag: 2.0,
                    gravity_y: -0.6,
                    size: 0.09,
                    color: [0.58, 0.94, 1.0],
                    end_color: [0.90, 0.98, 1.0],
                    age: 0.0,
                    lifetime: rng.range(0.25, 0.50),
                    shape: ParticleShape::Pixel,
                    emissive: true,
                    bounce: false,
                });
            }
            if enemy.status_burn > 0.05 && self.rng.f32() < 0.5 {
                self.spawn_with(|rng| Particle {
                    pos: Vec3::new(enemy.x + rng.range(-0.25, 0.25), 0.55, enemy.y + rng.range(-0.25, 0.25)),
                    vel: Vec3::new(rng.range(-0.5, 0.5), rng.range(1.0, 1.8), rng.range(-0.5, 0.5)),
                    drag: 2.0,
                    gravity_y: 0.8,
                    size: 0.13,
                    color: [1.0, 0.55, 0.16],
                    end_color: [0.95, 0.22, 0.08],
                    age: 0.0,
                    lifetime: rng.range(0.20, 0.40),
                    shape: ParticleShape::Pixel,
                    emissive: true,
                    bounce: false,
                });
            }
        }

        // Sampled overlay particles strictly inside visible world tile window
        let w = snap.map.width as i32;
        let h = snap.map.height as i32;
        let total = (w * h) as usize;
        if w > 0 && h > 0 && snap.map.overlays.len() == total {
            let min_tx = ((focus_xz.x - 12.0).floor() as i32).clamp(0, w - 1);
            let max_tx = ((focus_xz.x + 12.0).ceil() as i32).clamp(0, w - 1);
            let min_ty = ((focus_xz.y - 11.0).floor() as i32).clamp(0, h - 1);
            let max_ty = ((focus_xz.y + 11.0).ceil() as i32).clamp(0, h - 1);
            let span_x = (max_tx - min_tx + 1).max(1) as u32;
            let span_y = (max_ty - min_ty + 1).max(1) as u32;

            for _ in 0..16 {
                let tx = min_tx + (self.rng.next_u32() % span_x) as i32;
                let ty = min_ty + (self.rng.next_u32() % span_y) as i32;
                if !fow_visible(fow_mask, map_w_u16, map_h_u16, tx, ty) {
                    continue;
                }
                let idx = (ty * w + tx) as usize;
                let ov = snap.map.overlays[idx];
                if ov == TileOverlayKind::None {
                    continue;
                }
                let px = tx as f32 + self.rng.range(0.15, 0.85);
                let pz = ty as f32 + self.rng.range(0.15, 0.85);
                match ov {
                    TileOverlayKind::Fire => {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(px, 0.08, pz),
                            vel: Vec3::new(rng.range(-0.35, 0.35), rng.range(0.8, 1.8), rng.range(-0.35, 0.35)),
                            drag: 1.6,
                            gravity_y: 0.9,
                            size: 0.13,
                            color: [1.0, 0.62, 0.18],
                            end_color: [0.85, 0.18, 0.08],
                            age: 0.0,
                            lifetime: rng.range(0.24, 0.52),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: false,
                        });
                    }
                    TileOverlayKind::Steam => {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(px, 0.12, pz),
                            vel: Vec3::new(rng.range(-0.4, 0.4), rng.range(0.5, 1.2), rng.range(-0.4, 0.4)),
                            drag: 1.4,
                            gravity_y: 0.45,
                            size: 0.22,
                            color: [0.82, 0.90, 0.98],
                            end_color: [0.40, 0.48, 0.62],
                            age: 0.0,
                            lifetime: rng.range(0.32, 0.66),
                            shape: ParticleShape::Circle,
                            emissive: false,
                            bounce: false,
                        });
                    }
                    TileOverlayKind::Electrified => {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(px, 0.10, pz),
                            vel: Vec3::new(rng.range(-1.2, 1.2), rng.range(0.4, 1.6), rng.range(-1.2, 1.2)),
                            drag: 4.5,
                            gravity_y: -1.5,
                            size: 0.09,
                            color: [1.0, 0.95, 0.35],
                            end_color: [0.42, 0.92, 1.0],
                            age: 0.0,
                            lifetime: rng.range(0.08, 0.22),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                    TileOverlayKind::Ice => {
                        if self.rng.f32() < 0.35 {
                            self.spawn_with(|rng| Particle {
                                pos: Vec3::new(px, 0.08, pz),
                                vel: Vec3::new(rng.range(-0.2, 0.2), rng.range(0.2, 0.6), rng.range(-0.2, 0.2)),
                                drag: 2.0,
                                gravity_y: 0.0,
                                size: 0.09,
                                color: [0.65, 0.96, 1.0],
                                end_color: [1.0, 1.0, 1.0],
                                age: 0.0,
                                lifetime: rng.range(0.25, 0.5),
                                shape: ParticleShape::Spark,
                                emissive: true,
                                bounce: false,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        // Biome-specific atmospheric ambient particles (fireflies, autumn leaves, volcanic cinders, or crypt motes)
        if self.particles.len() < 440 {
            match crate::lighting::active_room_biome(snap) {
                BiomeKind::HighlandRuins => {
                    // Sunlit Meadow: warm golden pollen & fluttering sunlit butterflies!
                    if self.rng.f32() < 0.42 {
                        let butterfly = self.rng.f32() < 0.35;
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-10.0, 10.0),
                                rng.range(0.35, 2.30),
                                focus_xz.y + rng.range(-9.0, 9.0),
                            ),
                            vel: Vec3::new(
                                rng.range(-0.45, 0.45),
                                rng.range(0.06, 0.34),
                                rng.range(-0.45, 0.45),
                            ),
                            drag: 0.45,
                            gravity_y: 0.03,
                            size: if butterfly {
                                rng.range(0.11, 0.15)
                            } else {
                                rng.range(0.065, 0.095)
                            },
                            color: if butterfly {
                                [1.0, 0.94, 0.42]
                            } else {
                                [0.92, 1.0, 0.56]
                            },
                            end_color: [1.0, 0.98, 0.78],
                            age: 0.0,
                            lifetime: rng.range(1.6, 3.0),
                            shape: if butterfly {
                                ParticleShape::Spark
                            } else {
                                ParticleShape::Circle
                            },
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                BiomeKind::DesertOasis => {
                    // Sunlit Oasis: drifting warm golden sand motes across the breeze
                    if self.rng.f32() < 0.44 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-11.0, 9.0),
                                rng.range(0.20, 1.90),
                                focus_xz.y + rng.range(-9.0, 9.0),
                            ),
                            vel: Vec3::new(
                                rng.range(0.85, 1.90),
                                rng.range(-0.18, 0.16),
                                rng.range(-0.30, 0.30),
                            ),
                            drag: 0.30,
                            gravity_y: -0.04,
                            size: rng.range(0.065, 0.10),
                            color: [1.0, 0.88, 0.56],
                            end_color: [0.92, 0.74, 0.42],
                            age: 0.0,
                            lifetime: rng.range(1.4, 2.6),
                            shape: ParticleShape::Pixel,
                            emissive: false,
                            bounce: false,
                        });
                    }
                }
                BiomeKind::FrostTundra => {
                    // Glacial Tundra: crisp white drifting alpine snowflakes!
                    if self.rng.f32() < 0.56 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-11.0, 11.0),
                                rng.range(1.8, 3.6),
                                focus_xz.y + rng.range(-10.0, 10.0),
                            ),
                            vel: Vec3::new(
                                rng.range(-0.35, 0.55),
                                rng.range(-0.75, -0.35),
                                rng.range(-0.30, 0.35),
                            ),
                            drag: 0.25,
                            gravity_y: -0.10,
                            size: rng.range(0.075, 0.125),
                            color: [0.96, 0.99, 1.0],
                            end_color: [0.76, 0.90, 1.0],
                            age: 0.0,
                            lifetime: rng.range(2.2, 3.8),
                            shape: ParticleShape::Circle,
                            emissive: false,
                            bounce: false,
                        });
                    }
                }
                BiomeKind::AutumnSanctuary => {
                    // Fluttering warm amber, honey & crimson autumn leaves drifting across the sunlit courtyard!
                    if self.rng.f32() < 0.48 {
                        let pick = self.rng.next_u32() % 3;
                        let col = match pick {
                            0 => [1.0, 0.56, 0.16],
                            1 => [0.96, 0.28, 0.16],
                            _ => [1.0, 0.80, 0.24],
                        };
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-11.0, 9.0),
                                rng.range(1.6, 3.2),
                                focus_xz.y + rng.range(-9.0, 9.0),
                            ),
                            vel: Vec3::new(
                                rng.range(0.55, 1.35),
                                rng.range(-0.45, -0.15),
                                rng.range(-0.40, 0.55),
                            ),
                            drag: 0.28,
                            gravity_y: -0.22,
                            size: rng.range(0.09, 0.14),
                            color: col,
                            end_color: [0.68, 0.22, 0.12],
                            age: 0.0,
                            lifetime: rng.range(2.0, 3.6),
                            shape: ParticleShape::Pixel,
                            emissive: false,
                            bounce: true,
                        });
                    }
                }
                BiomeKind::ObsidianCitadel => {
                    // Rising glowing volcanic cinder embers
                    if self.rng.f32() < 0.34 {
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-10.0, 10.0),
                                rng.range(0.15, 1.4),
                                focus_xz.y + rng.range(-9.0, 9.0),
                            ),
                            vel: Vec3::new(
                                rng.range(-0.35, 0.35),
                                rng.range(0.35, 0.95),
                                rng.range(-0.35, 0.35),
                            ),
                            drag: 0.55,
                            gravity_y: 0.18,
                            size: rng.range(0.06, 0.10),
                            color: [1.0, 0.48, 0.14],
                            end_color: [0.65, 0.12, 0.14],
                            age: 0.0,
                            lifetime: rng.range(1.2, 2.4),
                            shape: ParticleShape::Spark,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
                BiomeKind::Catacombs => {
                    // Subtle atmospheric Catacombs dust motes floating in lit air
                    if self.rng.f32() < 0.22 {
                        let warm = self.rng.f32() < 0.45;
                        self.spawn_with(|rng| Particle {
                            pos: Vec3::new(
                                focus_xz.x + rng.range(-9.0, 9.0),
                                rng.range(0.35, 2.15),
                                focus_xz.y + rng.range(-8.0, 8.0),
                            ),
                            vel: Vec3::new(
                                rng.range(-0.22, 0.22),
                                rng.range(0.06, 0.24),
                                rng.range(-0.22, 0.22),
                            ),
                            drag: 0.35,
                            gravity_y: 0.05,
                            size: rng.range(0.055, 0.085),
                            color: if warm {
                                [1.0, 0.84, 0.48]
                            } else {
                                [0.72, 0.68, 1.0]
                            },
                            end_color: [0.35, 0.30, 0.58],
                            age: 0.0,
                            lifetime: rng.range(1.6, 2.8),
                            shape: ParticleShape::Pixel,
                            emissive: true,
                            bounce: false,
                        });
                    }
                }
            }
        }
    }
}
