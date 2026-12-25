//! Procedural 3D dungeon geometry & dynamic 3D prop mesh builders for the
//! True 3D HD-2D Midnight Crypt renderer.
//!
//! Coordinate system:
//! - Sim `(x, y)` maps directly to 3D `(X = x, Y = height, Z = y)`.
//! - Floor sits at `Y = 0.0`, `+Y` is UP, `+Z` faces south toward the camera.
//! - Walls extrude from `Y = 0.0` to `Y = WALL_HEIGHT (1.65)` with baked floor-edge AO.
//! - Water basins sit recessed at `Y = WATER_Y (-0.12)` with stone curbs (`0.0..-0.22`).
//! - Pits drop into dark abyss chasms (`Y = 0.0..-2.2`).

use crate::atlas::SpriteId;
use crate::lighting::biome_at_pos;
use bytemuck::{Pod, Zeroable};
use gaem_proto::{BiomeKind, RoomKind, TileKind, WorldSnapshot};
use glam::{Vec2, Vec3};

pub const CHUNK_SIZE: i32 = 16;
pub const WALL_HEIGHT: f32 = 1.65;
pub const WATER_Y: f32 = -0.12;
pub const WATER_FLOOR_Y: f32 = -0.24;
pub const PIT_DEPTH: f32 = -2.2;

/// Purely visual, deterministic smooth 3D outdoor ground heightfield (`0.0 .. +0.14` tiles).
/// Smoothly clamps to `0.0` in indoor biomes and within `1.5` tiles of walls, water, pits,
/// doors, gates, pedestals, plates, rock outcrops, and interior trees — zero seams, zero physics drift!
#[inline]
pub fn ground_height(snap: &WorldSnapshot, x: f32, z: f32) -> f32 {
    let biome = biome_at_pos(snap, x, z);
    if !biome.is_outdoor() {
        return 0.0;
    }
    let w = snap.map.width as i32;
    let h = snap.map.height as i32;
    if w <= 0 || h <= 0 || snap.map.tiles.len() != (w * h) as usize {
        return 0.0;
    }
    // Clamp smoothly to 0.0 whenever any non-Floor tile lies within ~1.5 tiles!
    let cx = x.floor() as i32;
    let cz = z.floor() as i32;
    let mut min_flat_d2 = 9.0_f32;
    for ty in (cz - 2)..=(cz + 2) {
        for tx in (cx - 2)..=(cx + 2) {
            let t = if tx < 0 || ty < 0 || tx >= w || ty >= h {
                TileKind::Void
            } else {
                snap.map.tiles[(ty * w + tx) as usize]
            };
            if t != TileKind::Floor {
                let bx = x.clamp(tx as f32, tx as f32 + 1.0);
                let bz = z.clamp(ty as f32, ty as f32 + 1.0);
                let d2 = (x - bx) * (x - bx) + (z - bz) * (z - bz);
                if d2 < min_flat_d2 {
                    min_flat_d2 = d2;
                }
            }
        }
    }
    if min_flat_d2 <= 0.15 * 0.15 {
        return 0.0;
    }
    let edge_t = ((min_flat_d2.sqrt() - 0.15) / 1.35).clamp(0.0, 1.0);
    let mask = edge_t * edge_t * (3.0 - 2.0 * edge_t);
    let phase = (snap.map.biome_seed & 1023) as f32 * 0.017;
    let raw = match biome {
        BiomeKind::DesertOasis => {
            // Sweeping diagonal wind-carved sand dunes
            let u = x * 0.42 + z * 0.24 + phase;
            let v = -x * 0.18 + z * 0.36 - phase * 0.6;
            0.5 + 0.36 * u.sin() + 0.14 * v.cos()
        }
        BiomeKind::FrostTundra => {
            // Broad pillowy alpine snowdrifts
            let w1 = (x * 0.32 + phase).sin() * (z * 0.28 - phase).cos();
            let w2 = ((x - z) * 0.22 + phase * 0.7).sin();
            0.5 + 0.34 * w1 + 0.16 * w2
        }
        BiomeKind::HighlandRuins | BiomeKind::AutumnSanctuary => {
            // Gentle rolling meadow / autumn glade knolls
            let w1 = (x * 0.35 + phase).sin() * (z * 0.33 + phase * 0.5).cos();
            let w2 = ((x + z) * 0.26 - phase).cos();
            0.5 + 0.32 * w1 + 0.18 * w2
        }
        _ => 0.0,
    };
    (raw.clamp(0.0, 1.0) * 0.135) * mask
}

/// 16×16-tile static geometry chunk index range + world XZ AABB for fast frustum/radius culling.
#[derive(Debug, Clone, Copy)]
pub struct DungeonChunk {
    pub min_x: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_z: f32,
    pub index_start: u32,
    pub index_count: u32,
}

/// Fast AABB-to-circle visibility check around the active camera focus point (`cull_radius` in tiles).
#[inline]
pub fn chunk_visible_from_focus(chunk: &DungeonChunk, focus_xz: Vec2, cull_radius: f32) -> bool {
    let cx = focus_xz.x.clamp(chunk.min_x, chunk.max_x);
    let cz = focus_xz.y.clamp(chunk.min_z, chunk.max_z);
    let dx = focus_xz.x - cx;
    let dz = focus_xz.y - cz;
    dx * dx + dz * dz <= cull_radius * cull_radius
}

/// Fast AABB-to-AABB frustum visibility check against camera XZ bounds `[min_x, max_x, min_z, max_z]`.
#[inline]
pub fn chunk_visible_in_bounds(chunk: &DungeonChunk, bounds_xz: [f32; 4]) -> bool {
    chunk.max_x >= bounds_xz[0]
        && chunk.min_x <= bounds_xz[1]
        && chunk.max_z >= bounds_xz[2]
        && chunk.min_z <= bounds_xz[3]
}

#[derive(Clone, Copy)]
struct BiomeMeshPalette {
    floor_primary: SpriteId,
    floor_accent: SpriteId,
    wall_top_sp: SpriteId,
    wall_side_sp: SpriteId,
    floor_tint: [f32; 3],
    floor_edge_tint: [f32; 3],
    wall_tint: [f32; 3],
    water_bed: [f32; 3],
    curb_tint: [f32; 3],
    perimeter_wall_h: f32,
    interior_wall_h: f32,
    outdoor: bool,
}

#[inline]
fn tint_col(c: [f32; 4], m: [f32; 3]) -> [f32; 4] {
    [
        (c[0] * m[0]).clamp(0.0, 1.35),
        (c[1] * m[1]).clamp(0.0, 1.35),
        (c[2] * m[2]).clamp(0.0, 1.35),
        c[3],
    ]
}

fn biome_mesh_palette(biome: BiomeKind, biome_seed: u32) -> BiomeMeshPalette {
    let jitter = ((((biome_seed.wrapping_mul(2654435761)) >> 16) & 0xFF) as f32 / 255.0 - 0.5) * 0.06;
    match biome {
        BiomeKind::HighlandRuins => BiomeMeshPalette {
            // "Sunlit Meadow": natural painterly meadow grass + wildflowers + warm limestone parapets
            floor_primary: SpriteId::FloorMeadow,
            floor_accent: SpriteId::FloorMeadowFlower,
            wall_top_sp: SpriteId::OutdoorWallTop,
            wall_side_sp: SpriteId::OutdoorWallSide,
            floor_tint: [0.94 + jitter * 0.3, 0.96, 0.92],
            floor_edge_tint: [0.86, 0.94, 0.84],
            wall_tint: [0.90, 0.94, 0.88],
            water_bed: [0.22, 0.62, 0.82],
            curb_tint: [0.88, 0.92, 0.86],
            perimeter_wall_h: 0.68,
            interior_wall_h: 0.86,
            outdoor: true,
        },
        BiomeKind::AutumnSanctuary => BiomeMeshPalette {
            // "Autumn Glade": calm earthy autumn woodland grass + crimson maple leaves + warm sandstone parapets
            floor_primary: SpriteId::FloorAutumn,
            floor_accent: SpriteId::FloorAutumnLeaves,
            wall_top_sp: SpriteId::OutdoorWallTop,
            wall_side_sp: SpriteId::OutdoorWallSide,
            floor_tint: [0.95 + jitter * 0.3, 0.94, 0.90],
            floor_edge_tint: [0.96, 0.88, 0.80],
            wall_tint: [0.98, 0.86, 0.72],
            water_bed: [0.24, 0.66, 0.74],
            curb_tint: [0.96, 0.86, 0.74],
            perimeter_wall_h: 0.70,
            interior_wall_h: 0.88,
            outdoor: true,
        },
        BiomeKind::DesertOasis => BiomeMeshPalette {
            // "Sunlit Oasis": natural warm wind-rippled sand + weathered sandstone + vivid cyan oasis pools
            floor_primary: SpriteId::FloorDesert,
            floor_accent: SpriteId::FloorDesertDune,
            wall_top_sp: SpriteId::OutdoorWallTop,
            wall_side_sp: SpriteId::OutdoorWallSide,
            floor_tint: [0.96 + jitter * 0.3, 0.94, 0.90],
            floor_edge_tint: [0.98, 0.90, 0.80],
            wall_tint: [1.02, 0.88, 0.68],
            water_bed: [0.16, 0.74, 0.84],
            curb_tint: [1.00, 0.88, 0.72],
            perimeter_wall_h: 0.72,
            interior_wall_h: 0.90,
            outdoor: true,
        },
        BiomeKind::FrostTundra => BiomeMeshPalette {
            // "Glacial Tundra": balanced sunlit snowdrifts + frosted ice-slate + alpine snowy rock
            floor_primary: SpriteId::FloorTundra,
            floor_accent: SpriteId::FloorTundraSnow,
            wall_top_sp: SpriteId::OutdoorWallTop,
            wall_side_sp: SpriteId::OutdoorWallSide,
            floor_tint: [0.94, 0.97, 1.00],
            floor_edge_tint: [0.88, 0.94, 1.00],
            wall_tint: [0.88, 0.94, 1.02],
            water_bed: [0.28, 0.70, 0.90],
            curb_tint: [0.88, 0.94, 1.00],
            perimeter_wall_h: 0.72,
            interior_wall_h: 0.90,
            outdoor: true,
        },
        BiomeKind::MidnightCrypt => BiomeMeshPalette {
            floor_primary: SpriteId::Floor0,
            floor_accent: SpriteId::Floor1,
            wall_top_sp: SpriteId::WallTop,
            wall_side_sp: SpriteId::Wall,
            floor_tint: [1.0, 1.0, 1.0],
            floor_edge_tint: [1.0, 1.0, 1.0],
            wall_tint: [1.0, 1.0, 1.0],
            water_bed: [0.22, 0.34, 0.48],
            curb_tint: [1.0, 1.0, 1.0],
            perimeter_wall_h: WALL_HEIGHT,
            interior_wall_h: WALL_HEIGHT,
            outdoor: false,
        },
        BiomeKind::ObsidianCitadel => BiomeMeshPalette {
            floor_primary: SpriteId::Floor0,
            floor_accent: SpriteId::Floor1,
            wall_top_sp: SpriteId::WallTop,
            wall_side_sp: SpriteId::Wall,
            floor_tint: [0.70 + jitter * 0.3, 0.58, 0.76],
            floor_edge_tint: [0.92, 0.52, 0.56],
            wall_tint: [0.68, 0.58, 0.74],
            water_bed: [0.46, 0.22, 0.34],
            curb_tint: [0.84, 0.62, 0.72],
            perimeter_wall_h: 1.68,
            interior_wall_h: 1.68,
            outdoor: false,
        },
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// `rgb` = baked vertex AO / sRGB face tint, `a` = signed material scalar:
    /// `< 0.0` => non-emissive shiny metallic/crystal (`shiny = -a`, cel specular dot + rim),
    /// `0.0`   => matte stone/cloth/wood,
    /// `> 0.0` => pure emissive HDR radiance (`emissive = a`, no Blinn-Phong specular).
    pub color_ao: [f32; 4],
}

pub struct CpuMesh {
    pub vertices: Vec<WorldVertex>,
    pub indices: Vec<u32>,
}

impl CpuMesh {
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    pub fn with_capacity(verts: usize, inds: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(verts),
            indices: Vec::with_capacity(inds),
        }
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// Push a quad with 4 vertices `(p0, p1, p2, p3)` automatically oriented in outward CCW
    /// order matching `normal` so `CullMode::Back` (and mirrored `FrontFace::Cw` reflections)
    /// are mathematically guaranteed to have zero inside-out faces.
    #[inline]
    pub fn push_quad(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 4],
        c0: [f32; 4],
        c1: [f32; 4],
        c2: [f32; 4],
        c3: [f32; 4],
    ) {
        let base = self.vertices.len() as u32;
        self.vertices.push(WorldVertex {
            pos: p0,
            normal,
            uv: [uv[0], uv[1]],
            color_ao: c0,
        });
        self.vertices.push(WorldVertex {
            pos: p1,
            normal,
            uv: [uv[2], uv[1]],
            color_ao: c1,
        });
        self.vertices.push(WorldVertex {
            pos: p2,
            normal,
            uv: [uv[2], uv[3]],
            color_ao: c2,
        });
        self.vertices.push(WorldVertex {
            pos: p3,
            normal,
            uv: [uv[0], uv[3]],
            color_ao: c3,
        });
        let v0 = Vec3::from_array(p0);
        let v1 = Vec3::from_array(p1);
        let v2 = Vec3::from_array(p2);
        let v3 = Vec3::from_array(p3);
        let n = Vec3::from_array(normal);
        let geo_n = (v1 - v0).cross(v2 - v0) + (v2 - v0).cross(v3 - v0);
        if geo_n.dot(n) >= 0.0 {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.indices
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    /// Push an axis-aligned 3D stone box `(x0..x1, y0..y1, z0..z1)` with 5 visible faces (top + 4 sides)
    /// and floor-to-top AO shading!
    #[allow(clippy::too_many_arguments)]
    pub fn push_box(
        &mut self,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
        top_uv: [f32; 4],
        side_uv: [f32; 4],
        top_col: [f32; 4],
        hi_col: [f32; 4],
        lo_col: [f32; 4],
    ) {
        // Top
        self.push_quad(
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
            [0.0, 1.0, 0.0],
            top_uv,
            top_col,
            top_col,
            top_col,
            top_col,
        );
        // South (+Z)
        self.push_quad(
            [x0, y1, z1],
            [x1, y1, z1],
            [x1, y0, z1],
            [x0, y0, z1],
            [0.0, 0.0, 1.0],
            side_uv,
            hi_col,
            hi_col,
            lo_col,
            lo_col,
        );
        // North (-Z)
        let n_hi = [hi_col[0] * 0.78, hi_col[1] * 0.78, hi_col[2] * 0.82, hi_col[3]];
        let n_lo = [lo_col[0] * 0.78, lo_col[1] * 0.78, lo_col[2] * 0.82, lo_col[3]];
        self.push_quad(
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z0],
            [x1, y0, z0],
            [0.0, 0.0, -1.0],
            side_uv,
            n_hi,
            n_hi,
            n_lo,
            n_lo,
        );
        // East (+X)
        let e_hi = [hi_col[0] * 0.86, hi_col[1] * 0.86, hi_col[2] * 0.90, hi_col[3]];
        let e_lo = [lo_col[0] * 0.86, lo_col[1] * 0.86, lo_col[2] * 0.90, lo_col[3]];
        self.push_quad(
            [x1, y1, z1],
            [x1, y1, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [1.0, 0.0, 0.0],
            side_uv,
            e_hi,
            e_hi,
            e_lo,
            e_lo,
        );
        // West (-X)
        let w_hi = [hi_col[0] * 0.92, hi_col[1] * 0.92, hi_col[2] * 0.96, hi_col[3]];
        let w_lo = [lo_col[0] * 0.92, lo_col[1] * 0.92, lo_col[2] * 0.96, lo_col[3]];
        self.push_quad(
            [x0, y1, z0],
            [x0, y1, z1],
            [x0, y0, z1],
            [x0, y0, z0],
            [-1.0, 0.0, 0.0],
            side_uv,
            w_hi,
            w_hi,
            w_lo,
            w_lo,
        );
    }

    #[inline]
    pub fn push_tri(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        color_ao: [f32; 4],
    ) {
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let norm = [n.x, n.y, n.z];
        let base = self.vertices.len() as u32;
        self.vertices.push(WorldVertex {
            pos: p0.to_array(),
            normal: norm,
            uv: uv0,
            color_ao,
        });
        self.vertices.push(WorldVertex {
            pos: p1.to_array(),
            normal: norm,
            uv: uv1,
            color_ao,
        });
        self.vertices.push(WorldVertex {
            pos: p2.to_array(),
            normal: norm,
            uv: uv2,
            color_ao,
        });
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

impl Default for CpuMesh {
    fn default() -> Self {
        Self::new()
    }
}

/// Build the cached static 3D dungeon mesh as a single flat mesh (wrapper over `build_dungeon_chunks`).
pub fn build_dungeon_mesh(snap: &WorldSnapshot, out: &mut CpuMesh) {
    let mut chunks = Vec::new();
    build_dungeon_chunks(snap, out, &mut chunks);
}

/// Build the cached static 3D biome-tinted dungeon mesh partitioned into `16×16`-tile chunks
/// (rebuilt ONLY when `tiles_rev`, map size, `biome`, or `biome_seed` change!).
pub fn build_dungeon_chunks(
    snap: &WorldSnapshot,
    out: &mut CpuMesh,
    chunks: &mut Vec<DungeonChunk>,
) {
    out.clear();
    chunks.clear();
    let w = snap.map.width as i32;
    let h = snap.map.height as i32;
    if w <= 0 || h <= 0 || snap.map.tiles.len() != (w * h) as usize {
        return;
    }

    let pals: [BiomeMeshPalette; 6] =
        BiomeKind::ALL.map(|b| biome_mesh_palette(b, snap.map.biome_seed));
    let pal_at = |tx: i32, ty: i32| -> BiomeMeshPalette {
        pals[biome_at_pos(snap, tx as f32 + 0.5, ty as f32 + 0.5).index() as usize]
    };

    let tile_at = |tx: i32, ty: i32| -> TileKind {
        if tx < 0 || ty < 0 || tx >= w || ty >= h {
            TileKind::Void
        } else {
            snap.map.tiles[(ty * w + tx) as usize]
        }
    };

    let is_wall_block = |t: TileKind| -> bool {
        matches!(
            t,
            TileKind::Wall | TileKind::CrackedWall | TileKind::PortcullisClosed
        )
    };

    let is_door_tile = |t: TileKind| -> bool {
        matches!(
            t,
            TileKind::DoorOpen | TileKind::PortcullisOpen | TileKind::PortcullisClosed
        )
    };

    let is_isolated_pillar = |tx: i32, ty: i32| -> bool {
        if tile_at(tx, ty) != TileKind::Wall {
            return false;
        }
        let open_n = (!is_wall_block(tile_at(tx, ty - 1)) && tile_at(tx, ty - 1) != TileKind::Void) as u8;
        let open_s = (!is_wall_block(tile_at(tx, ty + 1)) && tile_at(tx, ty + 1) != TileKind::Void) as u8;
        let open_e = (!is_wall_block(tile_at(tx + 1, ty)) && tile_at(tx + 1, ty) != TileKind::Void) as u8;
        let open_w = (!is_wall_block(tile_at(tx - 1, ty)) && tile_at(tx - 1, ty) != TileKind::Void) as u8;
        (open_n + open_s + open_e + open_w) >= 3
    };

    let wall_height_at = |tx: i32, ty: i32, tile: TileKind, pal: BiomeMeshPalette| -> f32 {
        if tile == TileKind::PortcullisClosed {
            return 1.42;
        }
        if !pal.outdoor {
            return pal.interior_wall_h;
        }
        if tile == TileKind::CrackedWall {
            // Keep cracked secret wall blocks flush & even (no jagged random stair-steps!)
            return pal.perimeter_wall_h + 0.04;
        }
        // In outdoor biomes, ALL natural stone walls are low mossy/grassy ruined embankments
        // so the sunlit open-air world & 3D forest canopy remain completely visible!
        let h_var = (((tx.wrapping_mul(37) ^ ty.wrapping_mul(73)) as u32) & 3) as f32 * 0.04;
        pal.perimeter_wall_h + h_var
    };

    let room_for = |tx: i32, ty: i32| -> Option<&gaem_proto::RoomInfo> {
        snap.map.rooms.iter().find(|r| {
            tx >= r.x as i32
                && tx < (r.x + r.w) as i32
                && ty >= r.y as i32
                && ty < (r.y + r.h) as i32
        })
    };

    let cracked_uv = SpriteId::CrackedWall.uv_rect();
    let portcullis_uv = SpriteId::PortcullisClosed.uv_rect();
    let pit_uv = SpriteId::Pit.uv_rect();
    let water_uv = SpriteId::Water.uv_rect();
    let sarc_uv = SpriteId::SarcophagusTop.uv_rect();
    let banner_red_uv = SpriteId::BannerCrimson.uv_rect();
    let banner_vio_uv = SpriteId::BannerViolet.uv_rect();
    let white_uv = SpriteId::WhitePixel.uv_rect();

    let chunks_x = (w + CHUNK_SIZE - 1) / CHUNK_SIZE;
    let chunks_y = (h + CHUNK_SIZE - 1) / CHUNK_SIZE;
    chunks.reserve((chunks_x * chunks_y) as usize);

    for cy in 0..chunks_y {
        for cx in 0..chunks_x {
            let tx0 = cx * CHUNK_SIZE;
            let ty0 = cy * CHUNK_SIZE;
            let tx1 = (tx0 + CHUNK_SIZE).min(w);
            let ty1 = (ty0 + CHUNK_SIZE).min(h);
            let index_start = out.indices.len() as u32;

            for ty in ty0..ty1 {
                for tx in tx0..tx1 {
                    let tile = tile_at(tx, ty);
                    if tile == TileKind::Void {
                        continue;
                    }
                    // RockOutcrop & InteriorTree render sculpted 3D formations in `scene.rs` atop natural biome ground!
                    let visual_tile = match tile {
                        TileKind::RockOutcrop | TileKind::InteriorTree => TileKind::Floor,
                        other => other,
                    };
                    let x0 = tx as f32;
                    let x1 = x0 + 1.0;
                    let z0 = ty as f32;
                    let z1 = z0 + 1.0;
                    let room_opt = room_for(tx, ty);
                    let room_kind = room_opt.map(|r| r.kind);
                    let pal = pal_at(tx, ty);
                    let wall_uv = pal.wall_side_sp.uv_rect();
                    let wall_top_uv = pal.wall_top_sp.uv_rect();
                    let pillar_uv = if pal.outdoor {
                        SpriteId::OutdoorWallSide.uv_rect()
                    } else {
                        SpriteId::PillarStone.uv_rect()
                    };
                    let trim_uv = if pal.outdoor {
                        SpriteId::OutdoorWallTop.uv_rect()
                    } else {
                        SpriteId::FloorTrim.uv_rect()
                    };
                    // Brick-face sub-rect: full height for outdoor embankment walls, lower masonry band for crypt walls
                    let brick_uv = if pal.outdoor {
                        wall_uv
                    } else {
                        [
                            wall_uv[0],
                            wall_uv[1] + (wall_uv[3] - wall_uv[1]) * 0.25,
                            wall_uv[2],
                            wall_uv[3],
                        ]
                    };

                    // 1. Ornate 3-tier Carved 3D Stone Column for isolated 1x1 pillars!
                    if is_isolated_pillar(tx, ty) {
                        let base_ao = tint_col([0.64, 0.62, 0.72, 0.0], pal.floor_tint);
                        out.push_quad(
                            [x0, 0.0, z0],
                            [x1, 0.0, z0],
                            [x1, 0.0, z1],
                            [x0, 0.0, z1],
                            [0.0, 1.0, 0.0],
                            trim_uv,
                            base_ao,
                            base_ao,
                            base_ao,
                            base_ao,
                        );
                        let col_h = if pal.outdoor { 1.62 } else { 1.94 };
                        out.push_box(
                            x0 + 0.04,
                            x1 - 0.04,
                            0.0,
                            0.28,
                            z0 + 0.04,
                            z1 - 0.04,
                            trim_uv,
                            brick_uv,
                            tint_col([0.98, 0.96, 1.04, 0.0], pal.wall_tint),
                            tint_col([0.92, 0.90, 0.98, 0.0], pal.wall_tint),
                            tint_col([0.54, 0.52, 0.62, 0.0], pal.wall_tint),
                        );
                        out.push_box(
                            x0 + 0.16,
                            x1 - 0.16,
                            0.28,
                            col_h,
                            z0 + 0.16,
                            z1 - 0.16,
                            wall_top_uv,
                            pillar_uv,
                            tint_col([1.0, 0.98, 1.06, 0.0], pal.wall_tint),
                            tint_col([1.04, 1.02, 1.08, 0.04], pal.wall_tint),
                            tint_col([0.68, 0.66, 0.76, 0.0], pal.wall_tint),
                        );
                        out.push_box(
                            x0 + 0.01,
                            x1 - 0.01,
                            col_h,
                            col_h + 0.30,
                            z0 + 0.01,
                            z1 - 0.01,
                            trim_uv,
                            pillar_uv,
                            tint_col([1.12, 1.08, 1.14, 0.04], pal.wall_tint),
                            tint_col([1.06, 1.02, 1.08, 0.02], pal.wall_tint),
                            tint_col([0.72, 0.68, 0.80, 0.0], pal.wall_tint),
                        );
                        continue;
                    }

                    // 2. Solid walls, cracked secret walls, closed portcullises
                    if is_wall_block(visual_tile) {
                        let (top_uv, side_uv, em) = match tile {
                            TileKind::CrackedWall => (wall_top_uv, cracked_uv, 0.14),
                            TileKind::PortcullisClosed => (portcullis_uv, portcullis_uv, 0.0),
                            _ => (wall_top_uv, brick_uv, 0.0),
                        };
                        let wh = wall_height_at(tx, ty, tile, pal);
                        let wtint = if tile == TileKind::CrackedWall && !pal.outdoor {
                            [0.64, 0.56, 0.78]
                        } else {
                            pal.wall_tint
                        };

                        // Top cap (Y = wh)
                        let top_c = tint_col([1.06, 1.04, 1.10, em], wtint);
                        out.push_quad(
                            [x0, wh, z0],
                            [x1, wh, z0],
                            [x1, wh, z1],
                            [x0, wh, z1],
                            [0.0, 1.0, 0.0],
                            top_uv,
                            top_c,
                            top_c,
                            top_c,
                            top_c,
                        );

                        // Neighbor check: hide shared face ONLY when neighbor wall is at least as tall (watertight!),
                        // and hide internal shared faces between adjacent `PortcullisClosed` tiles (zero Z-fighting!).
                        let hides_face = |nt: TileKind, ntx: i32, nty: i32| -> bool {
                            if tile == TileKind::PortcullisClosed {
                                return nt == TileKind::PortcullisClosed;
                            }
                            matches!(nt, TileKind::Wall | TileKind::CrackedWall)
                                && !is_isolated_pillar(ntx, nty)
                                && wall_height_at(ntx, nty, nt, pal_at(ntx, nty)) >= wh - 0.01
                        };

                        // South front face (+Z, facing camera!) with grounded floor-edge vertex AO
                        let south_exposed = !hides_face(tile_at(tx, ty + 1), tx, ty + 1);
                        if south_exposed {
                            let hi = tint_col([1.02, 1.00, 1.06, em], wtint);
                            let lo = tint_col([0.56, 0.54, 0.64, em * 0.7], wtint);
                            out.push_quad(
                                [x0, wh, z1],
                                [x1, wh, z1],
                                [x1, 0.0, z1],
                                [x0, 0.0, z1],
                                [0.0, 0.0, 1.0],
                                side_uv,
                                hi,
                                hi,
                                lo,
                                lo,
                            );

                            // Draped gothic wall tapestries / banners on tall indoor walls only!
                            let south_t = tile_at(tx, ty + 1);
                            if !pal.outdoor
                                && tile == TileKind::Wall
                                && south_t == TileKind::Floor
                                && is_wall_block(tile_at(tx - 1, ty))
                                && is_wall_block(tile_at(tx + 1, ty))
                                && ((tx.wrapping_mul(31) ^ ty.wrapping_mul(17)).rem_euclid(5) == 0)
                            {
                                let south_room = room_for(tx, ty + 1).map(|r| r.kind);
                                let b_uv = match south_room {
                                    Some(RoomKind::Puzzle | RoomKind::RelicSide | RoomKind::SecretRoom) => {
                                        banner_vio_uv
                                    }
                                    _ => banner_red_uv,
                                };
                                let b_hi = [1.05, 1.02, 1.05, 0.08];
                                let b_lo = [0.76, 0.72, 0.80, 0.04];
                                out.push_quad(
                                    [x0 + 0.14, 1.48, z1 + 0.035],
                                    [x1 - 0.14, 1.48, z1 + 0.035],
                                    [x1 - 0.14, 0.34, z1 + 0.035],
                                    [x0 + 0.14, 0.34, z1 + 0.035],
                                    [0.0, 0.0, 1.0],
                                    b_uv,
                                    b_hi,
                                    b_hi,
                                    b_lo,
                                    b_lo,
                                );
                            }
                        }

                        // North back face (-Z)
                        if !hides_face(tile_at(tx, ty - 1), tx, ty - 1) {
                            let hi = tint_col([0.76, 0.74, 0.84, em], wtint);
                            let lo = tint_col([0.46, 0.44, 0.54, em * 0.7], wtint);
                            out.push_quad(
                                [x1, wh, z0],
                                [x0, wh, z0],
                                [x0, 0.0, z0],
                                [x1, 0.0, z0],
                                [0.0, 0.0, -1.0],
                                side_uv,
                                hi,
                                hi,
                                lo,
                                lo,
                            );
                        }

                        // East side face (+X)
                        if !hides_face(tile_at(tx + 1, ty), tx + 1, ty) {
                            let hi = tint_col([0.84, 0.82, 0.92, em], wtint);
                            let lo = tint_col([0.50, 0.48, 0.58, em * 0.7], wtint);
                            out.push_quad(
                                [x1, wh, z1],
                                [x1, wh, z0],
                                [x1, 0.0, z0],
                                [x1, 0.0, z1],
                                [1.0, 0.0, 0.0],
                                side_uv,
                                hi,
                                hi,
                                lo,
                                lo,
                            );
                        }

                        // West side face (-X)
                        if !hides_face(tile_at(tx - 1, ty), tx - 1, ty) {
                            let hi = tint_col([0.90, 0.88, 0.98, em], wtint);
                            let lo = tint_col([0.54, 0.52, 0.62, em * 0.7], wtint);
                            out.push_quad(
                                [x0, wh, z0],
                                [x0, wh, z1],
                                [x0, 0.0, z1],
                                [x0, 0.0, z0],
                                [-1.0, 0.0, 0.0],
                                side_uv,
                                hi,
                                hi,
                                lo,
                                lo,
                            );
                        }

                        // Closed portcullises wear a clean overhead stone archway anchored ONLY to true stone walls
                        // (never treating adjacent `PortcullisClosed` tiles as walls, eliminating lintel/jamb Z-fighting!).
                        if tile == TileKind::PortcullisClosed {
                            let is_stone = |t: TileKind| matches!(t, TileKind::Wall | TileKind::CrackedWall);
                            let is_gate_or_door = |t: TileKind| is_door_tile(t) || t == TileKind::PortcullisClosed;
                            let wn = is_stone(tile_at(tx, ty - 1));
                            let ws = is_stone(tile_at(tx, ty + 1));
                            let ww = is_stone(tile_at(tx - 1, ty));
                            let we = is_stone(tile_at(tx + 1, ty));
                            let dn = is_gate_or_door(tile_at(tx, ty - 1));
                            let ds = is_gate_or_door(tile_at(tx, ty + 1));
                            emit_door_archway(out, tx, ty, wn, ws, ww, we, dn || ds || (wn && ws), trim_uv, pillar_uv, brick_uv);
                        }
                        continue;
                    }

                    if tile == TileKind::Pit {
                        let abyss = [0.06, 0.05, 0.10, 0.0];
                        out.push_quad(
                            [x0, PIT_DEPTH, z0],
                            [x1, PIT_DEPTH, z0],
                            [x1, PIT_DEPTH, z1],
                            [x0, PIT_DEPTH, z1],
                            [0.0, 1.0, 0.0],
                            pit_uv,
                            abyss,
                            abyss,
                            abyss,
                            abyss,
                        );
                        let rim = tint_col([0.68, 0.64, 0.78, 0.0], pal.wall_tint);
                        let deep = [0.06, 0.05, 0.10, 0.0];
                        if tile_at(tx, ty - 1) != TileKind::Pit {
                            out.push_quad(
                                [x0, 0.0, z0],
                                [x1, 0.0, z0],
                                [x1, PIT_DEPTH, z0],
                                [x0, PIT_DEPTH, z0],
                                [0.0, 0.0, 1.0],
                                brick_uv,
                                rim,
                                rim,
                                deep,
                                deep,
                            );
                        }
                        if tile_at(tx, ty + 1) != TileKind::Pit {
                            out.push_quad(
                                [x1, 0.0, z1],
                                [x0, 0.0, z1],
                                [x0, PIT_DEPTH, z1],
                                [x1, PIT_DEPTH, z1],
                                [0.0, 0.0, -1.0],
                                brick_uv,
                                rim,
                                rim,
                                deep,
                                deep,
                            );
                        }
                        if tile_at(tx - 1, ty) != TileKind::Pit {
                            out.push_quad(
                                [x0, 0.0, z1],
                                [x0, 0.0, z0],
                                [x0, PIT_DEPTH, z0],
                                [x0, PIT_DEPTH, z1],
                                [1.0, 0.0, 0.0],
                                brick_uv,
                                rim,
                                rim,
                                deep,
                                deep,
                            );
                        }
                        if tile_at(tx + 1, ty) != TileKind::Pit {
                            out.push_quad(
                                [x1, 0.0, z0],
                                [x1, 0.0, z1],
                                [x1, PIT_DEPTH, z1],
                                [x1, PIT_DEPTH, z0],
                                [-1.0, 0.0, 0.0],
                                brick_uv,
                                rim,
                                rim,
                                deep,
                                deep,
                            );
                        }
                        continue;
                    }

                    if tile == TileKind::Water {
                        let bed = [pal.water_bed[0], pal.water_bed[1], pal.water_bed[2], 0.0];
                        out.push_quad(
                            [x0, WATER_FLOOR_Y, z0],
                            [x1, WATER_FLOOR_Y, z0],
                            [x1, WATER_FLOOR_Y, z1],
                            [x0, WATER_FLOOR_Y, z1],
                            [0.0, 1.0, 0.0],
                            water_uv,
                            bed,
                            bed,
                            bed,
                            bed,
                        );
                        let curb_hi = tint_col([0.74, 0.72, 0.86, 0.0], pal.curb_tint);
                        let curb_lo = tint_col([0.34, 0.38, 0.52, 0.0], pal.curb_tint);
                        if tile_at(tx, ty - 1) != TileKind::Water {
                            out.push_quad(
                                [x0, 0.0, z0],
                                [x1, 0.0, z0],
                                [x1, WATER_FLOOR_Y, z0],
                                [x0, WATER_FLOOR_Y, z0],
                                [0.0, 0.0, 1.0],
                                brick_uv,
                                curb_hi,
                                curb_hi,
                                curb_lo,
                                curb_lo,
                            );
                        }
                        if tile_at(tx, ty + 1) != TileKind::Water {
                            out.push_quad(
                                [x1, 0.0, z1],
                                [x0, 0.0, z1],
                                [x0, WATER_FLOOR_Y, z1],
                                [x1, WATER_FLOOR_Y, z1],
                                [0.0, 0.0, -1.0],
                                brick_uv,
                                curb_hi,
                                curb_hi,
                                curb_lo,
                                curb_lo,
                            );
                        }
                        if tile_at(tx - 1, ty) != TileKind::Water {
                            out.push_quad(
                                [x0, 0.0, z1],
                                [x0, 0.0, z0],
                                [x0, WATER_FLOOR_Y, z0],
                                [x0, WATER_FLOOR_Y, z1],
                                [1.0, 0.0, 0.0],
                                brick_uv,
                                curb_hi,
                                curb_hi,
                                curb_lo,
                                curb_lo,
                            );
                        }
                        if tile_at(tx + 1, ty) != TileKind::Water {
                            out.push_quad(
                                [x1, 0.0, z0],
                                [x1, 0.0, z1],
                                [x1, WATER_FLOOR_Y, z1],
                                [x1, WATER_FLOOR_Y, z0],
                                [-1.0, 0.0, 0.0],
                                brick_uv,
                                curb_hi,
                                curb_hi,
                                curb_lo,
                                curb_lo,
                            );
                        }
                        continue;
                    }

                    // 3. Context-aware Walkable Floor Tiles (Carpets, Mossy Water Edges, Flagstone Trim, Ossuary, Conduit)
                    let adj_water_n = tile_at(tx, ty - 1) == TileKind::Water;
                    let adj_water_s = tile_at(tx, ty + 1) == TileKind::Water;
                    let adj_water_e = tile_at(tx + 1, ty) == TileKind::Water;
                    let adj_water_w = tile_at(tx - 1, ty) == TileKind::Water;
                    let adj_water = adj_water_n || adj_water_s || adj_water_e || adj_water_w;

                    let adj_wall_n = is_wall_block(tile_at(tx, ty - 1));
                    let adj_wall_s = is_wall_block(tile_at(tx, ty + 1));
                    let adj_wall_e = is_wall_block(tile_at(tx + 1, ty));
                    let adj_wall_w = is_wall_block(tile_at(tx - 1, ty));
                    let adj_wall = adj_wall_n || adj_wall_s || adj_wall_e || adj_wall_w;

                    let mut is_carpet = false;
                    let (floor_sp, em) = match visual_tile {
                        TileKind::Floor => {
                            let mut chosen: Option<(SpriteId, f32)> = None;

                            // Royal woven carpets in indoor crypts/citadels (outdoor ruins stay natural mossy/sandstone flagstones!)
                            if !pal.outdoor {
                                if let Some(r) = room_opt {
                                    let rcx = r.x as i32 + (r.w as i32) / 2;
                                    let rcy = r.y as i32 + (r.h as i32) / 2;
                                    let in_inner = tx >= r.x as i32 + 2
                                        && tx <= (r.x + r.w) as i32 - 3
                                        && ty >= r.y as i32 + 2
                                        && ty <= (r.y + r.h) as i32 - 3;
                                    match r.kind {
                                        RoomKind::Hub if in_inner && !adj_water => {
                                            let on_x = (ty - rcy).abs() <= 1 && (tx - rcx).abs() <= 5;
                                            let on_y = (tx - rcx).abs() <= 1 && (ty - rcy).abs() <= 4;
                                            if on_x || on_y {
                                                let is_end = (tx - rcx).abs() == 5 || (ty - rcy).abs() == 4;
                                                is_carpet = true;
                                                chosen = Some((
                                                    if is_end { SpriteId::CarpetEdge } else { SpriteId::CarpetMid },
                                                    0.0,
                                                ));
                                            }
                                        }
                                        RoomKind::BossSanctum if in_inner && !adj_water => {
                                            if (ty - rcy).abs() <= 1 || (tx - rcx).abs() <= 1 {
                                                is_carpet = true;
                                                chosen = Some((SpriteId::CarpetMid, 0.0));
                                            }
                                        }
                                        RoomKind::Combat if in_inner && !adj_water => {
                                            if ty == rcy && (tx - rcx).abs() <= 4 {
                                                let is_end = (tx - rcx).abs() == 4;
                                                is_carpet = true;
                                                chosen = Some((
                                                    if is_end { SpriteId::CarpetEdge } else { SpriteId::CarpetMid },
                                                    0.0,
                                                ));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }

                            if let Some(res) = chosen {
                                res
                            } else if pal.outdoor {
                                // Dedicated bright outdoor ground textures (ZERO dark charcoal dungeon bricks!)
                                let hval = ((tx.wrapping_mul(73) ^ ty.wrapping_mul(137)) & 7) as u32;
                                if hval < 2 || (adj_wall && hval < 4) {
                                    (pal.floor_accent, 0.0)
                                } else {
                                    (pal.floor_primary, 0.0)
                                }
                            } else if adj_water {
                                (SpriteId::FloorMoss, 0.0)
                            } else if adj_wall {
                                (SpriteId::FloorTrim, 0.0)
                            } else if room_kind == Some(RoomKind::BossSanctum) {
                                (SpriteId::FloorOssuary, 0.0)
                            } else if room_kind == Some(RoomKind::Puzzle) {
                                let hval = ((tx.wrapping_mul(29) ^ ty.wrapping_mul(53)) & 3) as u32;
                                if hval == 0 {
                                    (SpriteId::FloorConduit, 0.32)
                                } else {
                                    (SpriteId::Floor0, 0.0)
                                }
                            } else {
                                let hval = ((tx.wrapping_mul(73) ^ ty.wrapping_mul(137)) & 7) as u32;
                                let sp = match hval {
                                    0 => SpriteId::Floor1,
                                    1 => SpriteId::Floor2,
                                    _ => SpriteId::Floor0,
                                };
                                (sp, 0.0)
                            }
                        }
                        TileKind::DoorOpen => (SpriteId::DoorOpen, 0.0),
                        TileKind::PortcullisOpen => (SpriteId::PortcullisOpen, 0.0),
                        TileKind::PressurePlate => (SpriteId::FloorTrim, 0.0),
                        TileKind::SummonCircle => (SpriteId::SummonCircle, 0.48),
                        TileKind::PrismPedestal => (SpriteId::PrismPedestal, 0.28),
                        TileKind::BeamSensor => (SpriteId::BeamSensor, 0.42),
                        TileKind::RelicPedestal => (SpriteId::RelicPedestal, 0.36),
                        TileKind::CursedAltar => (SpriteId::CursedAltarTile, 0.42),
                        _ => (SpriteId::Floor0, 0.0),
                    };

                    // Biome tint: carpets & special glowing rune tiles stay crisp; floors & mossy edges take biome palette!
                    let ftint = if is_carpet
                        || matches!(
                            tile,
                            TileKind::SummonCircle
                                | TileKind::BeamSensor
                                | TileKind::RelicPedestal
                                | TileKind::CursedAltar
                        ) {
                        [1.0, 1.0, 1.0]
                    } else if adj_wall || adj_water || floor_sp == SpriteId::FloorMoss {
                        pal.floor_edge_tint
                    } else {
                        pal.floor_tint
                    };

                    // Per-corner baked ambient occlusion darkening where walls meet the floor!
                    let corner_ao = |dx: i32, dy: i32| -> [f32; 4] {
                        let s1 = is_wall_block(tile_at(tx + dx, ty)) as u8;
                        let s2 = is_wall_block(tile_at(tx, ty + dy)) as u8;
                        let diag = is_wall_block(tile_at(tx + dx, ty + dy)) as u8;
                        let occ = s1 + s2 + if s1 + s2 == 0 { diag } else { 0 };
                        let f = match occ {
                            0 => 1.0,
                            1 => if pal.outdoor { 0.80 } else { 0.70 },
                            _ => if pal.outdoor { 0.66 } else { 0.52 },
                        };
                        tint_col([f, f, (f + 0.04).min(1.0), em], ftint)
                    };

                    let c_nw = corner_ao(-1, -1);
                    let c_ne = corner_ao(1, -1);
                    let c_se = corner_ao(1, 1);
                    let c_sw = corner_ao(-1, 1);

                    // Subtle 3D outdoor ground undulations evaluated at shared integer corners (zero cracks!)
                    let (h00, h10, h11, h01, floor_n) = if pal.outdoor && visual_tile == TileKind::Floor {
                        let y00 = ground_height(snap, x0, z0);
                        let y10 = ground_height(snap, x1, z0);
                        let y11 = ground_height(snap, x1, z1);
                        let y01 = ground_height(snap, x0, z1);
                        let n = Vec3::new(
                            (y00 - y10) + (y01 - y11),
                            2.0,
                            (y00 - y01) + (y10 - y11),
                        )
                        .normalize_or_zero();
                        (y00, y10, y11, y01, n.to_array())
                    } else {
                        (0.0, 0.0, 0.0, 0.0, [0.0, 1.0, 0.0])
                    };

                    out.push_quad(
                        [x0, h00, z0],
                        [x1, h10, z0],
                        [x1, h11, z1],
                        [x0, h01, z1],
                        floor_n,
                        floor_sp.uv_rect(),
                        c_nw,
                        c_ne,
                        c_se,
                        c_sw,
                    );

                    // 4. 3D Stone Archways over open doors & portcullises
                    if matches!(tile, TileKind::DoorOpen | TileKind::PortcullisOpen) {
                        let wn = is_wall_block(tile_at(tx, ty - 1));
                        let ws = is_wall_block(tile_at(tx, ty + 1));
                        let ww = is_wall_block(tile_at(tx - 1, ty));
                        let we = is_wall_block(tile_at(tx + 1, ty));
                        let dn = is_door_tile(tile_at(tx, ty - 1));
                        let ds = is_door_tile(tile_at(tx, ty + 1));
                        emit_door_archway(out, tx, ty, wn, ws, ww, we, dn || ds || (wn && ws), trim_uv, pillar_uv, brick_uv);
                    }

                    // 5. Low Aqueduct Stone Bridge / Jetty Parapet Curbs along water-facing edges!
                    if tile == TileKind::Floor && adj_water {
                        let hi = tint_col([0.96, 0.94, 1.04, 0.0], pal.curb_tint);
                        let lo = tint_col([0.54, 0.52, 0.66, 0.0], pal.curb_tint);
                        let coping_h = if (adj_water_n && adj_water_s) || (adj_water_e && adj_water_w) {
                            0.15
                        } else {
                            0.09
                        };
                        if adj_water_n {
                            out.push_box(x0, x1, 0.0, coping_h, z0, z0 + 0.09, trim_uv, brick_uv, hi, hi, lo);
                        }
                        if adj_water_s {
                            out.push_box(x0, x1, 0.0, coping_h, z1 - 0.09, z1, trim_uv, brick_uv, hi, hi, lo);
                        }
                        if adj_water_w {
                            out.push_box(x0, x0 + 0.09, 0.0, coping_h, z0, z1, trim_uv, brick_uv, hi, hi, lo);
                        }
                        if adj_water_e {
                            out.push_box(x1 - 0.09, x1, 0.0, coping_h, z0, z1, trim_uv, brick_uv, hi, hi, lo);
                        }
                    }

                    // 6. Safe Environmental Storytelling Props tucked flush against wall edges (never blocking walkways!)
                    if tile == TileKind::Floor {
                        let near_door = is_door_tile(tile_at(tx - 1, ty))
                            || is_door_tile(tile_at(tx + 1, ty))
                            || is_door_tile(tile_at(tx, ty - 1))
                            || is_door_tile(tile_at(tx, ty + 1));
                        let hash = ((tx.wrapping_mul(193) ^ ty.wrapping_mul(97)) as u32) % 29;

                        // Indoor gothic sarcophagus vs outdoor mossy/autumn weathered cairn stones
                        if !near_door
                            && adj_wall_n
                            && !adj_wall_e
                            && !adj_wall_w
                            && !is_isolated_pillar(tx, ty - 1)
                            && hash == 3
                        {
                            let hi = tint_col([0.94, 0.92, 1.0, 0.0], pal.wall_tint);
                            let lo = tint_col([0.52, 0.50, 0.62, 0.0], pal.wall_tint);
                            if !pal.outdoor {
                                out.push_box(
                                    x0 + 0.08,
                                    x1 - 0.08,
                                    0.0,
                                    0.32,
                                    z0 + 0.02,
                                    z0 + 0.34,
                                    trim_uv,
                                    brick_uv,
                                    hi,
                                    hi,
                                    lo,
                                );
                                out.push_box(
                                    x0 + 0.12,
                                    x1 - 0.12,
                                    0.32,
                                    0.44,
                                    z0 + 0.05,
                                    z0 + 0.31,
                                    sarc_uv,
                                    trim_uv,
                                    [1.04, 1.02, 1.08, 0.04],
                                    hi,
                                    lo,
                                );
                            } else {
                                // Outdoor weathered stone bench / moss-draped ruin plinth
                                out.push_box(
                                    x0 + 0.10,
                                    x1 - 0.10,
                                    0.0,
                                    0.26,
                                    z0 + 0.04,
                                    z0 + 0.32,
                                    trim_uv,
                                    brick_uv,
                                    tint_col([0.92, 0.96, 0.90, 0.0], pal.floor_edge_tint),
                                    hi,
                                    lo,
                                );
                            }
                        }

                        // Crumbled corner stone rubble clusters in safe wall corners
                        if !near_door && ((adj_wall_n && adj_wall_w) || (adj_wall_n && adj_wall_e)) && (hash % 3 == 0) {
                            let rx = if adj_wall_w { x0 + 0.06 } else { x1 - 0.34 };
                            let hi = tint_col([0.84, 0.80, 0.92, 0.0], pal.wall_tint);
                            let lo = tint_col([0.44, 0.42, 0.54, 0.0], pal.wall_tint);
                            out.push_box(rx, rx + 0.22, 0.0, 0.20, z0 + 0.04, z0 + 0.24, trim_uv, brick_uv, hi, hi, lo);
                            out.push_box(
                                rx + 0.14,
                                rx + 0.29,
                                0.0,
                                0.13,
                                z0 + 0.16,
                                z0 + 0.30,
                                trim_uv,
                                brick_uv,
                                hi,
                                hi,
                                lo,
                            );
                        }

                        // Tiny glowing wax candle clusters tucked against indoor crypt north walls only
                        if !pal.outdoor
                            && !near_door
                            && adj_wall_n
                            && !is_isolated_pillar(tx, ty - 1)
                            && (hash == 11 || hash == 23)
                        {
                            let wax_hi = [0.96, 0.92, 0.82, 0.0];
                            let wax_lo = [0.68, 0.62, 0.56, 0.0];
                            let flame = [1.0, 0.78, 0.28, 0.98];
                            for &(cx_c, cz_c, ch) in &[
                                (x0 + 0.24, z0 + 0.12, 0.24_f32),
                                (x0 + 0.35, z0 + 0.16, 0.17_f32),
                                (x0 + 0.28, z0 + 0.20, 0.13_f32),
                            ] {
                                let r = 0.036;
                                out.push_box(cx_c - r, cx_c + r, 0.0, ch, cz_c - r, cz_c + r, white_uv, white_uv, wax_hi, wax_hi, wax_lo);
                                let fr = 0.024;
                                out.push_box(cx_c - fr, cx_c + fr, ch, ch + 0.06, cz_c - fr, cz_c + fr, white_uv, white_uv, flame, flame, flame);
                            }
                        }
                    }
                }
            }

            let index_count = (out.indices.len() as u32) - index_start;
            if index_count > 0 {
                chunks.push(DungeonChunk {
                    min_x: tx0 as f32,
                    min_z: ty0 as f32,
                    max_x: tx1 as f32,
                    max_z: ty1 as f32,
                    index_start,
                    index_count,
                });
            }
        }
    }
}

/// Emit a multi-tile-aware 3D Gothic Stone Archway:
/// - Side jambs are placed ONLY on edges touching actual solid walls (so 2- and 3-tile wide
///   passages stay 100% open with ZERO pillars blocking the walkable doorway!).
/// - High overhead carved stone lintel (`Y = 1.66..2.06`) spans cleanly across the entire passage
///   with a raised central keystone on the middle tile!
#[allow(clippy::too_many_arguments)]
fn emit_door_archway(
    out: &mut CpuMesh,
    tx: i32,
    ty: i32,
    wall_n: bool,
    wall_s: bool,
    wall_w: bool,
    wall_e: bool,
    is_ns_span: bool,
    trim_uv: [f32; 4],
    pillar_uv: [f32; 4],
    brick_uv: [f32; 4],
) {
    let x0 = tx as f32;
    let x1 = x0 + 1.0;
    let z0 = ty as f32;
    let z1 = z0 + 1.0;
    let top_c = [1.10, 1.06, 1.14, 0.04];
    let hi_c = [1.02, 0.98, 1.08, 0.02];
    let lo_c = [0.60, 0.56, 0.68, 0.0];

    let j = 0.14;
    if is_ns_span {
        // East-West corridor passing through a vertical doorway (spanning Z)
        if wall_n {
            out.push_box(x0 + 0.18, x1 - 0.18, 0.0, 1.655, z0, z0 + j, trim_uv, pillar_uv, top_c, hi_c, lo_c);
        }
        if wall_s {
            out.push_box(x0 + 0.18, x1 - 0.18, 0.0, 1.655, z1 - j, z1, trim_uv, pillar_uv, top_c, hi_c, lo_c);
        }
        // Continuous high overhead lintel bridging cleanly from North wall to South wall (zero inter-tile overlap!)
        let lz0 = if wall_n { z0 - 0.04 } else { z0 + 0.002 };
        let lz1 = if wall_s { z1 + 0.04 } else { z1 - 0.002 };
        out.push_box(
            x0 + 0.16,
            x1 - 0.16,
            1.66,
            2.06,
            lz0,
            lz1,
            trim_uv,
            brick_uv,
            top_c,
            hi_c,
            lo_c,
        );
        // Raised central keystone only on the center tile of the arch
        if (!wall_n && !wall_s) || (wall_n && wall_s) {
            out.push_box(
                x0 + 0.10,
                x1 - 0.10,
                1.60,
                2.20,
                z0 + 0.30,
                z1 - 0.30,
                trim_uv,
                pillar_uv,
                [1.14, 1.10, 1.18, 0.06],
                top_c,
                hi_c,
            );
        }
    } else {
        // North-South corridor passing through a horizontal doorway (spanning X)
        if wall_w {
            out.push_box(x0, x0 + j, 0.0, 1.655, z0 + 0.18, z1 - 0.18, trim_uv, pillar_uv, top_c, hi_c, lo_c);
        }
        if wall_e {
            out.push_box(x1 - j, x1, 0.0, 1.655, z0 + 0.18, z1 - 0.18, trim_uv, pillar_uv, top_c, hi_c, lo_c);
        }
        // Continuous high overhead lintel bridging cleanly from West wall to East wall (zero inter-tile overlap!)
        let lx0 = if wall_w { x0 - 0.04 } else { x0 + 0.002 };
        let lx1 = if wall_e { x1 + 0.04 } else { x1 - 0.002 };
        out.push_box(
            lx0,
            lx1,
            1.66,
            2.06,
            z0 + 0.16,
            z1 - 0.16,
            trim_uv,
            brick_uv,
            top_c,
            hi_c,
            lo_c,
        );
        // Raised central keystone only on the center tile of the arch
        if (!wall_w && !wall_e) || (wall_w && wall_e) {
            out.push_box(
                x0 + 0.30,
                x1 - 0.30,
                1.60,
                2.20,
                z0 + 0.10,
                z1 - 0.10,
                trim_uv,
                pillar_uv,
                [1.14, 1.10, 1.18, 0.06],
                top_c,
                hi_c,
            );
        }
    }
}

/// Faceted 3D chiseled stone boulder (icosahedron-like polyhedron centered at origin, radius ~0.46).
pub fn build_boulder_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(96, 96);
    let uv = SpriteId::WhitePixel.uv_rect();
    let u0 = [uv[0], uv[1]];
    let u1 = [uv[2], uv[1]];
    let u2 = [uv[2], uv[3]];

    let phi = 1.618_034_f32;
    let raw_verts = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ];
    let verts: Vec<Vec3> = raw_verts
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let bump = 0.90 + ((i * 37 % 11) as f32) * 0.018;
            v.normalize() * 0.45 * bump
        })
        .collect();

    let faces: [[usize; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];

    for (fi, [a, b, c]) in faces.iter().enumerate() {
        let shade = 0.72 + ((fi * 29 % 7) as f32) * 0.045;
        let col = [0.56 * shade, 0.54 * shade, 0.68 * shade, 0.0];
        let (va, vb, vc) = (verts[*a], verts[*b], verts[*c]);
        let centroid = va + vb + vc;
        if (vb - va).cross(vc - va).dot(centroid) >= 0.0 {
            m.push_tri(va, vb, vc, u0, u1, u2, col);
        } else {
            m.push_tri(va, vc, vb, u0, u1, u2, col);
        }
    }
    m
}

/// 8-sided 3D iron-banded wooden oil cask (`Y = 0.0..0.78`, radius `0.35`).
pub fn build_oil_cask_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(140, 210);
    let uv = SpriteId::WhitePixel.uv_rect();
    let sides = 8usize;
    let rings: [(f32, f32, [f32; 4]); 5] = [
        (0.00, 0.30, [0.42, 0.25, 0.14, 0.0]),
        (0.14, 0.35, [0.48, 0.50, 0.60, -0.55]), // lower shiny iron hoop
        (0.39, 0.37, [0.54, 0.34, 0.20, 0.0]),   // matte oak belly
        (0.64, 0.35, [0.48, 0.50, 0.60, -0.55]), // upper shiny iron hoop
        (0.78, 0.30, [0.44, 0.27, 0.16, 0.0]),
    ];

    for r in 0..(rings.len() - 1) {
        let (y0, rad0, col0) = rings[r];
        let (y1, rad1, col1) = rings[r + 1];
        for i in 0..sides {
            let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
            let am = (a0 + a1) * 0.5;
            let norm = [am.cos(), 0.0, am.sin()];
            let p0 = [a0.cos() * rad1, y1, a0.sin() * rad1];
            let p1 = [a1.cos() * rad1, y1, a1.sin() * rad1];
            let p2 = [a1.cos() * rad0, y0, a1.sin() * rad0];
            let p3 = [a0.cos() * rad0, y0, a0.sin() * rad0];
            m.push_quad(p0, p1, p2, p3, norm, uv, col1, col1, col0, col0);
        }
    }

    // Top lid cap
    let top_y = 0.78;
    let top_r = 0.30;
    let lid_col = [0.36, 0.22, 0.14, 0.0];
    let center = Vec3::new(0.0, top_y, 0.0);
    let u0 = [uv[0], uv[1]];
    let u1 = [uv[2], uv[1]];
    let u2 = [uv[2], uv[3]];
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
        m.push_tri(
            center,
            Vec3::new(a1.cos() * top_r, top_y, a1.sin() * top_r),
            Vec3::new(a0.cos() * top_r, top_y, a0.sin() * top_r),
            u0,
            u1,
            u2,
            lid_col,
        );
    }
    m
}

/// Faceted hovering 3D crystal octahedron for Glass Prisms (`Y = -0.45..+0.45`, centered at origin).
pub fn build_prism_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(48, 48);
    let uv = SpriteId::WhitePixel.uv_rect();
    let u0 = [uv[0], uv[1]];
    let u1 = [uv[2], uv[1]];
    let u2 = [uv[2], uv[3]];

    let top = Vec3::new(0.0, 0.46, 0.0);
    let bot = Vec3::new(0.0, -0.42, 0.0);
    let r = 0.30;
    let ring = [
        Vec3::new(r, 0.0, 0.0),
        Vec3::new(0.0, 0.0, r),
        Vec3::new(-r, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -r),
    ];

    for i in 0..4 {
        let a = ring[i];
        let b = ring[(i + 1) % 4];
        let hi_col = if i % 2 == 0 {
            [0.65, 0.96, 1.0, -0.85]
        } else {
            [0.82, 0.72, 1.0, -0.85]
        };
        let lo_col = [0.36, 0.76, 0.96, -0.75];
        m.push_tri(top, b, a, u0, u1, u2, hi_col);
        m.push_tri(bot, a, b, u0, u1, u2, lo_col);
    }
    m
}

/// Tall 6-sided faceted crystal pillar (`Y = 0.0..1.35`, radius `0.34`) for Shield Monoliths & Ice Walls.
pub fn build_crystal_pillar_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(96, 144);
    let uv = SpriteId::WhitePixel.uv_rect();
    let u0 = [uv[0], uv[1]];
    let u1 = [uv[2], uv[1]];
    let u2 = [uv[2], uv[3]];
    let sides = 6usize;
    let r_base = 0.36;
    let r_mid = 0.30;
    let y_mid = 1.05;
    let y_tip = 1.38;

    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
        let am = (a0 + a1) * 0.5;
        let norm = [am.cos(), 0.1, am.sin()];
        let shade = if i % 2 == 0 { 1.0 } else { 0.84 };
        let hi = [shade, shade, shade, -0.78];
        let lo = [0.62 * shade, 0.60 * shade, 0.68 * shade, -0.55];

        let p0 = [a0.cos() * r_mid, y_mid, a0.sin() * r_mid];
        let p1 = [a1.cos() * r_mid, y_mid, a1.sin() * r_mid];
        let p2 = [a1.cos() * r_base, 0.0, a1.sin() * r_base];
        let p3 = [a0.cos() * r_base, 0.0, a0.sin() * r_base];
        m.push_quad(p0, p1, p2, p3, norm, uv, hi, hi, lo, lo);

        // Pointed crystal spire cap
        m.push_tri(
            Vec3::new(0.0, y_tip, 0.0),
            Vec3::from_array(p1),
            Vec3::from_array(p0),
            u0,
            u1,
            u2,
            [1.0, 1.0, 1.0, -0.90],
        );
    }
    m
}

/// 3D wrought-iron torch sconce brazier post (`Y = 0.0..0.68`).
pub fn build_brazier_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(96, 144);
    let uv = SpriteId::WhitePixel.uv_rect();
    let sides = 6usize;
    let rings: [(f32, f32, [f32; 4]); 4] = [
        (0.00, 0.22, [0.28, 0.28, 0.36, -0.45]),
        (0.14, 0.11, [0.42, 0.44, 0.54, -0.55]),
        (0.50, 0.11, [0.46, 0.48, 0.58, -0.60]),
        (0.68, 0.24, [0.62, 0.52, 0.46, -0.65]),
    ];

    for r in 0..(rings.len() - 1) {
        let (y0, rad0, col0) = rings[r];
        let (y1, rad1, col1) = rings[r + 1];
        for i in 0..sides {
            let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
            let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
            let am = (a0 + a1) * 0.5;
            let norm = [am.cos(), 0.0, am.sin()];
            m.push_quad(
                [a0.cos() * rad1, y1, a0.sin() * rad1],
                [a1.cos() * rad1, y1, a1.sin() * rad1],
                [a1.cos() * rad0, y0, a1.sin() * rad0],
                [a0.cos() * rad0, y0, a0.sin() * rad0],
                norm,
                uv,
                col1,
                col1,
                col0,
                col0,
            );
        }
    }

    // Glowing amber ember bowl cap
    let u0 = [uv[0], uv[1]];
    let u1 = [uv[2], uv[1]];
    let u2 = [uv[2], uv[3]];
    let center = Vec3::new(0.0, 0.68, 0.0);
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / sides as f32) * std::f32::consts::TAU;
        m.push_tri(
            center,
            Vec3::new(a1.cos() * 0.22, 0.66, a1.sin() * 0.22),
            Vec3::new(a0.cos() * 0.22, 0.66, a0.sin() * 0.22),
            u0,
            u1,
            u2,
            [1.0, 0.58, 0.16, 0.95],
        );
    }
    m
}

/// Smooth translucent 3D hemisphere dome (`radius = 1.0`, `Y = 0.0..1.0`) for Shield Domes & Molten Bells.
pub fn build_dome_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(160, 420);
    let uv = SpriteId::WhitePixel.uv_rect();
    let slices = 12usize;
    let stacks = 5usize;

    for st in 0..stacks {
        let t0 = (st as f32 / stacks as f32) * std::f32::consts::FRAC_PI_2;
        let t1 = ((st + 1) as f32 / stacks as f32) * std::f32::consts::FRAC_PI_2;
        let (y0, r0) = (t0.sin(), t0.cos());
        let (y1, r1) = (t1.sin(), t1.cos());
        // Brighter rim near base for crisp magical forcefield Fresnel look
        let rim0 = 0.65 + 0.35 * (1.0 - y0);
        let rim1 = 0.65 + 0.35 * (1.0 - y1);
        let c0 = [rim0, rim0, rim0, 0.72];
        let c1 = [rim1, rim1, rim1, 0.72];

        for sl in 0..slices {
            let a0 = (sl as f32 / slices as f32) * std::f32::consts::TAU;
            let a1 = ((sl + 1) as f32 / slices as f32) * std::f32::consts::TAU;
            let p0 = [a0.cos() * r1, y1, a0.sin() * r1];
            let p1 = [a1.cos() * r1, y1, a1.sin() * r1];
            let p2 = [a1.cos() * r0, y0, a1.sin() * r0];
            let p3 = [a0.cos() * r0, y0, a0.sin() * r0];
            let mid_a = (a0 + a1) * 0.5;
            let mid_t = (t0 + t1) * 0.5;
            let norm = [
                mid_a.cos() * mid_t.cos(),
                mid_t.sin(),
                mid_a.sin() * mid_t.cos(),
            ];
            m.push_quad(p0, p1, p2, p3, norm, uv, c1, c1, c0, c0);
        }
    }
    m
}

/// Faceted 3D ice cube (`0.84 x 0.96 x 0.84`) for Self-Frozen bowling wizards.
pub fn build_ice_cube_mesh() -> CpuMesh {
    let mut m = CpuMesh::with_capacity(24, 36);
    let uv = SpriteId::OverlayIce.uv_rect();
    let hx = 0.42;
    let hz = 0.42;
    let h = 0.96;
    let top_c = [0.90, 0.98, 1.0, -0.85];
    let hi_c = [0.76, 0.94, 1.0, -0.78];
    let lo_c = [0.46, 0.78, 0.96, -0.68];

    // Top
    m.push_quad([-hx, h, -hz], [hx, h, -hz], [hx, h, hz], [-hx, h, hz], [0.0, 1.0, 0.0], uv, top_c, top_c, top_c, top_c);
    // South
    m.push_quad([-hx, h, hz], [hx, h, hz], [hx, 0.0, hz], [-hx, 0.0, hz], [0.0, 0.0, 1.0], uv, hi_c, hi_c, lo_c, lo_c);
    // North
    m.push_quad([hx, h, -hz], [-hx, h, -hz], [-hx, 0.0, -hz], [hx, 0.0, -hz], [0.0, 0.0, -1.0], uv, hi_c, hi_c, lo_c, lo_c);
    // East
    m.push_quad([hx, h, hz], [hx, h, -hz], [hx, 0.0, -hz], [hx, 0.0, hz], [1.0, 0.0, 0.0], uv, hi_c, hi_c, lo_c, lo_c);
    // West
    m.push_quad([-hx, h, -hz], [-hx, h, hz], [-hx, 0.0, hz], [-hx, 0.0, -hz], [-1.0, 0.0, 0.0], uv, hi_c, hi_c, lo_c, lo_c);
    m
}
