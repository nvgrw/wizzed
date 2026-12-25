//! Procedural hand-authored 256x256 RGBA8 sRGB pixel-art sprite atlas for GAEM
//! (Concept A — Midnight Crypt: deep midnight-indigo & charcoal-plum stone,
//! gothic dungeon architecture, elemental alchemy overlays, projectiles, props,
//! 8x8 element pips, and crisp 5x7 bitmap font with O(1) ASCII LUT).

pub const ATLAS_SIZE: u32 = 256;

const CLEAR: [u8; 4] = [0, 0, 0, 0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpriteId {
    // Row 0: Tiles (16x16)
    Floor0,
    Floor1,
    Floor2,
    Wall,
    WallTop,
    CrackedWall,
    Water,
    Pit,
    DoorOpen,
    PortcullisClosed,
    PortcullisOpen,
    PressurePlateUp,
    PressurePlateDown,
    SummonCircle,
    PrismPedestal,
    BeamSensor,

    // Row 1: Tiles & Overlays & Primitives (16x16)
    RelicPedestal,
    CursedAltarTile,
    OverlayIce,
    OverlayFire0,
    OverlayFire1,
    OverlayOil,
    OverlaySteam0,
    OverlaySteam1,
    OverlayElectric0,
    OverlayElectric1,
    OverlayGlassShards,
    WhitePixel,
    SoftCircle,
    RingCircle,
    SoftGlow,
    SparkStar,

    // Row 2: Projectiles & Shadow (16x16)
    ProjFireball,
    ProjIcicle,
    ProjStormShard,
    ProjOilPot,
    ProjLichOrb,
    ProjGlassShard,
    ShadowOval,

    // Row 4: Active Billboard Props (16x16)
    PropBonePile,
    PropRelicPickup,
    PropCursedAltar,
    PropMoltenBell,

    // Row 6: Element Pips & Micro Icons (8x8)
    PipFire,
    PipIce,
    PipShock,
    PipShield,
    StatusWet,
    StatusBurn,
    StatusFrozen,
    IconCrown,

    // Row 11 (y = 176): Magicka-style 3D gothic dungeon architectural tiles (16x16)
    CarpetMid,
    CarpetEdge,
    FloorTrim,
    FloorMoss,
    FloorOssuary,
    FloorConduit,
    BannerCrimson,
    BannerViolet,
    PillarStone,
    SarcophagusTop,

    // Row 12 (y = 192): Bright, cheerful, un-dingy Outdoor Biome tiles (16x16)
    FloorMeadow,
    FloorMeadowFlower,
    FloorAutumn,
    FloorAutumnLeaves,
    FloorDesert,
    FloorDesertDune,
    FloorTundra,
    FloorTundraSnow,
    OutdoorWallTop,
    OutdoorWallSide,
}

impl SpriteId {
    /// Pixel rect `(x, y, w, h)` in the 256x256 atlas.
    pub fn pixel_rect(self) -> (u32, u32, u32, u32) {
        match self {
            // Row 0
            Self::Floor0 => (0, 0, 16, 16),
            Self::Floor1 => (16, 0, 16, 16),
            Self::Floor2 => (32, 0, 16, 16),
            Self::Wall => (48, 0, 16, 16),
            Self::WallTop => (64, 0, 16, 16),
            Self::CrackedWall => (80, 0, 16, 16),
            Self::Water => (96, 0, 16, 16),
            Self::Pit => (112, 0, 16, 16),
            Self::DoorOpen => (128, 0, 16, 16),
            Self::PortcullisClosed => (144, 0, 16, 16),
            Self::PortcullisOpen => (160, 0, 16, 16),
            Self::PressurePlateUp => (176, 0, 16, 16),
            Self::PressurePlateDown => (192, 0, 16, 16),
            Self::SummonCircle => (208, 0, 16, 16),
            Self::PrismPedestal => (224, 0, 16, 16),
            Self::BeamSensor => (240, 0, 16, 16),

            // Row 1
            Self::RelicPedestal => (0, 16, 16, 16),
            Self::CursedAltarTile => (16, 16, 16, 16),
            Self::OverlayIce => (32, 16, 16, 16),
            Self::OverlayFire0 => (48, 16, 16, 16),
            Self::OverlayFire1 => (64, 16, 16, 16),
            Self::OverlayOil => (80, 16, 16, 16),
            Self::OverlaySteam0 => (96, 16, 16, 16),
            Self::OverlaySteam1 => (112, 16, 16, 16),
            Self::OverlayElectric0 => (128, 16, 16, 16),
            Self::OverlayElectric1 => (144, 16, 16, 16),
            Self::OverlayGlassShards => (160, 16, 16, 16),
            Self::WhitePixel => (176, 16, 16, 16),
            Self::SoftCircle => (192, 16, 16, 16),
            Self::RingCircle => (208, 16, 16, 16),
            Self::SoftGlow => (224, 16, 16, 16),
            Self::SparkStar => (240, 16, 16, 16),

            // Row 2: Projectiles & Shadow
            Self::ProjFireball => (128, 32, 16, 16),
            Self::ProjIcicle => (144, 32, 16, 16),
            Self::ProjStormShard => (176, 32, 16, 16),
            Self::ProjOilPot => (192, 32, 16, 16),
            Self::ProjLichOrb => (208, 32, 16, 16),
            Self::ProjGlassShard => (224, 32, 16, 16),
            Self::ShadowOval => (224, 48, 16, 16),

            // Row 4: Active Billboard Props
            Self::PropBonePile => (112, 64, 16, 16),
            Self::PropRelicPickup => (192, 64, 16, 16),
            Self::PropCursedAltar => (208, 64, 16, 16),
            Self::PropMoltenBell => (224, 64, 16, 16),

            // Row 6 (8x8 icons at y=96)
            Self::PipFire => (0, 96, 8, 8),
            Self::PipIce => (8, 96, 8, 8),
            Self::PipShock => (16, 96, 8, 8),
            Self::PipShield => (24, 96, 8, 8),
            Self::StatusWet => (32, 96, 8, 8),
            Self::StatusBurn => (40, 96, 8, 8),
            Self::StatusFrozen => (48, 96, 8, 8),
            Self::IconCrown => (56, 96, 8, 8),

            // Row 11 (y = 176): Magicka-style architectural floor, banner & column tiles
            Self::CarpetMid => (0, 176, 16, 16),
            Self::CarpetEdge => (16, 176, 16, 16),
            Self::FloorTrim => (32, 176, 16, 16),
            Self::FloorMoss => (48, 176, 16, 16),
            Self::FloorOssuary => (64, 176, 16, 16),
            Self::FloorConduit => (80, 176, 16, 16),
            Self::BannerCrimson => (96, 176, 16, 16),
            Self::BannerViolet => (112, 176, 16, 16),
            Self::PillarStone => (128, 176, 16, 16),
            Self::SarcophagusTop => (144, 176, 16, 16),

            // Row 12 (y = 192): Bright Outdoor Biome tiles (completely free row!)
            Self::FloorMeadow => (0, 192, 16, 16),
            Self::FloorMeadowFlower => (16, 192, 16, 16),
            Self::FloorAutumn => (32, 192, 16, 16),
            Self::FloorAutumnLeaves => (48, 192, 16, 16),
            Self::FloorDesert => (64, 192, 16, 16),
            Self::FloorDesertDune => (80, 192, 16, 16),
            Self::FloorTundra => (96, 192, 16, 16),
            Self::FloorTundraSnow => (112, 192, 16, 16),
            Self::OutdoorWallTop => (128, 192, 16, 16),
            Self::OutdoorWallSide => (144, 192, 16, 16),
        }
    }

    /// Normalized `[u0, v0, u1, v1]` UV rect in `[0, 1]`.
    #[inline]
    pub fn uv_rect(self) -> [f32; 4] {
        let (x, y, w, h) = self.pixel_rect();
        rect_to_uv(x, y, w, h)
    }
}

#[inline]
fn rect_to_uv(x: u32, y: u32, w: u32, h: u32) -> [f32; 4] {
    let s = ATLAS_SIZE as f32;
    let eps = 0.002 / s;
    [
        (x as f32) / s + eps,
        (y as f32) / s + eps,
        ((x + w) as f32) / s - eps,
        ((y + h) as f32) / s - eps,
    ]
}

const FONT_CHARS: &[char] = &[
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
    'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
    '6', '7', '8', '9', '!', '-', '/', '.', '?', ' ', ':', '+', '(', ')', '\'', ',',
    '%', '*',
];

/// Compile-time O(1) ASCII (0x20..=0x7F) -> `FONT_CHARS` index lookup table.
const FONT_SPACE_IDX: u8 = 41;
const FONT_ASCII_LUT: [u8; 96] = {
    let mut lut = [FONT_SPACE_IDX; 96];
    let mut idx = 0usize;
    while idx < FONT_CHARS.len() {
        let b = FONT_CHARS[idx] as u32;
        if b >= 0x20 && b < 0x80 {
            lut[(b - 0x20) as usize] = idx as u8;
            if b >= b'A' as u32 && b <= b'Z' as u32 {
                lut[(b - b'A' as u32 + b'a' as u32 - 0x20) as usize] = idx as u8;
            }
        }
        idx += 1;
    }
    lut
};

/// Returns the `[u0, v0, u1, v1]` UV rect for a 5x7 glyph baked into the atlas at y=128..160.
/// Uses an O(1) const ASCII LUT (zero linear search).
#[inline]
pub fn font_glyph_uv(ch: char) -> [f32; 4] {
    let code = ch as u32;
    let idx = if (0x20..0x80).contains(&code) {
        FONT_ASCII_LUT[(code - 0x20) as usize] as u32
    } else {
        FONT_SPACE_IDX as u32
    };
    let col = idx & 15;
    let row = idx >> 4;
    rect_to_uv(col * 8 + 1, 128 + row * 8, 5, 7)
}

struct Canvas {
    pixels: Vec<u8>,
}

impl Canvas {
    fn new() -> Self {
        Self {
            pixels: vec![0u8; (ATLAS_SIZE * ATLAS_SIZE * 4) as usize],
        }
    }

    #[inline]
    fn set(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= ATLAS_SIZE || y >= ATLAS_SIZE {
            return;
        }
        let idx = ((y * ATLAS_SIZE + x) * 4) as usize;
        self.pixels[idx..idx + 4].copy_from_slice(&rgba);
    }

    fn blit_grid<F>(&mut self, ox: u32, oy: u32, rows: &[&str], palette: F)
    where
        F: Fn(u8) -> [u8; 4],
    {
        for (ry, row) in rows.iter().enumerate() {
            for (rx, b) in row.bytes().enumerate() {
                let col = palette(b);
                if col[3] > 0 {
                    self.set(ox + rx as u32, oy + ry as u32, col);
                }
            }
        }
    }

    fn fill_rect(&mut self, ox: u32, oy: u32, w: u32, h: u32, rgba: [u8; 4]) {
        for dy in 0..h {
            for dx in 0..w {
                self.set(ox + dx, oy + dy, rgba);
            }
        }
    }
}

/// Build the complete 256x256 RGBA8 Midnight Crypt sprite sheet in memory.
pub fn build_atlas() -> Vec<u8> {
    let mut c = Canvas::new();

    paint_tiles(&mut c);
    paint_overlays_and_primitives(&mut c);
    paint_projectiles_and_shadow(&mut c);
    paint_props(&mut c);
    paint_pips_and_icons(&mut c);
    paint_architectural_tiles(&mut c);
    paint_outdoor_tiles(&mut c);
    paint_bitmap_font(&mut c);

    c.pixels
}

fn paint_tiles(c: &mut Canvas) {
    let stone_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [18, 15, 30, 255],   // deep mortar
            b'd' => [28, 24, 46, 255],   // dark slate indigo
            b'm' => [39, 34, 62, 255],   // mid crypt stone
            b'l' => [54, 48, 82, 255],   // lit bevel edge
            b'h' => [72, 65, 104, 255],  // bright top highlight
            b'p' => [62, 42, 74, 255],   // warm plum stone accent
            b'g' => [44, 64, 58, 255],   // subtle moss speck
            b'w' => [22, 46, 76, 255],   // deep water
            b'W' => [32, 74, 114, 255],  // mid water
            b'c' => [68, 146, 186, 255], // water wave highlight
            b'b' => [8, 7, 15, 255],     // abyss void
            b'a' => [255, 168, 62, 255], // warm amber glow
            b'f' => [255, 106, 48, 255], // orange fissure
            b'v' => [178, 96, 255, 255], // arcane violet rune
            b'V' => [102, 54, 156, 255], // dark violet rune
            b'i' => [96, 98, 118, 255],  // iron bar
            b'I' => [146, 152, 174, 255],// iron highlight
            b'r' => [198, 48, 68, 255],  // crimson blood altar
            b'R' => [116, 24, 44, 255],  // dark crimson
            b'y' => [242, 206, 98, 255], // gold trim
            b'Y' => [164, 124, 42, 255], // dark brass
            b'e' => [92, 224, 255, 255], // cyan crystal inlay
            _ => CLEAR,
        }
    };

    let (x, y, _, _) = SpriteId::Floor0.pixel_rect();
    c.blit_grid(x, y, &[
        "klllllllkkllllll",
        "lmmmmmmmdlmmmmmm",
        "lmmdmmmmdlmmmmmm",
        "lmmmmmmmdlmmpmmm",
        "lmmmmmmmdlmmmmmm",
        "lmmmmmmmdlmmdmmm",
        "ddddddddkddddddd",
        "kkkkkkkkkkkkkkkk",
        "llllkklllllllkkd",
        "mmmmdlmmmmmmmdlm",
        "mmmmdlmmmmmmmdlm",
        "mpmmdlmmmdmmmdlm",
        "mmmmdlmmmmmmmdlm",
        "mmmmdlmmmmmmmdlm",
        "ddddkddddddddkdd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::Floor1.pixel_rect();
    c.blit_grid(x, y, &[
        "klllllllkkllllll",
        "lmmmmmmmdlmmmmmm",
        "lmmkmmmmdlmmgmmm",
        "lmmmkmmmdlmmmmmm",
        "lmmkmmmmdlmmmmmm",
        "lmmmmmmmdlmmpmmm",
        "ddddddddkddddddd",
        "kkkkkkkkkkkkkkkk",
        "llllkklllllllkkd",
        "mmmmdlmmmmmmmdlm",
        "mggmdlmmkmmmmdlm",
        "mmmmdlmkmmmmmdlm",
        "mmmmdlmmkmmmmdlm",
        "mmmmdlmmmmmmmdlm",
        "ddddkddddddddkdd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::Floor2.pixel_rect();
    c.blit_grid(x, y, &[
        "kllllllllllllllk",
        "lmmmmmmmmmmmmmmd",
        "lmddddddddddddmd",
        "lmdlllllllllldmd",
        "lmdlmmmmmmmmddmd",
        "lmdlmpmmmmpmddmd",
        "lmdlmmmmmmmmddmd",
        "lmdlmmmddmmmddmd",
        "lmdlmmmddmmmddmd",
        "lmdlmmmmmmmmddmd",
        "lmdlmpmmmmpmddmd",
        "lmdlmmmmmmmmddmd",
        "lmdlddddddddddmd",
        "lmddddddddddddmd",
        "lddddddddddddddd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::Wall.pixel_rect();
    c.blit_grid(x, y, &[
        "hhhhhhhhhhhhhhhh",
        "lppplllllpppllll",
        "lppplllllpppllll",
        "llppplllllppplll",
        "llllllllllllllll",
        "kkkkkkkkkkkkkkkk",
        "lmmmmmmdlmmmmmmd",
        "lmmpmmmdlmmmmmmd",
        "lmmmmmmdlmmpmmmd",
        "ddddddddkddddddd",
        "kkkkkkkkkkkkkkkk",
        "mmmmdlmmmmmmmdlm",
        "mmmmdlmmpmmmmdlm",
        "ddddkddddddddkdd",
        "kkkkkkkkkkkkkkkk",
        "dddddddddddddddd",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::WallTop.pixel_rect();
    c.blit_grid(x, y, &[
        "dddddddddddddddd",
        "dppmmmmmmmmppddd",
        "dpmmmmmmmmmmpddd",
        "dmmmmpmmmmmmmddd",
        "dmmmmmmmmmmmmddd",
        "dmmmdmmmmmmmmddd",
        "dmmmmmmmdmmmmddd",
        "dmmmmmmmmmmmmddd",
        "dmmpmmmmmmmpmddd",
        "dmmmmmmmmmmmmddd",
        "dmmmmmdmmmmmmddd",
        "dmmmmmmmmmmmmddd",
        "dpmmmmmmmmmmpddd",
        "dppmmmmmmmmppddd",
        "dddddddddddddddd",
        "dkdddddkdddddkdd",
    ], stone_pal);

    // Weathered fractured masonry wall with crisp branching cracks & subtle warm ember seams
    let cracked_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [96, 98, 94, 255],
            b'd' => [144, 148, 140, 255],
            b'm' => [178, 182, 174, 255],
            b'l' => [206, 210, 202, 255],
            b'h' => [226, 230, 222, 255],
            b'v' => [54, 46, 42, 255],    // crisp dark fractured stone fissure
            b'f' => [216, 112, 34, 255],  // subtle warm amber glow deep inside crack
            b'a' => [246, 188, 76, 255],  // faint golden fracture glint
            _ => [178, 182, 174, 255],
        }
    };
    let (x, y, _, _) = SpriteId::CrackedWall.pixel_rect();
    c.blit_grid(x, y, &[
        "hhhhhhhhhhhhhhhh",
        "lllllllvllllllll",
        "mmmmmmvfmmmmmmmm",
        "mmmmmvfmmmmmmmmm",
        "dddddvvddddddddd",
        "kkkkvafkkkkkkkkk",
        "llmmmvmmmmmvllll",
        "mmmmvafmmmvmmmmm",
        "mmmmmvvmmvfmmmmm",
        "ddddmmvfvvdddddd",
        "kkkkkkvafkkkkkkk",
        "llmmmmmvmmmmllll",
        "mmmmmmvfmmmmmmmm",
        "ddddmvvmmmmddddd",
        "kkkkvkkkkkkkkkkk",
        "dddddddddddddddd",
    ], cracked_pal);

    let (x, y, _, _) = SpriteId::Water.pixel_rect();
    c.blit_grid(x, y, &[
        "dddddddddddddddd",
        "dwwwwwwwwwwwwwwd",
        "dwWWwwwwwwwWWwwd",
        "dwwccWWWWwwwWWwd",
        "dwwwwwwwwwwwwwwd",
        "dwwwwwWWwwwwwwwd",
        "dwwwwWWccWWwwwwd",
        "dwwwwwwwwwwwwwwd",
        "dwwwWWwwwwwwwWWd",
        "dwwWWwwwwwwwccwd",
        "dwwwwwwwwwwwwwwd",
        "dwwwwwwWWwwwwwwd",
        "dwwwwWWccWwwwwwd",
        "dwwwwwwwwwwwwwwd",
        "dwwwwwwwwwwwwwwd",
        "dddddddddddddddd",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::Pit.pixel_rect();
    c.blit_grid(x, y, &[
        "llllkkllllkkllll",
        "dddddddddddddddd",
        "dkkbbbbbbbbbbkkd",
        "dkbbbbbbbbbbbbkd",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "kbbbbbbbbbbbbbbk",
        "dkbbbbbbbbbbbbkd",
        "dkkbbbbbbbbbbkkd",
        "dkkkkkkkkkkkkkkd",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::DoorOpen.pixel_rect();
    c.blit_grid(x, y, &[
        "llkkkkkkkkkkkkll",
        "lpkllllllllllkpl",
        "lpklmmmmmmmmklpl",
        "lpklmmdmmmdmklpl",
        "lpklmmmmmmmmklpl",
        "lpklmmYyyYmmklpl",
        "lpklmmyVVymmklpl",
        "lpklmmYyyYmmklpl",
        "lpklmmmmmmmmklpl",
        "lpklmmdmmmdmklpl",
        "lpklmmmmmmmmklpl",
        "lpklmmmmmmmmklpl",
        "lpkddddddddddkpl",
        "llkkkkkkkkkkkkll",
        "dddddddddddddddd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::PortcullisClosed.pixel_rect();
    c.blit_grid(x, y, &[
        "hhhhhhhhhhhhhhhh",
        "kIIIIIIIIIIIIIIk",
        "kiIkiIkiIkiIkiIk",
        "kiIkiIkiIkiIkiIk",
        "kIIIIIIIIIIIIIIk",
        "kiIkiIkiIkiIkiIk",
        "kiIkiIkiIkiIkiIk",
        "kiIkiIkiIkiIkiIk",
        "kIIIIIIIIIIIIIIk",
        "kiIkiIkiIkiIkiIk",
        "kiIkiIkiIkiIkiIk",
        "kiIkiIkiIkiIkiIk",
        "kIIIIIIIIIIIIIIk",
        "kiIkiIkiIkiIkiIk",
        "kbbkbbkbbkbbkbbk",
        "dddddddddddddddd",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::PortcullisOpen.pixel_rect();
    c.blit_grid(x, y, &[
        "kIIIIIIIIIIIIIIk",
        "kiIkiIkiIkiIkiIk",
        "kIkkIkkIkkIkkIkk",
        "klmmmmmmmmmmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmdmmmmmdmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmdmmmmmdmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmmmmmmmmmmmkl",
        "klmmmmmmmmmmmmkl",
        "kddddddddddddddk",
        "kkkkkkkkkkkkkkkk",
        "dddddddddddddddd",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::PressurePlateUp.pixel_rect();
    c.blit_grid(x, y, &[
        "kllllllllllllllk",
        "lmmmmmmmmmmmmmmd",
        "lmkkkkkkkkkkkkmd",
        "lmkhhhhhhhhhhkmd",
        "lmkhllllllllhkmd",
        "lmkhlmmmmmmlhkmd",
        "lmkhlmVmmVmlhkmd",
        "lmkhlmmmmmmlhkmd",
        "lmkhlmmmmmmlhkmd",
        "lmkhlmVmmVmlhkmd",
        "lmkhlmmmmmmlhkmd",
        "lmkhddddddddhkmd",
        "lmkddddddddddkmd",
        "lmkkkkkkkkkkkkmd",
        "lddddddddddddddd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::PressurePlateDown.pixel_rect();
    c.blit_grid(x, y, &[
        "kllllllllllllllk",
        "lmmmmmmmmmmmmmmd",
        "lmkkkkkkkkkkkkmd",
        "lmkddddddddddkmd",
        "lmkdvvvvvvvvdkmd",
        "lmkdvmmmmmmvdkmd",
        "lmkdvmammamvdkmd",
        "lmkdvmaaaamvdkmd",
        "lmkdvmaaaamvdkmd",
        "lmkdvmammamvdkmd",
        "lmkdvmmmmmmvdkmd",
        "lmkdvvvvvvvvdkmd",
        "lmkddddddddddkmd",
        "lmkkkkkkkkkkkkmd",
        "lddddddddddddddd",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::SummonCircle.pixel_rect();
    c.blit_grid(x, y, &[
        "kmmmmvvvvvvmmmmk",
        "mmmvvVmmmmVvvmmm",
        "mmvVmmmaammmVvmm",
        "mvVmmmaVVammmVvm",
        "mvmmmaVmmVammmvm",
        "vVmmaVmvvmVammVv",
        "vmmmaVvaavVammmv",
        "vmmVmvvaavvmVmmv",
        "vmmVmvvaavvmVmmv",
        "vmmmaVvaavVammmv",
        "vVmmaVmvvmVammVv",
        "mvmmmaVmmVammmvm",
        "mvVmmmaVVammmVvm",
        "mmvVmmmaammmVvmm",
        "mmmvvVmmmmVvvmmm",
        "kmmmmvvvvvvmmmmk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::PrismPedestal.pixel_rect();
    c.blit_grid(x, y, &[
        "kmmmkllllllkmmmk",
        "mmmkhllllllhkmmm",
        "mmkhllmmmmllhkmm",
        "mkhllmeeeemllhkm",
        "khlmmeWWWWemmlhk",
        "khlmmeWccWemmlhk",
        "khlmmeWccWemmlhk",
        "khlmmeWWWWemmlhk",
        "khlmmmeeeemmmlhk",
        "khlmmmmmmmmmmlhk",
        "kdlmmmmmmmmmmldk",
        "mkdllmmmmmmlldkm",
        "mmkddddddddddkmm",
        "mmmkddddddddkmmm",
        "kmmmkkkkkkkkmmmk",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::BeamSensor.pixel_rect();
    c.blit_grid(x, y, &[
        "kmmmmmmmmmmmmmmk",
        "mmmkkYYYYYYkkmmm",
        "mmkYYyyyyyyYYkmm",
        "mkYyykkkkkkYyYkm",
        "mkYykbbbbbbkYykm",
        "kYykbbbaabbbkYyk",
        "kYykbbaaaaabkYyk",
        "kYykbbaaaaabkYyk",
        "kYykbbbaabbbkYyk",
        "mkYykbbbbbbkYykm",
        "mkYyykkkkkkYyYkm",
        "mmkYYyyyyyyYYkmm",
        "mmmkkYYYYYYkkmmm",
        "mmmmddddddddmmmm",
        "kmmmmmmmmmmmmmmk",
        "kkkkkkkkkkkkkkkk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::RelicPedestal.pixel_rect();
    c.blit_grid(x, y, &[
        "kmmmmmmmmmmmmmmk",
        "mmkYYYYYYYYYYkmm",
        "mkYyyyyyyyyyyYkm",
        "mkYyVVVVVVVVyYkm",
        "mkYyVvvvvvvVyYkm",
        "mkYyVvmmmmvVyYkm",
        "mkYyVvmaymvVyYkm",
        "mkYyVvmyymvVyYkm",
        "mkYyVvmyymvVyYkm",
        "mkYyVvmaymvVyYkm",
        "mkYyVvmmmmvVyYkm",
        "mkYyVvvvvvvVyYkm",
        "mkYyVVVVVVVVyYkm",
        "mkYyyyyyyyyyyYkm",
        "mmkYYYYYYYYYYkmm",
        "kmmmmmmmmmmmmmmk",
    ], stone_pal);

    let (x, y, _, _) = SpriteId::CursedAltarTile.pixel_rect();
    c.blit_grid(x, y, &[
        "kddddddddddddddk",
        "ddRRddddddddRRdd",
        "dRrRdkkkkkkdRrRd",
        "ddRdkbbRRbbkdRdd",
        "dddkbRrrrrRbdkdd",
        "ddkbRrbbbbRrkbdd",
        "ddkbrbbrrbbrkbdd",
        "ddkbrbrrrrbrkbdd",
        "ddkbrbrrrrbrkbdd",
        "ddkbrbbrrbbrkbdd",
        "ddkbRrbbbbRrkbdd",
        "dddkbRrrrrRbdkdd",
        "ddRdkbbRRbbkdRdd",
        "dRrRdkkkkkkdRrRd",
        "ddRRddddddddRRdd",
        "kddddddddddddddk",
    ], stone_pal);
}

fn paint_overlays_and_primitives(c: &mut Canvas) {
    let ov_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'c' => [72, 208, 248, 175],
            b'C' => [146, 238, 255, 210],
            b'w' => [232, 252, 255, 240],
            b'b' => [42, 134, 186, 150],
            b'r' => [216, 48, 28, 220],
            b'o' => [255, 118, 36, 235],
            b'y' => [255, 212, 68, 250],
            b'W' => [255, 250, 215, 255],
            b'k' => [14, 10, 22, 220],
            b'd' => [28, 20, 44, 215],
            b'p' => [68, 42, 102, 200],
            b't' => [44, 92, 108, 195],
            b's' => [175, 196, 218, 110],
            b'S' => [216, 232, 248, 165],
            b'h' => [242, 248, 255, 205],
            b'e' => [255, 236, 72, 245],
            b'E' => [102, 236, 255, 230],
            b'z' => [255, 255, 240, 255],
            b'g' => [118, 236, 255, 235],
            b'G' => [236, 250, 255, 255],
            b'm' => [226, 128, 255, 225],
            b'v' => [98, 128, 228, 210],
            _ => CLEAR,
        }
    };

    let (x, y, _, _) = SpriteId::OverlayIce.pixel_rect();
    c.blit_grid(x, y, &[
        ".bbbbbbbbbbbbbb.",
        "bccccccccwcccccb",
        "bcCcccccwccccCcb",
        "bccCcccwccccCccb",
        "bcccCccccccCcccb",
        "bccccccccccccccb",
        "bcwccccccwcccccb",
        "bccccccccwcccccb",
        "bccccCcccwCccccb",
        "bcccCccccccCcccb",
        "bccccccccccccccb",
        "bccccccwcccccccb",
        "bcCcccwcccccwccb",
        "bccCcwccccccCccb",
        "bccccccccccccccb",
        ".bbbbbbbbbbbbbb.",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayFire0.pixel_rect();
    c.blit_grid(x, y, &[
        "....o.......o...",
        "...oy.......yo..",
        "...oy...o...yo..",
        "..roy..oy..yor..",
        "..roy..oyy.yor..",
        ".rroyy.oyy.yyor.",
        ".rroyyoyWyyyorr.",
        "..royWyWWyWyor..",
        "..rroWWWWWorr...",
        ".o..roWWWWor..o.",
        ".yo.rroWWorr.oy.",
        "roy..rroorr..yor",
        "royy.rrrrrr.yyor",
        "rroWyyrrrrryWorr",
        ".rroWWyyyyWWorr.",
        "..rrrrrrrrrrrr..",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayFire1.pixel_rect();
    c.blit_grid(x, y, &[
        ".......o........",
        "..o...oy....o...",
        "..yo..oyy..yo...",
        ".ryo..oyy..yor..",
        ".ryyo.oWyy.yyor.",
        "..ryyoWWyyryor..",
        ".o.royWWWyor..o.",
        "oy.rroWWWWor.oy.",
        "oyy.roWWWWor.yyo",
        "royyrroWWorryyor",
        "rroWyyrroorryWrr",
        ".rroWWyrrryWWor.",
        "..rroWWWWWWWor..",
        ".rroWWyyyyWWorr.",
        "..rrrooooooorr..",
        "...rrrrrrrrrr...",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayOil.pixel_rect();
    c.blit_grid(x, y, &[
        "....dddddddd....",
        "..ddkkkkkkkkdd..",
        ".dkkkkkppkkkkkd.",
        ".dkkkppkkttkkkd.",
        "dkkkpkkkkkttkkkd",
        "dkkkkkkkkkkkkkkd",
        "dkkttkkkkkkkkkkd",
        "dkkktkkkkkppkkkd",
        "dkkkkkkkkkpkkkkd",
        "dkkkkkkkkppkkkkd",
        "dkkkppkkkkkkkkkd",
        "dkkkpkkkttkkkkkd",
        ".dkkkkkkttkkkkd.",
        ".dkkkkkkkkkkkkd.",
        "..ddkkkkkkkkdd..",
        "....dddddddd....",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlaySteam0.pixel_rect();
    c.blit_grid(x, y, &[
        "....sss.........",
        "...sSSSs....ss..",
        "..sShhSSs..sSSs.",
        "..sSSSSSs.sShSSs",
        "...sSSss..sSSSSs",
        "....ss....ssSSs.",
        ".sss.......sss..",
        "sSSSs...ssss....",
        "sShSSs.sSSSSs...",
        "sSSSSssShhhSSs..",
        ".sSSSs.sSSSSSs..",
        "..sss...sSSSs...",
        ".....sss.sss....",
        "....sSSSs.......",
        "....sShSSs......",
        ".....ssss.......",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlaySteam1.pixel_rect();
    c.blit_grid(x, y, &[
        "........sss.....",
        "..ss...sSSSs....",
        ".sSSs..sShSSs...",
        "sShSSs.sSSSSs...",
        "sSSSSs..sSSs....",
        ".sSSs....ss..ss.",
        "..ss........sSSs",
        "....ssss...sShSs",
        "...sSSSSs..sSSSs",
        "..sShhhSSs..sss.",
        "..sSSSSSs.......",
        "...sSSSs..sss...",
        "....sss..sSSSs..",
        "..sss....sShSSs.",
        ".sSSSs....ssss..",
        "..sss...........",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayElectric0.pixel_rect();
    c.blit_grid(x, y, &[
        "..E.............",
        "...Ee......E....",
        "....ez....eE....",
        ".....ze..ze.....",
        "....ez...e......",
        "...ze....Ee.....",
        "....ez....ze....",
        ".....eE....ez...",
        "..E..ze.....eE..",
        "...eEz.......ze.",
        "....ze..E.....E.",
        ".....e.Ez.......",
        "....ze.z........",
        "...Ee..eE.......",
        "..E.....ze......",
        ".........E......",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayElectric1.pixel_rect();
    c.blit_grid(x, y, &[
        "...........E....",
        "....E.....eE....",
        "...Ez....ze.....",
        "....e...ze......",
        "....ze..eE......",
        ".....ez..ze.....",
        "......eE..e.....",
        ".E....ze...Ez...",
        "..Ee..e.....e...",
        "...ze.......Ee..",
        "....eE..E....z..",
        ".....ze.eE......",
        "....ez...ze.....",
        "...Ee.....eE....",
        "...........z....",
        "................",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::OverlayGlassShards.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "..G.............",
        "..gG......m.....",
        "...vg....mg.....",
        "........Gmv.....",
        ".............G..",
        "....G.......Gg..",
        "...Gg......gv...",
        "..vg....G.......",
        ".......Gg.......",
        "......gmv.......",
        "..m.........G...",
        ".mgG.......Gg...",
        ".vg.......gv....",
        "................",
        "................",
    ], ov_pal);

    let (x, y, _, _) = SpriteId::WhitePixel.pixel_rect();
    c.fill_rect(x, y, 16, 16, [255, 255, 255, 255]);

    let (x, y, _, _) = SpriteId::SoftCircle.pixel_rect();
    for dy in 0..16 {
        for dx in 0..16 {
            let fx = dx as f32 - 7.5;
            let fy = dy as f32 - 7.5;
            let d = (fx * fx + fy * fy).sqrt();
            if d <= 6.8 {
                c.set(x + dx, y + dy, [255, 255, 255, 255]);
            }
        }
    }

    let (x, y, _, _) = SpriteId::RingCircle.pixel_rect();
    for dy in 0..16 {
        for dx in 0..16 {
            let fx = dx as f32 - 7.5;
            let fy = dy as f32 - 7.5;
            let d = (fx * fx + fy * fy).sqrt();
            if (5.6..=7.4).contains(&d) {
                c.set(x + dx, y + dy, [255, 255, 255, 255]);
            }
        }
    }

    let (x, y, _, _) = SpriteId::SoftGlow.pixel_rect();
    for dy in 0..16 {
        for dx in 0..16 {
            let fx = dx as f32 - 7.5;
            let fy = dy as f32 - 7.5;
            let d = (fx * fx + fy * fy).sqrt();
            let a = if d < 2.5 {
                235
            } else if d < 4.5 {
                145
            } else if d < 6.2 {
                72
            } else if d < 7.5 {
                28
            } else {
                0
            };
            if a > 0 {
                c.set(x + dx, y + dy, [255, 255, 255, a]);
            }
        }
    }

    let (x, y, _, _) = SpriteId::SparkStar.pixel_rect();
    c.blit_grid(x, y, &[
        ".......w........",
        ".......w........",
        ".......w........",
        "...w...w...w....",
        "....w..w..w.....",
        ".....w.w.w......",
        "......www.......",
        "wwwwwwwwwwwwwwww",
        "......www.......",
        ".....w.w.w......",
        "....w..w..w.....",
        "...w...w...w....",
        ".......w........",
        ".......w........",
        ".......w........",
        "................",
    ], |ch| if ch == b'w' { [255, 255, 255, 255] } else { CLEAR });
}

fn paint_projectiles_and_shadow(c: &mut Canvas) {
    let proj_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [14, 11, 24, 255],
            b'b' => [6, 5, 12, 255],
            b'G' => [240, 252, 255, 255],
            b'y' => [250, 206, 82, 255],
            b'i' => [236, 228, 208, 255],
            b'c' => [74, 212, 248, 205],
            b'C' => [158, 242, 255, 230],
            b'z' => [236, 252, 255, 250],
            b'u' => [42, 126, 178, 215],
            b'r' => [216, 46, 28, 255],
            b'o' => [255, 122, 38, 255],
            b'v' => [182, 92, 255, 255],
            b'V' => [98, 42, 156, 255],
            b'n' => [58, 236, 134, 255],
            b't' => [102, 72, 52, 255],
            _ => CLEAR,
        }
    };

    // (8,2) ProjFireball
    let (x, y, _, _) = SpriteId::ProjFireball.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "......r.........",
        "....rroor.......",
        "...rooooor......",
        "..rooyyyoor.....",
        "..royyGGyor.....",
        "..royGGGGyor....",
        "..royyGGyyor....",
        "..rooyyyyoor....",
        "...roooooor.....",
        "....rroorr......",
        "......rr........",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);

    // (9,2) ProjIcicle (pointing right +X for rotation along velocity)
    let (x, y, _, _) = SpriteId::ProjIcicle.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        "................",
        "................",
        "......uu........",
        "....uuzzCCuu....",
        "..uuzzzzCCCCCu..",
        ".uCzzzzzCCCCCCz.",
        "..uucCCCCCCCCu..",
        "....uuCCCCuu....",
        "......uu........",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);

    // (11,2) ProjStormShard (pointing right +X)
    let (x, y, _, _) = SpriteId::ProjStormShard.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        "................",
        ".......CC.......",
        ".....CCyyCC.....",
        "...CCyyGGyyCC...",
        "..CyyGGGGGGyyG..",
        "...CCyyGGyyCC...",
        ".....CCyyCC.....",
        ".......CC.......",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);

    // (12,2) ProjOilPot
    let (x, y, _, _) = SpriteId::ProjOilPot.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "......kkkk......",
        ".....kiiiik.....",
        "......kttk......",
        "....kkttttkk....",
        "...kttbbbbttk...",
        "..kttbbbbbbttk..",
        "..kttbbppbbttk..",
        "..kttbbbbbbttk..",
        "...kttbbbbttk...",
        "....kkttttkk....",
        "......kkkk......",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);

    // (13,2) ProjLichOrb
    let (x, y, _, _) = SpriteId::ProjLichOrb.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        ".....kVVVk......",
        "...kVVvvvVVk....",
        "..kVvnnnnnvVk...",
        "..kVnnGGGnnVk...",
        "..kVnGGGGGnVk...",
        "..kVnnGGGnnVk...",
        "..kVvnnnnnvVk...",
        "...kVVvvvVVk....",
        ".....kVVVk......",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);

    // (14,2) ProjGlassShard (pointing right +X)
    let (x, y, _, _) = SpriteId::ProjGlassShard.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        "................",
        "................",
        ".....kCk........",
        "...kCGGGvvkk....",
        "..kCGGGGGGGzk...",
        "...kCGGvvCkk....",
        ".....kvk........",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], proj_pal);


    // (14,3) ShadowOval: EXACTLY centered dark ground contact shadow (no offset drift!)
    let (x, y, _, _) = SpriteId::ShadowOval.pixel_rect();
    for dy in 0..16 {
        for dx in 0..16 {
            let fx = (dx as f32 - 7.5) / 6.8;
            let fy = (dy as f32 - 7.5) / 5.6;
            let d = fx * fx + fy * fy;
            if d <= 1.0 {
                let alpha = if d <= 0.42 {
                    220
                } else if d <= 0.72 {
                    150
                } else {
                    72
                };
                c.set(x + dx, y + dy, [6, 4, 14, alpha]);
            }
        }
    }
}


fn paint_props(c: &mut Canvas) {
    let prop_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [14, 11, 24, 255],
            b'd' => [54, 52, 74, 255],    // stone shadow
            b'm' => [92, 88, 114, 255],   // stone mid
            b'l' => [136, 132, 162, 255], // stone highlight
            b'h' => [186, 184, 208, 255], // stone top glint
            b't' => [118, 74, 44, 255],   // oak barrel
            b'T' => [76, 44, 26, 255],    // dark oak
            b'i' => [102, 108, 128, 255], // iron band / sconce
            b'I' => [164, 172, 196, 255], // iron highlight
            b'b' => [18, 14, 28, 255],    // oil drop / dark void
            b'c' => [78, 224, 255, 255],  // crystal cyan
            b'C' => [176, 246, 255, 255], // crystal bright
            b'z' => [246, 254, 255, 255], // pure diamond glint
            b'u' => [46, 124, 188, 255],  // crystal deep blue
            b'p' => [226, 124, 255, 255], // prism magenta sheen
            b'v' => [164, 84, 248, 255],  // monolith violet
            b'V' => [88, 42, 148, 255],   // dark monolith violet
            b'w' => [234, 228, 212, 255], // bone white
            b'W' => [168, 158, 144, 255], // bone shade
            b'r' => [224, 48, 44, 255],   // fire / crimson
            b'o' => [255, 132, 36, 255],  // molten orange
            b'y' => [255, 218, 72, 255],  // torch gold
            b'Y' => [176, 132, 38, 255],  // brass
            _ => CLEAR,
        }
    };

    // (7,4) PropBonePile: skull & crossed femurs
    let (x, y, _, _) = SpriteId::PropBonePile.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        ".....kkkkkk.....",
        "....kwwwwwwk....",
        "...kwwwwwwwwk...",
        "...kwwkwwkwwk...",
        "...kwwwwkwwwk...",
        "..kkWwwwwwwWkk..",
        ".kwwkWWkwWWkwwk.",
        ".kWWwwkkkkwwWWk.",
        "..kkWWwwwwWWkk..",
        ".kwwWWwwwwWWwwk.",
        ".kWWkWWWWWWkWWk.",
        "..kk.kkkkkk.kk..",
        "................",
        "................",
    ], prop_pal);

    // (12,4) PropRelicPickup: floating golden-violet mystic chalice/orb
    let (x, y, _, _) = SpriteId::PropRelicPickup.pixel_rect();
    c.blit_grid(x, y, &[
        ".......z........",
        ".....kkykk......",
        "....kyvvvyk.....",
        "...kyvzzvvyk....",
        "...kyvzzvvyk....",
        "...kyvvvvvyk....",
        "....kYvvvYk.....",
        ".....kYYYk......",
        "....kYYYYYk.....",
        ".....kkYkk......",
        "......kYk.......",
        "....kkYYYkk.....",
        "...kYYYYYYYk....",
        "....kkkkkkk.....",
        "................",
        "................",
    ], prop_pal);

    // (13,4) PropCursedAltar: horned skull pedestal with crimson offering bowl
    let (x, y, _, _) = SpriteId::PropCursedAltar.pixel_rect();
    c.blit_grid(x, y, &[
        "..k..........k..",
        ".kwk.rrrrrr.kwk.",
        "..kwkrrrrrrkwk..",
        "...kkrrrrrrkk...",
        "...kddddddddk...",
        "....kddwwddk....",
        "....kdwwwwdk....",
        "....kdwkkwdk....",
        "....kdwwwwdk....",
        "...kddmddmddk...",
        "...kddddddddk...",
        "..kddmmmmmmddk..",
        "..kddddddddddk..",
        ".kddddddddddddk.",
        "..kkkkkkkkkkkk..",
        "................",
    ], prop_pal);

    // (14,4) PropMoltenBell: glowing forged white-hot amber bell
    let (x, y, _, _) = SpriteId::PropMoltenBell.pixel_rect();
    c.blit_grid(x, y, &[
        "......kkkk......",
        ".....koooook....",
        "....koyyyyok....",
        "...koyzzzzook...",
        "...koyzzyyook...",
        "..koyzyyyyoook..",
        "..koyyyyyooork..",
        "..koyyyyoooorrk.",
        "..kooooooorrrk..",
        ".koyyyyyoooorrk.",
        ".krrrrrrrrrrrrk.",
        "..kkkkkoookkkk..",
        "......kzzk......",
        ".......kk.......",
        "................",
        "................",
    ], prop_pal);

}

fn paint_pips_and_icons(c: &mut Canvas) {
    let icon_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [12, 9, 22, 255],
            b'r' => [226, 52, 34, 255],
            b'o' => [255, 122, 38, 255],
            b'y' => [255, 228, 72, 255],
            b'w' => [252, 252, 255, 255],
            b'c' => [88, 224, 255, 255],
            b'u' => [46, 134, 212, 255],
            b'v' => [194, 108, 255, 255],
            b'V' => [116, 52, 186, 255],
            b'g' => [252, 206, 72, 255],
            _ => CLEAR,
        }
    };

    // PipFire (8x8)
    let (x, y, _, _) = SpriteId::PipFire.pixel_rect();
    c.blit_grid(x, y, &[
        "...kk...",
        "..krok..",
        ".krooyk.",
        ".koywyk.",
        "kroywyok",
        "kroyyyok",
        ".kroook.",
        "..kkkk..",
    ], icon_pal);

    // PipIce (8x8)
    let (x, y, _, _) = SpriteId::PipIce.pixel_rect();
    c.blit_grid(x, y, &[
        "...kk...",
        ".k.kw.k.",
        "..kcwk..",
        "kkcwwckk",
        ".kccwck.",
        "..kcwk..",
        ".k.kw.k.",
        "...kk...",
    ], icon_pal);

    // PipShock (8x8)
    let (x, y, _, _) = SpriteId::PipShock.pixel_rect();
    c.blit_grid(x, y, &[
        "...kkk..",
        "..kyyk..",
        ".kywyk..",
        "kywwyyk.",
        ".kkkyyk.",
        "..kyyk..",
        ".kykk...",
        ".kk.....",
    ], icon_pal);

    // PipShield (8x8)
    let (x, y, _, _) = SpriteId::PipShield.pixel_rect();
    c.blit_grid(x, y, &[
        ".kkkkkk.",
        "kvwwwwvk",
        "kvvvvVVk",
        "kvvwvVVk",
        "kVvvvVVk",
        ".kVvVVk.",
        "..kVVk..",
        "...kk...",
    ], icon_pal);

    // StatusWet (8x8)
    let (x, y, _, _) = SpriteId::StatusWet.pixel_rect();
    c.blit_grid(x, y, &[
        "...kk...",
        "..kcck..",
        ".kcwcck.",
        ".kccuuk.",
        "kccuuuk.",
        "kcuuuuk.",
        ".kkuuk..",
        "...kk...",
    ], icon_pal);

    // StatusBurn (8x8)
    let (x, y, _, _) = SpriteId::StatusBurn.pixel_rect();
    c.blit_grid(x, y, &[
        "...kk...",
        "..kook..",
        ".kooyok.",
        ".koyyok.",
        "kroyyrok",
        ".krrrok.",
        "..kkkk..",
        "........",
    ], icon_pal);

    // StatusFrozen (8x8)
    let (x, y, _, _) = SpriteId::StatusFrozen.pixel_rect();
    c.blit_grid(x, y, &[
        "..kkkk..",
        ".kccwck.",
        "kcwwccck",
        "kcccwcck",
        "kccuucuk",
        ".kuuuuk.",
        "..kkkk..",
        "........",
    ], icon_pal);

    // IconCrown (8x8)
    let (x, y, _, _) = SpriteId::IconCrown.pixel_rect();
    c.blit_grid(x, y, &[
        "........",
        "k..kk..k",
        "kgkggkgk",
        "kggggggk",
        "kgrggrgk",
        "kggggggk",
        ".kkkkkk.",
        "........",
    ], icon_pal);
}

/// Magicka-style gothic dungeon architectural textures (y = 176..192):
/// crimson woven runner carpets, beveled flagstone wall trim, mossy damp stone,
/// bone-inlaid ossuary tiles, arcane conduit tiles, draped crimson/violet wall banners,
/// fluted stone column shafts, and carved gothic sarcophagus lids.
fn paint_architectural_tiles(c: &mut Canvas) {
    let arch_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [18, 14, 30, 255],   // deep mortar/outline
            b'd' => [34, 29, 52, 255],   // dark crypt slate
            b'm' => [54, 48, 76, 255],   // mid slate
            b'l' => [80, 74, 108, 255],  // light beveled flagstone
            b'h' => [116, 110, 146, 255],// crisp stone edge highlight
            // Crimson & gold carpet / banner
            b'R' => [92, 20, 38, 255],   // deep burgundy shade
            b'r' => [146, 30, 52, 255],  // rich royal crimson
            b'p' => [182, 46, 68, 255],  // woven crimson highlight
            b'y' => [234, 186, 68, 255], // royal gold thread
            b'Y' => [156, 114, 34, 255], // antique gold shade
            // Mossy damp slate
            b'g' => [44, 96, 72, 255],   // crypt moss
            b'G' => [72, 136, 98, 255],  // bright damp moss
            b't' => [36, 56, 76, 255],   // damp blue-teal slate
            // Ossuary bone inlay
            b'w' => [198, 190, 176, 255],// inlaid bone
            b'W' => [138, 130, 122, 255],// weathered bone
            b'o' => [26, 20, 38, 255],   // obsidian tile
            // Arcane conduit & violet banner
            b'v' => [98, 48, 152, 255],  // royal violet fabric
            b'V' => [62, 28, 102, 255],  // deep violet fold
            b'a' => [166, 92, 242, 255], // bright arcane lavender
            b'c' => [74, 204, 240, 255], // glowing arcane conduit cyan
            b'C' => [42, 110, 148, 255], // conduit channel shade
            _ => CLEAR,
        }
    };

    // CarpetMid: ornate woven crimson & gold gothic runner
    let (x, y, _, _) = SpriteId::CarpetMid.pixel_rect();
    c.blit_grid(x, y, &[
        "RYyrrprrrprrryYR",
        "RYyrrrrrrrrrryYR",
        "RYyrprrYYrrpryYR",
        "RYyrrrYyyYrrryYR",
        "RYyrrYypPyYrrYUR",
        "RYyrYypPPpyYryYR",
        "RYyYypPyyPpyYyYR",
        "RYyYppYrrYppYyYR",
        "RYyYppYrrYppYyYR",
        "RYyYypPyyPpyYyYR",
        "RYyrYypPPpyYryYR",
        "RYyrrYypPyYrrYUR",
        "RYyrrrYyyYrrryYR",
        "RYyrprrYYrrpryYR",
        "RYyrrrrrrrrrryYR",
        "RYyrrprrrprrryYR",
    ], |ch| match ch {
        b'P' => [202, 58, 78, 255],
        b'U' => [234, 186, 68, 255],
        _ => arch_pal(ch),
    });

    // CarpetEdge: royal crimson carpet end with gold fringe
    let (x, y, _, _) = SpriteId::CarpetEdge.pixel_rect();
    c.blit_grid(x, y, &[
        "dmdmdmdmdmdmdmdm",
        "yYyYyYyYyYyYyYyY",
        "RRRRRRRRRRRRRRRR",
        "RYYYYYYYYYYYYYYR",
        "RYyyyyyyyyyyyyYR",
        "RYrrrrrrrrrrrrYR",
        "RYrprprprprprpYR",
        "RYrrrrYyyYrrrrYR",
        "RYrrrYprrpYrrrYR",
        "RYrrrrYyyYrrrrYR",
        "RYrprprprprprpYR",
        "RYrrrrrrrrrrrrYR",
        "RYyyyyyyyyyyyyYR",
        "RYYYYYYYYYYYYYYR",
        "RRRRRRRRRRRRRRRR",
        "yYyYyYyYyYyYyYyY",
    ], arch_pal);

    // FloorTrim: beveled gothic architectural border flagstone
    let (x, y, _, _) = SpriteId::FloorTrim.pixel_rect();
    c.blit_grid(x, y, &[
        "kkkkkkkkkkkkkkkk",
        "khhhhhhhhhhhhhhk",
        "khlllllllllllllk",
        "khlmmmmmmmmmmldk",
        "khlmddddddddmldk",
        "khlmdmmmmmmmdldk",
        "khlmdmllllmmdldk",
        "khlmdmlmmlmmdldk",
        "khlmdmlmmlmmdldk",
        "khlmdmllllmmdldk",
        "khlmdmmmmmmmdldk",
        "khlmddddddddmldk",
        "khlmmmmmmmmmmldk",
        "khdddddddddddddk",
        "kddddddddddddddk",
        "kkkkkkkkkkkkkkkk",
    ], arch_pal);

    // FloorMoss: damp slate stone with emerald crypt moss flecks
    let (x, y, _, _) = SpriteId::FloorMoss.pixel_rect();
    c.blit_grid(x, y, &[
        "kggGtttktttttttk",
        "gGgtmmtklllllltk",
        "ggttmmtklttmmltk",
        "kttttttklttmmltk",
        "ktmmtttkttmmggtk",
        "ktmmtttkttmgGGtk",
        "kttttttktmmggttk",
        "kkkkkkkkkkkkkkkk",
        "kllllltktmmttttk",
        "klttmmtkttttgGtk",
        "klttmmtklmmggGtk",
        "kttgggtklmmmmttk",
        "ktgGGgtktttttttk",
        "kttggttkttmmtttk",
        "kttttttktttttttk",
        "kkkkkkkkkkkkkkkk",
    ], arch_pal);

    // FloorOssuary: obsidian flagstones inlaid with pale bone mosaic for Boss Sanctum
    let (x, y, _, _) = SpriteId::FloorOssuary.pixel_rect();
    c.blit_grid(x, y, &[
        "kooooooooooooook",
        "koWwwwwwwwwwWook",
        "kowooooooooooWok",
        "kowoooddddooowok",
        "kowoodWwwWdoowok",
        "kowodWooooWdowok",
        "kowodwoWwoWdowok",
        "kowodwWddWwdowok",
        "kowodwWddWwdowok",
        "kowodwoWwoWdowok",
        "kowodWooooWdowok",
        "kowoodWwwWdoowok",
        "kowoooddddooowok",
        "kowooooooooooWok",
        "koWwwwwwwwwwWook",
        "kooooooooooooook",
    ], arch_pal);

    // FloorConduit: arcane etched puzzle chamber floor with subtle cyan-violet channels
    let (x, y, _, _) = SpriteId::FloorConduit.pixel_rect();
    c.blit_grid(x, y, &[
        "kmmmmmmCCmmmmmmk",
        "klllllmccmlmlllk",
        "klmmmmkcckmmmmmk",
        "klmdddkcckdddmlk",
        "klmdmmkcckmmdmlk",
        "klmdmkkcckkmdmlk",
        "kmmmkCcaacCkmmmk",
        "CcccccaVVVaccccC",
        "CcccccaVVVaccccC",
        "kmmmkCcaacCkmmmk",
        "klmdmkkcckkmdmlk",
        "klmdmmkcckmmdmlk",
        "klmdddkcckdddmlk",
        "klmmmmkcckmmmmmk",
        "kdddddmccmdmdddk",
        "kmmmmmmCCmmmmmmk",
    ], arch_pal);

    // BannerCrimson: draped royal crimson & gold gothic wall tapestry
    let (x, y, _, _) = SpriteId::BannerCrimson.pixel_rect();
    c.blit_grid(x, y, &[
        "kYYYYYYYYYYYYYYk",
        ".kYyyyyyyyyyyYk.",
        ".kRrrrrrrrrrrRk.",
        ".kRrYrrrrrrYrRk.",
        ".kRrYrpprprYrRk.",
        ".kRrYrpyyprYrRk.",
        ".kRrYpyyyypYrRk.",
        ".kRrYrpyyprYrRk.",
        ".kRrYrrpprrYrRk.",
        ".kRrYrrYYrrYrRk.",
        ".kRrYrrrrrrYrRk.",
        ".kRrrYYYYYYrrRk.",
        ".kRrrrrrrrrrrRk.",
        "..kRrrrkkrrrRk..",
        "..kRrrk..krrRk..",
        "...kkk....kkk...",
    ], arch_pal);

    // BannerViolet: draped amethyst & silver arcane tapestry
    let (x, y, _, _) = SpriteId::BannerViolet.pixel_rect();
    c.blit_grid(x, y, &[
        "khhhhhhhhhhhhhhk",
        ".kllccccccccclk.",
        ".kVvvvvvvvvvvVk.",
        ".kVvavvvvvvavVk.",
        ".kVvavvaavvavVk.",
        ".kVvavacccavvVk.",
        ".kVvavacccavvVk.",
        ".kVvavvaavvavVk.",
        ".kVvavvccvvavVk.",
        ".kVvavvvvvvavVk.",
        ".kVvavvvvvvavVk.",
        ".kVvvccccccvvVk.",
        ".kVvvvvvvvvvvVk.",
        "..kVvvvkkvvvVk..",
        "..kVvvk..kvvVk..",
        "...kkk....kkk...",
    ], arch_pal);

    // PillarStone: fluted carved gothic stone column texture with gold trim band
    let (x, y, _, _) = SpriteId::PillarStone.pixel_rect();
    c.blit_grid(x, y, &[
        "khhhhhhhhhhhhhhk",
        "kYYYYYYYYYYYYYYk",
        "kYyyyyyyyyyyyyYk",
        "kddddddddddddddk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "khllmdhllmdhllmk",
        "kddddddddddddddk",
        "kYyyyyyyyyyyyyYk",
        "kddddddddddddddk",
        "kkkkkkkkkkkkkkkk",
    ], arch_pal);

    // SarcophagusTop: carved gothic stone coffin lid with sculpted sword/cross relief
    let (x, y, _, _) = SpriteId::SarcophagusTop.pixel_rect();
    c.blit_grid(x, y, &[
        "kkkkkkkkkkkkkkkk",
        "khhhhhhhhhhhhhhk",
        "khlllllllllllllk",
        "khlmmmmmmmmmmldk",
        "khlmmmhllhmmmldk",
        "khlmmmhllhmmmldk",
        "khlmhhllllhhmldk",
        "khlmhhllllhhmldk",
        "khlmmmhllhmmmldk",
        "khlmmmhllhmmmldk",
        "khlmmmhllhmmmldk",
        "khlmmmhllhmmmldk",
        "khlmmmmmmmmmmldk",
        "khdddddddddddddk",
        "kddddddddddddddk",
        "kkkkkkkkkkkkkkkk",
    ], arch_pal);
}

/// Dedicated bright, cheerful, un-dingy 16x16 outdoor ground & cliff textures on Row 12 (`y = 192`).
/// Zero charcoal dungeon brick grout — vibrant sunlit meadow grass, wildflowers, warm autumn
/// meadow leaves, golden desert sand, crisp sunlit tundra snow, and bright limestone/earth walls!
fn paint_outdoor_tiles(c: &mut Canvas) {
    let meadow_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'd' => [64, 96, 54, 255],    // rich earthy shaded grass tuft
            b'm' => [84, 120, 66, 255],   // natural painterly meadow grass
            b'l' => [102, 138, 76, 255],  // soft warm sunlit grass
            b'h' => [120, 154, 88, 255],  // subtle sunlit blade tip
            b's' => [156, 152, 140, 255], // warm limestone pebble
            b'S' => [126, 124, 114, 255], // pebble shadow edge
            b'y' => [232, 206, 112, 255], // gentle buttercup wildflower
            b'w' => [236, 234, 224, 255], // soft daisy petal
            b'b' => [136, 178, 214, 255], // muted wild bluebell
            _ => [84, 120, 66, 255],
        }
    };

    // FloorMeadow: lush sunny emerald-lime grass with subtle tufts & sunlit pebble
    let (x, y, _, _) = SpriteId::FloorMeadow.pixel_rect();
    c.blit_grid(x, y, &[
        "mmlmmmmmmmlmmmmm",
        "mdhmmmmmmmdhmmmm",
        "mmmmmmmlmmmmmmmm",
        "mmmmmmmdhmmmmmlm",
        "mmmlmmmmmmmmmmdh",
        "mmdhmmmmSSmmmmmm",
        "mmmmmmmSssSmmmlm",
        "mmlmmmmSssSmmmdh",
        "mdhmmmmmSSmmmmmm",
        "mmmmmmmmmmmmmmmm",
        "mmmmmlmmmmmmlmmm",
        "mmmmmdhmmmmmdhmm",
        "mmlmmmmmmmmmmmmm",
        "mdhmmmmmmlmmmmmm",
        "mmmmmmmmmdhmmmld",
        "mmmmmlmmmmmmmmlm",
    ], meadow_pal);

    // FloorMeadowFlower: bright sunlit meadow dotted with sunny yellow, daisy & sky wildflowers
    let (x, y, _, _) = SpriteId::FloorMeadowFlower.pixel_rect();
    c.blit_grid(x, y, &[
        "mmmmmmlmmmmmmmmm",
        "mmwmmmdhmmmmmmmm",
        "mwywmmmmmmmmymmm",
        "mmwmmmmmmmmlhmmm",
        "mmmdmmmmmmmdmmmm",
        "mmmmmmmmmmmmmmbm",
        "mmlmmmmmmlmmmbwb",
        "mdhmmmmmdhmmmbmb",
        "mmmmmmmmmmmmmdmm",
        "mmmmymmmmmmmmmmm",
        "mmmywyimmmmmlmmm",
        "mmmmymmmmmmdhmmm",
        "mmmmdmmmmmmmmmmm",
        "mmlmmmmmmmwmmmmm",
        "mdhmmmmmmwywmmlm",
        "mmmmmmmmmmwmmdhm",
    ], meadow_pal);

    let autumn_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'd' => [96, 82, 48, 255],    // earthy woodland olive-umber shade
            b'm' => [122, 104, 62, 255],  // calm painterly autumn grass
            b'l' => [142, 122, 74, 255],  // gentle sunlit ochre highlight
            b'h' => [162, 140, 88, 255],  // soft honey grass tip
            b'o' => [196, 102, 34, 255],  // rich burnt-amber fallen leaf
            b'r' => [172, 48, 34, 255],   // deep crimson maple leaf
            b'g' => [206, 158, 52, 255],  // warm antique-gold leaf
            _ => [122, 104, 62, 255],
        }
    };

    // FloorAutumn: warm sunlit golden-olive meadow grass
    let (x, y, _, _) = SpriteId::FloorAutumn.pixel_rect();
    c.blit_grid(x, y, &[
        "mmlmmmmmmlmmmmmm",
        "mdhmmmmmdhmmmmmm",
        "mmmmmmmmmmmmmmlm",
        "mmmmlmmmmmmmmmdh",
        "mmmmdhmmmmmmlmmm",
        "mmmmmmmmmmmmdhmm",
        "mmlmmmmmmmmmmmmm",
        "mdhmmmmmmlmmmmmm",
        "mmmmmmmmmdhmmmlm",
        "mmmmmlmmmmmmmmdh",
        "mmmmmdhmmmmmmmmm",
        "mmmmmmmmmmlmmmmm",
        "mmlmmmmmmmdhmmmm",
        "mdhmmmmmmmmmmlmm",
        "mmmmmmlmmmmmdhmm",
        "mmmmmmdhmmmmmmmm",
    ], autumn_pal);

    // FloorAutumnLeaves: sunlit autumn grass dappled with crimson, amber & gold maple leaves
    let (x, y, _, _) = SpriteId::FloorAutumnLeaves.pixel_rect();
    c.blit_grid(x, y, &[
        "mmlmmmmmmmmmmmmm",
        "mdhmmmrrummmmlmm",
        "mmmmmrrrmmmmdhmm",
        "mmmmmmrmmmmmmmmm",
        "mmoommmmmmmggmmm",
        "mmooommmmmlggmmm",
        "mmommmmmmdhmmmmr",
        "mmmmmmmmmmmmmmrr",
        "mmmmmmlmmmmmmmrm",
        "mmmmmmdhmmmmmmmm",
        "mmggmmmmmmmoommm",
        "mgggmmmmmmmoommm",
        "mmlmmmmmmmmommmm",
        "mdhmmmrrummmmmlm",
        "mmmmmrrrmmmmmmdh",
        "mmmmmmmmmmggmmmm",
    ], autumn_pal);

    let desert_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'd' => [146, 116, 70, 255],  // warm desert ripple trough
            b'm' => [172, 142, 92, 255],  // natural warm sandstone sand
            b'l' => [190, 162, 110, 255], // sunlit sand crest
            b'h' => [206, 180, 130, 255], // gentle sunlit grain glint
            b's' => [162, 132, 88, 255],  // weathered desert sandstone slab
            b'k' => [126, 98, 60, 255],   // carved sandstone mortar seam
            _ => [172, 142, 92, 255],
        }
    };

    // FloorDesert: bright warm golden wind-rippled desert sand
    let (x, y, _, _) = SpriteId::FloorDesert.pixel_rect();
    c.blit_grid(x, y, &[
        "mlllhhlllmmmmmdd",
        "ddmllllmmmmddddd",
        "mmmmmmmmmddddmmm",
        "mmmmmmmmmmmmmmmm",
        "mmmmmlllhhlllmmm",
        "mmmddmllllmmmddd",
        "ddmmmmmmmmmmmmmm",
        "mmmmmmmmmmmmmmmm",
        "lllhhlllmmmmmddd",
        "mllllmmmmdddddmm",
        "mmmmmmddmmmmmmmm",
        "mmmmmmmmmmmmmmmm",
        "mmmmmmlllhhlllmm",
        "mmmmddmllllmmmdd",
        "dddmmmmmmmmmmmmm",
        "mmmmmmmmmmhmmlmm",
    ], desert_pal);

    // FloorDesertDune: warm sun-bleached desert sandstone flagstones with golden sand drift
    let (x, y, _, _) = SpriteId::FloorDesertDune.pixel_rect();
    c.blit_grid(x, y, &[
        "kllllllkklllllll",
        "lssssssdlssssssl",
        "lssmmssdlssllssl",
        "lssssssdlssssssl",
        "lssssssdlssmmssl",
        "lssmmssdlssssssl",
        "ddddddddkddddddd",
        "kkkkkklllmkkkkkk",
        "llllkllmllllkkll",
        "ssssdllllsssdsss",
        "ssssdlssssssdsss",
        "ssmsdlssssssdsms",
        "ssssdlssmmssdsss",
        "ssssdlssssssdsss",
        "ddddkddddddddkdd",
        "kkkkkkkkkkkkkkkk",
    ], desert_pal);

    let tundra_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'd' => [146, 172, 196, 255], // crisp glacial shadow blue
            b'm' => [178, 196, 212, 255], // calm alpine snow
            b'l' => [198, 212, 226, 255], // soft snowdrift crest
            b'h' => [218, 230, 240, 255], // subtle snow glint
            b'i' => [126, 164, 194, 255], // frosted ice-slate
            b'k' => [108, 140, 168, 255], // stone frost seam
            _ => [178, 196, 212, 255],
        }
    };

    // FloorTundra: crisp sunlit snowdrifts with bright sparkles
    let (x, y, _, _) = SpriteId::FloorTundra.pixel_rect();
    c.blit_grid(x, y, &[
        "mlllhhlllmmmmmdd",
        "ddmllllmmmmddddd",
        "mmmmmmhmmmmmmmmm",
        "mmmmmmmmmmmmmlmm",
        "mmmmmlllhhlllmmm",
        "mmmddmllllmmmddd",
        "ddmmmmmmmmmmmmmm",
        "mmmhmmmmmmmmmmmm",
        "lllhhlllmmmmmddd",
        "mllllmmmmdddddmm",
        "mmmmmmmmmmhmmmmm",
        "mmmmmmmmmmmmmmmm",
        "mmmmmmlllhhlllmm",
        "mmmmddmllllmmmdd",
        "dddmmhmmmmmmmmmm",
        "mmmmmmmmmmmmmlmm",
    ], tundra_pal);

    // FloorTundraSnow: pale frosted glacial stone partially blanketed in crisp snow
    let (x, y, _, _) = SpriteId::FloorTundraSnow.pixel_rect();
    c.blit_grid(x, y, &[
        "kllllllkklllllll",
        "lmmmmmmlimiiiiik",
        "lmmllmmliiiiiiik",
        "lmmmmmmliiimmmik",
        "lmmlmmliiiimllik",
        "lmmmmmmliiimmmik",
        "ddddddddkddddddd",
        "kkllllkkkkmmmmkk",
        "llmmllkllmmmmkll",
        "miiiimdlmmmmmdmm",
        "miiiimdlmmllmdmm",
        "miimimdlmmmmmdmm",
        "mimmimdlmmmmmdmm",
        "mmmmmmldmmllmdmm",
        "dddddkddddddddkd",
        "kkkkkkkkkkkkkkkk",
    ], tundra_pal);

    // Neutral bright weathered limestone / earthy cliff texture tinted cleanly per outdoor biome!
    let cliff_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [132, 138, 134, 255], // soft sunlit stone mortar (NEVER black!)
            b'd' => [164, 170, 166, 255], // mid-shaded stone
            b'm' => [194, 200, 194, 255], // bright sunlit limestone
            b'l' => [218, 224, 218, 255], // sunlit beveled ridge
            b'h' => [240, 244, 238, 255], // crisp bright highlight
            _ => [194, 200, 194, 255],
        }
    };

    let (x, y, _, _) = SpriteId::OutdoorWallTop.pixel_rect();
    c.blit_grid(x, y, &[
        "khhhhhhhhhhhhhhk",
        "hllllllllllllllh",
        "hlmmmmmmmmmmmmld",
        "hlmmllmmmmmmmmlk",
        "hlmmmmmmddmmmmld",
        "hlmmmmmmmmmmmmld",
        "hlmddmmmmmmllmlk",
        "hlmmmmmmmmmmmmld",
        "hlmmmmmmlmmmmmld",
        "hlmmmmmmmmddmmlk",
        "hlmmllmmmmmmmmld",
        "hlmmmmmmmmmmmmld",
        "hlmmmmddmmmmlmlk",
        "hlmmmmmmmmmmmmld",
        "kddddddddddddddk",
        "kkkkkkkkkkkkkkkk",
    ], cliff_pal);

    let (x, y, _, _) = SpriteId::OutdoorWallSide.pixel_rect();
    c.blit_grid(x, y, &[
        "hhhhhhhhhhhhhhhh",
        "llllllllllllllll",
        "kmmmmmmkmmmmmmmk",
        "kmmmmmdkmmmmmmmd",
        "kmllmmmkmmllmmmd",
        "kdddddkkdddddddk",
        "kkkkkkkkkkkkkkkk",
        "mmmkmmmmmmmkmmmm",
        "mmdkmmmmmmmkmmmd",
        "mmdkmmllmmmkmmmd",
        "dddkdddddddkdddd",
        "kkkkkkkkkkkkkkkk",
        "kmmmmmmkmmmmmmmk",
        "kmmmmmdkmmmmmmmd",
        "kdddddkkdddddddk",
        "kkkkkkkkkkkkkkkk",
    ], cliff_pal);
}

/// Crisp 5x7 bitmap font baked into rows y=128..160 as pure white glyphs
/// (tinted and drop-shadowed dynamically at draw time).
fn paint_bitmap_font(c: &mut Canvas) {
    let white = [255, 255, 255, 255];
    for (idx, &ch) in FONT_CHARS.iter().enumerate() {
        let rows = glyph_5x7(ch);
        let col = (idx % 16) as u32;
        let row = (idx / 16) as u32;
        let ox = col * 8 + 1;
        let oy = 128 + row * 8;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits & (1 << (4 - rx))) != 0 {
                    c.set(ox + rx, oy + ry as u32, white);
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '\'' => [0b00100, 0b00100, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '*' => [0b00000, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0b00000],
        _ => [0, 0, 0, 0, 0, 0, 0],
    }
}
