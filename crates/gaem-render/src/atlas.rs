//! Procedural hand-authored 256x256 RGBA8 pixel-art sprite atlas for GAEM
//! (Concept A — Midnight Crypt: deep midnight-indigo & charcoal-plum stone,
//! warm amber torches, vivid jewel-tone magic, chunky grim-cute 16x16 & 24x24 sprites,
//! 8x8 element pips, and crisp 5x7 bitmap font with O(1) ASCII LUT).

pub const ATLAS_SIZE: u32 = 256;

/// Sentinel RGB colors replaced in `SPRITE_WGSL` when the robe-swap flag is set.
const ROBE_PRI: [u8; 4] = [255, 0, 255, 255];
const ROBE_SHD: [u8; 4] = [128, 0, 128, 255];
const ROBE_HI: [u8; 4] = [255, 0, 128, 255];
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

    // Row 2: Wizard, Hats, Self-Freeze, Projectiles (16x16)
    WizardWalk0,
    WizardWalk1,
    HatPointedHood,
    HatTinBucket,
    HatSparkCrown,
    HatPlagueBeak,
    HatJesterCowl,
    SelfFrozenBlock,
    ProjFireball,
    ProjIcicle,
    ProjSteamOrb,
    ProjStormShard,
    ProjOilPot,
    ProjLichOrb,
    ProjGlassShard,
    WizardDown,

    // Row 3: Enemies (16x16)
    Skeleton0,
    Skeleton1,
    Necromancer0,
    Necromancer1,
    OilGoblin0,
    OilGoblin1,
    DreadKnight0,
    DreadKnight1,
    FrostWraith0,
    FrostWraith1,
    TrainingDummy0,
    TrainingDummy1,
    FriendlySkull0,
    FriendlySkull1,
    ShadowOval,

    // Row 4..5: Boss (24x24) & Props (16x16)
    ReliquaryLich0,
    ReliquaryLich1,
    PropStoneBoulder,
    PropOilCask,
    PropGlassPrism,
    PropBonePile,
    PropShieldMonolith,
    PropIceWall,
    PropTorch0,
    PropTorch1,
    PropRelicPickup,
    PropCursedAltar,
    PropMoltenBell,
    PropShieldDomeIcon,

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

            // Row 2
            Self::WizardWalk0 => (0, 32, 16, 16),
            Self::WizardWalk1 => (16, 32, 16, 16),
            Self::HatPointedHood => (32, 32, 16, 16),
            Self::HatTinBucket => (48, 32, 16, 16),
            Self::HatSparkCrown => (64, 32, 16, 16),
            Self::HatPlagueBeak => (80, 32, 16, 16),
            Self::HatJesterCowl => (96, 32, 16, 16),
            Self::SelfFrozenBlock => (112, 32, 16, 16),
            Self::ProjFireball => (128, 32, 16, 16),
            Self::ProjIcicle => (144, 32, 16, 16),
            Self::ProjSteamOrb => (160, 32, 16, 16),
            Self::ProjStormShard => (176, 32, 16, 16),
            Self::ProjOilPot => (192, 32, 16, 16),
            Self::ProjLichOrb => (208, 32, 16, 16),
            Self::ProjGlassShard => (224, 32, 16, 16),
            Self::WizardDown => (240, 32, 16, 16),

            // Row 3 (16x16 misc) & High-Craft 24x24 Dark-Fantasy Enemies at y = 192..216!
            Self::Skeleton0 => (0, 192, 24, 24),
            Self::Skeleton1 => (24, 192, 24, 24),
            Self::Necromancer0 => (48, 192, 24, 24),
            Self::Necromancer1 => (72, 192, 24, 24),
            Self::OilGoblin0 => (96, 192, 24, 24),
            Self::OilGoblin1 => (120, 192, 24, 24),
            Self::DreadKnight0 => (144, 192, 24, 24),
            Self::DreadKnight1 => (168, 192, 24, 24),
            Self::FrostWraith0 => (192, 192, 24, 24),
            Self::FrostWraith1 => (216, 192, 24, 24),
            Self::TrainingDummy0 => (160, 48, 16, 16),
            Self::TrainingDummy1 => (176, 48, 16, 16),
            Self::FriendlySkull0 => (192, 48, 16, 16),
            Self::FriendlySkull1 => (208, 48, 16, 16),
            Self::ShadowOval => (224, 48, 16, 16),

            // Row 4..5
            Self::ReliquaryLich0 => (0, 64, 24, 24),
            Self::ReliquaryLich1 => (24, 64, 24, 24),
            Self::PropStoneBoulder => (64, 64, 16, 16),
            Self::PropOilCask => (80, 64, 16, 16),
            Self::PropGlassPrism => (96, 64, 16, 16),
            Self::PropBonePile => (112, 64, 16, 16),
            Self::PropShieldMonolith => (128, 64, 16, 16),
            Self::PropIceWall => (144, 64, 16, 16),
            Self::PropTorch0 => (160, 64, 16, 16),
            Self::PropTorch1 => (176, 64, 16, 16),
            Self::PropRelicPickup => (192, 64, 16, 16),
            Self::PropCursedAltar => (208, 64, 16, 16),
            Self::PropMoltenBell => (224, 64, 16, 16),
            Self::PropShieldDomeIcon => (240, 64, 16, 16),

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
    paint_wizard_hats_projectiles(&mut c);
    paint_enemies(&mut c);
    paint_lich_and_props(&mut c);
    paint_pips_and_icons(&mut c);
    paint_architectural_tiles(&mut c);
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

    let (x, y, _, _) = SpriteId::CrackedWall.pixel_rect();
    c.blit_grid(x, y, &[
        "hhhhhhhhhhhhhhhh",
        "lppplkllfpppllll",
        "lppplkafvpppllll",
        "llppplkfvpppplll",
        "llllllafvlllllll",
        "kkkkkkfavkkkkkkk",
        "lmmmmkafmmmmmmdk",
        "lmmpmmfaVmmmmmdk",
        "lmmmmmafmmmmmmmd",
        "dddddkfavkdddddd",
        "kkkkkfaVkkkkkkkk",
        "mmmmkafmmmmmdlmk",
        "mmmkafmmmmmmdlmk",
        "dddkfvddddddkddk",
        "kkkkakkkkkkkkkkk",
        "dddddddddddddddd",
    ], stone_pal);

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

fn paint_wizard_hats_projectiles(c: &mut Canvas) {
    let wiz_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [14, 11, 24, 255],   // crisp midnight outline
            b'b' => [6, 5, 12, 255],     // pitch-black hood void
            b'P' => ROBE_PRI,            // robe primary (WGSL swapped!)
            b'S' => ROBE_SHD,            // robe shadow (WGSL swapped!)
            b'H' => ROBE_HI,             // robe highlight (WGSL swapped!)
            b'e' => [255, 224, 68, 255], // glowing golden wizard eyes!
            b'w' => [118, 76, 46, 255],  // wooden staff
            b'W' => [156, 108, 66, 255], // staff highlight
            b'g' => [108, 236, 255, 255],// staff arcane gem
            b'G' => [240, 252, 255, 255],// gem glint
            b'f' => [54, 42, 68, 255],   // boots
            b'y' => [250, 206, 82, 255], // gold belt / buckle / bells
            b'Y' => [168, 122, 38, 255], // dark gold
            // Tin bucket
            b'm' => [142, 152, 172, 255],
            b'M' => [198, 208, 228, 255],
            b'd' => [86, 94, 112, 255],
            // Plague beak
            b'i' => [236, 228, 208, 255],
            b'I' => [176, 166, 148, 255],
            // Self-freeze ice block
            b'c' => [74, 212, 248, 205],
            b'C' => [158, 242, 255, 230],
            b'z' => [236, 252, 255, 250],
            b'u' => [42, 126, 178, 215],
            // Projectiles
            b'r' => [216, 46, 28, 255],
            b'o' => [255, 122, 38, 255],
            b'v' => [182, 92, 255, 255],
            b'V' => [98, 42, 156, 255],
            b'n' => [58, 236, 134, 255], // lich emerald
            b't' => [102, 72, 52, 255],  // oil pot clay
            _ => CLEAR,
        }
    };

    // (0,2) WizardWalk0: chunky grim-cute hooded wizard grounded flush on bottom row 15!
    let (x, y, _, _) = SpriteId::WizardWalk0.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        ".....kkkkkk.....",
        "....kHPPHPPk....",
        "...kHPbbbbPHk...",
        "...kPbbbbbPPk.kg",
        "...kPbeebePSkkgG",
        "...kSbbbbbSSkkwk",
        "....kSSSSSSk.kwk",
        "...kHPyPPyPHkkwk",
        "..kHPPyPPyPPWkwk",
        "..kHPPPPPPPPkkwk",
        "..kSPPPPPPSSk.wk",
        "..kSSPPPPSSSk.wk",
        "...kSSSSSSSk..wk",
        "...kffk.kffk....",
        "...kkkk.kkkk....",
    ], wiz_pal);

    // (1,2) WizardWalk1: stride & 1px head bob, boots grounded flush on bottom row 15!
    let (x, y, _, _) = SpriteId::WizardWalk1.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        ".....kkkkkk.....",
        "....kHPPHPPk..kg",
        "...kHPbbbbPHkkgG",
        "...kPbbbbbPPkkwk",
        "...kPbeebePSkkwk",
        "...kSbbbbbSSk.wk",
        "....kSSSSSSk..wk",
        "..kHPPyPPyPHk.wk",
        "..kHPPPPPPPPWkwk",
        "..kSPPPPPPSSkkwk",
        "...kSSPPPSSk..wk",
        "..kffkSSSffk....",
        "..kffkSSSffk....",
        "..kkkkkk.kkk....",
    ], wiz_pal);

    // (2,2) HatPointedHood: classic bent pointed wizard hat (robe-swapped!)
    let (x, y, _, _) = SpriteId::HatPointedHood.pixel_rect();
    c.blit_grid(x, y, &[
        ".........kkk....",
        ".......kkHPk....",
        "......kHPPSk....",
        ".....kHPPSk.....",
        "....kHPPSSk.....",
        "...kHPPPPSSk....",
        "..kHHyPPPySSk...",
        ".kkSSSSSSSSSkk..",
        "..kkkkkkkkkkk...",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

    // (3,2) HatTinBucket: goofy dented steel tin bucket worn over the head!
    let (x, y, _, _) = SpriteId::HatTinBucket.pixel_rect();
    c.blit_grid(x, y, &[
        "....kkkkkkkk....",
        "...kMMmmmmddk...",
        "...kMmmmmdddk...",
        "..kMMmmmmddddk..",
        "..kMmdmmmdmddk..",
        "..kMmmmmmmdddk..",
        ".kkddddddddddkk.",
        ".kMMmmmmmmmmddk.",
        "..kkkkkkkkkkkk..",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

    // (4,2) HatSparkCrown: crackling jagged golden lightning crown
    let (x, y, _, _) = SpriteId::HatSparkCrown.pixel_rect();
    c.blit_grid(x, y, &[
        "...G....G....G..",
        "...k...kkk...k..",
        "..kyk..kyk..kyk.",
        "..kyykkkykkkyyk.",
        "..kyyyyyyyyyyyk.",
        "..kYygYyyYgyYYk.",
        "..kYYYYYYYYYYYk.",
        "...kkkkkkkkkkk..",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

    // (5,2) HatPlagueBeak: grim-cute wide dark hat + ivory bird-beak mask
    let (x, y, _, _) = SpriteId::HatPlagueBeak.pixel_rect();
    c.blit_grid(x, y, &[
        "....kkkkkkkk....",
        "...kddddddddk...",
        "...kddyyyyddk...",
        ".kkddddddddddkk.",
        ".kkkkkkkkkkkkkk.",
        "....kbbiiik.....",
        "....kbeiIIikkk..",
        "....kbbiiiiIIk..",
        ".....kkbbkkkk...",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

    // (6,2) HatJesterCowl: two-horned floppy jester cowl with gold bells!
    let (x, y, _, _) = SpriteId::HatJesterCowl.pixel_rect();
    c.blit_grid(x, y, &[
        ".yk..........ky.",
        "kyyk.kk..kk.kyyk",
        ".kkHPk.kk.kPHkk.",
        "..kHPPk..kPPHk..",
        "...kPPPHHPPPk...",
        "...kSSPPPPSSk...",
        "...kySSPPSSyk...",
        "....kkkkkkkk....",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

    // (7,2) SelfFrozenBlock: faceted translucent cyan ice block grounded flush on row 15
    let (x, y, _, _) = SpriteId::SelfFrozenBlock.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "..kkkkkkkkkkkk..",
        ".kzzzzCCCCCCCuk.",
        ".kzCCzzzzCCCCuk.",
        ".kCCcccccccccuk.",
        ".kCcckbbbckccuk.",
        ".kCckbeebekccuk.",
        ".kCcckbbbckczuk.",
        ".kCcccPPSPcczuk.",
        ".kCccPPSSPPccuk.",
        ".kCCcPPSSPPccuk.",
        ".kCccSSSSSSccuk.",
        ".kCCcccccccccuk.",
        ".kCCCccccCCCCuk.",
        ".kuuuuuuuuuuuuk.",
        "..kkkkkkkkkkkk..",
    ], wiz_pal);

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
    ], wiz_pal);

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
    ], wiz_pal);

    // (10,2) ProjSteamOrb
    let (x, y, _, _) = SpriteId::ProjSteamOrb.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        ".....uuuuu......",
        "...uuCCCCCuu....",
        "..uCCzzzzzCCu...",
        "..uCzzGGGzzCu...",
        "..uCzGGGGGzCu...",
        "..uCzzGGGzzCu...",
        "..uCCzzzzzCCu...",
        "...uuCCCCCuu....",
        ".....uuuuu......",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], wiz_pal);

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
    ], wiz_pal);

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
    ], wiz_pal);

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
    ], wiz_pal);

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
    ], wiz_pal);

    // (15,2) WizardDown: comical fallen wizard cloak pile grounded flush on row 15
    let (x, y, _, _) = SpriteId::WizardDown.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "................",
        "................",
        "................",
        "....y.....y.....",
        ".......y........",
        "................",
        "................",
        "................",
        "....kkkkkkkk....",
        "..kkHPPPPPPSkk..",
        ".kHPPPbbbbPPSSk.",
        ".kSPPbebebPPSSk.",
        ".kSSPPbbbbSSSSk.",
        "..kSSSSSSSSSSk..",
        "...kkkkkkkkkk...",
    ], wiz_pal);
}

fn paint_enemies(c: &mut Canvas) {
    let en_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [12, 9, 22, 255],    // crisp midnight outline
            b'b' => [5, 4, 10, 255],     // deep socket / void shadow
            // 3-tone ivory bone
            b'B' => [252, 248, 236, 255],// bone highlight
            b'w' => [226, 218, 200, 255],// ivory bone
            b'W' => [156, 146, 134, 255],// bone deep shade
            // Fiery / crimson accents
            b'r' => [242, 54, 62, 255],  // crimson glow / eye / cape trim
            b'R' => [132, 22, 38, 255],  // tattered blood-dark cape
            b'q' => [72, 16, 30, 255],   // dark cape shadow
            // Fire / amber / gold
            b'o' => [255, 118, 28, 255], // vivid flame orange
            b'y' => [255, 224, 76, 255], // bright ember / gold / goblin eyes
            b'Y' => [174, 126, 38, 255], // aged bronze / gold shadow
            // Necromancer dark violet / obsidian robes & arcane glow
            b'p' => [44, 22, 68, 255],   // dark cultist shadow cloak
            b'V' => [82, 38, 128, 255],  // deep violet cloak
            b'v' => [166, 86, 242, 255], // bright arcane violet
            b'm' => [236, 162, 255, 255],// blazing violet eye/orb core
            b'n' => [68, 248, 148, 255], // necromantic emerald glint
            // Goblin shadowy moss skin & leather
            b'g' => [96, 166, 66, 255],  // goblin skin
            b'G' => [54, 98, 42, 255],   // shadowy goblin skin
            b'h' => [146, 212, 98, 255], // goblin ear/brow highlight
            // 3-tone forged dark steel & silver
            b's' => [236, 242, 255, 255],// gleaming blade edge / silver
            b'I' => [174, 184, 208, 255],// steel highlight
            b'i' => [104, 112, 136, 255],// forged steel midtone
            b'd' => [48, 52, 70, 255],   // dark gunmetal steel
            // Frost Wraith crystalline ice
            b'z' => [242, 254, 255, 255],// white-cyan eyes & crystal tips
            b'C' => [178, 244, 255, 255],// bright ice crystal
            b'c' => [86, 208, 248, 255], // spectral cyan
            b'u' => [42, 114, 178, 255], // deep glacial blue
            b'U' => [24, 58, 108, 255],  // dark frost shroud
            // Wood / leather / oil jug
            b't' => [148, 98, 56, 255],  // leather / clay jug
            b'T' => [88, 54, 30, 255],   // dark leather / wood
            _ => CLEAR,
        }
    };

    // (0,192) Skeleton0 (24x24): hunched ivory warrior, fiery eyes, tattered crimson cape, cracked shield & notched sword raised
    let (x, y, _, _) = SpriteId::Skeleton0.pixel_rect();
    c.blit_grid(x, y, &[
        "...................k....",
        "..................ksk...",
        "........kkkkkk...ksIk...",
        ".......kBBwwwwk..kIik...",
        "......kBwwwwwwWk.kIik...",
        "......kwwbkbwbWk.kIik...",
        ".....kkwbrobrbWkkkiik...",
        "....kRqwwbbbwbWk.kIik...",
        "...kRrrkkwkwkwkk.kYyk...",
        "...kRrqqkBBwBBk..kTk....",
        "..kRrrqkBwkWkBkk.kWk....",
        "..kRrqkkWWkWkWWkkWWk....",
        ".kTkkRk.kkwwwkk.kkk.....",
        "kTIIkkq..kBWwk..........",
        "kTIikRq..kWkkWk.........",
        "kTddkRq.kBwk.kWk........",
        "kTIIkRqqkWk..kWk........",
        "kTddk.qqkWk..kWk........",
        ".kTTk..kBwk..kBwk.......",
        "..kk...kWk....kWk.......",
        ".......kWk....kWk.......",
        "......kBBk....kBBk......",
        "......kWWk....kWWk......",
        "......kkkk....kkkk......",
    ], en_pal);

    // (24,192) Skeleton1 (24x24): crisp forward blade slash + wide grounded bone stride!
    let (x, y, _, _) = SpriteId::Skeleton1.pixel_rect();
    c.blit_grid(x, y, &[
        "........................",
        "........kkkkkk..........",
        ".......kBBwwwwk.........",
        "......kBwwwwwwWk........",
        "......kwwbkbwbWk........",
        ".....kkwbrobrbWkk.......",
        "....kRqwwbbbwbWkk.......",
        "...kRrrkkwkwkwkk........",
        "..kRrrqqkBBwBBk.........",
        "..kRrqkkBwkWkBkk...kkkk.",
        ".kTkkRqkWWkWkWWkkkYsssk.",
        "kTIIkkq.kkwwwkkWWTTIisk.",
        "kTIikRq..kBWwk.kkYkIikk.",
        "kTddkRq.kBwkWk....kkkk..",
        "kTIIkRqqkWk.kWk.........",
        "kTddk.qqkWk..kWk........",
        ".kTTk..kBwk..kBwk.......",
        "..kk..kBwk....kBwk......",
        "......kWk......kWk......",
        ".....kBwk......kBwk.....",
        ".....kWk........kWk.....",
        "....kBBk........kBBk....",
        "....kWWk........kWWk....",
        "....kkkk........kkkk....",
    ], en_pal);

    // (48,192) Necromancer0 (24x24): tall gaunt dark-robed cultist, pale skull mask, glowing violet eyes, tall bone staff + arcane orb
    let (x, y, _, _) = SpriteId::Necromancer0.pixel_rect();
    c.blit_grid(x, y, &[
        "..................kvk...",
        ".................kvmvk..",
        ".......kkkkkk...kvmmmvk.",
        "......kVVvvVVk..kvmvmvk.",
        ".....kVvvppvvVk..kvvvk..",
        "....kVvpBBBBpvVk..kBk...",
        "....kVpBwwwwBpVk..kWk...",
        "....kVpwbmbwbpVk..kBk...",
        "....kVppwbbwppVk..kWk...",
        ".....kVpBwwBpVk...kBk...",
        "....kkVVppppVVkk..kWk...",
        "...kVVvvVVVVvvVVk.kBk...",
        "..kVVvppVVVVppvVVkkWk...",
        "..kVpVppVvvVppVpVkkBk...",
        "..kVppVpVvvVpVppVk.kWk..",
        "..kVpppVVvvVVpppVk.kBk..",
        "..kVppppVvvVppppVk.kWk..",
        "...kVpppVvvVpppVk..kBk..",
        "...kVppVVvvVVppVk..kWk..",
        "...kVppVpVVpVppVk..kBk..",
        "..kVppVkpVVpkVppVk.kWk..",
        "..kVppk.kppk.kppVk.kkk..",
        "..kppk..kppk..kppk......",
        "...kk....kk....kk.......",
    ], en_pal);

    // (72,192) Necromancer1 (24x24): staff raised higher with blazing violet-emerald arcane surge & billowing tattered hem
    let (x, y, _, _) = SpriteId::Necromancer1.pixel_rect();
    c.blit_grid(x, y, &[
        ".................kmnmk..",
        ".......kkkkkk...kvmmmvk.",
        "......kVVvvVVk..kmmvmmk.",
        ".....kVvvppvvVk..kvnvk..",
        "....kVvpBBBBpvVk..kBk...",
        "....kVpBwwwwBpVk..kWk...",
        "....kVpwbmbwbpVk..kBk...",
        "....kVppwbbwppVk..kWk...",
        ".....kVpBwwBpVk...kBk...",
        "....kkVVppppVVkk.kkWk...",
        "...kVVvvVVVVvvVVkkBk....",
        "..kVVvppVVVVppvVVkWk....",
        "..kVpVppVvvVppVpVkBk....",
        "..kVppVpVvvVpVppVkWk....",
        "..kVpppVVvvVVpppVkBk....",
        "..kVppppVvvVppppVkWk....",
        "..kVpppVVvvVVpppVkBk....",
        "...kVppVpVVpVppVk.kWk...",
        "..kVpppVpVVpVpppVk.kkk..",
        "..kVppVppVVppVppVk......",
        ".kVppVk.kVVk.kVppVk.....",
        ".kVppk..kppk..kppVk.....",
        "..kkk...kppk...kkk......",
        ".........kk.............",
    ], en_pal);

    // (96,192) OilGoblin0 (24x24): shadowy hunched gremlin, pointed ears, bright amber eyes, leather harness & flaming-wick oil jug!
    let (x, y, _, _) = SpriteId::OilGoblin0.pixel_rect();
    c.blit_grid(x, y, &[
        "........................",
        "........................",
        "........................",
        "........................",
        "........................",
        ".................oy.....",
        "................oyyo....",
        "..kk...........kooyok...",
        ".khhk..kkkkkk...kTTk....",
        "khhggkkGggggGk.kttttk...",
        ".kGGgggGggggGgkttttttk..",
        "..kkGGgbyGbyGGktbbbbtk..",
        "....kGGggGgggGkbbppbbk..",
        "....kGGGkkkkGGktbbbbtk..",
        "...kTttGggggGgkttttttk..",
        "..kTtttGGggGGgkTttttTk..",
        "..kTtkGGttttGGkkTTTTk...",
        "...kk.kGGTTGGk..kkkk....",
        "......kGGkkGGk..........",
        ".....kGGk..kGGk.........",
        ".....kTTk..kTTk.........",
        "....kTTk....kTTk........",
        "....kTTk....kTTk........",
        "....kkkk....kkkk........",
    ], en_pal);

    // (120,192) OilGoblin1 (24x24): hunched scurrying stride with flaming oil jug swung forward!
    let (x, y, _, _) = SpriteId::OilGoblin1.pixel_rect();
    c.blit_grid(x, y, &[
        "........................",
        "........................",
        "........................",
        "........................",
        "..................yo....",
        ".................oyyo...",
        "................kooyok..",
        "..kk.............kTTk...",
        ".khhk..kkkkkk...kttttk..",
        "khhggkkGggggGk.kttttttk.",
        ".kGGgggGggggGgkktbbbbtk.",
        "..kkGGgbyGbyGGkkbbppbbk.",
        "....kGGggGgggGkktbbbbtk.",
        "....kGGGkkkkGGkkttttttk.",
        "...kTttGggggGgk.kTTTTk..",
        "..kTtttGGggGGk...kkkk...",
        "...kk.kGGttttk..........",
        ".....kGGkTTkGGk.........",
        "....kGGk....kGGk........",
        "...kGGk......kGGk.......",
        "...kTTk......kTTk.......",
        "..kTTk........kTTk......",
        "..kTTk........kTTk......",
        "..kkkk........kkkk......",
    ], en_pal);

    // (144,192) DreadKnight0 (24x24): broad imposing horned dark-steel juggernaut, crimson visor, silver-trimmed heater shield & heavy greatsword!
    let (x, y, _, _) = SpriteId::DreadKnight0.pixel_rect();
    c.blit_grid(x, y, &[
        "....................ks..",
        "...................kss..",
        "...ks..........sk.ksIk..",
        "..ksIk..kkkk..kIsksIik..",
        "..kIikkkIIIIkkkIiksIik..",
        "...kIkdIiiiiIdkkIksIik..",
        "....kkdIiiiiIdkk.ksIik..",
        "....kdiirrrriidk.ksIik..",
        "....kdibbrrbbidk.ksIik..",
        "....kddddddddddk.kYyyk..",
        "..kkkIIIidddIIIkkkTTk...",
        ".kssIdddIiiiIdddIIsIk...",
        "ksIIdIidIiiiIddIiiIik...",
        "ksIrIdddIiiiIdddIiiik...",
        "ksIrIddIiiiiIdddIiddk...",
        "ksIrIdddIiiiIdddkddk....",
        "ksIIddddIiiiIdddk.kk....",
        ".ksIIdddiiiiidddk.......",
        "..ksIdddiikidddk........",
        "...kkdddk..kdddk........",
        ".....kddk..kddk.........",
        "....kIddk..kddIk........",
        "....kdddk..kdddk........",
        "....kkkkk..kkkkk........",
    ], en_pal);

    // (168,192) DreadKnight1 (24x24): heavy marching stride + greatsword swung down & shield raised!
    let (x, y, _, _) = SpriteId::DreadKnight1.pixel_rect();
    c.blit_grid(x, y, &[
        "........................",
        "...ks..........sk.......",
        "..ksIk..kkkk..kIsk......",
        "..kIikkkIIIIkkkIik......",
        "...kIkdIiiiiIdkkIk......",
        "....kkdIiiiiIdkk........",
        ".ksskdiirrrriidk........",
        "ksIIkdibbrrbbidk........",
        "ksIrkddddddddddk........",
        "ksIrkIIIidddIIIkk.......",
        "ksIrIdddIiiiIdddIk.kkkk.",
        "ksIIdIidIiiiIddIikkYsssk",
        ".ksIIdddIiiiIdddITTIissk",
        "..ksIddIiiiiIdddkYYIissk",
        "...kkdddIiiiIdddk..kkkk.",
        "....kdddiiiiidddk.......",
        "....kdddiikkidddk.......",
        "...kdddk....kdddk.......",
        "...kddk......kddk.......",
        "..kIddk......kddIk......",
        "..kdddk......kdddk......",
        "..kIddk......kddIk......",
        "..kdddk......kdddk......",
        "..kkkkk......kkkkk......",
    ], en_pal);

    // (192,192) FrostWraith0 (24x24): jagged crystalline ice-phantom, crystal horns, blazing white-cyan eyes & tattered frost shroud
    let (x, y, _, _) = SpriteId::FrostWraith0.pixel_rect();
    c.blit_grid(x, y, &[
        ".....z............z.....",
        "....kCk....zz....kCk....",
        "....kCck..kCCk..kcCk....",
        ".....kcukcCCCCckuck.....",
        "......kucCCzzCCcuk......",
        "......kuCCuuuuCCuk......",
        ".....kuCuUuuuuUuCuk.....",
        ".....kuUuzUuuUzuUuk.....",
        ".....kuUuUUuuUUuUuk.....",
        "......kuUUuuuuUUuk......",
        "....kcckUUccccUUkcck....",
        "...kCCcUUccccccUUcCCk...",
        "..kCccUUccUUUUccUUccCk..",
        ".kCcuUUccUccccUccUUucCk.",
        ".kcuUUcccUccccUcccUUuck.",
        "..kk.kUUccUccUccUUk.kk..",
        ".....kUUcccUUcccUUk.....",
        "......kUUccccccUUk......",
        "......kUUcUUUcUUUk......",
        ".....kUUckUUUkcUUk......",
        ".....kUuk.kUuk.kUk......",
        "......kk..kUk...k.......",
        "...........k............",
        "........................",
    ], en_pal);

    // (216,192) FrostWraith1 (24x24): surging frost claws & swirling jagged shroud tendrils
    let (x, y, _, _) = SpriteId::FrostWraith1.pixel_rect();
    c.blit_grid(x, y, &[
        "....z..............z....",
        "....kCk....zz....kCk....",
        ".....kCk..kCCk..kCk.....",
        ".....kcukcCCCCckuck.....",
        "......kucCCzzCCcuk......",
        "......kuCCuuuuCCuk......",
        ".....kuCuUuuuuUuCuk.....",
        ".....kuUuzUuuUzuUuk.....",
        "...k.kuUuUUuuUUuUuk.k...",
        "..kCk.kuUUuuuuUUuk.kCk..",
        ".kCCckkkUUccccUUkkkCCk..",
        "kCccUUccUUccccUUccUUcck.",
        ".kcuUUcccUccccUcccUUuck.",
        "..kkUUccUUccccUUccUUkk..",
        "....kUUcccUccUcccUUk....",
        ".....kUUccUUUUccUUk.....",
        ".....kUUcccUUcccUUk.....",
        "......kUUcUUUcUUUk......",
        "......kUukUUUkkUuk......",
        ".....kUuk.kUuk.kUuk.....",
        ".....kUk...kk...kUk.....",
        "......k..........k......",
        "........................",
        "........................",
    ], en_pal);

    // (10,3) TrainingDummy0: wooden post grounded on row 15
    let (x, y, _, _) = SpriteId::TrainingDummy0.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        ".....y.y.y......",
        "....ktttttk.....",
        "....ktbtbtk.....",
        "....ktttttk.....",
        ".....kTTTk......",
        ".kkkktTTTtkkkk..",
        "kTTTtttttttTTTk.",
        ".kkkttrrrttk.kk.",
        "....ktrwrttk....",
        "....kttrrrtk....",
        "....ktttttk.....",
        ".....kTTTk......",
        ".....kTTTk......",
        "....kTTTTTk.....",
        "...kkkkkkkkk....",
    ], en_pal);

    // (11,3) TrainingDummy1: slightly tilted wobble, grounded on row 15
    let (x, y, _, _) = SpriteId::TrainingDummy1.pixel_rect();
    c.blit_grid(x, y, &[
        "................",
        "......y.y.y.....",
        ".....ktttttk....",
        ".....ktbtbtk....",
        ".....ktttttk....",
        "......kTTTk.....",
        "..kkkktTTTtkkkk.",
        ".kTTTtttttttTTTk",
        "..kkkttrrrttk.kk",
        ".....ktrwrttk...",
        ".....kttrrrtk...",
        ".....ktttttk....",
        ".....kTTTk......",
        ".....kTTTk......",
        "....kTTTTTk.....",
        "...kkkkkkkkk....",
    ], en_pal);

    // (12,3) FriendlySkull0: cute floating skull wreathed in amber flame
    let (x, y, _, _) = SpriteId::FriendlySkull0.pixel_rect();
    c.blit_grid(x, y, &[
        "......o.........",
        "....ooyoo.......",
        "...oyyyyoo......",
        "..ooykkkkkoo....",
        "..oykwwwwwkoy...",
        ".ooykwwwwwkoy...",
        "..oykwbwbwkoy...",
        "..ookwwwwwkoo...",
        "...okwwbwwko....",
        "....kwwkwkk.....",
        ".....kkkkk......",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], en_pal);

    // (13,3) FriendlySkull1
    let (x, y, _, _) = SpriteId::FriendlySkull1.pixel_rect();
    c.blit_grid(x, y, &[
        "........o.......",
        ".....ooyyo......",
        "...ooyyyyoo.....",
        "..ooykkkkkoo....",
        "..oykwwwwwkoy...",
        "..oykwwwwwkoy...",
        "..oykwbwbwkoy...",
        "...okwwwwwko....",
        "...okwwbwwko....",
        "....kwwkwkk.....",
        ".....kkkkk......",
        "................",
        "................",
        "................",
        "................",
        "................",
    ], en_pal);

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

fn paint_lich_and_props(c: &mut Canvas) {
    let boss_pal = |ch: u8| -> [u8; 4] {
        match ch {
            b'k' => [12, 9, 22, 255],
            b'b' => [5, 4, 11, 255],
            b'w' => [238, 234, 222, 255], // skull bone
            b'W' => [174, 166, 156, 255], // bone shade
            b'y' => [252, 208, 76, 255],  // royal crown gold
            b'Y' => [164, 122, 34, 255],  // dark gold
            b'v' => [186, 92, 255, 255],  // phylactery violet
            b'V' => [94, 40, 152, 255],   // royal mantle violet
            b'p' => [52, 24, 86, 255],    // deep mantle shadow
            b'n' => [68, 250, 146, 255],  // blazing lich emerald eyes!
            b'N' => [24, 164, 96, 255],
            b'G' => [244, 255, 248, 255], // white-hot soul core
            _ => CLEAR,
        }
    };

    // (0,64) ReliquaryLich0 (24x24 imposing crowned skull boss!)
    let (x, y, _, _) = SpriteId::ReliquaryLich0.pixel_rect();
    c.blit_grid(x, y, &[
        "........k..kk..k........",
        ".......kykkyykyk........",
        "......kyykyvvykyk.......",
        "......kYYYYYYYYYk.......",
        ".....kkwwwwwwwwwkk......",
        "....kwwwwwwwwwwwwwk.....",
        "....kwwwbbbwwwbbbwk.....",
        "....kwwbGnnbwbGnnbk.....",
        "....kwwwbbbwwwbbbwk.....",
        "....kwwwwwwbbbwwwwk.....",
        ".....kwwWwwwwwwwWk......",
        "...kkVkkwkwkwkwkkVkk....",
        "..kVVvvVkkkkkkkVvvVVk...",
        ".kVVvvVVkwwVwwkVVvvVVk..",
        ".kVvvVVkwwvGvwwkVVvvVk..",
        "kwkVVppkwvGGGvwkppVVkwk.",
        "kwkVpppkwvvGvvWkpppVkwk.",
        ".k.kVppkkwwvwwkkppVk.k..",
        "...kVppVVkwwwkVVppVk....",
        "...kVpppVVkkkVVpppVk....",
        "....kppVVpppppVVppk.....",
        "....kpVppkpppkppVpk.....",
        ".....kk..k.k.k..kk......",
        "........................",
    ], boss_pal);

    // (24,64) ReliquaryLich1 (hovering casting pose, raised hands, blazing phylactery!)
    let (x, y, _, _) = SpriteId::ReliquaryLich1.pixel_rect();
    c.blit_grid(x, y, &[
        ".......k...kk...k.......",
        "......kyk.kyyk.kyk......",
        "......kyykyvvykyyk......",
        "......kYYYYYYYYYYk......",
        ".....kkwwwwwwwwwkk......",
        "....kwwwwwwwwwwwwwk.....",
        "....kwwwbbbwwwbbbwk.....",
        "....kwwbnGnbwbnGnbk.....",
        "....kwwwbbbwwwbbbwk.....",
        "kn..kwwwwwwbbbwwwwk..nk.",
        "kwk..kwwWwwwwwwwWk..kwk.",
        "kwk.kVkkwkwkwkwkkVk.kwk.",
        ".kkkVVvvVkkkkkVvvVVkkk..",
        "..kVVvvVVkwvvwkVVvvVVk..",
        "..kVvvVVkwvGGvwkVVvvVk..",
        "..kVVppkwvGGGGvwkppVVk..",
        "...kVppkwvvGGvvWkppVk...",
        "...kVppkkwwvvwwkkppVk...",
        "....kppVVkwwwkVVpppk....",
        "....kpppVVkkkVVpppk.....",
        ".....kppVVpppVVppk......",
        ".....kpVpkpppkpVpk......",
        "......kk..k.k..kk.......",
        "........................",
    ], boss_pal);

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

    // (4,4) PropStoneBoulder: heavy chiseled dungeon boulder
    let (x, y, _, _) = SpriteId::PropStoneBoulder.pixel_rect();
    c.blit_grid(x, y, &[
        "....kkkkkkkk....",
        "..kkllhhhhllkk..",
        ".kllhllllllmmmk.",
        ".kllllllllkmmmk.",
        "kllllllmmmkmmmmk",
        "kllllmmmmkmmmdmk",
        "kllmmmmmmkmmddmk",
        "klmmmmkmmmmmddmk",
        "kmmmmmkmmmmddddk",
        "kmmmmmmkmmdddddk",
        "kdmmmmmmmmdddddk",
        ".kddmmmmmdddddk.",
        ".kddddddddddddk.",
        "..kkddddddddkk..",
        "....kkkkkkkk....",
        "................",
    ], prop_pal);

    // (5,4) PropOilCask: iron-banded dark oak barrel with oil drop emblem
    let (x, y, _, _) = SpriteId::PropOilCask.pixel_rect();
    c.blit_grid(x, y, &[
        "...kkkkkkkkkk...",
        "..kTTttttttTTk..",
        ".kIIIIIIIIIIIIk.",
        ".kiittttttTtiik.",
        "kTtttttbttttttTk",
        "kTttttbbbtttttTk",
        "kTtttbbbbbttttTk",
        "kIIIIIIIIIIIIIIk",
        "kTtttbbbbbttttTk",
        "kTttttbbbtttttTk",
        "kTttttttttttttTk",
        ".kIIIIIIIIIIIIk.",
        ".kTTttttttttTTk.",
        "..kTTTTTTTTTTk..",
        "...kkkkkkkkkk...",
        "................",
    ], prop_pal);

    // (6,4) PropGlassPrism: sparkling diamond crystal prism with rainbow facets
    let (x, y, _, _) = SpriteId::PropGlassPrism.pixel_rect();
    c.blit_grid(x, y, &[
        ".......kk.......",
        "......kzzk......",
        ".....kzCCzk.....",
        "....kzCCCCpk....",
        "...kzCCzCCppk...",
        "..kzCCzzzCCppk..",
        ".kzCCCzzzCCcppk.",
        ".kCCCcczccCCupk.",
        "..kCCccccCCuuk..",
        "...kCccccCuuk...",
        "....kCccCuuk....",
        ".....kCCuuk.....",
        "....kkduudkk....",
        "...kddmmmmddk...",
        "....kkkkkkkk....",
        "................",
    ], prop_pal);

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

    // (8,4) PropShieldMonolith: faceted violet crystalline obelisk pillar
    let (x, y, _, _) = SpriteId::PropShieldMonolith.pixel_rect();
    c.blit_grid(x, y, &[
        "......kkkk......",
        ".....kppppk.....",
        "....kpvvvvpk....",
        "...kpvvzzvvpk...",
        "...kpvvzzvvVk...",
        "...kvvvzzvvVk...",
        "...kvvvvvvvVk...",
        "...kvvvzzvvVk...",
        "...kvvvzzvvVk...",
        "...kVvvzzvvVk...",
        "...kVvvvvvvVk...",
        "...kVVvvvvVVk...",
        "..kddVVVVVVddk..",
        "..kddddddddddk..",
        "...kkkkkkkkkk...",
        "................",
    ], prop_pal);

    // (9,4) PropIceWall: jagged translucent glacier barricade
    let (x, y, _, _) = SpriteId::PropIceWall.pixel_rect();
    c.blit_grid(x, y, &[
        "..k....kk....k..",
        ".kzk..kzzk..kzk.",
        ".kzCk.kzCk.kCzk.",
        "kzCCckzCCckCCzuk",
        "kCCcczCCCczCCuuk",
        "kCcccCCCCccCCuuk",
        "kCcczCCCCcccCuuk",
        "kCCzCCCCCCccCuuk",
        "kCCCCCCCCcccCuuk",
        "kCccCCCCCccCCuuk",
        "kCcccCCCcccCCuuk",
        "kucccCCCcccuuuuk",
        "kuuuccccccuuuuuk",
        ".kuuuuuuuuuuuuk.",
        "..kkkkkkkkkkkk..",
        "................",
    ], prop_pal);

    // (10,4) PropTorch0: wrought-iron sconce brazier flame frame 0
    let (x, y, _, _) = SpriteId::PropTorch0.pixel_rect();
    c.blit_grid(x, y, &[
        ".......r........",
        "......roy.......",
        ".....rozyo......",
        ".....oyzzyo.....",
        "....royzzyor....",
        "....rrooyorr....",
        ".....kkrrkk.....",
        "...kkIIIIIIkk...",
        "...kiiiiiiiik...",
        "....kiidddik....",
        ".....kiiiik.....",
        "......kiik......",
        "......kiik......",
        ".....kIIIIk.....",
        "....kkkkkkkk....",
        "................",
    ], prop_pal);

    // (11,4) PropTorch1: flame frame 1
    let (x, y, _, _) = SpriteId::PropTorch1.pixel_rect();
    c.blit_grid(x, y, &[
        "........r.......",
        "......yor.......",
        ".....oyzor......",
        "....oyzzzyo.....",
        "....royyyoor....",
        ".....rooorr.....",
        ".....kkrrkk.....",
        "...kkIIIIIIkk...",
        "...kiiiiiiiik...",
        "....kiidddik....",
        ".....kiiiik.....",
        "......kiik......",
        "......kiik......",
        ".....kIIIIk.....",
        "....kkkkkkkk....",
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

    // (15,4) PropShieldDomeIcon: faceted violet dome emblem
    let (x, y, _, _) = SpriteId::PropShieldDomeIcon.pixel_rect();
    c.blit_grid(x, y, &[
        "....kkkkkkkk....",
        "..kkppvvvvppkk..",
        ".kppzzvvvvvvppk.",
        ".kpzvvvvvvvvvpk.",
        "kpvvvppvvppvvvpk",
        "kvvvpvvvvvvpvvvk",
        "kvvvvvvvvvvvvvvk",
        "kVvvvvvvvvvvvvVk",
        "kVVvvvvvvvvvvVVk",
        ".kVVvvvvvvvvVVk.",
        ".kVVVvvvvvvVVVk.",
        "..kkVVVVVVVVkk..",
        "....kkkkkkkk....",
        "................",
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
