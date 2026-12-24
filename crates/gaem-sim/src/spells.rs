use gaem_proto::{CastMode, ChannelKind, Element};

const FIRE_STEMS: [&str; 5] = ["SCROM", "SNARK", "BLISP", "TINDLE", "CHARP"];
const ICE_STEMS: [&str; 5] = ["GLINT", "CHUND", "SLURB", "PLIM", "FROTH"];
const SHOCK_STEMS: [&str; 5] = ["FLIM", "ZORP", "SKRIT", "TWIZ", "VOLK"];
const SHIELD_STEMS: [&str; 5] = ["BUNDL", "CLUMP", "GRONK", "DORP", "BULF"];

const FORWARD_SUFFIXES: [&str; 3] = ["ATE", "LE", "IFY"];
const SELF_SUFFIXES: [&str; 2] = ["OID", "OSIS"];
const AOE_SUFFIXES: [&str; 3] = ["AGE", "ITUDE", "ATION"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NovaElement {
    Fire,
    Ice,
    Shock,
    Steam,
}

/// Canonical spell classification produced from 1..=3 queued elements and a cast mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpellAction {
    /// Shield + Shock + Fire (any order): revive fallen teammates.
    Revive,
    /// Ice + Shock + Shield (any order): phase-dash blink along aim direction.
    Blink,
    /// Fire + Fire + Shock (any order): delayed meteor slam breaking CrackedWalls & boss wards.
    Meteor,

    // Forward channeled streams (active while cast_forward_down is held, up to 2.8s).
    Channel {
        kind: ChannelKind,
        power: u8,
    },

    // Forward instant spells.
    Fireball {
        power: u8,
    },
    Icicle {
        power: u8,
    },
    SteamOrb {
        power: u8,
    },
    ShieldMonolith {
        power: u8,
    },
    ShieldDome {
        power: u8,
    },
    IceWall {
        power: u8,
    },
    HeatedMonolith {
        power: u8,
    },
    ChargedDome {
        power: u8,
    },

    // Self-cast spells.
    SelfFreeze {
        power: u8,
    },
    WarmCleanse {
        power: u8,
    },
    PersonalWard {
        element: Element,
        power: u8,
    },
    ShockJolt {
        power: u8,
        bonus: Option<Element>,
    },
    SteamShroud {
        power: u8,
    },

    // AoE nova spells.
    KineticShove {
        power: u8,
        bonus: Option<Element>,
    },
    ElementalNova {
        element: NovaElement,
        power: u8,
        secondary_shock: bool,
    },
}

/// Counts of (fire, ice, shock, shield) in a spell queue.
#[inline]
pub fn count_elements(elements: &[Element]) -> (u8, u8, u8, u8) {
    let mut f = 0u8;
    let mut i = 0u8;
    let mut z = 0u8;
    let mut s = 0u8;
    for &e in elements.iter().take(3) {
        match e {
            Element::Fire => f += 1,
            Element::Ice => i += 1,
            Element::Shock => z += 1,
            Element::Shield => s += 1,
        }
    }
    (f, i, z, s)
}

/// Returns `Some(ChannelKind)` if releasing `elements` in `CastMode::Forward` produces a channeled beam/cone.
pub fn channel_kind_for_forward(elements: &[Element]) -> Option<ChannelKind> {
    match classify_spell(elements, CastMode::Forward)? {
        SpellAction::Channel { kind, .. } => Some(kind),
        _ => None,
    }
}

/// Classifies 1..=3 queued elements and a cast mode into a concrete `SpellAction`.
pub fn classify_spell(elements: &[Element], mode: CastMode) -> Option<SpellAction> {
    if elements.is_empty() {
        return None;
    }
    let (f, i, z, s) = count_elements(elements);
    let power = (f + i + z + s).clamp(1, 3);

    // Special 3-element recipes (order-independent).
    if s == 1 && z == 1 && f == 1 && i == 0 {
        return Some(SpellAction::Revive);
    }
    if i == 1 && z == 1 && s == 1 && f == 0 {
        return Some(SpellAction::Blink);
    }
    if f == 2 && z == 1 && i == 0 && s == 0 {
        return Some(SpellAction::Meteor);
    }

    match mode {
        CastMode::Forward => {
            // Channeled forward beams & cones
            if z > 0 && f == 0 && i == 0 && s == 0 {
                return Some(SpellAction::Channel {
                    kind: ChannelKind::ShockBeam,
                    power: z,
                });
            }
            if z > 0 && i > 0 && f == 0 && s == 0 {
                return Some(SpellAction::Channel {
                    kind: ChannelKind::CryoBeam,
                    power,
                });
            }
            if f > 0 && z > 0 && s == 0 {
                // Covers F+Z, F+ZZ, F+Z+I (2F+Z already matched Meteor above)
                return Some(SpellAction::Channel {
                    kind: ChannelKind::Flamethrower,
                    power,
                });
            }

            // Instant forward spells
            if s > 0 {
                if i > 0 && f == 0 && z == 0 {
                    return Some(SpellAction::IceWall { power });
                }
                if f > 0 {
                    // Covers S+F, SS+F, S+FF, S+F+I
                    return Some(SpellAction::HeatedMonolith { power });
                }
                if z > 0 {
                    // Covers S+Z, SS+Z, S+ZZ
                    return Some(SpellAction::ChargedDome { power });
                }
                if s >= 2 {
                    return Some(SpellAction::ShieldDome { power: s });
                }
                return Some(SpellAction::ShieldMonolith { power: 1 });
            }

            if f > 0 && i > 0 {
                return Some(SpellAction::SteamOrb { power });
            }
            if f > 0 {
                return Some(SpellAction::Fireball { power: f });
            }
            Some(SpellAction::Icicle { power: i })
        }

        CastMode::SelfCast => {
            if s > 0 {
                let ward_elem = if f > 0 {
                    Element::Fire
                } else if i > 0 {
                    Element::Ice
                } else if z > 0 {
                    Element::Shock
                } else {
                    Element::Shield
                };
                return Some(SpellAction::PersonalWard {
                    element: ward_elem,
                    power,
                });
            }
            if i > 0 && f == 0 && z == 0 {
                return Some(SpellAction::SelfFreeze { power: i });
            }
            if f > 0 && i == 0 && z == 0 {
                return Some(SpellAction::WarmCleanse { power: f });
            }
            if f > 0 && i > 0 && z == 0 {
                return Some(SpellAction::SteamShroud { power });
            }
            let bonus = if f > 0 {
                Some(Element::Fire)
            } else if i > 0 {
                Some(Element::Ice)
            } else {
                None
            };
            Some(SpellAction::ShockJolt { power, bonus })
        }

        CastMode::AoE => {
            if s > 0 {
                let bonus = if f > 0 {
                    Some(Element::Fire)
                } else if i > 0 {
                    Some(Element::Ice)
                } else if z > 0 {
                    Some(Element::Shock)
                } else {
                    None
                };
                return Some(SpellAction::KineticShove { power, bonus });
            }
            if f > 0 && i > 0 {
                return Some(SpellAction::ElementalNova {
                    element: NovaElement::Steam,
                    power,
                    secondary_shock: z > 0,
                });
            }
            if f > 0 {
                return Some(SpellAction::ElementalNova {
                    element: NovaElement::Fire,
                    power,
                    secondary_shock: z > 0,
                });
            }
            if i > 0 {
                return Some(SpellAction::ElementalNova {
                    element: NovaElement::Ice,
                    power,
                    secondary_shock: z > 0,
                });
            }
            Some(SpellAction::ElementalNova {
                element: NovaElement::Shock,
                power,
                secondary_shock: false,
            })
        }
    }
}

#[inline]
fn stem_table(e: Element) -> &'static [&'static str; 5] {
    match e {
        Element::Fire => &FIRE_STEMS,
        Element::Ice => &ICE_STEMS,
        Element::Shock => &SHOCK_STEMS,
        Element::Shield => &SHIELD_STEMS,
    }
}

#[inline]
fn suffix_for(mode: CastMode, hash: usize) -> &'static str {
    match mode {
        CastMode::Forward => FORWARD_SUFFIXES[hash % FORWARD_SUFFIXES.len()],
        CastMode::SelfCast => SELF_SUFFIXES[hash % SELF_SUFFIXES.len()],
        CastMode::AoE => AOE_SUFFIXES[hash % AOE_SUFFIXES.len()],
    }
}

/// Deterministic Surreal Cursed Pseudo-English single-word compounding spell chant generator.
///
/// Produces ONE uppercase pseudo-English word ending with `!` (no hyphens, no spaces),
/// distinct across every element combination and cast mode.
pub fn generate_chant(elements: &[Element], mode: CastMode) -> String {
    if elements.is_empty() {
        return match mode {
            CastMode::Forward => "PLIMBLISPATE!".to_string(),
            CastMode::SelfCast => "PLIMBLISPOID!".to_string(),
            CastMode::AoE => "PLIMBLISPAGE!".to_string(),
        };
    }

    let (f, i, z, s) = count_elements(elements);

    // Signature curated chants matching key iconic combos.
    match ((f, i, z, s), mode) {
        ((1, 0, 1, 0), CastMode::Forward) => return "SCROMZORPATE!".to_string(),
        ((0, 1, 0, 0), CastMode::SelfCast) => return "CHUNDGLINTOID!".to_string(),
        ((1, 1, 0, 0), CastMode::Forward) => return "BLISPGLINTLE!".to_string(),
        ((0, 0, 0, 1), CastMode::AoE) => return "BUNDLGRONKAGE!".to_string(),
        ((1, 0, 1, 1), CastMode::Forward) => return "CLUMPZORPTINDLE!".to_string(),
        ((1, 0, 1, 1), CastMode::SelfCast) => return "CLUMPZORPTINDLOID!".to_string(),
        ((1, 0, 1, 1), CastMode::AoE) => return "CLUMPZORPTINDLAGE!".to_string(),
        ((0, 1, 1, 1), CastMode::Forward) => return "GLINTFLIMDORP!".to_string(),
        ((0, 1, 1, 1), CastMode::SelfCast) => return "GLINTFLIMDORPOID!".to_string(),
        ((0, 1, 1, 1), CastMode::AoE) => return "GLINTFLIMDORPAGE!".to_string(),
        ((2, 0, 1, 0), CastMode::Forward) => return "SNARKSCROMZORP!".to_string(),
        ((2, 0, 1, 0), CastMode::SelfCast) => return "SNARKSCROMZORPOID!".to_string(),
        ((2, 0, 1, 0), CastMode::AoE) => return "SNARKSCROMZORPAGE!".to_string(),
        _ => {}
    }

    let hash = (f as usize) * 31
        + (i as usize) * 17
        + (z as usize) * 13
        + (s as usize) * 7
        + match mode {
            CastMode::Forward => 1,
            CastMode::SelfCast => 2,
            CastMode::AoE => 3,
        };

    // Build canonical stem compound uniquely identifying the element multiset.
    // Disjoint stem tables + disjoint stem-index patterns per multiplicity guarantee
    // zero collisions across all 34 unordered multisets × 3 cast modes = 102 chants.
    let counts = [
        (Element::Fire, f),
        (Element::Ice, i),
        (Element::Shock, z),
        (Element::Shield, s),
    ];

    let total = f + i + z + s;
    let mut body = String::with_capacity(24);

    if total == 1 {
        // Single element (1): stems [0] + [2] (distinct from double [1]+[3] and triple [4]+[0]+[1])
        for &(elem, c) in &counts {
            if c == 1 {
                let tbl = stem_table(elem);
                body.push_str(tbl[0]);
                body.push_str(tbl[2]);
            }
        }
    } else if total == 2 {
        // Either double (2 of one) or pair (1 + 1)
        let mut handled_double = false;
        for &(elem, c) in &counts {
            if c == 2 {
                let tbl = stem_table(elem);
                body.push_str(tbl[1]);
                body.push_str(tbl[3]);
                handled_double = true;
            }
        }
        if !handled_double {
            // Pair of two distinct elements in canonical order
            for &(elem, c) in &counts {
                if c == 1 {
                    let tbl = stem_table(elem);
                    body.push_str(tbl[0]);
                }
            }
        }
    } else {
        // total == 3
        let mut handled_triple = false;
        for &(elem, c) in &counts {
            if c == 3 {
                let tbl = stem_table(elem);
                body.push_str(tbl[4]);
                body.push_str(tbl[0]);
                body.push_str(tbl[1]);
                handled_triple = true;
            }
        }
        if !handled_triple {
            // Either 2+1 or 1+1+1
            let has_two = counts.iter().any(|&(_, c)| c == 2);
            if has_two {
                // Put the doubled element's 2 stems first, then the singleton element's stem.
                for &(elem, c) in &counts {
                    if c == 2 {
                        let tbl = stem_table(elem);
                        body.push_str(tbl[1]);
                        body.push_str(tbl[2]);
                    }
                }
                for &(elem, c) in &counts {
                    if c == 1 {
                        let tbl = stem_table(elem);
                        body.push_str(tbl[3]);
                    }
                }
            } else {
                // Three distinct elements: take stem[2] from each in canonical order
                for &(elem, c) in &counts {
                    if c == 1 {
                        let tbl = stem_table(elem);
                        body.push_str(tbl[2]);
                    }
                }
            }
        }
    }

    let suffix = suffix_for(mode, hash);
    body.push_str(suffix);
    body.push('!');
    body
}
