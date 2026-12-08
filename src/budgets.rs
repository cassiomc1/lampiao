//! Per-target budgets for `lampiao check --target <target>`: triangles per object, maximum texture side and
//! the number of LOD levels the target expects. Each number is a planning default, not a limit enforced by
//! an engine: the table says so per row (`source`), so an agent does not mistake a default for an official limit.
//! It does not replace `--profile`, which stays the geometry check; `--target` adds budgets on top of it.

use serde_json::{json, Value};

/// A destination target and its budgets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub name: &'static str,
    /// maximum triangles per object (planning default for the target)
    pub max_tris: usize,
    /// maximum texture side in pixels (planning default for the target)
    pub max_texture: u32,
    /// suggested LOD levels, counting LOD0
    pub lod_levels: usize,
    /// where the number comes from: the default is this project's planning, not an engine rule
    pub source: &'static str,
}

pub const TARGETS: &[Target] = &[
    Target {
        name: "game",
        max_tris: 100_000,
        max_texture: 2048,
        lod_levels: 3,
        source: "lampiao default: --profile game (100k) + 2048 px and 3 LODs as planning",
    },
    Target {
        name: "unity",
        max_tris: 20_000,
        max_texture: 2048,
        lod_levels: 3,
        source: "lampiao planning for Unity (no official limit cited)",
    },
    Target {
        name: "mobile",
        max_tris: 5_000,
        max_texture: 1024,
        lod_levels: 2,
        source: "lampiao planning for mobile (no official limit cited)",
    },
    Target {
        name: "print",
        max_tris: 2_000_000,
        max_texture: 8192,
        lod_levels: 1,
        source: "lampiao planning for 3D printing (closed mesh and one LOD)",
    },
];

/// The target by name, or an error that lists the valid ones.
pub fn find(name: &str) -> Result<&'static Target, String> {
    TARGETS.iter().find(|t| t.name == name).ok_or_else(|| {
        let valid: Vec<&str> = TARGETS.iter().map(|t| t.name).collect();
        format!("invalid target \"{name}\". Use: {}", valid.join(", "))
    })
}

/// Checks an object against the target. `tris` is the measured count; `texture_sides` are the sides (width and height) of
/// the textures the object uses, already read by the caller. Returns the violations as text, in a stable order.
pub fn violations(target: &Target, tris: usize, texture_sides: &[(String, u32, u32)]) -> Vec<String> {
    let mut out = Vec::new();
    if tris > target.max_tris {
        out.push(format!("{tris} triangles exceed the budget of {} for {}", target.max_tris, target.name));
    }
    for (path, w, h) in texture_sides {
        let side = (*w).max(*h);
        if side > target.max_texture {
            out.push(format!("texture {path} ({w}x{h}) exceeds {} px for {}", target.max_texture, target.name));
        }
    }
    out
}

/// The target as JSON, for the `check` answer.
pub fn json_of(target: &Target) -> Value {
    json!({
        "name": target.name,
        "max_tris": target.max_tris,
        "max_texture": target.max_texture,
        "lod_levels": target.lod_levels,
        "source": target.source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_accepts_known_and_lists_valid_on_error() {
        assert_eq!(find("unity").unwrap().name, "unity");
        let err = find("roblox").unwrap_err();
        assert!(err.contains("game") && err.contains("mobile") && err.contains("print"));
    }

    #[test]
    fn triangle_budget_is_strict_and_reported() {
        let m = find("mobile").unwrap();
        assert!(violations(m, 5_000, &[]).is_empty(), "exactly at the limit is not a violation");
        let v = violations(m, 5_001, &[]);
        assert_eq!(v.len(), 1);
        assert!(v[0].contains("5001") && v[0].contains("mobile"));
    }

    #[test]
    fn texture_side_uses_longest_edge() {
        let m = find("mobile").unwrap();
        let v = violations(m, 10, &[("a.png".into(), 1024, 1024), ("b.png".into(), 1025, 512)]);
        assert_eq!(v.len(), 1);
        assert!(v[0].contains("b.png") && v[0].contains("1024"));
    }

    #[test]
    fn every_target_states_its_source() {
        assert!(TARGETS.iter().all(|t| !t.source.is_empty()));
    }
}
