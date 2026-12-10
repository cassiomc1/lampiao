//! Destination presets for `lampiao export --target <name>`: unit scale, up axis and a triangle budget per
//! destination tool. They only touch what a file format leaves open:
//! - glTF (`.glb`) is meters and Y-up by its spec, and USD carries `metersPerUnit`/`upAxis` metadata, so the
//!   preset never rescales or rotates them;
//! - OBJ, STL and PLY carry no unit or axis, so the preset bakes the destination's scale and up axis into them.
//!
//! Each row says where its numbers come from (`source`). A value that was not checked against the
//! destination's own documentation says so: it is a convention, not a cited rule.

use glam::{Mat4, Vec4};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Up {
    Y,
    Z,
}

#[derive(Debug, Clone, Copy)]
pub struct ExportTarget {
    pub name: &'static str,
    /// destination units per meter in unit-less formats (OBJ/STL/PLY)
    pub units_per_m: f32,
    /// up axis written into unit-less formats
    pub up: Up,
    /// triangles per object, when the destination states a limit
    pub max_tris: Option<usize>,
    /// extensions the destination is expected to import (a convention, reported in the `target` event only)
    pub formats: &'static [&'static str],
    pub source: &'static str,
}

pub const EXPORT_TARGETS: &[ExportTarget] = &[
    ExportTarget {
        name: "blender",
        units_per_m: 1.0,
        up: Up::Z,
        max_tris: None,
        formats: &["glb", "obj", "ply", "stl", "usda", "usdz"],
        source: "Blender 5.3 factory startup: unit_settings METRIC, scale_length 1.0, METERS; its glTF exporter converts to \"glTF convention, +Y up\" (Blender itself is Z-up)",
    },
    ExportTarget {
        name: "godot",
        units_per_m: 1.0,
        up: Up::Y,
        max_tris: None,
        formats: &["glb", "tscn", "obj"],
        source: "Godot docs, introduction to 3D: \"1 unit being equal to 1 meter\", \"The Y coordinate is used for up\"",
    },
    ExportTarget {
        name: "unity",
        units_per_m: 1.0,
        up: Up::Y,
        max_tris: None,
        formats: &["glb", "obj"],
        source: "Unity manual, FBX importer: \"1 m in the game world to be 1 unit\"; scripting API, Vector3.up: \"Shorthand for writing Vector3(0, 1, 0)\"; glb needs a glTF importer package",
    },
    ExportTarget {
        name: "unreal",
        units_per_m: 100.0,
        up: Up::Z,
        max_tris: None,
        formats: &["glb", "obj", "usda", "usdz"],
        source: "Unreal docs: \"left-handed and uses a Z-up axis\"; units of measurement: distance defaults to centimeters",
    },
    ExportTarget {
        name: "roblox",
        units_per_m: 1.0,
        up: Up::Y,
        max_tris: Some(20_000),
        formats: &["obj", "glb"],
        source: "Roblox Creator Hub, CFrames: \"the global Y axis pointing straight up\"; mesh specifications: \"Individual meshes can not exceed 20,000 triangles\" (it recommends .fbx, which lampiao does not write)",
    },
];

pub fn find(name: &str) -> Result<&'static ExportTarget, String> {
    EXPORT_TARGETS.iter().find(|t| t.name == name).ok_or_else(|| {
        let valid: Vec<&str> = EXPORT_TARGETS.iter().map(|t| t.name).collect();
        format!("invalid export target \"{name}\". Use: {}", valid.join(", "))
    })
}

/// Lower-case extension of an output path (`-` uses `out_fmt`).
pub fn ext_of(path: &str) -> String {
    std::path::Path::new(path).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// Matrix applied to the world (Lampião is Z-up, meters) before the writer runs, so the written file ends up in
/// the target's unit and axis. Identity for formats whose unit and axis are fixed by spec or metadata.
pub fn world_fix(t: &ExportTarget, ext: &str) -> Mat4 {
    let s = Mat4::from_scale(glam::Vec3::splat(t.units_per_m));
    // (x, y, z) → (x, z, −y): Z-up world written as Y-up
    let z_to_y = Mat4::from_cols(Vec4::new(1.0, 0.0, 0.0, 0.0), Vec4::new(0.0, 0.0, -1.0, 0.0), Vec4::new(0.0, 1.0, 0.0, 0.0), Vec4::W);
    match ext {
        // STL and PLY are written as-is (Z-up)
        "stl" | "ply" => match t.up {
            Up::Z => s,
            Up::Y => s * z_to_y,
        },
        // the OBJ writer already converts Z-up → Y-up; a Z-up destination undoes it
        "obj" => match t.up {
            Up::Y => s,
            Up::Z => s * z_to_y.inverse(),
        },
        _ => Mat4::IDENTITY,
    }
}

/// Warnings for a finished export: objects over the destination's (sourced) triangle budget.
pub fn check(t: &ExportTarget, tris_per_obj: &[(String, usize)]) -> Vec<String> {
    let mut w = Vec::new();
    if let Some(max) = t.max_tris {
        for (name, n) in tris_per_obj {
            if *n > max {
                w.push(format!("target {}: object {name} has {n} triangles, over the {max} per mesh", t.name));
            }
        }
    }
    w
}

pub fn json_of(t: &ExportTarget, ext: &str) -> Value {
    let applied = !matches!(ext, "glb" | "usda" | "usdz" | "tscn" | "xml" | "urdf" | "3mf" | "ifc");
    json!({
        "name": t.name,
        "units_per_m": t.units_per_m,
        "up": if t.up == Up::Y { "Y" } else { "Z" },
        "max_tris": t.max_tris,
        "scale_axis_baked": applied,
        "format_expected": t.formats.contains(&ext),
        "source": t.source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn unknown_target_lists_valid() {
        let e = find("maya").unwrap_err();
        assert!(e.contains("unreal") && e.contains("roblox"));
    }

    #[test]
    fn spec_fixed_formats_are_untouched() {
        for t in EXPORT_TARGETS {
            for ext in ["glb", "usda", "usdz", "tscn"] {
                assert_eq!(world_fix(t, ext), Mat4::IDENTITY, "{} {ext}", t.name);
            }
        }
    }

    #[test]
    fn unreal_stl_is_centimeters_z_up() {
        let m = world_fix(find("unreal").unwrap(), "stl");
        assert!((m.transform_point3(Vec3::new(0.0, 0.0, 1.0)) - Vec3::new(0.0, 0.0, 100.0)).length() < 1e-4);
    }

    #[test]
    fn unity_stl_is_y_up() {
        let m = world_fix(find("unity").unwrap(), "stl");
        assert!((m.transform_point3(Vec3::new(0.0, 0.0, 1.0)) - Vec3::Y).length() < 1e-5);
        assert!((m.transform_point3(Vec3::new(0.0, 1.0, 0.0)) - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);
    }

    #[test]
    fn blender_obj_undoes_the_writer_y_up() {
        // the OBJ writer maps (x, y, z) → (x, z, −y); composed with the fix, Z-up comes out unchanged
        let m = world_fix(find("blender").unwrap(), "obj");
        let p = m.transform_point3(Vec3::new(1.0, 2.0, 3.0));
        let written = Vec3::new(p.x, p.z, -p.y);
        assert!((written - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
    }

    #[test]
    fn roblox_budget_warning_and_format_note() {
        let t = find("roblox").unwrap();
        assert!(check(t, &[("a".into(), 20_000)]).is_empty());
        let w = check(t, &[("a".into(), 20_001)]);
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("20001"));
        assert_eq!(json_of(t, "stl")["format_expected"], false);
        assert_eq!(json_of(t, "obj")["format_expected"], true);
    }

    #[test]
    fn every_row_states_its_source() {
        assert!(EXPORT_TARGETS.iter().all(|t| !t.source.is_empty()));
    }
}
