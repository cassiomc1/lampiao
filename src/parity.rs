//! Matriz de paridade entre os motores: o que cada um faz, aproxima ou ignora. É a fonte única da tabela em
//! `docs/FORMATO.md` (um teste confere que a tabela do documento é exatamente `table()`) e dos avisos
//! `{"ev":"warn"}` do carregamento (que usam as chaves daqui).

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Sup {
    Yes,
    /// funciona, mas aproximado (nota explica)
    Approx(&'static str),
    /// ignorado (com aviso no carregamento)
    No,
}

#[allow(dead_code)]
pub struct Feat {
    pub key: &'static str,
    pub what: &'static str,
    pub raster: Sup,
    pub path: Sup,
}

use Sup::*;

pub const FEATURES: &[Feat] = &[
    Feat { key: "materials", what: "PBR materials (base, rough, metal, emission, alpha)", raster: Yes, path: Yes },
    Feat { key: "nodes", what: "material node graphs (`nodes` + `out`)", raster: Yes, path: Yes },
    Feat { key: "graph_alpha_shadow", what: "node-graph `alpha` cutting shadows", raster: No, path: Yes },
    Feat { key: "textures", what: "textures, box mapping, normal map, height bump, plaster, wet floor", raster: Yes, path: Yes },
    Feat { key: "glass", what: "glass (`transm`)", raster: Approx("alpha blend with Fresnel, no refraction"), path: Yes },
    Feat { key: "sss", what: "subsurface (`sss`)", raster: Approx("wrap lighting + back light"), path: Approx("diffuse transmission, not random walk") },
    Feat { key: "toon", what: "cel/toon (`toon`)", raster: Yes, path: Yes },
    Feat { key: "unlit", what: "emission only (`unlit`)", raster: Yes, path: Yes },
    Feat { key: "lights", what: "point, spot, sun, area lights with soft shadows", raster: Approx("shadow maps + PCSS"), path: Yes },
    Feat { key: "indirect", what: "bounced (indirect) light", raster: Approx("`post.gi`: one screen-space bounce"), path: Yes },
    Feat { key: "gi", what: "`post.gi`", raster: Yes, path: No },
    Feat { key: "sky", what: "HDRI, dawn mix, camera-only background", raster: Yes, path: Yes },
    Feat { key: "fog", what: "volumetric fog box (`kind: fog`)", raster: Yes, path: Yes },
    Feat { key: "motion_blur", what: "motion blur (`post.motion_blur`)", raster: Yes, path: Yes },
    Feat { key: "outline", what: "ink outline (`post.outline`)", raster: Yes, path: Yes },
    Feat { key: "dof", what: "depth of field (`fstop`)", raster: Approx("post blur by depth"), path: Yes },
    Feat { key: "panoramic", what: "panoramic cameras (`camera.projection`: \"equirect\", \"fisheye\" + `fov`, Blender 5.3)", raster: No, path: Yes },
    Feat { key: "aniso_spec", what: "roughness anisotropy (`aniso`) — specular", raster: No, path: Yes },
    Feat { key: "aniso_transm", what: "roughness anisotropy — glass/transmission (Blender 5.3)", raster: No, path: Yes },
    Feat { key: "vis_cam_shadow", what: "`vis.cam`, `vis.shadow`, `vis.holdout`, `vis.shadow_catcher`, `light_group`", raster: Approx("`cam`/`shadow` only"), path: Yes },
    Feat { key: "vis_diffuse_glossy", what: "`vis.diffuse`, `vis.glossy`", raster: Yes, path: No },
    Feat { key: "geometry", what: "primitives, GLB (skin, shape keys), OBJ/PLY/STL/USDA/FBX, raw, text, grass, hair, rain, particles, simulations, instances", raster: Yes, path: Yes },
    Feat { key: "aov", what: "AOV passes (`post.aov`)", raster: Yes, path: Yes },
    Feat { key: "post", what: "bloom, exposure, AgX looks, transparent film, float compositor", raster: Yes, path: Yes },
];

pub fn get(key: &str) -> &'static Feat {
    FEATURES.iter().find(|f| f.key == key).unwrap_or_else(|| panic!("parity: chave desconhecida {key}"))
}

#[allow(dead_code)]
fn cell(s: Sup) -> String {
    match s {
        Yes => "yes".into(),
        Approx(n) => format!("approx. ({n})"),
        No => "**no** (warn)".into(),
    }
}

/// Tabela em Markdown, como aparece no FORMATO.md.
#[allow(dead_code)]
pub fn table() -> String {
    let mut s = String::from("| feature | raster | path |\n|---|---|---|\n");
    for f in FEATURES {
        s.push_str(&format!("| {} | {} | {} |\n", f.what, cell(f.raster), cell(f.path)));
    }
    s
}

/// Rótulo de aviso para uma chave (o texto que vai em `"what"` do evento warn).
pub fn label(key: &str) -> &'static str {
    get(key).what
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chaves_unicas() {
        for (i, f) in FEATURES.iter().enumerate() {
            assert!(FEATURES[..i].iter().all(|g| g.key != f.key), "chave repetida {}", f.key);
        }
    }

    /// O FORMATO.md traz a tabela gerada entre os marcadores; se o código mudar, o documento tem de mudar junto.
    #[test]
    fn formato_tem_a_tabela_de_paridade() {
        let doc = include_str!("../docs/FORMATO.md");
        let (a, b) = ("<!-- parity:begin -->\n", "<!-- parity:end -->");
        let i = doc.find(a).expect("FORMATO.md sem <!-- parity:begin -->") + a.len();
        let j = doc[i..].find(b).expect("FORMATO.md sem <!-- parity:end -->") + i;
        assert_eq!(&doc[i..j], table(), "tabela de paridade do FORMATO.md desatualizada; cole parity::table()");
    }
}
