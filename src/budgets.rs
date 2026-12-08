//! Orçamentos por alvo de destino para `lampiao check --target <alvo>`: triângulos por objeto, lado máximo de textura e
//! o número de níveis de LOD que o alvo espera. Cada número é um padrão de planejamento, não um limite cobrado por
//! uma engine: a tabela diz isso por linha (`source`), para que um agente não confunda um padrão com um limite oficial.
//! Não substitui `--profile`, que continua sendo a checagem de geometria; `--target` soma orçamentos por cima dela.

use serde_json::{json, Value};

/// Um alvo de destino e seus orçamentos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub name: &'static str,
    /// triângulos máximos por objeto (padrão de planejamento para o alvo)
    pub max_tris: usize,
    /// lado máximo de textura em pixels (padrão de planejamento para o alvo)
    pub max_texture: u32,
    /// níveis de LOD sugeridos, contando o LOD0
    pub lod_levels: usize,
    /// de onde vem o número: o padrão é um planejamento deste projeto, não uma regra da engine
    pub source: &'static str,
}

pub const TARGETS: &[Target] = &[
    Target {
        name: "game",
        max_tris: 100_000,
        max_texture: 2048,
        lod_levels: 3,
        source: "padrão do lampiao: --profile game (100k) + 2048 px e 3 LODs como planejamento",
    },
    Target {
        name: "unity",
        max_tris: 20_000,
        max_texture: 2048,
        lod_levels: 3,
        source: "planejamento do lampiao para Unity (sem limite oficial citado)",
    },
    Target {
        name: "mobile",
        max_tris: 5_000,
        max_texture: 1024,
        lod_levels: 2,
        source: "planejamento do lampiao para celular (sem limite oficial citado)",
    },
    Target {
        name: "print",
        max_tris: 2_000_000,
        max_texture: 8192,
        lod_levels: 1,
        source: "planejamento do lampiao para impressão 3D (malha fechada e um LOD)",
    },
];

/// O alvo pelo nome, ou um erro que lista os válidos.
pub fn find(name: &str) -> Result<&'static Target, String> {
    TARGETS.iter().find(|t| t.name == name).ok_or_else(|| {
        let valid: Vec<&str> = TARGETS.iter().map(|t| t.name).collect();
        format!("alvo inválido \"{name}\". Use: {}", valid.join(", "))
    })
}

/// Avalia um objeto contra o alvo. `tris` é a contagem medida; `texture_sides` são os lados (largura e altura) das
/// texturas que o objeto usa, já lidos pelo chamador. Devolve as violações como texto, em ordem estável.
pub fn violations(target: &Target, tris: usize, texture_sides: &[(String, u32, u32)]) -> Vec<String> {
    let mut out = Vec::new();
    if tris > target.max_tris {
        out.push(format!("{tris} triângulos excede o orçamento de {} para {}", target.max_tris, target.name));
    }
    for (path, w, h) in texture_sides {
        let side = (*w).max(*h);
        if side > target.max_texture {
            out.push(format!("textura {path} ({w}x{h}) excede {} px para {}", target.max_texture, target.name));
        }
    }
    out
}

/// O alvo como JSON, para a resposta do `check`.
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
        assert!(violations(m, 5_000, &[]).is_empty(), "no limite exato não é violação");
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
