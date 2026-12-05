//! Formato de entrada (pensado para agentes): `scene.json` (estático) + `frames.jsonl` (um quadro por linha, só o que muda).
//! Unidades e eixos iguais aos do Blender: metros, Z para cima, ângulos em radianos (Euler XYZ), lente em mm (sensor 36 mm).
use serde::Deserialize;
use std::collections::HashMap;

fn one() -> f32 { 1.0 }
fn ones3() -> [f32; 3] { [1.0, 1.0, 1.0] }
fn white() -> [f32; 3] { [0.8, 0.8, 0.8] }
fn d_rough() -> f32 { 0.5 }
fn d_ss() -> u32 { 2 }
fn d_quality() -> u8 { 93 }
fn d_fps() -> f32 { 24.0 }
fn d_bump() -> f32 { 0.6 }
fn d_spot() -> f32 { 0.785 }
fn d_blend() -> f32 { 0.15 }
fn d_size() -> f32 { 0.1 }
fn d_v() -> u32 { 12 }
fn d_segs() -> u32 { 24 }
fn d_noise() -> f32 { 0.08 }
fn d_len() -> f32 { 0.3 }
fn d_rad() -> f32 { 0.012 }

#[derive(Deserialize, Clone, Debug)]
pub struct Scene {
    #[serde(default)]
    pub version: u32,
    pub width: u32,
    pub height: u32,
    /// superamostragem (1 ou 2): renderiza em ss× e reduz — antisserrilhado
    #[serde(default = "d_ss")]
    pub ss: u32,
    #[serde(default = "d_fps")]
    pub fps: f32,
    #[serde(default = "d_quality")]
    pub quality: u8,
    #[serde(default)]
    pub world: World,
    #[serde(default)]
    pub materials: HashMap<String, Material>,
    pub objects: Vec<Object>,
    #[serde(default)]
    pub post: Post,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct World {
    /// HDRI equiretangular (.hdr); sem ele o céu é `color`
    pub hdr: Option<String>,
    #[serde(default)]
    pub color: Option<[f32; 3]>,
    /// cor do "amanhecer" misturada ao HDRI pelo parâmetro `dawn` do quadro
    #[serde(default)]
    pub dawn_color: Option<[f32; 3]>,
    /// cor de fundo vista só pela câmera (Light Path "Is Camera Ray" do Blender); o HDRI continua iluminando
    #[serde(default)]
    pub cam_color: Option<[f32; 3]>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Post {
    #[serde(default = "d_bloom")]
    pub bloom: f32,
    #[serde(default = "d_bloom_th")]
    pub bloom_threshold: f32,
    /// "agx_punchy" | "agx" | "filmic_simple"
    #[serde(default = "d_look")]
    pub look: String,
    /// luz indireta aproximada (substitui os rebatimentos do Cycles): fração da luz direta média espalhada como ambiente
    #[serde(default = "d_bounce")]
    pub bounce: f32,
    #[serde(default = "d_fog_steps")]
    pub fog_steps: u32,
    #[serde(default = "d_shadow_res")]
    pub shadow_res: u32,
    /// camadas de sombra por quadro (luz pontual usa 6, spot/área/sol 1) — menos = mais rápido
    #[serde(default = "d_shadow_layers")]
    pub shadow_layers: u32,
    /// imita o Cycles: superfície exatamente na face de uma caixa de névoa não recebe luz direta (artefato do Cycles)
    #[serde(default)]
    pub fog_border_dark: bool,
    /// oclusão do céu: nº de mapas de sombra direcionais vindos do céu (0 = desliga; interiores deixam de pegar céu)
    #[serde(default = "d_sky_probes")]
    pub sky_probes: u32,
    /// borrão de movimento: fração do quadro com o obturador aberto (0 = desliga; Blender padrão 0.5) e nº de sub-quadros
    #[serde(default)]
    pub motion_blur: f32,
    #[serde(default = "d_mb_samples")]
    pub mb_samples: u32,
    /// contorno de tinta (silhuetas por profundidade): limiar relativo (0 = desliga, ~0.08), largura em px, cor
    #[serde(default)]
    pub outline: f32,
    #[serde(default = "d_outline_px")]
    pub outline_px: f32,
    /// gravidade da física em múltiplos de 9,81 m/s² (0.5 = metade, 0.165 = Lua)
    #[serde(default = "d_one")]
    pub gravity: f32,
    #[serde(default)]
    pub outline_color: [f32; 3],
}
fn d_mb_samples() -> u32 { 6 }
fn d_outline_px() -> f32 { 1.5 }
fn d_sky_probes() -> u32 { 8 }
fn d_shadow_layers() -> u32 { 32 }
fn d_bloom() -> f32 { 0.06 }
fn d_bloom_th() -> f32 { 1.0 }
fn d_look() -> String { "agx_punchy".into() }
fn d_bounce() -> f32 { 0.02 }
fn d_fog_steps() -> u32 { 48 }
fn d_shadow_res() -> u32 { 1024 }
impl Default for Post {
    fn default() -> Self {
        Post { bloom: d_bloom(), bloom_threshold: d_bloom_th(), look: d_look(), bounce: d_bounce(), fog_steps: d_fog_steps(), shadow_res: d_shadow_res(), shadow_layers: d_shadow_layers(), fog_border_dark: false, sky_probes: d_sky_probes(), motion_blur: 0.0, mb_samples: d_mb_samples(), outline: 0.0, outline_px: d_outline_px(), gravity: 1.0, outline_color: [0.0; 3] }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Material {
    #[serde(default = "white")]
    pub base: [f32; 3],
    #[serde(default = "d_rough")]
    pub rough: f32,
    #[serde(default)]
    pub metal: f32,
    #[serde(default)]
    pub emit: [f32; 3],
    #[serde(default)]
    pub emit_k: f32,
    #[serde(default = "one")]
    pub alpha: f32,
    #[serde(default)]
    pub transm: f32,
    /// textura de cor (sRGB) e de relevo (altura, linear)
    pub albedo_tex: Option<String>,
    pub bump_tex: Option<String>,
    /// textura que vira emissão (ex.: tela do celular)
    pub emit_tex: Option<String>,
    #[serde(default = "one")]
    pub tex_scale: f32,
    /// projeção caixa (triplanar) em coordenadas do objeto, em vez de UV
    #[serde(default, rename = "box")]
    pub box_map: bool,
    #[serde(default = "ones3")]
    pub tint: [f32; 3],
    #[serde(default = "d_bump")]
    pub bump: f32,
    /// chão molhado (poças com ruído): 0..1
    #[serde(default)]
    pub wet: f32,
    /// reboco procedural (manchas) com esta cor
    pub plaster: Option<[f32; 3]>,
    #[serde(default)]
    pub alpha_test: bool,
    /// cel/toon: nº de faixas de luz (0 = sombreado normal)
    #[serde(default)]
    pub toon: u32,
    /// só emissão (como um material só com Emission no Blender): sem luz, sem reflexo
    #[serde(default)]
    pub unlit: bool,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Empty,
    Mesh { mesh: Prim, mat: Option<String> },
    Light {
        #[serde(rename = "type")]
        ltype: String,
        energy: f32,
        #[serde(default = "ones3")]
        color: [f32; 3],
        #[serde(default = "d_size")]
        size: f32,
        #[serde(default = "d_spot")]
        spot: f32,
        #[serde(default = "d_blend")]
        blend: f32,
        #[serde(default = "yes")]
        shadow: bool,
    },
    Fog {
        size: [f32; 3],
        dens: [f32; 2],
        #[serde(default = "white")]
        col: [f32; 3],
        #[serde(default)]
        aniso: f32,
        #[serde(default = "d_noise")]
        noise: f32,
    },
    Glb {
        path: String,
        /// chama pintada na textura vira emissão (máscara de brilho × altura) — ex.: vela ou fósforo aceso
        #[serde(default)]
        flame: Option<[f32; 4]>,
        #[serde(default)]
        emit_k: f32,
        /// animação do GLB (nome ou índice): toca no tempo do quadro × anim_speed + anim_offset, em laço
        #[serde(default)]
        anim: Option<String>,
        #[serde(default = "d_one")]
        anim_speed: f32,
        #[serde(default)]
        anim_offset: f32,
        #[serde(default = "d_true")]
        anim_loop: bool,
    },
    Text {
        body: String,
        #[serde(default = "d_tsize")]
        size: f32,
        font: Option<String>,
        #[serde(default = "center")]
        align_x: String,
        #[serde(default = "baseline")]
        align_y: String,
        mat: Option<String>,
    },
    Grass {
        size: [f32; 2],
        count: u32,
        #[serde(default = "d_len")]
        length: f32,
        #[serde(default = "d_rad")]
        radius: f32,
        mat: Option<String>,
        #[serde(default)]
        seed: u32,
    },
    Rain {
        /// [x, y, z0, altura, velocidade] por gota, em coordenadas do objeto
        drops: Vec<[f32; 5]>,
        #[serde(default = "d_rain_r")]
        radius: f32,
        #[serde(default = "d_rain_len")]
        len: f32,
        mat: Option<String>,
    },
}
fn yes() -> bool { true }
fn d_tsize() -> f32 { 0.2 }
fn center() -> String { "CENTER".into() }
fn baseline() -> String { "BOTTOM_BASELINE".into() }
fn d_rain_r() -> f32 { 0.003 }
fn d_rain_len() -> f32 { 0.11 }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "prim", rename_all = "lowercase")]
pub enum Prim {
    Box { size: [f32; 3] },
    Plane { size: [f32; 2] },
    Cyl {
        r: f32,
        #[serde(default)]
        r2: Option<f32>,
        h: f32,
        #[serde(default = "d_v")]
        v: u32,
    },
    Sphere {
        r: f32,
        #[serde(default = "d_segs")]
        segs: u32,
    },
    /// malha bruta (ponte do Blender): u32 nv, u32 ni, nv×(pos3, nrm3, uv2) f32, ni×u32 — little-endian
    Raw { path: String },
}

#[derive(Deserialize, Clone, Debug)]
pub struct Object {
    pub name: String,
    #[serde(default)]
    pub parent: Option<usize>,
    #[serde(default)]
    pub loc: [f32; 3],
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default = "ones3")]
    pub scale: [f32; 3],
    #[serde(default)]
    pub hide: bool,
    /// corpo rígido (física pré-calculada); só objetos sem pai
    #[serde(default)]
    pub rigid: Option<Body>,
    #[serde(flatten)]
    pub kind: Kind,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Body {
    /// "active" (cai/quica) ou "passive" (chão, mesa, rampa)
    #[serde(rename = "type", default = "d_active")]
    pub kind: String,
    /// forma: caixa (tamanho total) ou esfera; sem isso usa a primitiva da malha
    #[serde(default)]
    pub size: Option<[f32; 3]>,
    #[serde(default)]
    pub radius: Option<f32>,
    /// centro da forma no espaço do objeto (ex.: [0,0,h/2] para modelos apoiados na base)
    #[serde(default)]
    pub center: Option<[f32; 3]>,
    #[serde(default = "d_bounce_b")]
    pub bounce: f32,
    #[serde(default = "d_friction")]
    pub friction: f32,
    #[serde(default = "d_one_b")]
    pub mass: f32,
    #[serde(default)]
    pub vel: [f32; 3],
    #[serde(default)]
    pub spin: [f32; 3],
}
fn d_active() -> String { "active".into() }
fn d_bounce_b() -> f32 { 0.35 }
fn d_friction() -> f32 { 0.5 }
fn d_one_b() -> f32 { 1.0 }

// ------------------------------------------------------------------ quadros
#[derive(Deserialize, Clone, Debug, Default)]
pub struct Frame {
    /// número do quadro (nome do arquivo fNNNN.jpg)
    pub f: i64,
    /// caminho de saída explícito (opcional)
    pub out: Option<String>,
    /// tempo em segundos (chuva, cintilação); padrão f/fps
    pub t: Option<f32>,
    pub cam: Option<Cam>,
    pub env: Option<Env>,
    /// mudanças por objeto (índice → campos); persistem nos quadros seguintes
    #[serde(default)]
    pub set: HashMap<String, Delta>,
    /// mudanças por material (nome → campos); persistem
    #[serde(default)]
    pub mat: HashMap<String, MatDelta>,
    /// sobrescreve a resolução só deste quadro (capa)
    pub width: Option<u32>,
    pub height: Option<u32>,
    #[serde(default)]
    pub skip: bool,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Cam {
    pub pos: [f32; 3],
    pub target: [f32; 3],
    #[serde(default = "d_lens")]
    pub lens: f32,
    #[serde(default = "d_clip")]
    pub clip: [f32; 2],
    /// profundidade de campo: abertura f/ (sem = desligada) e distância de foco em m (padrão: até o alvo)
    #[serde(default)]
    pub fstop: Option<f32>,
    #[serde(default)]
    pub focus: Option<f32>,
}
fn d_lens() -> f32 { 50.0 }
fn d_clip() -> [f32; 2] { [0.02, 400.0] }

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Env {
    pub world: Option<f32>,
    pub exposure: Option<f32>,
    pub dawn: Option<f32>,
    pub env_rot: Option<f32>,
    /// troca a cor de fundo só-câmera neste quadro
    pub cam_color: Option<[f32; 3]>,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Delta {
    pub loc: Option<[f32; 3]>,
    pub rot: Option<[f32; 3]>,
    pub scale: Option<[f32; 3]>,
    pub hide: Option<bool>,
    pub energy: Option<f32>,
    pub emit_k: Option<f32>,
    pub body: Option<String>,
    /// tempo da animação do GLB (s), em vez do automático
    pub anim_t: Option<f32>,
    /// pose de ossos/nós do GLB por nome: rotação (Euler XYZ, rad) e deslocamento somados ao repouso, como o Pose Mode
    pub bones: Option<std::collections::HashMap<String, BonePose>>,
    /// pesos de shape keys (morph targets) por nome ou índice
    pub morph: Option<std::collections::HashMap<String, f32>>,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct BonePose {
    #[serde(default)]
    pub rot: [f32; 3],
    #[serde(default)]
    pub loc: [f32; 3],
    pub scale: Option<[f32; 3]>,
}

fn d_one() -> f32 { 1.0 }
fn d_true() -> bool { true }

#[derive(Deserialize, Clone, Debug, Default)]
pub struct MatDelta {
    pub emit_k: Option<f32>,
    pub rough: Option<f32>,
    pub alpha: Option<f32>,
    pub base: Option<[f32; 3]>,
}

pub fn load_frames(path: &str) -> anyhow::Result<Vec<Frame>> {
    let txt = std::fs::read_to_string(path)?;
    let mut v = Vec::new();
    for (i, l) in txt.lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        v.push(serde_json::from_str::<Frame>(l).map_err(|e| anyhow::anyhow!("frames linha {}: {}", i + 1, e))?);
    }
    Ok(v)
}
