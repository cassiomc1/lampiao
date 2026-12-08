//! Formato de entrada (pensado para agentes): `scene.json` (estático) + `frames.jsonl` (um quadro por linha, só o que muda).
//! Unidades e eixos iguais aos do Blender: metros, Z para cima, ângulos em radianos (Euler XYZ), lente em mm (sensor 36 mm).
use serde::Deserialize;
use std::collections::HashMap;

fn one() -> f32 { 1.0 }
fn ones3() -> [f32; 3] { [1.0, 1.0, 1.0] }
fn u_one3() -> [u32; 3] { [1, 1, 1] }
fn white() -> [f32; 3] { [0.8, 0.8, 0.8] }
fn d_rough() -> f32 { 0.5 }
fn d_ss() -> u32 { 2 }
fn d_quality() -> u8 { 93 }
fn d_format() -> String { "jpg".into() }
fn d_units() -> String { "m".into() }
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
fn d_sss_radius() -> f32 { 0.01 }

#[derive(Deserialize, Clone, Debug)]
pub struct Scene {
    #[allow(dead_code)]
    #[serde(default)]
    pub version: u32,
    /// largura para a qual os valores em px do compositor foram escritos, quando a renderização usa
    /// outra (o `look` troca `width` pelo tamanho do tile); `None` = `width`. Não vem do JSON.
    #[serde(skip)]
    pub comp_ref_width: Option<u32>,
    pub width: u32,
    pub height: u32,
    /// superamostragem (1 ou 2): renderiza em ss× e reduz — antisserrilhado
    #[serde(default = "d_ss")]
    pub ss: u32,
    #[serde(default = "d_fps")]
    pub fps: f32,
    #[serde(default = "d_quality")]
    pub quality: u8,
    /// formato dos quadros: "jpg" (padrão), "png" (8 bits com alfa), "png16" (16 bits de exibição),
    /// "exr" (float linear de cena, meia precisão, com os passes de `post.aov` como camadas) ou "exr32" (float 32)
    #[serde(default = "d_format")]
    pub format: String,
    /// model unit: "m" (default), "cm", "mm", "in", "ft" (used in .3mf/.glb/.svg export)
    #[serde(default = "d_units")]
    pub units: String,
    #[serde(default)]
    pub world: World,
    #[serde(default)]
    pub materials: HashMap<String, Material>,
    pub objects: Vec<Object>,
    #[serde(default)]
    pub post: Post,
    /// curvas de animação (F-Curves): alvo + chaves no tempo, avaliadas antes do render (src/curves.rs)
    #[serde(default)]
    pub anim: Vec<crate::curves::CurveSpec>,
    /// drivers: expressões matemáticas avaliadas por quadro (src/drivers.rs)
    #[serde(default)]
    pub drivers: Vec<crate::drivers::DriverSpec>,
    /// juntas de corpo rígido (fixed, revolute, spherical, prismatic)
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    /// compositor pós-render (item 6.1): cadeia de nós aplicada em float RGBA após cada quadro
    #[serde(default)]
    pub compositor: Vec<crate::compositor::CompNode>,
    /// trilhas de áudio mixadas para `audio.wav` (item 6.4)
    #[serde(default)]
    pub audio: Vec<crate::video::AudioTrack>,
}

impl Scene {
    /// Scale factor to convert scene units to meters (e.g. "mm" -> 0.001).
    pub fn unit_scale(&self) -> f32 {
        match self.units.to_ascii_lowercase().as_str() {
            "mm" => 0.001,
            "cm" => 0.01,
            "in" | "inch" => 0.0254,
            "ft" | "foot" => 0.3048,
            _ => 1.0,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Sky {
    /// elevação do sol em radianos (0 = horizonte, π/2 = zênite; padrão 15°)
    #[serde(default = "d_sun_elev")]
    pub sun_elevation: f32,
    /// azimute do sol em radianos em torno de +Z (padrão 0)
    #[serde(default)]
    pub sun_rotation: f32,
    /// diâmetro angular do disco solar em radianos (padrão 0,545°)
    #[serde(default = "d_sun_size")]
    pub sun_size: f32,
    /// multiplicador do disco solar (padrão 1)
    #[serde(default = "one")]
    pub sun_intensity: f32,
    /// desenha o disco solar (padrão true)
    #[serde(default = "yes")]
    pub sun_disc: bool,
    /// altitude do observador em metros (padrão 0)
    #[serde(default)]
    pub altitude: f32,
    /// densidade do ar / Rayleigh (padrão 1)
    #[serde(default = "one")]
    pub air: f32,
    /// densidade de poeira / Mie (padrão 1)
    #[serde(default = "one")]
    pub dust: f32,
    /// densidade de ozônio (padrão 1)
    #[serde(default = "one")]
    pub ozone: f32,
}
fn d_sun_elev() -> f32 { 0.2617994 } // 15°
fn d_sun_size() -> f32 { 0.0095120 } // 0.545°

#[derive(Deserialize, Clone, Debug, Default)]
pub struct World {
    /// HDRI equiretangular (.hdr); sem ele o céu é `sky` (físico Nishita) ou `color`
    pub hdr: Option<String>,
    /// céu físico (Nishita: Rayleigh + Mie + ozônio + disco solar)
    #[serde(default)]
    pub sky: Option<Sky>,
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
    /// iluminação global de um rebatimento por tela (SSGI, como o "bounce" do Cycles): força 0..1 (0 = desliga)
    #[serde(default)]
    pub gi: f32,
    /// modo de GI no raster: "ssgi" (padrão) ou "sdf" (multi-bounce SDF/SHaRC aproximado)
    #[serde(default = "d_gi_mode")]
    pub gi_mode: String,
    /// path: reconstrução rápida edge-preserving para poucos samples (1–8 spp)
    #[serde(default)]
    pub reconstruct: bool,
    /// path: upscaling espacial 2x guiado por bordas
    #[serde(default)]
    pub upscale: bool,
    /// film transparente (Cycles: Film > Transparent): o fundo do PNG sai com alfa 0
    #[serde(default)]
    pub transparent: bool,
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
    /// motor: "raster" (padrão, rápido) ou "path" (path tracing, como o Cycles)
    #[serde(default = "d_engine")]
    pub engine: String,
    /// path: amostras por pixel, rebatimentos máximos e limite de brilho do indireto (0 = sem limite)
    #[serde(default = "d_samples")]
    pub samples: u32,
    #[serde(default = "d_max_bounces")]
    pub max_bounces: u32,
    #[serde(default = "d_clamp")]
    pub clamp: f32,
    /// path: denoiser (à-trous guiado por normal/albedo/profundidade)
    #[serde(default = "d_true")]
    pub denoise: bool,
    /// passes gravados ao lado de cada quadro (`<quadro>.<passe>.png` ou canais EXR): depth, normal, albedo, object, material, emission, environment, ao, shadow, mist, vector, cryptomatte_object, cryptomatte_material
    #[serde(default)]
    pub aov: Vec<String>,
    /// faixa do passe `mist`: [início, profundidade] em metros (padrão [5, 25])
    #[serde(default = "d_mist")]
    pub mist: [f32; 2],
    /// path: cáusticas refrativas (3.12), passos do denoiser (3.13, padrão 3), limiar adaptativo e tempo limite em s (3.14)
    #[serde(default)]
    pub caustics: bool,
    #[serde(default = "d_dn_passes")]
    pub denoise_passes: u32,
    #[serde(default)]
    pub noise_threshold: f32,
    #[serde(default)]
    pub time_limit: f32,
}
fn d_dn_passes() -> u32 { 5 }
fn d_engine() -> String { "raster".into() }
fn d_samples() -> u32 { 64 }
fn d_max_bounces() -> u32 { 8 }
fn d_clamp() -> f32 { 10.0 }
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
fn d_mist() -> [f32; 2] { [5.0, 25.0] }
fn d_gi_mode() -> String { "ssgi".into() }
impl Default for Post {
    fn default() -> Self {
        Post { bloom: d_bloom(), bloom_threshold: d_bloom_th(), look: d_look(), bounce: d_bounce(), gi: 0.0, gi_mode: d_gi_mode(), reconstruct: false, upscale: false, transparent: false, fog_steps: d_fog_steps(), shadow_res: d_shadow_res(), shadow_layers: d_shadow_layers(), fog_border_dark: false, sky_probes: d_sky_probes(), motion_blur: 0.0, mb_samples: d_mb_samples(), outline: 0.0, outline_px: d_outline_px(), gravity: 1.0, outline_color: [0.0; 3], engine: d_engine(), samples: d_samples(), max_bounces: d_max_bounces(), clamp: d_clamp(), denoise: true, aov: Vec::new(), mist: d_mist(), caustics: false, denoise_passes: d_dn_passes(), noise_threshold: 0.0, time_limit: 0.0 }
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
    /// amostragem nearest-neighbor (pixel-art / estilo Minecraft sem borrão)
    #[serde(default)]
    pub nearest: bool,
    /// cel/toon: nº de faixas de luz (0 = sombreado normal)
    #[serde(default)]
    pub toon: u32,
    /// só emissão (como um material só com Emission no Blender): sem luz, sem reflexo
    #[serde(default)]
    pub unlit: bool,
    /// subsurface (Cycles: Subsurface Weight): luz que entra na pele/cera e sai manchada — 0..1
    #[serde(default)]
    pub sss: f32,
    /// raio de difusão do subsurface em metros (Cycles: Subsurface Radius × Scale; pele ~0.01, cera ~0.02)
    #[serde(default = "d_sss_radius")]
    pub sss_radius: f32,
    /// grafo de nós de material (ruído, Voronoi, rampa, mistura, matemática…): nome → {"type": …, entradas}
    pub nodes: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// saídas do grafo: base, alpha, rough, metal, emit, height, transm → "nó.saída" ou valor
    pub out: Option<std::collections::BTreeMap<String, serde_json::Value>>,
    /// relevo do grafo (saída height): metros de deslocamento por unidade de altura
    #[serde(default = "d_bump_dist")]
    pub bump_dist: f32,
    /// Principled BSDF: índice de refração (padrão 1.45), verniz (coat + coat_rough), veludo (sheen + sheen_tint),
    /// tint especular (spec_tint), anisotropia (0..1) e interferência de película fina (thin_film em nm, 0 = desliga)
    #[serde(default = "d_ior")]
    pub ior: f32,
    #[serde(default)]
    pub coat: f32,
    #[serde(default = "d_coat_rough")]
    pub coat_rough: f32,
    #[serde(default)]
    pub sheen: f32,
    #[serde(default = "ones3")]
    pub sheen_tint: [f32; 3],
    #[serde(default = "ones3")]
    pub spec_tint: [f32; 3],
    #[serde(default)]
    pub aniso: f32,
    #[serde(default)]
    pub thin_film: f32,
    /// Cauchy spectral dispersion for glass/transmission (`KHR_materials_dispersion`, 0 = disabled)
    #[serde(default)]
    pub dispersion: f32,
    /// rugosidade difusa (Oren-Nayar com conservação de energia, como o Diffuse Roughness do Cycles/EEVEE
    /// 5.4 e do OpenPBR), 0..1; 0 = Lambert, bit a bit o resultado de antes
    #[serde(default)]
    pub diffuse_rough: f32,
    /// preset PBR calibrado (ex.: "brushed_steel", "oak_wood", "glass_clear") — `lampiao presets` lista todos
    #[serde(default)]
    pub preset: Option<String>,
    /// expressão compacta de shader inline (ex.: "g=noise(pos*6); rough=0.1+g*0.5") compilada para `nodes` + `out`
    #[serde(default)]
    pub shader: Option<String>,
}
fn d_bump_dist() -> f32 { 0.01 }
fn d_ior() -> f32 { 1.45 }
fn d_coat_rough() -> f32 { 0.03 }

#[derive(Deserialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Empty,
    Mesh {
        mesh: Prim,
        mat: Option<String>,
        /// pilha de modificadores (mirror, array, solidify, weld, triangulate, smooth_by_angle), em ordem
        #[serde(default)]
        modifiers: Vec<crate::modifiers::Modifier>,
    },
    Light {
        #[serde(rename = "type")]
        ltype: String,
        energy: f32,
        #[serde(default = "ones3")]
        color: [f32; 3],
        #[serde(default = "d_size")]
        size: f32,
        /// segundo lado da luz AREA ("rect"/"ellipse"); padrão = size
        #[serde(default)]
        size_y: Option<f32>,
        /// forma da luz AREA: "square" (padrão), "rect", "disk", "ellipse"
        #[serde(default)]
        shape: Option<String>,
        /// abertura do feixe da luz AREA em radianos (padrão π = 180°)
        #[serde(default)]
        spread: Option<f32>,
        /// luz AREA visível diretamente para câmera e reflexões no `path` (padrão false)
        #[serde(default)]
        visible: bool,
        #[serde(default = "d_spot")]
        spot: f32,
        #[serde(default = "d_blend")]
        blend: f32,
        #[serde(default = "yes")]
        shadow: bool,
        /// grupo de light linking (item 3.16)
        #[serde(default)]
        group: Option<String>,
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
        #[serde(default)]
        emit: [f32; 3],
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
        /// faixas NLA (múltiplas ações com blend in/out, influência, repetição e modo aditivo)
        #[serde(default)]
        nla: Vec<crate::anim::NlaStrip>,
        /// cadeias IK (2-bone analítico ou FABRIK) por nome do osso efetor
        #[serde(default)]
        ik: Vec<crate::anim::IkSpec>,
        /// retarget: transfere uma animação de outro GLB para este esqueleto
        #[serde(default)]
        retarget: Option<crate::anim::RetargetSpec>,
        /// modo de skinning: "lbs" (padrão) ou "cor" (Center-of-Rotation, evita colapso candy-wrapper)
        #[serde(default = "d_skinning")]
        skinning: String,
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
    /// instância de outro objeto, como o Alt+D / a coleção instanciada do Blender: a malha é uma só e as cópias
    /// são matrizes na GPU (florestas, multidões, grades)
    Instance {
        /// objeto de origem: índice de um objeto anterior na lista (sem animação de esqueleto)
        of: usize,
        /// grade de cópias [nx, ny, nz], centrada na origem deste objeto
        #[serde(default = "u_one3")]
        grid: [u32; 3],
        /// distância entre as cópias (m)
        #[serde(default = "ones3")]
        spacing: [f32; 3],
        /// deslocamento aleatório de cada cópia (m), como o Randomize do Blender
        #[serde(default)]
        jitter: f32,
        /// giro aleatório de cada cópia em Z (rad)
        #[serde(default)]
        spin: f32,
        #[serde(default)]
        seed: u32,
    },
    /// curva 3D (Bézier cúbica / polilinha): alvo de `follow_path` / `clamp_to`
    Curve {
        points: Vec<crate::pathcurve::CurvePtIn>,
        #[serde(default)]
        cyclic: bool,
        #[serde(default = "d_curve_res")]
        resolution: u32,
    },
    /// sistema de partículas determinístico (item 4.1)
    Particles(crate::particles::ParticleSpec),
    /// cabelo / pelo em fios multi-segmento (item 3.11)
    Hair {
        size: [f32; 2],
        count: u32,
        #[serde(default = "d_len")]
        length: f32,
        #[serde(default = "d_rad")]
        radius: f32,
        #[serde(default = "d_hair_segs")]
        segments: u32,
        #[serde(default)]
        curl: f32,
        #[serde(default)]
        droop: f32,
        mat: Option<String>,
        #[serde(default)]
        seed: u32,
    },
    /// 3D Gaussian Splatting (.ply 3DGS ou splats inline; estilo "gaussian" ou "brush" pictórico)
    Splat {
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        splats: Vec<crate::splat::SplatItem>,
        #[serde(default = "d_splat_style")]
        style: String,
        #[serde(default = "d_one")]
        scale_mult: f32,
        #[serde(default = "d_max_splats")]
        max_splats: usize,
        mat: Option<String>,
    },
}
fn d_skinning() -> String { "lbs".into() }
fn d_splat_style() -> String { "gaussian".into() }
fn d_max_splats() -> usize { 10_000 }
fn d_hair_segs() -> u32 { 5 }
fn yes() -> bool { true }
fn d_curve_res() -> u32 { 24 }
fn d_tsize() -> f32 { 0.2 }
fn center() -> String { "CENTER".into() }
fn baseline() -> String { "BOTTOM_BASELINE".into() }
fn d_rain_r() -> f32 { 0.003 }
fn d_rain_len() -> f32 { 0.11 }

#[derive(Deserialize, Clone, Debug, PartialEq)]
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
    /// esfera de topologia quadrada (cubo projetado na esfera; primitiva Quad-Sphere da Blender 5.3):
    /// toda quadrilátero, sem leque nos polos, base de modelagem por subdivisão
    QuadSphere {
        r: f32,
        #[serde(default = "d_segs")]
        segs: u32,
    },
    /// rocha procedural SDF com rede de fraturas (joint-set fracture, inspirado em loverocks)
    Rock {
        #[serde(default = "d_rock_r")]
        radius: f32,
        #[serde(default)]
        seed: u32,
        #[serde(default = "d_rock_detail")]
        detail: u32,
        #[serde(default = "d_rock_frac")]
        fractures: u32,
    },
    /// malha bruta (ponte do Blender): u32 nv, u32 ni, nv×(pos3, nrm3, uv2) f32, ni×u32 — little-endian
    Raw { path: String },
    /// OBJ (+MTL): Y para cima no arquivo, como o importador do Blender
    Obj {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
    Ply {
        path: String,
        #[serde(default)]
        up: crate::import::Up,
    },
    Stl {
        path: String,
        #[serde(default)]
        up: crate::import::Up,
    },
    /// USD ASCII (.usda, item 1.9)
    Usda {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
    /// FBX ASCII (.fbx, item 1.10)
    Fbx {
        path: String,
        #[serde(default = "d_up_y")]
        up: crate::import::Up,
    },
}

fn d_up_y() -> crate::import::Up { crate::import::Up::Y }
fn d_rock_r() -> f32 { 0.6 }
fn d_rock_detail() -> u32 { 2 }
fn d_rock_frac() -> u32 { 3 }

impl Prim {
    /// Arquivo importado (caminho, formato, eixo para cima).
    pub fn file(&self) -> Option<(&str, crate::import::Fmt, crate::import::Up)> {
        use crate::import::Fmt;
        match self {
            Prim::Obj { path, up } => Some((path, Fmt::Obj, *up)),
            Prim::Ply { path, up } => Some((path, Fmt::Ply, *up)),
            Prim::Stl { path, up } => Some((path, Fmt::Stl, *up)),
            Prim::Usda { path, up } => Some((path, Fmt::Usda, *up)),
            Prim::Fbx { path, up } => Some((path, Fmt::Fbx, *up)),
            _ => None,
        }
    }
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
    /// visibilidade aos raios (Cycles: Object > Visibility), para os dois lados: câmera/sombra e o que o objeto recebe
    #[serde(default)]
    pub vis: Vis,
    /// grupo de light linking (item 3.16)
    #[serde(default)]
    pub light_group: Option<String>,
    /// restrições (constraints) avaliadas após o parentesco em ordem topológica
    #[serde(default)]
    pub constraints: Vec<crate::constraints::Constraint>,
    /// posicionamento relacional (ex.: {"on": "floor", "align": {"x": "center"}})
    #[serde(default)]
    pub place: Option<crate::place::PlaceSpec>,
    #[serde(flatten)]
    pub kind: Kind,
}

/// Visibilidade aos raios (Cycles: Object Properties > Visibility).
/// `cam` desligado = o objeto não aparece na câmera (mas continua fazendo sombra); `shadow` desligado = não faz sombra;
/// `diffuse`/`glossy` desligados = o objeto não recebe luz difusa/especular (só céu e emissão, como no Cycles).
#[derive(Deserialize, Clone, Debug)]
pub struct Vis {
    #[serde(default = "d_true")]
    pub cam: bool,
    #[serde(default = "d_true")]
    pub shadow: bool,
    #[serde(default = "d_true")]
    pub diffuse: bool,
    #[serde(default = "d_true")]
    pub glossy: bool,
    /// holdout (recorta o objeto como alfa 0 no render, item 3.16)
    #[serde(default)]
    pub holdout: bool,
    /// shadow catcher (item 3.16)
    #[serde(default)]
    pub shadow_catcher: bool,
}
impl Default for Vis {
    fn default() -> Self {
        Vis { cam: true, shadow: true, diffuse: true, glossy: true, holdout: false, shadow_catcher: false }
    }
}
impl Vis {
    /// bits levados à GPU no `prm.w` da instância: 1 = sem difusa, 2 = sem brilho
    pub fn bits(&self) -> f32 {
        (if self.diffuse { 0.0 } else { 1.0 }) + (if self.glossy { 0.0 } else { 2.0 })
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Body {
    /// "active" (cai/quica), "passive" (fixo: chão, mesa) ou "kinematic" (animado, empurra ativos)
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
    /// forma avançada de colisor: "convex_hulls" (decomposição convexa estilo CoACD) ou padrão
    #[serde(default)]
    pub shape: Option<String>,
    #[serde(default = "d_max_hulls")]
    pub max_hulls: usize,
}
fn d_max_hulls() -> usize { 8 }
fn d_active() -> String { "active".into() }
fn d_bounce_b() -> f32 { 0.35 }
fn d_friction() -> f32 { 0.5 }
fn d_one_b() -> f32 { 1.0 }
fn d_axis_z() -> [f32; 3] { [0.0, 0.0, 1.0] }

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct JointSpec {
    /// "fixed" | "revolute" | "spherical" | "prismatic"
    #[serde(rename = "type")]
    pub kind: String,
    pub a: usize,
    pub b: usize,
    #[serde(default)]
    pub anchor_a: [f32; 3],
    #[serde(default)]
    pub anchor_b: [f32; 3],
    #[serde(default = "d_axis_z")]
    pub axis: [f32; 3],
    #[serde(default)]
    pub limits: Option<[f32; 2]>,
}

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
    /// projeção: `persp` (padrão), `equirect` (360°×180°) ou `fisheye` (equidistante; `fov` em graus, 180 padrão).
    /// Panorâmicas rodam no motor path (o raster avisa e usa perspectiva); sem profundidade de campo.
    #[serde(default)]
    pub projection: Proj,
    /// campo de visão total do fisheye, em graus (só com `projection: "fisheye"`; 180 padrão)
    #[serde(default)]
    pub fov: Option<f32>,
}
fn d_lens() -> f32 { 50.0 }
fn d_clip() -> [f32; 2] { [0.02, 400.0] }

/// Projeção da câmera (panorâmicas inspiradas nas da Blender 5.3, que o EEVEE ganhou nesta versão).
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Proj {
    #[default]
    Persp,
    Equirect,
    Fisheye,
}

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
    /// posição ao longo da curva (0..1) para a restrição `follow_path`
    pub path_offset: Option<f32>,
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
    /// entradas de nós do grafo: {"nó": {"entrada": número ou [x, y, z]}}
    #[serde(default)]
    pub nodes: std::collections::BTreeMap<String, std::collections::BTreeMap<String, NVal>>,
}

/// Valor de entrada de nó num quadro: número ou vetor/cor.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum NVal {
    N(f32),
    V([f32; 3]),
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


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsurface_visibilidade_e_instancias_sao_lidos() {
        let s: Scene = serde_json::from_str(
            r#"{"width": 64, "height": 64, "objects": [{"name": "a", "kind": "mesh", "mesh": {"prim": "box", "size": [1, 1, 1]}}]}"#,
        )
        .unwrap();
        assert_eq!(s.post.gi, 0.0);
        assert!(!s.post.transparent);
        assert_eq!(s.objects[0].vis.bits(), 0.0);
        assert!(s.objects[0].vis.cam && s.objects[0].vis.shadow && s.objects[0].vis.diffuse && s.objects[0].vis.glossy);
        let m: Material = serde_json::from_str("{}").unwrap();
        assert_eq!(m.sss, 0.0);
        assert_eq!(m.sss_radius, 0.01);

        let s: Scene = serde_json::from_str(
            r#"{"width": 64, "height": 64,
                "post": {"gi": 0.4, "transparent": true},
                "materials": {"pele": {"base": [1, 0.8, 0.7], "sss": 0.6, "sss_radius": 0.02}},
                "objects": [
                    {"name": "a", "kind": "mesh", "mesh": {"prim": "sphere", "r": 1}, "mat": "pele"},
                    {"name": "b", "kind": "instance", "of": 0, "grid": [2, 2, 1], "spacing": [1.5, 1.5, 0],
                     "jitter": 0.1, "spin": 0.3, "seed": 4, "vis": {"shadow": false, "diffuse": false}}
                ]}"#,
        )
        .unwrap();
        assert_eq!(s.post.gi, 0.4);
        assert!(s.post.transparent);
        assert_eq!(s.materials["pele"].sss, 0.6);
        assert_eq!(s.materials["pele"].sss_radius, 0.02);
        assert!(!s.objects[1].vis.shadow);
        assert_eq!(s.objects[1].vis.bits(), 1.0);
        match &s.objects[1].kind {
            Kind::Instance { of, grid, spacing, jitter, spin, seed } => {
                assert_eq!((*of, *grid, *spacing, *jitter, *spin, *seed), (0, [2, 2, 1], [1.5, 1.5, 0.0], 0.1, 0.3, 4));
            }
            _ => panic!("kind instance"),
        }
    }
}
