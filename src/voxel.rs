//! Modelador modular voxel / pixel-art estilo Blockbench para o lampião.
//!
//! Resolve a criação de personagens blocados (estilo Minecraft / low-poly voxel) com acessórios
//! trocáveis (cabelo, roupa, mochila, acessórios), Box-UV pixel-perfect, textura pixel-art
//! (`nearest`), interoperabilidade com `.bbmodel` (Blockbench 4.x), exportação `.glb` modular
//! (um nó nomeado por parte/acessório) e geração de cena pronta para preview (`scene.json` +
//! `frames.jsonl`).

use crate::export::{ExpMat, ExpObj, ExpScene, ImgSrc};
use crate::geom::{MeshData, Vertex};
use anyhow::{bail, Context, Result};
use glam::{EulerRot, Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Escala padrão Minecraft: 16 voxels = 1 metro (personagem de 32 px = 2,0 m).
fn d_pixel_scale() -> f32 { 0.0625 }
fn d_tex_size() -> u32 { 64 }
fn d_true() -> bool { true }
fn d_root() -> String { "root".into() }

/// Mapeamento UV de um cuboide: Box-UV estilo Minecraft/Blockbench ou UV explícito por face.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CubeUv {
    /// Box-UV clássico (origem `[u, v]` em pixels no atlas).
    Box {
        origin: [u32; 2],
        #[serde(default)]
        mirror: bool,
    },
    /// UV explícito por face em coordenadas de pixel `[u0, v0, u1, v1]`.
    PerFace {
        north: [f32; 4],
        south: [f32; 4],
        east: [f32; 4],
        west: [f32; 4],
        up: [f32; 4],
        down: [f32; 4],
    },
}

/// Face nomeada de um cuboide (convenção Blockbench: +Y cima, +Z frente/sul, +X leste/esquerda).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FaceDir {
    North,
    South,
    East,
    West,
    Up,
    Down,
}

impl FaceDir {
    pub const ALL: [FaceDir; 6] = [
        FaceDir::North,
        FaceDir::South,
        FaceDir::East,
        FaceDir::West,
        FaceDir::Up,
        FaceDir::Down,
    ];
}

/// Grupo hierárquico / pivô (equivale a um osso/pasta no Outliner do Blockbench).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VoxelGroup {
    pub name: String,
    #[serde(default)]
    pub parent: Option<String>,
    /// Pivô em unidades de voxel (convenção Blockbench: Y para cima).
    #[serde(default)]
    pub origin: [f32; 3],
    /// Rotação Euler XYZ em graus em torno de `origin`.
    #[serde(default)]
    pub rot: [f32; 3],
    /// Tag de slot modular opcional (`"body"`, `"hair"`, `"outfit"`, `"backpack"`, `"accessory"`).
    #[serde(default)]
    pub slot: Option<String>,
    #[serde(default = "d_true")]
    pub visible: bool,
}

/// Cuboide estilo Blockbench (`from`..`to` em unidades de voxel, Y-up).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VoxelCube {
    pub name: String,
    #[serde(default = "d_root")]
    pub group: String,
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// Inflação em unidades de voxel (ex.: `0.25` ou `0.5` para camada externa de roupa/cabelo).
    #[serde(default)]
    pub inflate: f32,
    /// Pivô local em unidades de voxel.
    #[serde(default)]
    pub origin: [f32; 3],
    /// Rotação Euler XYZ em graus em torno de `origin`.
    #[serde(default)]
    pub rot: [f32; 3],
    pub uv: CubeUv,
    /// Cor base RGBA opcional pintada automaticamente na região UV do cuboide.
    #[serde(default)]
    pub color: Option<[u8; 4]>,
    /// Aplica sombreamento direcional sutil nas faces ao auto-pintar `color`.
    #[serde(default = "d_true")]
    pub shade: bool,
}

/// Operação de pintura pixel-art no atlas de textura.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PixelOp {
    /// Pinta um pixel `(x, y)` com RGBA `[r, g, b, a]`.
    Pixel { x: u32, y: u32, color: [u8; 4] },
    /// Preenche um retângulo `(x, y, w, h)` com RGBA.
    Rect { x: u32, y: u32, w: u32, h: u32, color: [u8; 4] },
    /// Pinta um padrão quadriculado (útil para tecidos, malha, cabelo texturizado).
    Checker { x: u32, y: u32, w: u32, h: u32, a: [u8; 4], b: [u8; 4] },
    /// Preenche a região UV de uma face específica de um cuboide nomeado.
    FillFace { cube: String, face: FaceDir, color: [u8; 4] },
}

/// Acessório modular encaixável num slot (`hair`, `outfit`, `backpack`, `accessory`, etc.).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Accessory {
    pub name: String,
    pub slot: String,
    /// Grupo pai no corpo base ao qual este acessório se acopla (ex.: `"head"`, `"body"`).
    pub attach_group: String,
    #[serde(default)]
    pub cubes: Vec<VoxelCube>,
    #[serde(default)]
    pub pixels: Vec<PixelOp>,
}

/// Modelo completo de personagem voxel modular (salvo como `.voxel.json`).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct VoxelModel {
    pub name: String,
    #[serde(default = "d_pixel_scale")]
    pub pixel_scale: f32,
    #[serde(default = "d_tex_size")]
    pub tex_width: u32,
    #[serde(default = "d_tex_size")]
    pub tex_height: u32,
    #[serde(default)]
    pub groups: Vec<VoxelGroup>,
    #[serde(default)]
    pub cubes: Vec<VoxelCube>,
    #[serde(default)]
    pub accessories: Vec<Accessory>,
    /// Slot -> nome do acessório equipado atualmente (ausente = nada equipado naquele slot).
    #[serde(default)]
    pub equipped: BTreeMap<String, String>,
    #[serde(default)]
    pub pixels: Vec<PixelOp>,
}

/// Retângulos UV (em pixels `[u0, v0, u1, v1]`) das 6 faces de um cuboide.
#[derive(Clone, Copy, Debug)]
pub struct FaceUvs {
    pub north: [f32; 4],
    pub south: [f32; 4],
    pub east: [f32; 4],
    pub west: [f32; 4],
    pub up: [f32; 4],
    pub down: [f32; 4],
}

impl FaceUvs {
    pub fn get(&self, dir: FaceDir) -> [f32; 4] {
        match dir {
            FaceDir::North => self.north,
            FaceDir::South => self.south,
            FaceDir::East => self.east,
            FaceDir::West => self.west,
            FaceDir::Up => self.up,
            FaceDir::Down => self.down,
        }
    }
}

/// Calcula os 6 retângulos UV em pixels para um cuboide (layout oficial Minecraft/Blockbench Box-UV).
pub fn compute_face_uvs(cube: &VoxelCube) -> FaceUvs {
    match &cube.uv {
        CubeUv::PerFace { north, south, east, west, up, down } => FaceUvs {
            north: *north,
            south: *south,
            east: *east,
            west: *west,
            up: *up,
            down: *down,
        },
        CubeUv::Box { origin: [u, v], mirror } => {
            let u = *u as f32;
            let v = *v as f32;
            let dx = (cube.to[0] - cube.from[0]).abs().floor().max(1.0);
            let dy = (cube.to[1] - cube.from[1]).abs().floor().max(1.0);
            let dz = (cube.to[2] - cube.from[2]).abs().floor().max(1.0);
            let mut f = FaceUvs {
                up: [u + dz, v, u + dz + dx, v + dz],
                down: [u + dz + dx, v, u + dz + dx + dx, v + dz],
                east: [u, v + dz, u + dz, v + dz + dy],
                south: [u + dz, v + dz, u + dz + dx, v + dz + dy],
                west: [u + dz + dx, v + dz, u + dz + dx + dz, v + dz + dy],
                north: [u + dz + dx + dz, v + dz, u + dz + dx + dz + dx, v + dz + dy],
            };
            if *mirror {
                std::mem::swap(&mut f.east, &mut f.west);
                for r in [&mut f.north, &mut f.south, &mut f.east, &mut f.west, &mut f.up, &mut f.down] {
                    r.swap(0, 2);
                }
            }
            f
        }
    }
}

impl VoxelModel {
    pub fn load(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path).with_context(|| format!("lendo {}", path.display()))?;
        serde_json::from_str(&txt).with_context(|| format!("JSON inválido em {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
        let s = serde_json::to_string_pretty(self)?;
        std::fs::write(path, s).with_context(|| format!("gravando {}", path.display()))
    }

    /// Equipa um acessório num slot (`"none"` ou `""` desequipa o slot).
    pub fn equip(&mut self, slot: &str, accessory_name: &str) -> Result<()> {
        if accessory_name.is_empty() || accessory_name.eq_ignore_ascii_case("none") {
            self.equipped.remove(slot);
            return Ok(());
        }
        let exists = self.accessories.iter().any(|a| a.slot == slot && a.name == accessory_name);
        if !exists {
            let avail: Vec<&str> = self.accessories.iter().filter(|a| a.slot == slot).map(|a| a.name.as_str()).collect();
            bail!("acessório \"{accessory_name}\" não encontrado no slot \"{slot}\" (disponíveis: {avail:?})");
        }
        self.equipped.insert(slot.to_string(), accessory_name.to_string());
        Ok(())
    }

    /// Adiciona ou substitui um acessório na biblioteca do modelo.
    pub fn upsert_accessory(&mut self, acc: Accessory, auto_equip: bool) {
        let slot = acc.slot.clone();
        let name = acc.name.clone();
        if let Some(existing) = self.accessories.iter_mut().find(|a| a.slot == slot && a.name == name) {
            *existing = acc;
        } else {
            self.accessories.push(acc);
        }
        if auto_equip {
            self.equipped.insert(slot, name);
        }
    }

    /// Adiciona ou substitui um cuboide no modelo base.
    pub fn upsert_cube(&mut self, cube: VoxelCube) {
        if let Some(existing) = self.cubes.iter_mut().find(|c| c.name == cube.name) {
            *existing = cube;
        } else {
            self.cubes.push(cube);
        }
    }

    /// Retorna todos os cuboides ativos (corpo base + acessórios atualmente equipados), com o grupo efetivo.
    pub fn active_cubes(&self) -> Vec<(String, VoxelCube)> {
        let mut out = Vec::new();
        for c in &self.cubes {
            if self.is_group_visible(&c.group) {
                out.push((c.group.clone(), c.clone()));
            }
        }
        for (slot, acc_name) in &self.equipped {
            if let Some(acc) = self.accessories.iter().find(|a| &a.slot == slot && &a.name == acc_name) {
                if !self.is_group_visible(&acc.attach_group) {
                    continue;
                }
                let node_name = format!("slot_{slot}__{acc_name}");
                for c in &acc.cubes {
                    let mut cc = c.clone();
                    cc.group = acc.attach_group.clone();
                    out.push((node_name.clone(), cc));
                }
            }
        }
        out
    }

    fn is_group_visible(&self, name: &str) -> bool {
        let mut cur = Some(name);
        let mut depth = 0;
        while let Some(n) = cur {
            if depth > 32 {
                break;
            }
            depth += 1;
            if let Some(g) = self.groups.iter().find(|g| g.name == n) {
                if !g.visible {
                    return false;
                }
                cur = g.parent.as_deref();
            } else {
                break;
            }
        }
        true
    }

    /// Transformação acumulada (em unidades de voxel, Y-up) de um grupo.
    fn group_matrix_bb(&self, group_name: &str) -> Mat4 {
        let mut chain = Vec::new();
        let mut cur = Some(group_name);
        let mut depth = 0;
        while let Some(n) = cur {
            if depth > 32 {
                break;
            }
            depth += 1;
            if let Some(g) = self.groups.iter().find(|g| g.name == n) {
                chain.push(g);
                cur = g.parent.as_deref();
            } else {
                break;
            }
        }
        chain.reverse();
        let mut m = Mat4::IDENTITY;
        for g in chain {
            m *= pivot_rot_mat(g.origin, g.rot);
        }
        m
    }

    /// Gera o atlas de textura pixel-art RGBA (`tex_width × tex_height`).
    pub fn render_texture(&self) -> Vec<u8> {
        let (w, h) = (self.tex_width.max(1), self.tex_height.max(1));
        let mut rgba = vec![0u8; (w * h * 4) as usize];

        let mut all_cubes: Vec<VoxelCube> = self.cubes.clone();
        let mut all_pixels: Vec<PixelOp> = self.pixels.clone();
        for (slot, acc_name) in &self.equipped {
            if let Some(acc) = self.accessories.iter().find(|a| &a.slot == slot && &a.name == acc_name) {
                all_cubes.extend(acc.cubes.iter().cloned());
                all_pixels.extend(acc.pixels.iter().cloned());
            }
        }

        // 1. Auto-pinta cuboides que declararam `color`
        for c in &all_cubes {
            let Some(col) = c.color else { continue };
            let uvs = compute_face_uvs(c);
            for dir in FaceDir::ALL {
                let r = uvs.get(dir);
                let shaded = if c.shade { shade_face(col, dir) } else { col };
                paint_uv_rect(&mut rgba, w, h, r, shaded);
            }
        }

        // 2. Aplica operações explícitas de pixel-art
        for op in &all_pixels {
            apply_pixel_op(&mut rgba, w, h, op, &all_cubes);
        }
        rgba
    }

    /// Compila o modelo em `ExpScene` (um `ExpObj` nomeado por grupo do corpo e por acessório equipado),
    /// com material pixel-art (`nearest: true`) e textura RGBA embutida.
    pub fn to_exp_scene(&self) -> ExpScene {
        let rgba = Rc::new(self.render_texture());
        let mat = ExpMat {
            name: format!("{}_pixel_mat", self.name),
            base: [1.0, 1.0, 1.0, 1.0],
            rough: 0.85,
            metal: 0.0,
            emit: [0.0; 3],
            transm: 0.0,
            blend: false,
            mask: true,
            nearest: true,
            img: [Some(0), None, None, None],
        };

        // Agrupa cuboides por nó de saída (ex.: "head", "body", "slot_hair__spiky_hair")
        let mut by_node: BTreeMap<String, Vec<VoxelCube>> = BTreeMap::new();
        for (node_name, cube) in self.active_cubes() {
            by_node.entry(node_name).or_default().push(cube);
        }

        let mut objs = Vec::new();
        for (node_name, cubes) in by_node {
            let mut md = MeshData::default();
            for c in &cubes {
                let gmat = self.group_matrix_bb(&c.group);
                append_cube_mesh(&mut md, c, gmat, self.pixel_scale, self.tex_width, self.tex_height);
            }
            if !md.i.is_empty() {
                objs.push(ExpObj {
                    name: node_name,
                    parts: vec![(Rc::new(md), 0)],
                    xf: vec![Mat4::IDENTITY],
                });
            }
        }

        ExpScene {
            objs,
            mats: vec![mat],
            imgs: vec![ImgSrc::Rgba { w: self.tex_width, h: self.tex_height, rgba }],
        }
    }

    /// Exporta o modelo modular diretamente para `.glb` (ou `.obj`/`.ply`/`.stl`).
    pub fn export_mesh(&self, out_path: &Path) -> Result<crate::export::Stats> {
        let sc = self.to_exp_scene();
        let (files, stats) = crate::export::write(&out_path.to_string_lossy(), &sc)?;
        for (p, bytes) in files {
            let pp = Path::new(&p);
            if let Some(parent) = pp.parent().filter(|x| !x.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(pp, bytes)?;
        }
        Ok(stats)
    }

    /// Gera um pacote completo pronto para render/preview no `lampiao`:
    /// `<out_dir>/<name>.glb`, `<out_dir>/texture.png`, `<out_dir>/scene.json`, `<out_dir>/frames.jsonl`.
    pub fn export_studio_scene(&self, out_dir: &Path) -> Result<StudioPaths> {
        std::fs::create_dir_all(out_dir)?;
        let tex_path = out_dir.join("texture.png");
        let glb_path = out_dir.join(format!("{}.glb", self.name));
        let scene_path = out_dir.join("scene.json");
        let frames_path = out_dir.join("frames.jsonl");

        // Grava textura PNG
        let rgba = self.render_texture();
        image::save_buffer_with_format(
            &tex_path,
            &rgba,
            self.tex_width,
            self.tex_height,
            image::ExtendedColorType::Rgba8,
            image::ImageFormat::Png,
        )?;

        // Grava GLB modular
        self.export_mesh(&glb_path)?;

        // Calcula altura aproximada para enquadrar a câmera automaticamente
        let (mut z_min, mut z_max) = (0.0f32, 0.0f32);
        for (_, c) in self.active_cubes() {
            z_min = z_min.min(c.from[1] * self.pixel_scale);
            z_max = z_max.max(c.to[1] * self.pixel_scale);
        }
        let center_z = ((z_min + z_max) * 0.5).max(0.5);
        let dist = ((z_max - z_min).max(1.2) * 2.1).max(2.6);

        let scene_json = json!({
            "width": 768,
            "height": 768,
            "ss": 2,
            "format": "png",
            "world": {
                "color": [0.06, 0.07, 0.10]
            },
            "post": {
                "bounce": 0.04,
                "bloom": 0.02
            },
            "materials": {
                "floor": {
                    "base": [0.16, 0.17, 0.20],
                    "rough": 0.85
                }
            },
            "objects": [
                {
                    "name": "floor",
                    "kind": "mesh",
                    "mesh": {"prim": "plane", "size": [10.0, 10.0]},
                    "mat": "floor"
                },
                {
                    "name": "key_light",
                    "kind": "light",
                    "type": "AREA",
                    "energy": 140.0,
                    "size": 2.2,
                    "loc": [2.4, -2.8, 3.4],
                    "rot": [0.85, 0.0, 0.65]
                },
                {
                    "name": "fill_light",
                    "kind": "light",
                    "type": "AREA",
                    "energy": 55.0,
                    "color": [0.82, 0.90, 1.0],
                    "size": 2.5,
                    "loc": [-2.6, -2.0, 2.2],
                    "rot": [1.05, 0.0, -0.85]
                },
                {
                    "name": "rim_light",
                    "kind": "light",
                    "type": "AREA",
                    "energy": 70.0,
                    "color": [1.0, 0.94, 0.86],
                    "size": 1.8,
                    "loc": [0.0, 2.8, 2.8],
                    "rot": [-0.95, 0.0, 0.0]
                },
                {
                    "name": self.name,
                    "kind": "glb",
                    "path": format!("{}.glb", self.name)
                }
            ]
        });
        std::fs::write(&scene_path, serde_json::to_string_pretty(&scene_json)?)?;

        // 4 ângulos de inspeção: frente, 3/4 frente-direita, lado, costas
        let angles: [(u32, f32); 4] = [
            (1, 0.0),
            (2, 0.65),
            (3, std::f32::consts::FRAC_PI_2),
            (4, std::f32::consts::PI),
        ];
        let mut lines = String::new();
        for (f, ang) in angles {
            let cx = dist * ang.sin();
            let cy = -dist * ang.cos();
            let cz = center_z + 0.35;
            let line = json!({
                "f": f,
                "cam": {"pos": [cx, cy, cz], "target": [0.0, 0.0, center_z], "lens": 50}
            });
            lines.push_str(&line.to_string());
            lines.push('\n');
        }
        std::fs::write(&frames_path, lines)?;

        Ok(StudioPaths { tex_path, glb_path, scene_path, frames_path })
    }

    /// Exporta para o formato `.bbmodel` (Blockbench 4.x JSON com textura PNG base64 embutida).
    pub fn to_bbmodel_json(&self) -> Result<Value> {
        let mut elements = Vec::new();
        let mut group_children: BTreeMap<String, Vec<Value>> = BTreeMap::new();

        for (idx, (node_name, c)) in self.active_cubes().into_iter().enumerate() {
            let uuid = pseudo_uuid("elem", idx, &c.name);
            let uvs = compute_face_uvs(&c);
            let face_obj = |r: [f32; 4]| json!({"uv": r, "texture": 0});
            elements.push(json!({
                "name": c.name,
                "box_uv": matches!(c.uv, CubeUv::Box { .. }),
                "rescale": false,
                "locked": false,
                "from": c.from,
                "to": c.to,
                "inflate": c.inflate,
                "origin": c.origin,
                "rotation": c.rot,
                "color": 0,
                "uuid": uuid,
                "type": "cube",
                "faces": {
                    "north": face_obj(uvs.north),
                    "east": face_obj(uvs.east),
                    "south": face_obj(uvs.south),
                    "west": face_obj(uvs.west),
                    "up": face_obj(uvs.up),
                    "down": face_obj(uvs.down),
                }
            }));
            group_children.entry(node_name).or_default().push(json!(uuid));
        }

        let mut outliner = Vec::new();
        for (gi, (gname, children)) in group_children.into_iter().enumerate() {
            let (origin, rot) = self
                .groups
                .iter()
                .find(|g| g.name == gname)
                .map(|g| (g.origin, g.rot))
                .unwrap_or(([0.0; 3], [0.0; 3]));
            outliner.push(json!({
                "name": gname,
                "origin": origin,
                "rotation": rot,
                "color": gi % 8,
                "uuid": pseudo_uuid("grp", gi, &gname),
                "export": true,
                "mirror_uv": false,
                "isOpen": true,
                "visibility": true,
                "children": children,
            }));
        }

        // Codifica textura PNG em base64 para abrir direto no Blockbench
        let rgba = self.render_texture();
        let mut png = Vec::new();
        image::write_buffer_with_format(
            &mut std::io::Cursor::new(&mut png),
            &rgba,
            self.tex_width,
            self.tex_height,
            image::ExtendedColorType::Rgba8,
            image::ImageFormat::Png,
        )?;
        let data_uri = format!("data:image/png;base64,{}", base64_encode(&png));

        Ok(json!({
            "meta": {
                "format_version": "4.10",
                "model_format": "free",
                "box_uv": true
            },
            "name": self.name,
            "model_identifier": self.name,
            "visible_box": [1, 1, 0],
            "resolution": {
                "width": self.tex_width,
                "height": self.tex_height
            },
            "elements": elements,
            "outliner": outliner,
            "textures": [{
                "name": format!("{}.png", self.name),
                "id": "0",
                "width": self.tex_width,
                "height": self.tex_height,
                "uv_width": self.tex_width,
                "uv_height": self.tex_height,
                "mode": "bitmap",
                "saved": true,
                "uuid": pseudo_uuid("tex", 0, &self.name),
                "source": data_uri
            }]
        }))
    }

    /// Importa um arquivo `.bbmodel` (Blockbench JSON) para `VoxelModel`.
    pub fn from_bbmodel_json(v: &Value) -> Result<Self> {
        let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("bb_model").to_string();
        let tex_width = v.pointer("/resolution/width").and_then(|x| x.as_u64()).unwrap_or(64) as u32;
        let tex_height = v.pointer("/resolution/height").and_then(|x| x.as_u64()).unwrap_or(64) as u32;

        // Mapa uuid -> nome do grupo a partir do outliner
        let mut elem_group: BTreeMap<String, String> = BTreeMap::new();
        let mut groups = vec![VoxelGroup {
            name: "root".into(),
            parent: None,
            origin: [0.0; 3],
            rot: [0.0; 3],
            slot: None,
            visible: true,
        }];
        if let Some(arr) = v.get("outliner").and_then(|x| x.as_array()) {
            collect_bb_outliner(arr, "root", &mut groups, &mut elem_group);
        }

        let mut cubes = Vec::new();
        if let Some(elems) = v.get("elements").and_then(|x| x.as_array()) {
            for (i, e) in elems.iter().enumerate() {
                if e.get("type").and_then(|x| x.as_str()).is_some_and(|t| t != "cube") {
                    continue;
                }
                let cname = e.get("name").and_then(|x| x.as_str()).map(String::from).unwrap_or_else(|| format!("cube_{i}"));
                let uuid = e.get("uuid").and_then(|x| x.as_str()).unwrap_or("");
                let group = elem_group.get(uuid).cloned().unwrap_or_else(|| "root".into());
                let from = read_vec3(e.get("from")).unwrap_or([0.0; 3]);
                let to = read_vec3(e.get("to")).unwrap_or([1.0; 3]);
                let origin = read_vec3(e.get("origin")).unwrap_or([0.0; 3]);
                let rot = read_vec3(e.get("rotation")).unwrap_or([0.0; 3]);
                let inflate = e.get("inflate").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;

                let uv = if let Some(faces) = e.get("faces").and_then(|x| x.as_object()) {
                    let rf = |k: &str| {
                        faces
                            .get(k)
                            .and_then(|f| f.get("uv"))
                            .and_then(|a| a.as_array())
                            .filter(|a| a.len() == 4)
                            .map(|a| [
                                a[0].as_f64().unwrap_or(0.0) as f32,
                                a[1].as_f64().unwrap_or(0.0) as f32,
                                a[2].as_f64().unwrap_or(0.0) as f32,
                                a[3].as_f64().unwrap_or(0.0) as f32,
                            ])
                            .unwrap_or([0.0, 0.0, 1.0, 1.0])
                    };
                    CubeUv::PerFace {
                        north: rf("north"),
                        south: rf("south"),
                        east: rf("east"),
                        west: rf("west"),
                        up: rf("up"),
                        down: rf("down"),
                    }
                } else {
                    let uv_off = e.get("uv_offset").and_then(|a| a.as_array());
                    let u = uv_off.and_then(|a| a.first()).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                    let vv = uv_off.and_then(|a| a.get(1)).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                    CubeUv::Box { origin: [u, vv], mirror: false }
                };

                cubes.push(VoxelCube {
                    name: cname,
                    group,
                    from,
                    to,
                    inflate,
                    origin,
                    rot,
                    uv,
                    color: Some([180, 180, 190, 255]),
                    shade: true,
                });
            }
        }

        // Decodifica textura base64 embutida (se houver) como PixelOps
        let mut pixels = Vec::new();
        let mut has_embedded_tex = false;
        if let Some(src) = v.pointer("/textures/0/source").and_then(|x| x.as_str()) {
            if let Some(b64) = src.strip_prefix("data:image/png;base64,") {
                if let Ok(raw) = base64_decode(b64) {
                    if let Ok(img) = image::load_from_memory(&raw) {
                        has_embedded_tex = true;
                        let rgba = img.to_rgba8();
                        for (x, y, p) in rgba.enumerate_pixels() {
                            if p[3] > 0 {
                                pixels.push(PixelOp::Pixel { x, y, color: p.0 });
                            }
                        }
                    }
                }
            }
        }
        if has_embedded_tex {
            // Preserva pixels transparentes (alpha cutout) da textura embutida sem fundo cinza
            for c in &mut cubes {
                c.color = None;
            }
        }

        Ok(VoxelModel {
            name,
            pixel_scale: d_pixel_scale(),
            tex_width,
            tex_height,
            groups,
            cubes,
            accessories: Vec::new(),
            equipped: BTreeMap::new(),
            pixels,
        })
    }

    /// Resumo JSON estruturado para agentes (grupos, slots, acessórios disponíveis e equipados).
    pub fn summary(&self) -> Value {
        let mut by_slot: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for a in &self.accessories {
            by_slot.entry(a.slot.as_str()).or_default().push(a.name.as_str());
        }
        json!({
            "name": self.name,
            "pixel_scale": self.pixel_scale,
            "resolution": [self.tex_width, self.tex_height],
            "groups": self.groups.iter().map(|g| &g.name).collect::<Vec<_>>(),
            "base_cubes": self.cubes.len(),
            "active_cubes": self.active_cubes().len(),
            "equipped": self.equipped,
            "available_accessories": by_slot,
        })
    }
}

pub struct StudioPaths {
    pub tex_path: PathBuf,
    pub glb_path: PathBuf,
    pub scene_path: PathBuf,
    pub frames_path: PathBuf,
}

/// Cria um personagem modular estilo Minecraft (32 px = 2,0 m) com biblioteca pronta de
/// acessórios trocáveis: cabelo (`hair`), roupa (`outfit`), mochila (`backpack`) e acessórios (`accessory`).
pub fn preset_minecraft(name: &str) -> VoxelModel {
    let skin = [235, 190, 155, 255];
    let shirt_base = [70, 145, 200, 255];
    let pants = [55, 72, 115, 255];
    let shoes = [42, 42, 48, 255];

    let groups = vec![
        VoxelGroup { name: "root".into(), parent: None, origin: [0.0, 0.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "body".into(), parent: Some("root".into()), origin: [0.0, 24.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "head".into(), parent: Some("body".into()), origin: [0.0, 24.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "right_arm".into(), parent: Some("body".into()), origin: [-6.0, 22.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "left_arm".into(), parent: Some("body".into()), origin: [6.0, 22.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "right_leg".into(), parent: Some("root".into()), origin: [-2.0, 12.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
        VoxelGroup { name: "left_leg".into(), parent: Some("root".into()), origin: [2.0, 12.0, 0.0], rot: [0.0; 3], slot: Some("body".into()), visible: true },
    ];

    // Corpo base estilo Minecraft (64x64 Box-UV padrão sem sobreposição)
    let cubes = vec![
        VoxelCube {
            name: "head_base".into(),
            group: "head".into(),
            from: [-4.0, 24.0, -4.0],
            to: [4.0, 32.0, 4.0],
            inflate: 0.0,
            origin: [0.0, 24.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [0, 0], mirror: false },
            color: Some(skin),
            shade: true,
        },
        VoxelCube {
            name: "torso_base".into(),
            group: "body".into(),
            from: [-4.0, 12.0, -2.0],
            to: [4.0, 24.0, 2.0],
            inflate: 0.0,
            origin: [0.0, 24.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [16, 16], mirror: false },
            color: Some(shirt_base),
            shade: true,
        },
        VoxelCube {
            name: "right_arm_base".into(),
            group: "right_arm".into(),
            from: [-8.0, 12.0, -2.0],
            to: [-4.0, 24.0, 2.0],
            inflate: 0.0,
            origin: [-6.0, 22.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [40, 16], mirror: false },
            color: Some(skin),
            shade: true,
        },
        VoxelCube {
            name: "left_arm_base".into(),
            group: "left_arm".into(),
            from: [4.0, 12.0, -2.0],
            to: [8.0, 24.0, 2.0],
            inflate: 0.0,
            origin: [6.0, 22.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [32, 48], mirror: false },
            color: Some(skin),
            shade: true,
        },
        VoxelCube {
            name: "right_leg_base".into(),
            group: "right_leg".into(),
            from: [-4.0, 0.0, -2.0],
            to: [0.0, 12.0, 2.0],
            inflate: 0.0,
            origin: [-2.0, 12.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [0, 16], mirror: false },
            color: Some(pants),
            shade: true,
        },
        VoxelCube {
            name: "left_leg_base".into(),
            group: "left_leg".into(),
            from: [0.0, 0.0, -2.0],
            to: [4.0, 12.0, 2.0],
            inflate: 0.0,
            origin: [2.0, 12.0, 0.0],
            rot: [0.0; 3],
            uv: CubeUv::Box { origin: [16, 48], mirror: false },
            color: Some(pants),
            shade: true,
        },
    ];

    // Detalhes pixel-art no rosto (face south da cabeça fica em u=8..16, v=8..16) + sapatos
    let pixels = vec![
        // Olhos (esclera branca + íris escura)
        PixelOp::Pixel { x: 9, y: 11, color: [245, 245, 250, 255] },
        PixelOp::Pixel { x: 10, y: 11, color: [35, 55, 95, 255] },
        PixelOp::Pixel { x: 13, y: 11, color: [35, 55, 95, 255] },
        PixelOp::Pixel { x: 14, y: 11, color: [245, 245, 250, 255] },
        // Sobrancelhas
        PixelOp::Rect { x: 9, y: 10, w: 2, h: 1, color: [72, 48, 32, 255] },
        PixelOp::Rect { x: 13, y: 10, w: 2, h: 1, color: [72, 48, 32, 255] },
        // Boca
        PixelOp::Rect { x: 11, y: 14, w: 2, h: 1, color: [165, 95, 85, 255] },
        // Sapatos na base das pernas (v = 28..32 e v = 60..64)
        PixelOp::Rect { x: 0, y: 29, w: 16, h: 3, color: shoes },
        PixelOp::Rect { x: 16, y: 61, w: 16, h: 3, color: shoes },
    ];

    // Biblioteca de acessórios modulares trocáveis (regiões UV exclusivas no atlas 128×128,
    // sem sobreposição entre peças do corpo nem entre sub-cubos de um mesmo acessório)
    // Faixas reservadas:
    //   y=0..64,   x=0..64   -> corpo base (layout clássico Minecraft 64×64)
    //   y=0..64,   x=64..128 -> slot hair (y=0..24: principal, y=24..64: secundários)
    //   y=64..96,  x=0..64   -> slot outfit
    //   y=64..96,  x=64..128 -> slot backpack
    //   y=96..128, x=0..128  -> slot accessory
    let hair_brown = [68, 44, 28, 255];
    let hair_dark = [36, 30, 38, 255];
    let cap_red = [205, 52, 48, 255];
    let jacket_col = [180, 62, 48, 255];
    let armor_col = [135, 148, 162, 255];
    let pack_col = [125, 82, 44, 255];
    let pack_trim = [195, 162, 72, 255];
    let jet_col = [95, 108, 122, 255];
    let glasses_col = [32, 36, 44, 255];
    let scarf_col = [215, 65, 55, 255];

    let accessories = vec![
        // --- SLOT: hair (x=64..128, y=0..64) ---
        Accessory {
            name: "short_hair".into(),
            slot: "hair".into(),
            attach_group: "head".into(),
            cubes: vec![
                VoxelCube {
                    name: "hair_top".into(),
                    group: "head".into(),
                    from: [-4.25, 31.0, -4.25],
                    to: [4.25, 32.8, 4.25],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 0], mirror: false },
                    color: Some(hair_brown),
                    shade: true,
                },
                VoxelCube {
                    name: "hair_back".into(),
                    group: "head".into(),
                    from: [-4.25, 26.0, -4.5],
                    to: [4.25, 31.5, -3.5],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 16], mirror: false },
                    color: Some(hair_brown),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        Accessory {
            name: "spiky_hair".into(),
            slot: "hair".into(),
            attach_group: "head".into(),
            cubes: vec![
                VoxelCube {
                    name: "spiky_base".into(),
                    group: "head".into(),
                    from: [-4.3, 30.8, -4.3],
                    to: [4.3, 32.8, 4.3],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 0], mirror: false },
                    color: Some(hair_dark),
                    shade: true,
                },
                VoxelCube {
                    name: "spike_center".into(),
                    group: "head".into(),
                    from: [-1.5, 32.5, -1.5],
                    to: [1.5, 35.5, 2.5],
                    inflate: 0.0,
                    origin: [0.0, 32.5, 0.0],
                    rot: [-12.0, 0.0, 0.0],
                    uv: CubeUv::Box { origin: [64, 16], mirror: false },
                    color: Some(hair_dark),
                    shade: true,
                },
                VoxelCube {
                    name: "spike_left".into(),
                    group: "head".into(),
                    from: [1.5, 32.2, -1.0],
                    to: [4.0, 34.6, 2.0],
                    inflate: 0.0,
                    origin: [2.5, 32.2, 0.5],
                    rot: [0.0, 0.0, -18.0],
                    uv: CubeUv::Box { origin: [84, 16], mirror: false },
                    color: Some(hair_dark),
                    shade: true,
                },
                VoxelCube {
                    name: "spike_right".into(),
                    group: "head".into(),
                    from: [-4.0, 32.2, -1.0],
                    to: [-1.5, 34.6, 2.0],
                    inflate: 0.0,
                    origin: [-2.5, 32.2, 0.5],
                    rot: [0.0, 0.0, 18.0],
                    uv: CubeUv::Box { origin: [104, 16], mirror: false },
                    color: Some(hair_dark),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        Accessory {
            name: "cap".into(),
            slot: "hair".into(),
            attach_group: "head".into(),
            cubes: vec![
                VoxelCube {
                    name: "cap_crown".into(),
                    group: "head".into(),
                    from: [-4.4, 30.2, -4.4],
                    to: [4.4, 33.2, 4.4],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 0], mirror: false },
                    color: Some(cap_red),
                    shade: true,
                },
                VoxelCube {
                    name: "cap_brim".into(),
                    group: "head".into(),
                    from: [-4.2, 30.2, 4.0],
                    to: [4.2, 31.2, 7.2],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 16], mirror: false },
                    color: Some([165, 38, 35, 255]),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        // --- SLOT: outfit (x=0..64, y=64..96) ---
        Accessory {
            name: "jacket".into(),
            slot: "outfit".into(),
            attach_group: "body".into(),
            cubes: vec![
                VoxelCube {
                    name: "jacket_torso".into(),
                    group: "body".into(),
                    from: [-4.0, 12.0, -2.0],
                    to: [4.0, 24.0, 2.0],
                    inflate: 0.45,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [0, 64], mirror: false },
                    color: Some(jacket_col),
                    shade: true,
                },
                VoxelCube {
                    name: "jacket_collar".into(),
                    group: "body".into(),
                    from: [-4.5, 23.0, -2.6],
                    to: [4.5, 24.8, 2.5],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [0, 82], mirror: false },
                    color: Some([48, 48, 56, 255]),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        Accessory {
            name: "armor_vest".into(),
            slot: "outfit".into(),
            attach_group: "body".into(),
            cubes: vec![
                VoxelCube {
                    name: "chestplate".into(),
                    group: "body".into(),
                    from: [-4.0, 14.0, -2.0],
                    to: [4.0, 24.0, 2.0],
                    inflate: 0.6,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [0, 64], mirror: false },
                    color: Some(armor_col),
                    shade: true,
                },
                VoxelCube {
                    name: "pauldron_r".into(),
                    group: "body".into(),
                    from: [-8.6, 20.5, -2.6],
                    to: [-3.8, 24.8, 2.6],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [28, 64], mirror: false },
                    color: Some([110, 122, 136, 255]),
                    shade: true,
                },
                VoxelCube {
                    name: "pauldron_l".into(),
                    group: "body".into(),
                    from: [3.8, 20.5, -2.6],
                    to: [8.6, 24.8, 2.6],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [28, 78], mirror: false },
                    color: Some([110, 122, 136, 255]),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        // --- SLOT: backpack (x=64..128, y=64..96) ---
        Accessory {
            name: "adventurer_pack".into(),
            slot: "backpack".into(),
            attach_group: "body".into(),
            cubes: vec![
                VoxelCube {
                    name: "pack_main".into(),
                    group: "body".into(),
                    from: [-3.5, 14.0, -6.2],
                    to: [3.5, 23.0, -2.2],
                    inflate: 0.0,
                    origin: [0.0, 20.0, -2.2],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 64], mirror: false },
                    color: Some(pack_col),
                    shade: true,
                },
                VoxelCube {
                    name: "pack_pocket".into(),
                    group: "body".into(),
                    from: [-2.5, 14.8, -7.2],
                    to: [2.5, 18.5, -6.0],
                    inflate: 0.0,
                    origin: [0.0, 16.0, -6.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 80], mirror: false },
                    color: Some(pack_trim),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        Accessory {
            name: "jetpack".into(),
            slot: "backpack".into(),
            attach_group: "body".into(),
            cubes: vec![
                VoxelCube {
                    name: "jet_left".into(),
                    group: "body".into(),
                    from: [0.6, 14.5, -5.8],
                    to: [3.6, 23.0, -2.2],
                    inflate: 0.0,
                    origin: [2.0, 18.0, -4.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [64, 64], mirror: false },
                    color: Some(jet_col),
                    shade: true,
                },
                VoxelCube {
                    name: "jet_right".into(),
                    group: "body".into(),
                    from: [-3.6, 14.5, -5.8],
                    to: [-0.6, 23.0, -2.2],
                    inflate: 0.0,
                    origin: [-2.0, 18.0, -4.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [80, 64], mirror: false },
                    color: Some(jet_col),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        // --- SLOT: accessory (x=0..128, y=96..128) ---
        Accessory {
            name: "glasses".into(),
            slot: "accessory".into(),
            attach_group: "head".into(),
            cubes: vec![
                VoxelCube {
                    name: "glasses_frame".into(),
                    group: "head".into(),
                    from: [-4.2, 27.6, 4.0],
                    to: [4.2, 29.4, 4.7],
                    inflate: 0.0,
                    origin: [0.0, 28.0, 4.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [0, 96], mirror: false },
                    color: Some(glasses_col),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
        Accessory {
            name: "scarf".into(),
            slot: "accessory".into(),
            attach_group: "body".into(),
            cubes: vec![
                VoxelCube {
                    name: "scarf_ring".into(),
                    group: "body".into(),
                    from: [-4.6, 22.8, -3.0],
                    to: [4.6, 24.6, 3.0],
                    inflate: 0.0,
                    origin: [0.0, 24.0, 0.0],
                    rot: [0.0; 3],
                    uv: CubeUv::Box { origin: [0, 96], mirror: false },
                    color: Some(scarf_col),
                    shade: true,
                },
                VoxelCube {
                    name: "scarf_tail".into(),
                    group: "body".into(),
                    from: [1.0, 17.0, 2.2],
                    to: [3.4, 23.2, 3.2],
                    inflate: 0.0,
                    origin: [2.2, 23.0, 2.7],
                    rot: [6.0, 0.0, 0.0],
                    uv: CubeUv::Box { origin: [36, 96], mirror: false },
                    color: Some(scarf_col),
                    shade: true,
                },
            ],
            pixels: vec![],
        },
    ];

    let mut equipped = BTreeMap::new();
    equipped.insert("hair".into(), "short_hair".into());
    equipped.insert("backpack".into(), "adventurer_pack".into());

    VoxelModel {
        name: name.to_string(),
        pixel_scale: d_pixel_scale(),
        tex_width: 128,
        tex_height: 128,
        groups,
        cubes,
        accessories,
        equipped,
        pixels,
    }
}

// ------------------------------------------------------------------ geometria e pintura interna

fn pivot_rot_mat(origin: [f32; 3], rot_deg: [f32; 3]) -> Mat4 {
    if rot_deg == [0.0; 3] {
        return Mat4::IDENTITY;
    }
    let o = Vec3::from(origin);
    let r = Mat4::from_euler(
        EulerRot::ZYX,
        rot_deg[2].to_radians(),
        rot_deg[1].to_radians(),
        rot_deg[0].to_radians(),
    );
    Mat4::from_translation(o) * r * Mat4::from_translation(-o)
}

/// Converte ponto em unidades Blockbench (Y-up, +Z frente) para Lampião (Z-up, -Y frente).
#[inline]
fn bb_to_lampiao(p: Vec3, scale: f32) -> Vec3 {
    Vec3::new(p.x * scale, -p.z * scale, p.y * scale)
}

fn append_cube_mesh(
    md: &mut MeshData,
    cube: &VoxelCube,
    group_mat: Mat4,
    scale: f32,
    tex_w: u32,
    tex_h: u32,
) {
    let inf = cube.inflate;
    let x0 = cube.from[0].min(cube.to[0]) - inf;
    let y0 = cube.from[1].min(cube.to[1]) - inf;
    let z0 = cube.from[2].min(cube.to[2]) - inf;
    let x1 = cube.from[0].max(cube.to[0]) + inf;
    let y1 = cube.from[1].max(cube.to[1]) + inf;
    let z1 = cube.from[2].max(cube.to[2]) + inf;

    let xf = group_mat * pivot_rot_mat(cube.origin, cube.rot);
    let uvs = compute_face_uvs(cube);
    let tw = tex_w.max(1) as f32;
    let th = tex_h.max(1) as f32;

    // 6 faces em ordem CCW vistas de fora (em Y-up; bb_to_lampiao tem det = +1, então preserva CCW!)
    // Ordem dos 4 cantos: [top-left, bottom-left, bottom-right, top-right] para mapear UV (u0,v0)..(u1,v1)
    let faces: [(FaceDir, [Vec3; 4]); 6] = [
        // South (+Z, frente)
        (FaceDir::South, [
            Vec3::new(x0, y1, z1),
            Vec3::new(x0, y0, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y1, z1),
        ]),
        // North (-Z, costas)
        (FaceDir::North, [
            Vec3::new(x1, y1, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y1, z0),
        ]),
        // East (+X)
        (FaceDir::East, [
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y0, z1),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y1, z0),
        ]),
        // West (-X)
        (FaceDir::West, [
            Vec3::new(x0, y1, z0),
            Vec3::new(x0, y0, z0),
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y1, z1),
        ]),
        // Up (+Y)
        (FaceDir::Up, [
            Vec3::new(x0, y1, z0),
            Vec3::new(x0, y1, z1),
            Vec3::new(x1, y1, z1),
            Vec3::new(x1, y1, z0),
        ]),
        // Down (-Y)
        (FaceDir::Down, [
            Vec3::new(x0, y0, z1),
            Vec3::new(x0, y0, z0),
            Vec3::new(x1, y0, z0),
            Vec3::new(x1, y0, z1),
        ]),
    ];

    for (dir, corners) in faces {
        let p: [Vec3; 4] = corners.map(|c| bb_to_lampiao(xf.transform_point3(c), scale));
        let nrm = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let r = uvs.get(dir);
        let [u0, v0, u1, v1] = [r[0] / tw, r[1] / th, r[2] / tw, r[3] / th];
        let uv_c = [[u0, v0], [u0, v1], [u1, v1], [u1, v0]];

        let base = md.v.len() as u32;
        for k in 0..4 {
            md.v.push(Vertex {
                pos: p[k].into(),
                nrm: nrm.into(),
                uv: uv_c[k],
                opos: p[k].into(),
                gen: [0.0; 3],
            });
        }
        md.i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn shade_face(col: [u8; 4], dir: FaceDir) -> [u8; 4] {
    let k = match dir {
        FaceDir::Up => 1.08,
        FaceDir::South => 1.00,
        FaceDir::East | FaceDir::West => 0.92,
        FaceDir::North => 0.88,
        FaceDir::Down => 0.78,
    };
    [
        ((col[0] as f32) * k).clamp(0.0, 255.0) as u8,
        ((col[1] as f32) * k).clamp(0.0, 255.0) as u8,
        ((col[2] as f32) * k).clamp(0.0, 255.0) as u8,
        col[3],
    ]
}

fn set_px(rgba: &mut [u8], w: u32, h: u32, x: u32, y: u32, col: [u8; 4]) {
    if x < w && y < h {
        let i = ((y * w + x) * 4) as usize;
        rgba[i..i + 4].copy_from_slice(&col);
    }
}

fn paint_uv_rect(rgba: &mut [u8], w: u32, h: u32, r: [f32; 4], col: [u8; 4]) {
    let x0 = r[0].min(r[2]).floor().max(0.0) as u32;
    let x1 = r[0].max(r[2]).ceil().min(w as f32) as u32;
    let y0 = r[1].min(r[3]).floor().max(0.0) as u32;
    let y1 = r[1].max(r[3]).ceil().min(h as f32) as u32;
    for y in y0..y1 {
        for x in x0..x1 {
            set_px(rgba, w, h, x, y, col);
        }
    }
}

fn apply_pixel_op(rgba: &mut [u8], w: u32, h: u32, op: &PixelOp, cubes: &[VoxelCube]) {
    match op {
        PixelOp::Pixel { x, y, color } => set_px(rgba, w, h, *x, *y, *color),
        PixelOp::Rect { x, y, w: rw, h: rh, color } => {
            for dy in 0..*rh {
                for dx in 0..*rw {
                    set_px(rgba, w, h, x + dx, y + dy, *color);
                }
            }
        }
        PixelOp::Checker { x, y, w: rw, h: rh, a, b } => {
            for dy in 0..*rh {
                for dx in 0..*rw {
                    let c = if (dx + dy) % 2 == 0 { *a } else { *b };
                    set_px(rgba, w, h, x + dx, y + dy, c);
                }
            }
        }
        PixelOp::FillFace { cube, face, color } => {
            if let Some(c) = cubes.iter().find(|c| &c.name == cube) {
                let uvs = compute_face_uvs(c);
                paint_uv_rect(rgba, w, h, uvs.get(*face), *color);
            }
        }
    }
}

fn read_vec3(v: Option<&Value>) -> Option<[f32; 3]> {
    let a = v?.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some([
        a[0].as_f64()? as f32,
        a[1].as_f64()? as f32,
        a[2].as_f64()? as f32,
    ])
}

fn collect_bb_outliner(
    items: &[Value],
    parent: &str,
    groups: &mut Vec<VoxelGroup>,
    elem_group: &mut BTreeMap<String, String>,
) {
    for it in items {
        if let Some(uuid) = it.as_str() {
            elem_group.insert(uuid.to_string(), parent.to_string());
        } else if let Some(obj) = it.as_object() {
            let name = obj.get("name").and_then(|x| x.as_str()).unwrap_or("group").to_string();
            let origin = read_vec3(obj.get("origin")).unwrap_or([0.0; 3]);
            let rot = read_vec3(obj.get("rotation")).unwrap_or([0.0; 3]);
            let visible = obj.get("visibility").and_then(|x| x.as_bool()).unwrap_or(true);
            if !groups.iter().any(|g| g.name == name) {
                groups.push(VoxelGroup {
                    name: name.clone(),
                    parent: Some(parent.to_string()),
                    origin,
                    rot,
                    slot: None,
                    visible,
                });
            }
            if let Some(ch) = obj.get("children").and_then(|x| x.as_array()) {
                collect_bb_outliner(ch, &name, groups, elem_group);
            }
        }
    }
}

fn pseudo_uuid(prefix: &str, idx: usize, name: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in prefix.bytes().chain(name.bytes()).chain((idx as u64).to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!(
        "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
        (h >> 32) as u32,
        (h >> 16) as u16,
        (h & 0x0fff) as u16,
        ((h >> 4) & 0x0fff) as u16,
        h.wrapping_mul(0x9e3779b97f4a7c15) & 0x0000_ffff_ffff_ffff
    )
}

fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn base64_decode(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => bail!("caractere base64 inválido"),
        };
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ CLI `lampiao voxel ...`

pub fn cli(args: &[String]) -> Result<()> {
    let sub = args.get(2).map(|s| s.as_str()).unwrap_or("");
    match sub {
        "init" => {
            // lampiao voxel init <model.voxel.json> [--name hero] [--preset minecraft]
            let out = args.get(3).context("uso: lampiao voxel init <model.voxel.json> [--name <nome>]")?;
            let name = flag(args, "--name").unwrap_or_else(|| {
                Path::new(out)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("character")
                    .trim_end_matches(".voxel")
                    .to_string()
            });
            let model = preset_minecraft(&name);
            model.save(Path::new(out))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        "info" => {
            let path = args.get(3).context("uso: lampiao voxel info <model.voxel.json>")?;
            let model = VoxelModel::load(Path::new(path))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        "equip" => {
            // lampiao voxel equip <model.voxel.json> --slot hair --item spiky_hair
            let path = args.get(3).context("uso: lampiao voxel equip <model.voxel.json> --slot <slot> --item <nome|none>")?;
            let slot = flag(args, "--slot").context("falta --slot")?;
            let item = flag(args, "--item").context("falta --item")?;
            let mut model = VoxelModel::load(Path::new(path))?;
            model.equip(&slot, &item)?;
            model.save(Path::new(path))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        "add-cube" => {
            // lampiao voxel add-cube <model.voxel.json> --spec <cube.json|inline-json>
            let path = args.get(3).context("uso: lampiao voxel add-cube <model.voxel.json> --spec <json-ou-arquivo>")?;
            let spec = flag(args, "--spec").context("falta --spec")?;
            let cube: VoxelCube = parse_json_or_file(&spec)?;
            let mut model = VoxelModel::load(Path::new(path))?;
            model.upsert_cube(cube);
            model.save(Path::new(path))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        "add-accessory" => {
            // lampiao voxel add-accessory <model.voxel.json> --spec <acc.json|inline-json> [--equip]
            let path = args.get(3).context("uso: lampiao voxel add-accessory <model.voxel.json> --spec <json-ou-arquivo> [--equip]")?;
            let spec = flag(args, "--spec").context("falta --spec")?;
            let auto_equip = args.iter().any(|a| a == "--equip");
            let acc: Accessory = parse_json_or_file(&spec)?;
            let mut model = VoxelModel::load(Path::new(path))?;
            model.upsert_accessory(acc, auto_equip);
            model.save(Path::new(path))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        "paint" => {
            // lampiao voxel paint <model.voxel.json> --ops <ops.json|inline-json>
            let path = args.get(3).context("uso: lampiao voxel paint <model.voxel.json> --ops <json-ou-arquivo>")?;
            let spec = flag(args, "--ops").context("falta --ops")?;
            let ops: Vec<PixelOp> = parse_json_or_file(&spec)?;
            let mut model = VoxelModel::load(Path::new(path))?;
            model.pixels.extend(ops);
            model.save(Path::new(path))?;
            println!("{}", serde_json::to_string_pretty(&json!({"ok": true, "pixel_ops": model.pixels.len()}))?);
            Ok(())
        }
        "export" => {
            // lampiao voxel export <model.voxel.json> --out <out.glb|out.bbmodel|out.png|out_dir> [--studio]
            let path = args.get(3).context("uso: lampiao voxel export <model.voxel.json> --out <destino> [--studio]")?;
            let out = flag(args, "--out").context("falta --out")?;
            let studio = args.iter().any(|a| a == "--studio");
            let model = VoxelModel::load(Path::new(path))?;
            let out_p = Path::new(&out);
            if studio {
                let sp = model.export_studio_scene(out_p)?;
                println!("{}", serde_json::to_string_pretty(&json!({
                    "ok": true,
                    "glb": sp.glb_path,
                    "texture": sp.tex_path,
                    "scene": sp.scene_path,
                    "frames": sp.frames_path,
                }))?);
                return Ok(());
            }
            let ext = out_p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            match ext.as_str() {
                "bbmodel" => {
                    let bb = model.to_bbmodel_json()?;
                    if let Some(p) = out_p.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(out_p, serde_json::to_string_pretty(&bb)?)?;
                    println!("{}", serde_json::to_string_pretty(&json!({"ok": true, "format": "bbmodel", "out": out}))?);
                }
                "png" => {
                    let rgba = model.render_texture();
                    if let Some(p) = out_p.parent().filter(|p| !p.as_os_str().is_empty()) {
                        std::fs::create_dir_all(p)?;
                    }
                    image::save_buffer_with_format(
                        out_p,
                        &rgba,
                        model.tex_width,
                        model.tex_height,
                        image::ExtendedColorType::Rgba8,
                        image::ImageFormat::Png,
                    )?;
                    println!("{}", serde_json::to_string_pretty(&json!({"ok": true, "format": "png", "out": out}))?);
                }
                "glb" | "obj" | "ply" | "stl" => {
                    let st = model.export_mesh(out_p)?;
                    println!("{}", serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "format": ext,
                        "out": out,
                        "objects": st.objects,
                        "triangles": st.triangles,
                        "vertices": st.vertices,
                    }))?);
                }
                _ => bail!("extensão não suportada \"{ext}\" (use .glb, .bbmodel, .png, .obj, .ply, .stl ou --studio)"),
            }
            Ok(())
        }
        "import-bbmodel" => {
            // lampiao voxel import-bbmodel <in.bbmodel> --out <out.voxel.json>
            let inp = args.get(3).context("uso: lampiao voxel import-bbmodel <in.bbmodel> --out <out.voxel.json>")?;
            let out = flag(args, "--out").context("falta --out")?;
            let raw = std::fs::read_to_string(inp).with_context(|| format!("lendo {inp}"))?;
            let v: Value = serde_json::from_str(&raw).with_context(|| format!("JSON inválido em {inp}"))?;
            let model = VoxelModel::from_bbmodel_json(&v)?;
            model.save(Path::new(&out))?;
            println!("{}", serde_json::to_string_pretty(&model.summary())?);
            Ok(())
        }
        _ => bail!(
            "uso: lampiao voxel <init|info|equip|add-cube|add-accessory|paint|export|import-bbmodel> ...\n\
             exemplos:\n\
               lampiao voxel init hero.voxel.json --name hero\n\
               lampiao voxel equip hero.voxel.json --slot hair --item spiky_hair\n\
               lampiao voxel export hero.voxel.json --out hero.glb\n\
               lampiao voxel export hero.voxel.json --out hero.bbmodel\n\
               lampiao voxel export hero.voxel.json --out studio_out --studio"
        ),
    }
}

fn flag(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|x| x == k).and_then(|i| args.get(i + 1).cloned())
}

fn parse_json_or_file<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    let trimmed = s.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str(trimmed).context("parseando JSON inline")
    } else {
        let raw = std::fs::read_to_string(trimmed).with_context(|| format!("lendo {trimmed}"))?;
        serde_json::from_str(&raw).with_context(|| format!("parseando JSON de {trimmed}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_uv_matches_minecraft_head_layout() {
        let m = preset_minecraft("steve");
        let head = m.cubes.iter().find(|c| c.name == "head_base").unwrap();
        let uvs = compute_face_uvs(head);
        // Cabeça 8x8x8 em origem (0, 0):
        // up: (8,0)-(16,8), down: (16,0)-(24,8), east: (0,8)-(8,16), south: (8,8)-(16,16), west: (16,8)-(24,16), north: (24,8)-(32,16)
        assert_eq!(uvs.up, [8.0, 0.0, 16.0, 8.0]);
        assert_eq!(uvs.down, [16.0, 0.0, 24.0, 8.0]);
        assert_eq!(uvs.east, [0.0, 8.0, 8.0, 16.0]);
        assert_eq!(uvs.south, [8.0, 8.0, 16.0, 16.0]);
        assert_eq!(uvs.west, [16.0, 8.0, 24.0, 16.0]);
        assert_eq!(uvs.north, [24.0, 8.0, 32.0, 16.0]);
    }

    #[test]
    fn equip_swap_and_unequip_accessories() {
        let mut m = preset_minecraft("alex");
        assert_eq!(m.equipped.get("hair").map(|s| s.as_str()), Some("short_hair"));
        let base_count = m.active_cubes().len();

        // Troca para spiky_hair (4 cubos vs 2 cubos)
        m.equip("hair", "spiky_hair").unwrap();
        assert_eq!(m.active_cubes().len(), base_count + 2);

        // Equipa roupa e óculos
        m.equip("outfit", "armor_vest").unwrap();
        m.equip("accessory", "glasses").unwrap();
        assert_eq!(m.active_cubes().len(), base_count + 2 + 3 + 1);

        // Desequipa mochila
        m.equip("backpack", "none").unwrap();
        assert!(!m.equipped.contains_key("backpack"));
        assert_eq!(m.active_cubes().len(), base_count + 2 + 3 + 1 - 2);
    }

    #[test]
    fn bbmodel_roundtrip_preserves_cubes_and_texture() {
        let m = preset_minecraft("hero");
        let bb = m.to_bbmodel_json().unwrap();
        assert_eq!(bb["meta"]["format_version"], "4.10");
        assert!(bb["textures"][0]["source"].as_str().unwrap().starts_with("data:image/png;base64,"));

        let imported = VoxelModel::from_bbmodel_json(&bb).unwrap();
        assert_eq!(imported.name, "hero");
        assert_eq!(imported.cubes.len(), m.active_cubes().len());
        assert!(!imported.pixels.is_empty());
        // Textura embutida preserva transparência (color == None)
        assert!(imported.cubes.iter().all(|c| c.color.is_none()));
    }

    #[test]
    fn preset_minecraft_has_zero_uv_overlap_across_all_combos() {
        for hair in ["short_hair", "spiky_hair", "cap"] {
            for outfit in ["jacket", "armor_vest"] {
                for pack in ["adventurer_pack", "jetpack"] {
                    for acc in ["glasses", "scarf"] {
                        let mut m = preset_minecraft("check");
                        m.equip("hair", hair).unwrap();
                        m.equip("outfit", outfit).unwrap();
                        m.equip("backpack", pack).unwrap();
                        m.equip("accessory", acc).unwrap();

                        let mut owner: Vec<Option<String>> = vec![None; (m.tex_width * m.tex_height) as usize];
                        for (_, c) in m.active_cubes() {
                            let uvs = compute_face_uvs(&c);
                            for dir in FaceDir::ALL {
                                let r = uvs.get(dir);
                                let x0 = r[0].min(r[2]).floor() as u32;
                                let x1 = r[0].max(r[2]).ceil() as u32;
                                let y0 = r[1].min(r[3]).floor() as u32;
                                let y1 = r[1].max(r[3]).ceil() as u32;
                                assert!(x1 <= m.tex_width && y1 <= m.tex_height, "UV fora do atlas em {}", c.name);
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let idx = (y * m.tex_width + x) as usize;
                                        if let Some(prev) = &owner[idx] {
                                            if prev != &c.name {
                                                panic!("Sobreposição UV em ({x},{y}) entre {prev} e {} ({hair}/{outfit}/{pack}/{acc})", c.name);
                                            }
                                        }
                                        owner[idx] = Some(c.name.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn export_modular_glb_uses_nearest_sampler_and_named_nodes() {
        let mut m = preset_minecraft("hero");
        m.equip("hair", "cap").unwrap();
        m.equip("outfit", "jacket").unwrap();
        let sc = m.to_exp_scene();
        assert!(sc.mats[0].nearest);
        let names: Vec<&str> = sc.objs.iter().map(|o| o.name.as_str()).collect();
        assert!(names.contains(&"head"));
        assert!(names.contains(&"body"));
        assert!(names.contains(&"slot_hair__cap"));
        assert!(names.contains(&"slot_outfit__jacket"));
        assert!(names.contains(&"slot_backpack__adventurer_pack"));

        let (files, stats) = crate::export::write("hero.glb", &sc).unwrap();
        assert_eq!(files.len(), 1);
        assert!(stats.triangles > 100);
        // Confirma que o GLB contém sampler GL_NEAREST (9728)
        let glb_str = String::from_utf8_lossy(&files[0].1);
        assert!(glb_str.contains("9728"), "GLB pixel-art deve usar magFilter/minFilter 9728 (NEAREST)");
    }
}
