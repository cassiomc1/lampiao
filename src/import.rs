//! Importadores OBJ (+MTL), PLY e STL (item 1.8 do PLANO). Montam direto a malha poligonal (`mesh.rs`), com as faces
//! de n lados do arquivo, para que `subdivision` e os outros modificadores vejam os quads originais.
//! O comportamento segue os importadores do Blender 5 (conferido com arquivos exportados e reimportados por ele):
//! - OBJ: Y para cima → Z para cima, (x, y, z) → (x, −z, y) (o Blender põe isso na rotação do objeto; aqui vai na
//!   malha); vértices na indexação do arquivo; com `vn` as normais do arquivo valem (suave, quinas onde elas mudam),
//!   sem `vn` o grupo `s` decide suave/chapado; `usemtl` vira `Face.mat`.
//! - MTL: base = `Kd` (0.8), rugosidade = `Pr` ou 1 − √(Ns/1000) (sem `Ns`: 0 com `illum 2`, senão 1), metal = `Pm`
//!   ou 1 com `illum` 3–8, alfa = `d` (o Blender ignora `Tr`), emissão = `Ke`; `map_Kd` (sRGB) e `map_Bump`/`bump`/
//!   `norm` (como mapa de normais, como o Blender) entram; os outros mapas viram aviso.
//! - PLY (ascii e binário): Z para cima, sem soldar; `nx ny nz` viram normais do arquivo (suave), senão chapado;
//!   UV de `s t`/`u v`/`texture_u texture_v`.
//! - STL (ascii e binário): Z para cima, vértices soldados pela posição exata, faces chapadas, sem UV.
//! Arquivo de malha ausente ou quebrado é erro (com a linha, quando há); MTL ou textura ausente é aviso.

use crate::geom::{GlbImage, GlbMat};
use crate::mesh::Mesh;
use anyhow::{anyhow, bail, ensure, Context, Result};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::path::Path;

/// Malha importada: `Face.mat` 0 = sem material (o padrão da cena), k + 1 = `mats[k]`.
pub struct Imported {
    pub mesh: Mesh,
    pub mats: Vec<GlbMat>,
    pub mat_names: Vec<String>,
    pub images: Vec<GlbImage>,
    pub warns: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Up {
    Y,
    #[default]
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Obj,
    Ply,
    Stl,
    Usda,
    Fbx,
}

pub fn load(path: &str, fmt: Fmt, up: Up) -> Result<Imported> {
    let b = std::fs::read(path).with_context(|| format!("{path}"))?;
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    let mut im = match fmt {
        Fmt::Obj => obj(&String::from_utf8_lossy(&b), dir),
        Fmt::Ply => ply(&b),
        Fmt::Stl => stl(&b),
        Fmt::Usda => usda(&String::from_utf8_lossy(&b)),
        Fmt::Fbx => fbx(&b),
    }
    .with_context(|| format!("{path}"))?;
    ensure!(!im.mesh.faces.is_empty(), "{path}: nenhuma face");
    ensure!(im.mesh.pos.iter().all(|p| p.is_finite()), "{path}: posição não finita (nan/inf)");
    if up == Up::Y {
        let f = |p: Vec3| Vec3::new(p.x, -p.z, p.y);
        im.mesh.pos.iter_mut().for_each(|p| *p = f(*p));
        im.mesh.corner_nrm.iter_mut().for_each(|n| *n = f(*n));
    }
    finish(&mut im.mesh);
    Ok(im)
}

/// Coordenada "generated" pela caixa da malha (como as primitivas e a malha bruta).
fn finish(m: &mut Mesh) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &m.pos {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let d = (hi - lo).max(Vec3::splat(1e-6));
    m.gen = m.pos.iter().map(|p| (*p - lo) / d).collect();
}

/// Normais: as do arquivo (se todos os cantos têm) definem suave/quinas; senão, as faces decidem.
fn normals(m: &mut Mesh, from_file: bool) {
    if from_file {
        m.corner_nrm.iter_mut().for_each(|n| *n = n.normalize_or_zero());
        m.derive_flags();
    } else {
        m.recompute_normals(None);
    }
}

// ------------------------------------------------------------------ OBJ

fn obj(text: &str, dir: &Path) -> Result<Imported> {
    let (mut pos, mut uv, mut nrm): (Vec<Vec3>, Vec<Vec2>, Vec<Vec3>) = Default::default();
    let mut m = Mesh::default();
    let mut warns = Vec::new();
    let mut lib: HashMap<String, (GlbMat, Option<String>, Option<String>)> = HashMap::new();
    let mut slot: HashMap<String, u32> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let (mut cur, mut smooth, mut any_n) = (0u32, false, false);
    // corners com vt/vn faltando: (vt, vn) por canto, resolvidos depois
    let mut corner_n: Vec<Option<Vec3>> = Vec::new();
    // junta linhas continuadas com '\'
    let mut joined = String::new();
    let mut lines: Vec<(usize, String)> = Vec::new();
    for (k, l) in text.lines().enumerate() {
        let l = l.trim_end_matches('\r');
        if let Some(s) = l.strip_suffix('\\') {
            joined.push_str(s);
            joined.push(' ');
            continue;
        }
        joined.push_str(l);
        lines.push((k + 1, std::mem::take(&mut joined)));
    }
    for (ln, l) in &lines {
        let l = l.split('#').next().unwrap_or("").trim();
        let mut t = l.split_whitespace();
        let Some(kw) = t.next() else { continue };
        let num = |s: Option<&str>| -> Result<f32> {
            let s = s.ok_or_else(|| anyhow!("linha {ln}: faltou número"))?;
            s.parse::<f32>().map_err(|_| anyhow!("linha {ln}: número inválido \"{s}\""))
        };
        match kw {
            "v" => pos.push(Vec3::new(num(t.next())?, num(t.next())?, num(t.next())?)),
            "vt" => {
                let u = num(t.next())?;
                let v = t.next().map(|s| num(Some(s))).transpose()?.unwrap_or(0.0);
                uv.push(Vec2::new(u, v));
            }
            "vn" => nrm.push(Vec3::new(num(t.next())?, num(t.next())?, num(t.next())?)),
            "f" => {
                let idx = |s: &str, n: usize, what: &str| -> Result<Option<usize>> {
                    if s.is_empty() {
                        return Ok(None);
                    }
                    let i: i64 = s.parse().map_err(|_| anyhow!("linha {ln}: índice inválido \"{s}\""))?;
                    let r = if i > 0 { i - 1 } else { n as i64 + i };
                    ensure!(i != 0 && r >= 0 && (r as usize) < n, "linha {ln}: {what} {i} não existe ({n} definidos)");
                    Ok(Some(r as usize))
                };
                let (mut vs, mut us, mut ns) = (Vec::new(), Vec::new(), Vec::new());
                for c in t {
                    let mut p = c.split('/');
                    let v = idx(p.next().unwrap_or(""), pos.len(), "vértice")?.ok_or_else(|| anyhow!("linha {ln}: canto sem vértice"))?;
                    let vt = idx(p.next().unwrap_or(""), uv.len(), "vt")?;
                    let vn = idx(p.next().unwrap_or(""), nrm.len(), "vn")?;
                    vs.push(v as u32);
                    us.push(vt.map(|k| Vec2::new(uv[k].x, 1.0 - uv[k].y)).unwrap_or(Vec2::ZERO));
                    ns.push(vn.map(|k| nrm[k]));
                }
                if vs.len() < 3 {
                    warns.push(format!("linha {ln}: face com {} vértices ignorada", vs.len()));
                    continue;
                }
                any_n |= ns.iter().any(|n| n.is_some());
                corner_n.extend(ns.iter().copied());
                m.add_face(&vs, &us, &vec![Vec3::ZERO; vs.len()], cur, smooth);
            }
            "s" => smooth = !matches!(t.next(), None | Some("off") | Some("0")),
            "usemtl" => {
                let name = t.collect::<Vec<_>>().join(" ");
                cur = *slot.entry(name.clone()).or_insert_with(|| {
                    names.push(name);
                    names.len() as u32
                });
            }
            "mtllib" => {
                // como o Blender: a linha inteira é um nome (com espaços); se não existir, tenta cada palavra
                let rest: Vec<&str> = t.collect();
                let whole = rest.join(" ");
                let files = if rest.len() > 1 && dir.join(slash(&whole)).is_file() { vec![whole] } else { rest.iter().map(|x| x.to_string()).collect() };
                for f in files {
                    let fp = dir.join(slash(&f));
                    match std::fs::read(&fp) {
                        Ok(b) => mtl(&String::from_utf8_lossy(&b), fp.parent().unwrap_or(dir), &mut lib, &mut warns),
                        Err(e) => warns.push(format!("mtllib {f}: {e}")),
                    }
                }
            }
            _ => {} // o, g, l, p, mg, … não mudam a malha
        }
    }
    m.pos = pos;
    // com algum `vn` no arquivo, as normais do arquivo valem (como no Blender, que vira tudo suave com normais
    // próprias); canto sem `vn` fica com a normal da face
    let from_file = any_n;
    if from_file {
        let fnrm: Vec<Vec3> = (0..m.faces.len()).map(|f| m.face_normal(f)).collect();
        for f in 0..m.faces.len() {
            for c in m.face_corners(f) {
                m.corner_nrm[c] = corner_n[c].unwrap_or(fnrm[f]);
            }
        }
        m.faces.iter_mut().for_each(|f| f.smooth = true);
    }
    normals(&mut m, from_file);
    // materiais na ordem do primeiro `usemtl`; nome que o MTL não define vira material padrão (como no Blender)
    let mut images: Vec<GlbImage> = Vec::new();
    let mut img_ix: HashMap<String, usize> = HashMap::new();
    let mut mats = Vec::new();
    for n in &names {
        let (mut gm, kd, bump) = lib.get(n).cloned().unwrap_or_else(|| {
            warns.push(format!("material \"{n}\" não está no MTL"));
            (mtl_default(), None, None)
        });
        let mut tex = |p: &Option<String>| -> Option<usize> {
            let p = p.as_ref()?;
            if let Some(&i) = img_ix.get(p) {
                return Some(i);
            }
            match image::open(p) {
                Ok(im) => {
                    let im = im.to_rgba8();
                    let (w, h) = im.dimensions();
                    images.push(GlbImage { w, h, rgba: im.into_raw() });
                    img_ix.insert(p.clone(), images.len() - 1);
                    Some(images.len() - 1)
                }
                Err(e) => {
                    warns.push(format!("textura {p}: {e}"));
                    None
                }
            }
        };
        gm.base_tex = tex(&kd);
        gm.normal_tex = tex(&bump);
        if gm.base_tex.is_some() {
            // a imagem substitui o Kd (no Blender ela liga na cor base)
            gm.base = [1.0, 1.0, 1.0, gm.base[3]];
        }
        mats.push(gm);
    }
    Ok(Imported { mesh: m, mats, mat_names: names, images, warns })
}

fn mtl_default() -> GlbMat {
    GlbMat { base: [0.8, 0.8, 0.8, 1.0], rough: 1.0, metal: 0.0, emit: [0.0; 3], base_tex: None, normal_tex: None, mr_tex: None, alpha_blend: false, alpha_mask: false, nearest: false }
}

/// Lê um MTL: nome → (material, map_Kd, mapa de normais).
fn mtl(text: &str, dir: &Path, lib: &mut HashMap<String, (GlbMat, Option<String>, Option<String>)>, warns: &mut Vec<String>) {
    struct Raw {
        kd: [f32; 3],
        ke: [f32; 3],
        ns: Option<f32>,
        pr: Option<f32>,
        pm: Option<f32>,
        d: f32,
        illum: i32,
        map_kd: Option<String>,
        bump: Option<String>,
    }
    let fresh = || Raw { kd: [0.8; 3], ke: [0.0; 3], ns: None, pr: None, pm: None, d: 1.0, illum: -1, map_kd: None, bump: None };
    let mut out: Vec<(String, Raw)> = Vec::new();
    for l in text.lines() {
        let l = l.split('#').next().unwrap_or("").trim();
        let mut t = l.split_whitespace();
        let Some(kw) = t.next() else { continue };
        let rest: Vec<&str> = t.collect();
        if kw == "newmtl" {
            out.push((rest.join(" "), fresh()));
            continue;
        }
        let Some((_, r)) = out.last_mut() else { continue };
        let f = |k: usize| rest.get(k).and_then(|s| s.parse::<f32>().ok());
        let rgb = || -> Option<[f32; 3]> {
            let a = f(0)?;
            Some([a, f(1).unwrap_or(a), f(2).unwrap_or(a)])
        };
        match kw {
            "Kd" => r.kd = rgb().unwrap_or(r.kd),
            "Ke" => r.ke = rgb().unwrap_or(r.ke),
            "Ns" => r.ns = f(0),
            "Pr" => r.pr = f(0),
            "Pm" => r.pm = f(0),
            "d" => r.d = f(0).unwrap_or(1.0),
            "illum" => r.illum = rest.first().and_then(|s| s.parse().ok()).unwrap_or(-1),
            // caminho da textura relativo à pasta do MTL
            "map_Kd" => r.map_kd = map_file(&rest).map(|f| dir.join(slash(&f)).to_string_lossy().to_string()),
            "map_Bump" | "map_bump" | "bump" | "norm" => r.bump = map_file(&rest).map(|f| dir.join(slash(&f)).to_string_lossy().to_string()),
            k if k.starts_with("map_") || k == "disp" || k == "decal" || k == "refl" => {
                warns.push(format!("MTL: {k} ainda não entra (só map_Kd e map_Bump)"))
            }
            _ => {}
        }
    }
    for (n, r) in out {
        let rough = r.pr.unwrap_or_else(|| match r.ns {
            Some(ns) => 1.0 - (ns.clamp(0.0, 1000.0) / 1000.0).sqrt(),
            None if r.illum == 2 => 0.0,
            None => 1.0,
        });
        let metal = r.pm.unwrap_or(if (3..=8).contains(&r.illum) { 1.0 } else { 0.0 });
        let gm = GlbMat {
            base: [r.kd[0], r.kd[1], r.kd[2], r.d],
            rough: rough.clamp(0.0, 1.0),
            metal: metal.clamp(0.0, 1.0),
            emit: r.ke,
            base_tex: None,
            normal_tex: None,
            mr_tex: None,
            alpha_blend: r.d < 1.0,
            alpha_mask: false,
            nearest: false,
        };
        lib.insert(n, (gm, r.map_kd, r.bump));
    }
}

/// Separador do Windows (comum em modelos baixados) → `/`.
fn slash(p: &str) -> String {
    p.replace('\\', "/")
}

/// Nome do arquivo de um `map_*`, depois das opções (`-bm 0.5`, `-s 1 1 1`, …).
fn map_file(t: &[&str]) -> Option<String> {
    let mut k = 0;
    while k < t.len() && t[k].starts_with('-') {
        let n = match t[k] {
            "-o" | "-s" | "-t" => {
                // 1 a 3 números
                let mut j = k + 1;
                while j < t.len() && j <= k + 3 && t[j].parse::<f32>().is_ok() {
                    j += 1;
                }
                j - k - 1
            }
            "-mm" => 2,
            _ => 1,
        };
        k += 1 + n;
    }
    (k < t.len()).then(|| t[k..].join(" "))
}

// ------------------------------------------------------------------ PLY

#[derive(Clone, Copy, Debug)]
enum Ty {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Ty {
    fn parse(s: &str) -> Result<Ty> {
        Ok(match s {
            "char" | "int8" => Ty::I8,
            "uchar" | "uint8" => Ty::U8,
            "short" | "int16" => Ty::I16,
            "ushort" | "uint16" => Ty::U16,
            "int" | "int32" => Ty::I32,
            "uint" | "uint32" => Ty::U32,
            "float" | "float32" => Ty::F32,
            "double" | "float64" => Ty::F64,
            _ => bail!("tipo PLY desconhecido \"{s}\""),
        })
    }
    fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::F64 => 8,
        }
    }
}

struct Prop {
    name: String,
    ty: Ty,
    /// tipo da contagem, se for lista
    list: Option<Ty>,
}

struct Elem {
    name: String,
    count: usize,
    props: Vec<Prop>,
}

/// Leitor de valores: ascii (tokens) ou binário (bytes, com a ordem do arquivo).
enum Rd<'a> {
    Ascii { toks: std::str::SplitAsciiWhitespace<'a> },
    Bin { b: &'a [u8], o: usize, be: bool },
}

impl Rd<'_> {
    fn get(&mut self, ty: Ty) -> Result<f64> {
        match self {
            Rd::Ascii { toks } => {
                let s = toks.next().ok_or_else(|| anyhow!("arquivo acabou antes do esperado"))?;
                s.parse::<f64>().map_err(|_| anyhow!("valor inválido \"{s}\""))
            }
            Rd::Bin { b, o, be } => {
                let n = ty.size();
                ensure!(*o + n <= b.len(), "arquivo acabou antes do esperado");
                let mut a = [0u8; 8];
                a[..n].copy_from_slice(&b[*o..*o + n]);
                if *be {
                    a[..n].reverse();
                }
                *o += n;
                Ok(match ty {
                    Ty::I8 => a[0] as i8 as f64,
                    Ty::U8 => a[0] as f64,
                    Ty::I16 => i16::from_le_bytes([a[0], a[1]]) as f64,
                    Ty::U16 => u16::from_le_bytes([a[0], a[1]]) as f64,
                    Ty::I32 => i32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                    Ty::U32 => u32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                    Ty::F32 => f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64,
                    Ty::F64 => f64::from_le_bytes(a),
                })
            }
        }
    }
    fn left(&self) -> usize {
        match self {
            Rd::Ascii { .. } => usize::MAX,
            Rd::Bin { b, o, .. } => b.len() - o,
        }
    }
}

fn ply(b: &[u8]) -> Result<Imported> {
    // cabeçalho em texto até "end_header\n"
    let end = b.windows(10).position(|w| w == b"end_header").ok_or_else(|| anyhow!("PLY sem end_header"))?;
    let mut body = end + 10;
    while body < b.len() && b[body] != b'\n' {
        body += 1;
    }
    body = (body + 1).min(b.len());
    let head = std::str::from_utf8(&b[..end]).map_err(|_| anyhow!("cabeçalho PLY não é texto"))?;
    let mut lines = head.lines().map(|l| l.trim());
    ensure!(lines.next() == Some("ply"), "não é um PLY (falta \"ply\" na 1ª linha)");
    let mut fmt = None;
    let mut els: Vec<Elem> = Vec::new();
    for l in lines {
        let t: Vec<&str> = l.split_whitespace().collect();
        match t.as_slice() {
            ["format", f, ..] => fmt = Some(f.to_string()),
            ["element", n, c] => els.push(Elem { name: n.to_string(), count: c.parse().map_err(|_| anyhow!("contagem inválida em \"{l}\""))?, props: Vec::new() }),
            ["property", "list", ct, it, n] => {
                let e = els.last_mut().ok_or_else(|| anyhow!("property antes de element"))?;
                e.props.push(Prop { name: n.to_string(), ty: Ty::parse(it)?, list: Some(Ty::parse(ct)?) });
            }
            ["property", ty, n] => {
                let e = els.last_mut().ok_or_else(|| anyhow!("property antes de element"))?;
                e.props.push(Prop { name: n.to_string(), ty: Ty::parse(ty)?, list: None });
            }
            [] | ["comment", ..] | ["obj_info", ..] => {}
            _ => bail!("linha de cabeçalho PLY desconhecida \"{l}\""),
        }
    }
    let text;
    let mut rd = match fmt.as_deref() {
        Some("ascii") => {
            text = std::str::from_utf8(&b[body..]).map_err(|_| anyhow!("PLY ascii com bytes inválidos"))?;
            Rd::Ascii { toks: text.split_ascii_whitespace() }
        }
        Some("binary_little_endian") => Rd::Bin { b: &b[body..], o: 0, be: false },
        Some("binary_big_endian") => Rd::Bin { b: &b[body..], o: 0, be: true },
        f => bail!("formato PLY desconhecido {f:?}"),
    };
    let mut m = Mesh::default();
    let mut warns = Vec::new();
    let (mut uvs, mut nrms): (Vec<Vec2>, Vec<Vec3>) = Default::default();
    let (mut has_uv, mut has_n) = (false, false);
    for e in &els {
        // tamanho mínimo de um item: confere a contagem antes de alocar
        let min: usize = e.props.iter().map(|p| p.list.map_or(p.ty.size(), |c| c.size())).sum();
        ensure!(e.count.saturating_mul(min) <= rd.left(), "elemento {} declara {} itens, mais do que o arquivo tem", e.name, e.count);
        let find = |names: &[&str]| e.props.iter().position(|p| p.list.is_none() && names.contains(&p.name.as_str()));
        match e.name.as_str() {
            "vertex" => {
                let ix = [find(&["x"]), find(&["y"]), find(&["z"])];
                ensure!(ix.iter().all(|i| i.is_some()), "vertex sem x/y/z");
                let ni = [find(&["nx"]), find(&["ny"]), find(&["nz"])];
                let ti = [find(&["s", "u", "texture_u", "texture_s"]), find(&["t", "v", "texture_v", "texture_t"])];
                has_n = ni.iter().all(|i| i.is_some());
                has_uv = ti.iter().all(|i| i.is_some());
                if find(&["red", "r", "diffuse_red"]).is_some() {
                    warns.push("PLY: cor por vértice ainda não entra".into());
                }
                m.pos.reserve(e.count.min(1 << 20));
                let mut vals = vec![0f64; e.props.len()];
                for _ in 0..e.count {
                    for (k, p) in e.props.iter().enumerate() {
                        vals[k] = match p.list {
                            None => rd.get(p.ty)?,
                            Some(ct) => {
                                let n = rd.get(ct)? as usize;
                                for _ in 0..n {
                                    rd.get(p.ty)?;
                                }
                                0.0
                            }
                        };
                    }
                    let g = |i: Option<usize>| vals[i.unwrap()] as f32;
                    m.pos.push(Vec3::new(g(ix[0]), g(ix[1]), g(ix[2])));
                    if has_n {
                        nrms.push(Vec3::new(g(ni[0]), g(ni[1]), g(ni[2])));
                    }
                    if has_uv {
                        uvs.push(Vec2::new(g(ti[0]), 1.0 - g(ti[1])));
                    }
                }
            }
            "face" => {
                let li = e.props.iter().position(|p| p.list.is_some() && (p.name == "vertex_indices" || p.name == "vertex_index"));
                let li = li.ok_or_else(|| anyhow!("face sem vertex_indices"))?;
                for fi in 0..e.count {
                    let mut vs: Vec<u32> = Vec::new();
                    for (k, p) in e.props.iter().enumerate() {
                        match p.list {
                            None => {
                                rd.get(p.ty)?;
                            }
                            Some(ct) => {
                                let n = rd.get(ct)?;
                                ensure!(n >= 0.0 && n <= 1e6, "face {fi}: lista com {n} itens");
                                for _ in 0..n as usize {
                                    let v = rd.get(p.ty)?;
                                    if k == li {
                                        ensure!(v >= 0.0 && (v as usize) < m.pos.len(), "face {fi}: vértice {v} não existe ({} definidos)", m.pos.len());
                                        vs.push(v as u32);
                                    }
                                }
                            }
                        }
                    }
                    if vs.len() < 3 {
                        warns.push(format!("face {fi} com {} vértices ignorada", vs.len()));
                        continue;
                    }
                    let us: Vec<Vec2> = vs.iter().map(|&v| if has_uv { uvs[v as usize] } else { Vec2::ZERO }).collect();
                    let ns: Vec<Vec3> = vs.iter().map(|&v| if has_n { nrms[v as usize] } else { Vec3::ZERO }).collect();
                    m.add_face(&vs, &us, &ns, 0, has_n);
                }
            }
            _ => {
                // elemento que não usamos (arestas, material…): só pula
                for _ in 0..e.count {
                    for p in &e.props {
                        match p.list {
                            None => {
                                rd.get(p.ty)?;
                            }
                            Some(ct) => {
                                let n = rd.get(ct)?;
                                ensure!(n >= 0.0 && n <= 1e6, "elemento {}: lista com {n} itens", e.name);
                                for _ in 0..n as usize {
                                    rd.get(p.ty)?;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let from_file = has_n && !m.faces.is_empty();
    normals(&mut m, from_file);
    Ok(Imported { mesh: m, mats: Vec::new(), mat_names: Vec::new(), images: Vec::new(), warns })
}

// ------------------------------------------------------------------ STL

fn stl(b: &[u8]) -> Result<Imported> {
    let mut tris: Vec<[Vec3; 3]> = Vec::new();
    let n_bin = (b.len() >= 84).then(|| u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize);
    if n_bin.is_some_and(|n| n.checked_mul(50).and_then(|x| x.checked_add(84)) == Some(b.len())) {
        let n = n_bin.unwrap();
        let f = |o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        tris.reserve(n);
        for k in 0..n {
            let o = 84 + k * 50 + 12;
            let v = |j: usize| Vec3::new(f(o + j * 12), f(o + j * 12 + 4), f(o + j * 12 + 8));
            tris.push([v(0), v(1), v(2)]);
        }
    } else {
        let text = std::str::from_utf8(b).map_err(|_| anyhow!("STL binário com tamanho errado (nem ascii)"))?;
        ensure!(text.trim_start().starts_with("solid"), "não é STL (nem binário de tamanho certo, nem ascii \"solid\")");
        let mut cur: Vec<Vec3> = Vec::new();
        for (k, l) in text.lines().enumerate() {
            let t: Vec<&str> = l.split_whitespace().collect();
            match t.first().copied() {
                Some("vertex") => {
                    let g = |i: usize| -> Result<f32> {
                        t.get(i).and_then(|s| s.parse().ok()).ok_or_else(|| anyhow!("linha {}: vertex inválido", k + 1))
                    };
                    cur.push(Vec3::new(g(1)?, g(2)?, g(3)?));
                }
                Some("endfacet") => {
                    ensure!(cur.len() >= 3, "linha {}: faceta com {} vértices", k + 1, cur.len());
                    // faceta com mais de 3 vértices: leque
                    for i in 1..cur.len() - 1 {
                        tris.push([cur[0], cur[i], cur[i + 1]]);
                    }
                    cur.clear();
                }
                _ => {}
            }
        }
    }
    let mut m = Mesh::default();
    let mut ix: HashMap<[u32; 3], u32> = HashMap::new();
    // -0.0 e 0.0 são o mesmo ponto
    let key = |p: Vec3| [(p.x + 0.0).to_bits(), (p.y + 0.0).to_bits(), (p.z + 0.0).to_bits()];
    for t in &tris {
        ensure!(t.iter().all(|p| p.is_finite()), "vértice não finito");
        let vs: Vec<u32> = t
            .iter()
            .map(|&p| {
                *ix.entry(key(p)).or_insert_with(|| {
                    m.pos.push(p);
                    (m.pos.len() - 1) as u32
                })
            })
            .collect();
        m.add_face(&vs, &[Vec2::ZERO; 3], &[Vec3::ZERO; 3], 0, false);
    }
    normals(&mut m, false);
    Ok(Imported { mesh: m, mats: Vec::new(), mat_names: Vec::new(), images: Vec::new(), warns: Vec::new() })
}

// ------------------------------------------------------------------ USD (.usda ASCII, item 1.9)

fn extract_bracket_floats(src: &str, key: &str) -> Option<Vec<f32>> {
    let pos = src.find(key)?;
    let rest = &src[pos + key.len()..];
    let eq = rest.find('=')?;
    let after = &rest[eq + 1..];
    let open = after.find('[')?;
    let close = after[open + 1..].find(']')?;
    let inner = &after[open + 1..open + 1 + close];
    let mut out = Vec::new();
    for tok in inner.split(|c: char| c == ',' || c == '(' || c == ')' || c.is_ascii_whitespace()) {
        if let Ok(v) = tok.parse::<f32>() {
            out.push(v);
        }
    }
    Some(out)
}

fn extract_bracket_ints(src: &str, key: &str) -> Option<Vec<i32>> {
    let pos = src.find(key)?;
    let rest = &src[pos + key.len()..];
    let eq = rest.find('=')?;
    let after = &rest[eq + 1..];
    let open = after.find('[')?;
    let close = after[open + 1..].find(']')?;
    let inner = &after[open + 1..open + 1 + close];
    let mut out = Vec::new();
    for tok in inner.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        if let Ok(v) = tok.parse::<i32>() {
            out.push(v);
        }
    }
    Some(out)
}

fn usda(text: &str) -> Result<Imported> {
    ensure!(text.trim_start().starts_with("#usda"), "arquivo não começa com #usda");
    let pts_f = extract_bracket_floats(text, "points").ok_or_else(|| anyhow!("USDA: sem array points"))?;
    let counts = extract_bracket_ints(text, "faceVertexCounts").ok_or_else(|| anyhow!("USDA: sem faceVertexCounts"))?;
    let indices = extract_bracket_ints(text, "faceVertexIndices").ok_or_else(|| anyhow!("USDA: sem faceVertexIndices"))?;
    let uvs_f = extract_bracket_floats(text, "primvars:st").or_else(|| extract_bracket_floats(text, "st"));
    let nrms_f = extract_bracket_floats(text, "normals");

    let mut m = Mesh::default();
    for c in pts_f.chunks_exact(3) {
        m.pos.push(Vec3::new(c[0], c[1], c[2]));
    }
    let uvs: Vec<Vec2> = uvs_f
        .map(|v| v.chunks_exact(2).map(|c| Vec2::new(c[0], 1.0 - c[1])).collect())
        .unwrap_or_default();
    let nrms: Vec<Vec3> = nrms_f
        .map(|v| v.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect())
        .unwrap_or_default();

    let mut cursor = 0usize;
    let has_n = !nrms.is_empty();
    for &cnt in &counts {
        let n = cnt.max(0) as usize;
        if cursor + n > indices.len() || n < 3 {
            cursor += n;
            continue;
        }
        let mut vs = Vec::with_capacity(n);
        let mut us = Vec::with_capacity(n);
        let mut ns = Vec::with_capacity(n);
        for k in 0..n {
            let ci = cursor + k;
            let vi = indices[ci].max(0) as usize;
            ensure!(vi < m.pos.len(), "USDA: índice de vértice {vi} fora do intervalo");
            vs.push(vi as u32);
            let uv = if uvs.len() == indices.len() { uvs[ci] } else if vi < uvs.len() { uvs[vi] } else { Vec2::ZERO };
            let nrm = if nrms.len() == indices.len() { nrms[ci] } else if vi < nrms.len() { nrms[vi] } else { Vec3::ZERO };
            us.push(uv);
            ns.push(nrm);
        }
        m.add_face(&vs, &us, &ns, 0, has_n);
        cursor += n;
    }
    normals(&mut m, has_n);
    Ok(Imported { mesh: m, mats: Vec::new(), mat_names: Vec::new(), images: Vec::new(), warns: Vec::new() })
}

// ------------------------------------------------------------------ FBX (ASCII, item 1.10)

fn extract_fbx_block_nums(src: &str, key: &str) -> Option<Vec<f64>> {
    let pos = src.find(key)?;
    let rest = &src[pos + key.len()..];
    let a_pos = rest.find("a:")?;
    let after = &rest[a_pos + 2..];
    let end = after.find('}').unwrap_or(after.len());
    let body = &after[..end];
    let mut out = Vec::new();
    for tok in body.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
        if let Ok(v) = tok.parse::<f64>() {
            out.push(v);
        }
    }
    Some(out)
}

fn fbx(b: &[u8]) -> Result<Imported> {
    if b.starts_with(b"Kaydara FBX Binary") {
        bail!("FBX binário detectado: converta para FBX ASCII ou glTF/OBJ (suporte ASCII nativo ativo)");
    }
    let text = std::str::from_utf8(b).map_err(|_| anyhow!("FBX: codificação inválida"))?;
    let verts = extract_fbx_block_nums(text, "Vertices:").ok_or_else(|| anyhow!("FBX: bloco Vertices não encontrado"))?;
    let polys = extract_fbx_block_nums(text, "PolygonVertexIndex:").ok_or_else(|| anyhow!("FBX: bloco PolygonVertexIndex não encontrado"))?;
    let uvs_raw = extract_fbx_block_nums(text, "UV:");
    let uvs: Vec<Vec2> = uvs_raw
        .map(|v| v.chunks_exact(2).map(|c| Vec2::new(c[0] as f32, 1.0 - c[1] as f32)).collect())
        .unwrap_or_default();

    let mut m = Mesh::default();
    for c in verts.chunks_exact(3) {
        m.pos.push(Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32));
    }
    let mut cur_vs: Vec<u32> = Vec::new();
    let mut cur_us: Vec<Vec2> = Vec::new();
    let mut corner_i = 0usize;
    for raw in polys {
        let idx_i = raw.round() as i32;
        let end_face = idx_i < 0;
        let vi = if end_face { (!idx_i) as usize } else { idx_i as usize };
        ensure!(vi < m.pos.len(), "FBX: índice de vértice {vi} fora do intervalo");
        cur_vs.push(vi as u32);
        let uv = uvs.get(corner_i).or_else(|| uvs.get(vi)).copied().unwrap_or(Vec2::ZERO);
        cur_us.push(uv);
        corner_i += 1;
        if end_face {
            if cur_vs.len() >= 3 {
                let ns = vec![Vec3::ZERO; cur_vs.len()];
                m.add_face(&cur_vs, &cur_us, &ns, 0, false);
            }
            cur_vs.clear();
            cur_us.clear();
        }
    }
    normals(&mut m, false);
    Ok(Imported { mesh: m, mats: Vec::new(), mat_names: Vec::new(), images: Vec::new(), warns: Vec::new() })
}

#[cfg(test)]
mod usda_fbx_tests {
    use super::*;

    #[test]
    fn importa_usda_e_fbx_ascii() {
        let u = r#"#usda 1.0
def Mesh "Quad" {
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)]
}"#;
        let im_u = usda(u).unwrap();
        assert_eq!(im_u.mesh.pos.len(), 4);
        assert_eq!(im_u.mesh.faces.len(), 1);
        assert_eq!(im_u.mesh.faces[0].len, 4);

        let f = r#"; FBX 7.4.0 project file
Objects: {
    Geometry: 1, "Geometry::Quad", "Mesh" {
        Vertices: *12 { a: 0,0,0, 1,0,0, 1,1,0, 0,1,0 }
        PolygonVertexIndex: *4 { a: 0,1,2,-4 }
    }
}"#;
        let im_f = fbx(f.as_bytes()).unwrap();
        assert_eq!(im_f.mesh.pos.len(), 4);
        assert_eq!(im_f.mesh.faces.len(), 1);
        assert_eq!(im_f.mesh.faces[0].len, 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/import");

    fn ld(f: &str, fmt: Fmt, up: Up) -> Imported {
        load(&format!("{D}/{f}"), fmt, up).unwrap()
    }
    fn sizes(m: &Mesh) -> Vec<u32> {
        m.faces.iter().map(|f| f.len).collect()
    }
    /// A malha modelada no Blender (os arquivos em tests/import foram exportados dela pelo Blender 5.3).
    const ORIG: [[f32; 3]; 9] = [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.], [0., 0., 3.], [2., 0., 3.], [2., 1., 3.], [0., 1., 3.], [1., -1., 1.5]];

    #[test]
    fn obj_bate_com_o_blender() {
        let im = ld("a.obj", Fmt::Obj, Up::Y);
        let m = &im.mesh;
        // o Blender reimporta 9 vértices e 9 faces (quads, triângulos) na ordem do arquivo; Y para cima → Z
        assert_eq!(m.pos.len(), 9);
        assert_eq!(sizes(m), vec![4, 3, 3, 3, 3, 4, 4, 4, 4]);
        for (p, o) in m.pos.iter().zip(ORIG) {
            assert!(p.distance(Vec3::from(o)) < 1e-5, "{p} ≠ {o:?}");
        }
        assert_eq!(m.faces.iter().map(|f| f.mat).collect::<Vec<_>>(), vec![1, 1, 1, 1, 1, 1, 1, 1, 2]);
        assert_eq!(im.mat_names, vec!["m0", "m1"]);
        // Principled do Blender depois de importar: m0 (0.8, 0.1, 0.1) rugosidade 0.3; m1 rugosidade 0.7 metal 1
        let (a, b) = (&im.mats[0], &im.mats[1]);
        assert_eq!(a.base, [0.8, 0.1, 0.1, 1.0]);
        assert!((a.rough - 0.3).abs() < 1e-4 && a.metal == 0.0);
        assert!((b.rough - 0.7).abs() < 1e-4 && b.metal == 1.0);
        // UV com origem em cima
        assert_eq!(m.corner_uv[0], Vec2::new(0.0, 1.0));
        assert_eq!(m.corner_uv[2], Vec2::new(1.0, 0.0));
        // normais do arquivo: base para baixo, topo para cima (já em Z)
        assert!(m.corner_nrm[0].distance(-Vec3::Z) < 1e-4);
        assert!(m.corner_nrm[m.faces[8].start as usize].distance(Vec3::Z) < 1e-4);
        assert!(m.validate().is_ok());
    }

    #[test]
    fn mtl_segue_as_regras_do_blender() {
        let im = ld("u.obj", Fmt::Obj, Up::Y);
        let exp = std::fs::read_to_string(format!("{D}/u.expect")).unwrap();
        for l in exp.lines() {
            let t: Vec<&str> = l.split_whitespace().collect();
            let k = im.mat_names.iter().position(|n| n == t[0]).unwrap();
            let g = &im.mats[k];
            let f = |i: usize| t[i].parse::<f32>().unwrap();
            assert!((g.rough - f(1)).abs() < 1e-3, "{}: rugosidade {} ≠ {}", t[0], g.rough, f(1));
            assert_eq!(g.metal, f(2), "{}: metal", t[0]);
            assert_eq!(g.base[3], f(3), "{}: alfa", t[0]);
            assert_eq!(g.alpha_blend, f(3) < 1.0);
        }
        let a = &im.mats[im.mat_names.iter().position(|n| n == "a").unwrap()];
        assert_eq!(a.emit, [1.0, 0.5, 0.0]);
    }

    #[test]
    fn grupos_s_decidem_suave() {
        let im = ld("s.obj", Fmt::Obj, Up::Y);
        assert_eq!(im.mesh.faces.iter().map(|f| f.smooth).collect::<Vec<_>>(), vec![true, true, false]);
    }

    #[test]
    fn ply_e_stl_batem_com_o_blender() {
        for f in ["a.ply", "ab.ply"] {
            let m = ld(f, Fmt::Ply, Up::Z).mesh;
            // o Blender não solda o PLY: 21 vértices (um por UV), 9 faces, chapadas sem normais no arquivo
            assert_eq!(m.pos.len(), 21, "{f}");
            assert_eq!(sizes(&m), vec![4, 4, 3, 3, 3, 3, 4, 4, 4], "{f}");
            assert_eq!(&m.pos[..8].iter().map(|p| p.to_array()).collect::<Vec<_>>(), &[[0., 0., 0.], [0., 1., 0.], [2., 1., 0.], [2., 0., 0.], [0., 0., 3.], [2., 0., 3.], [2., 1., 3.], [0., 1., 3.]]);
            assert!(m.faces.iter().all(|f| !f.smooth));
        }
        let a = ld("a.ply", Fmt::Ply, Up::Z).mesh;
        let b = ld("ab.ply", Fmt::Ply, Up::Z).mesh;
        assert_eq!(a, b, "ascii e binário dão a mesma malha");
        for f in ["a.stl", "ab.stl"] {
            let m = ld(f, Fmt::Stl, Up::Z).mesh;
            // soldado: 9 vértices, 14 triângulos
            assert_eq!(m.pos.len(), 9, "{f}");
            assert_eq!(m.faces.len(), 14, "{f}");
            let mut p: Vec<[f32; 3]> = m.pos.iter().map(|p| p.to_array()).collect();
            let mut o = ORIG.to_vec();
            let srt = |v: &mut Vec<[f32; 3]>| v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            srt(&mut p);
            srt(&mut o);
            assert_eq!(p, o, "{f}");
            assert_eq!(m.topo().boundary_edges(), 0, "{f}: fechado");
        }
    }

    #[test]
    fn ply_com_normais_fica_suave() {
        let im = ld("n.ply", Fmt::Ply, Up::Z);
        assert!(im.mesh.faces[0].smooth);
        assert!(im.mesh.corner_nrm[2].distance(Vec3::new(0.6, 0.0, 0.8)) < 1e-5);
        assert!(im.warns.iter().any(|w| w.contains("cor por vértice")));
    }

    #[test]
    fn arquivos_da_cena_dourada_batem_com_o_blender() {
        // contagens, caixa e o vértice mais à frente (−Y) depois de importar no Blender 5.3
        let g = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/importar");
        let casos: [(&str, Fmt, Up, usize, usize, [f32; 3], [f32; 3], [f32; 3]); 3] = [
            ("macaco.stl", Fmt::Stl, Up::Z, 505, 968, [-0.547, -0.341, -0.394], [0.547, 0.341, 0.394], [0.081, -0.341, 0.247]),
            ("toro.obj", Fmt::Obj, Up::Y, 392, 390, [-0.95, -0.95, -0.7], [0.95, 0.95, 0.25], [-0.25, -0.25, -0.7]),
            ("esfera.ply", Fmt::Ply, Up::Z, 162, 320, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [0.0, -0.5, 0.0]),
        ];
        for (f, fmt, up, nv, nf, lo, hi, _) in casos {
            let m = load(&format!("{g}/{f}"), fmt, up).unwrap().mesh;
            assert_eq!((m.pos.len(), m.faces.len()), (nv, nf), "{f}");
            let a = m.pos.iter().fold(Vec3::splat(f32::MAX), |a, p| a.min(*p));
            let b = m.pos.iter().fold(Vec3::splat(f32::MIN), |a, p| a.max(*p));
            assert!(a.distance(Vec3::from(lo)) < 2e-3 && b.distance(Vec3::from(hi)) < 2e-3, "{f}: caixa {a} {b}");
        }
        let m = load(&format!("{g}/macaco.stl"), Fmt::Stl, Up::Z).unwrap().mesh;
        let nariz = m.pos.iter().copied().min_by(|a, b| a.y.partial_cmp(&b.y).unwrap()).unwrap();
        assert!(nariz.y < -0.34 && nariz.z > 0.2, "o macaco olha para −Y, em pé: {nariz}");
    }

    fn tmp(name: &str, b: &[u8]) -> String {
        let d = std::env::temp_dir().join(format!("lampiao_import_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join(name);
        std::fs::write(&p, b).unwrap();
        p.to_string_lossy().to_string()
    }

    #[test]
    fn obj_aceita_variacoes() {
        // CRLF, continuação, índices negativos, v//vn, sem vt, n-ágono, vértice com cor
        let s = "v 0 0 0 1 0 0\r\nv 1 0 0\r\nv 1 1 0\r\nv 0.5 1.5 0\r\nv 0 1 \\\n 0\r\nvn 0 1 0\r\nf -5//1 -4//1 -3//1 -2//1 -1//1\r\nf 1 2 3\r\n";
        let im = load(&tmp("v.obj", s.as_bytes()), Fmt::Obj, Up::Y).unwrap();
        assert_eq!(sizes(&im.mesh), vec![5, 3]);
        assert_eq!(im.mesh.pos[4], Vec3::new(0.0, 0.0, 1.0));
        // algum vn no arquivo: tudo suave com as normais do arquivo; canto sem vn fica com a normal da face
        // (face cujos cantos têm todos a normal da face volta a ser chapada: dá a mesma imagem)
        assert!(im.mesh.faces[0].smooth);
        assert!(im.mesh.corner_nrm[0].distance(Vec3::Z) < 1e-5, "vn 0 1 0 com Y para cima vira +Z");
        assert!(im.mesh.corner_nrm[5].distance(Vec3::NEG_Y) < 1e-5, "face no plano XY do arquivo → normal −Y");
        assert_eq!(im.mesh.faces[0].mat, 0);
    }

    #[test]
    fn arquivo_ruim_e_erro_sem_panico() {
        let bad: [(&str, &[u8], Fmt); 9] = [
            ("i.obj", b"v 0 0 0\nv 1 0 0\nf 1 2 3\n", Fmt::Obj),
            ("z.obj", b"v 0 0 0\nf 0 1 1\n", Fmt::Obj),
            ("n.obj", b"v 0 0 x\n", Fmt::Obj),
            ("e.obj", b"# nada\n", Fmt::Obj),
            ("c.ply", b"ply\nformat binary_little_endian 1.0\nelement vertex 1000000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n\0\0\0\0", Fmt::Ply),
            ("t.ply", b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n3 0 1 7\n", Fmt::Ply),
            ("h.ply", b"plyx\n", Fmt::Ply),
            ("b.stl", &[0u8; 90], Fmt::Stl),
            ("a.stl", b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0\nendloop\nendfacet\n", Fmt::Stl),
        ];
        for (n, b, f) in bad {
            assert!(load(&tmp(n, b), f, Up::Z).is_err(), "{n} deveria falhar");
        }
        assert!(load("/nao/existe.obj", Fmt::Obj, Up::Y).is_err());
        assert!(load(&tmp("nan.obj", b"v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"), Fmt::Obj, Up::Y).is_err());
        assert!(load(&tmp("inf.ply", b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\ninf 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"), Fmt::Ply, Up::Z).is_err());
        let e = format!("{:#}", load(&tmp("i2.obj", b"v 0 0 0\nv 1 0 0\nf 1 2 3\n"), Fmt::Obj, Up::Y).err().unwrap());
        assert!(e.contains("linha 3"), "{e}");
    }

    #[test]
    fn mtl_e_textura_faltando_viram_aviso() {
        let d = std::env::temp_dir().join(format!("lampiao_import_m{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("m.mtl"), "newmtl x\nKd 1 0 0\nmap_Kd -s 2 2 1 nao existe.png\nmap_Ks k.png\n").unwrap();
        std::fs::write(d.join("m.obj"), "mtllib m.mtl falta.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl x\nf 1 2 3\nusemtl y\nf 1 3 2\n").unwrap();
        let im = load(d.join("m.obj").to_str().unwrap(), Fmt::Obj, Up::Y).unwrap();
        let w = im.warns.join("|");
        assert!(w.contains("falta.mtl") && w.contains("nao existe.png") && w.contains("map_Ks") && w.contains("\"y\""), "{w}");
        assert_eq!(im.mats[0].base, [1.0, 0.0, 0.0, 1.0], "sem a textura, o Kd fica");
        assert_eq!(im.mats[1].base, [0.8, 0.8, 0.8, 1.0], "nome fora do MTL: material padrão do Blender");
    }

    #[test]
    fn mtllib_com_espaco_e_textura_na_pasta_do_mtl() {
        let d = std::env::temp_dir().join(format!("lampiao_import_t{}", std::process::id()));
        std::fs::create_dir_all(d.join("mat/tex")).unwrap();
        image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255])).save(d.join("mat/tex/c.png")).unwrap();
        // como o Blender: a linha inteira do mtllib é o nome; a textura é relativa ao MTL; `\` vira `/`
        std::fs::write(d.join("mat/meu mat.mtl"), "newmtl x\nmap_Kd tex\\c.png\n").unwrap();
        std::fs::write(d.join("o.obj"), "mtllib mat/meu mat.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nusemtl x\nf 1/1 2/1 3/1\n").unwrap();
        let im = load(d.join("o.obj").to_str().unwrap(), Fmt::Obj, Up::Y).unwrap();
        assert!(im.warns.is_empty(), "{:?}", im.warns);
        assert_eq!(im.mats[0].base_tex, Some(0));
        assert_eq!(&im.images[0].rgba[..4], &[10, 20, 30, 255]);
        assert_eq!(im.mats[0].base, [1.0, 1.0, 1.0, 1.0], "a imagem substitui o Kd");
    }

    #[test]
    fn materiais_sobrevivem_aos_modificadores() {
        let g = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/importar/toro.obj");
        let mut m = load(g, Fmt::Obj, Up::Y).unwrap().mesh;
        let sub: crate::modifiers::Modifier = serde_json::from_str(r#"{"type": "subdivision", "levels": 1}"#).unwrap();
        crate::modifiers::apply(&mut m, &[sub]).unwrap();
        // toro (material 1, 384 quads) e caixa (material 2, 6 quads): cada quad vira 4
        assert_eq!(m.mat_slots(), vec![1, 2]);
        let n = |k: u32| m.faces.iter().filter(|f| f.mat == k).count();
        assert_eq!((n(1), n(2)), (384 * 4, 6 * 4));
        assert_eq!(m.to_meshdata_where(Some(1)).i.len(), 384 * 4 * 6);
        assert_eq!(m.to_meshdata_where(Some(2)).i.len(), 6 * 4 * 6);
    }

    #[test]
    fn opcoes_do_map() {
        assert_eq!(map_file(&["-bm", "0.5", "a b.png"]), Some("a b.png".into()));
        assert_eq!(map_file(&["-s", "1", "2", "x.png"]), Some("x.png".into()));
        assert_eq!(map_file(&["-o", "1", "2", "3", "-mm", "0", "1", "y", "z.png"]), Some("y z.png".into()));
        assert_eq!(map_file(&["-bm", "1"]), None);
    }
}
