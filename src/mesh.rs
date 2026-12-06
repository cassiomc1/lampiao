//! Malha poligonal (item 0.2 do PLANO): vértices soldados, faces com n lados e atributos por canto (UV, normal),
//! por aresta (vinco, peso de bevel, quina, costura), por face (material, suave) e grupos de vértices com peso.
//! É a base dos modificadores, geometry nodes, importadores e UV. Guarda como o Blender guarda (cantos/"loops");
//! a vizinhança (meia-aresta, arestas, bordas) sai de `topo()` quando uma operação precisa.
//!
//! Ida e volta: `from_meshdata` + `to_meshdata` devolvem os mesmos triângulos, na mesma ordem, com os mesmos atributos
//! (testado), então passar uma malha por aqui não muda a imagem.

use crate::geom::{MeshData, Vertex};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// primeiro canto em `corner_*`
    pub start: u32,
    pub len: u32,
    pub mat: u32,
    /// sombreamento suave (normais por canto) ou chapado (normal da face)
    pub smooth: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeData {
    /// vinco da subdivisão (0..1)
    pub crease: f32,
    /// peso do bevel (0..1)
    pub bevel: f32,
    /// quina: separa as normais suaves
    pub sharp: bool,
    /// costura do desdobramento UV
    pub seam: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VertexGroup {
    pub name: String,
    /// peso por vértice (0 = fora do grupo)
    pub w: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub pos: Vec<Vec3>,
    pub faces: Vec<Face>,
    /// vértice de cada canto
    pub corner_vert: Vec<u32>,
    /// UV de cada canto (origem em cima, como `Vertex.uv`)
    pub corner_uv: Vec<Vec2>,
    /// normal de cada canto (recalculada por `recompute_normals` depois de mexer na forma)
    pub corner_nrm: Vec<Vec3>,
    /// dados por aresta, pela chave (menor vértice, maior vértice); ausente = padrão
    pub edges: HashMap<(u32, u32), EdgeData>,
    pub groups: Vec<VertexGroup>,
    /// coordenada "generated" por vértice (0..1 na caixa da malha original; deformar não mexe nela, como no Blender;
    /// vértices novos de um modificador interpolam a dos vizinhos)
    pub gen: Vec<Vec3>,
}

/// Com `LAMPIAO_MESH_ROUNDTRIP=1`, passa a malha pela malha poligonal e volta (verificação: as imagens douradas
/// têm de sair idênticas). Primitivas, malha bruta e capim; GLB fica de fora porque pele e shape keys indexam os
/// vértices originais.
pub fn debug_roundtrip(md: MeshData) -> MeshData {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("LAMPIAO_MESH_ROUNDTRIP").is_ok_and(|v| v == "1")) {
        Mesh::from_meshdata(&md).to_meshdata()
    } else {
        md
    }
}

pub fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Vizinhança derivada: arestas únicas, meia-aresta gêmea de cada canto e faces de cada aresta.
#[derive(Debug)]
pub struct Topo {
    /// arestas (a < b)
    pub edges: Vec<(u32, u32)>,
    /// aresta que sai de cada canto (canto → próximo canto da face); u32::MAX se degenerada (a == b)
    pub corner_edge: Vec<u32>,
    /// cantos (de início) que usam cada aresta
    pub edge_corners: Vec<Vec<u32>>,
    /// face de cada canto
    pub corner_face: Vec<u32>,
}

impl Topo {
    #[allow(dead_code)]
    pub fn boundary_edges(&self) -> usize {
        self.edge_corners.iter().filter(|c| c.len() == 1).count()
    }
    #[allow(dead_code)]
    pub fn nonmanifold_edges(&self) -> usize {
        self.edge_corners.iter().filter(|c| c.len() > 2).count()
    }
    /// Gêmea de um canto: o canto da face vizinha que percorre a mesma aresta (só em aresta com 2 faces).
    pub fn twin(&self, c: u32) -> Option<u32> {
        let e = *self.corner_edge.get(c as usize)?;
        let cs = self.edge_corners.get(e as usize)?;
        if cs.len() != 2 {
            return None;
        }
        Some(if cs[0] == c { cs[1] } else { cs[0] })
    }
}

impl Mesh {
    pub fn face_corners(&self, f: usize) -> std::ops::Range<usize> {
        let fc = self.faces[f];
        fc.start as usize..(fc.start + fc.len) as usize
    }
    fn next_corner(&self, f: usize, c: usize) -> usize {
        let r = self.face_corners(f);
        if c + 1 == r.end { r.start } else { c + 1 }
    }

    /// Soldagem exata por posição; triângulos vizinhos no padrão (a,b,c),(a,c,d) que `geom::quad` gera viram um
    /// quadrilátero (a,b,c,d) quando os 4 vértices são distintos e os atributos dos cantos compartilhados batem.
    pub fn from_meshdata(md: &MeshData) -> Mesh {
        let key = |p: [f32; 3]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let mut ix: HashMap<[u32; 3], u32> = HashMap::new();
        let (mut pos, mut gen) = (Vec::new(), Vec::new());
        let vmap: Vec<u32> = md
            .v
            .iter()
            .map(|v| {
                *ix.entry(key(v.pos)).or_insert_with(|| {
                    pos.push(Vec3::from(v.pos));
                    gen.push(Vec3::from(v.gen));
                    (pos.len() - 1) as u32
                })
            })
            .collect();
        let mut m = Mesh { pos, gen, ..Default::default() };
        let tris: Vec<[u32; 3]> = md.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let mut k = 0;
        while k < tris.len() {
            let t0 = tris[k];
            if let Some(t1) = tris.get(k + 1) {
                // mesmo canto (índice de vértice da MeshData) em a e c: atributos iguais por construção
                if t1[0] == t0[0] && t1[1] == t0[2] {
                    let q = [t0[0], t0[1], t0[2], t1[2]];
                    let w: Vec<u32> = q.iter().map(|&i| vmap[i as usize]).collect();
                    let distinct = (0..4).all(|i| (i + 1..4).all(|j| w[i] != w[j]));
                    // só junta se `triangulate_face` for refazer o mesmo leque (convexo pelo mesmo teste)
                    let p: Vec<Vec3> = w.iter().map(|&i| m.pos[i as usize]).collect();
                    if distinct && is_convex(&p, newell(&p)) {
                        m.push_face(&q.map(|i| md.v[i as usize]), &w);
                        k += 2;
                        continue;
                    }
                }
            }
            let w: Vec<u32> = t0.iter().map(|&i| vmap[i as usize]).collect();
            m.push_face(&t0.map(|i| md.v[i as usize]), &w);
            k += 1;
        }
        m.derive_flags();
        m
    }

    /// Lê das normais/UVs por canto o que a malha triangular só guardava implícito: face chapada (todos os cantos com a
    /// normal da face), aresta quina (normais diferentes dos dois lados) e costura (UVs diferentes dos dois lados).
    pub(crate) fn derive_flags(&mut self) {
        for f in 0..self.faces.len() {
            let n = self.face_normal(f);
            if n != Vec3::ZERO && self.face_corners(f).all(|c| self.corner_nrm[c].distance(n) < 1e-5) {
                self.faces[f].smooth = false;
            }
        }
        let topo = self.topo();
        for (e, cs) in topo.edge_corners.iter().enumerate() {
            let cs: Vec<u32> = cs.iter().copied().filter(|&c| !self.is_degenerate(topo.corner_face[c as usize] as usize)).collect();
            if cs.len() != 2 {
                continue;
            }
            let (ka, kb) = (cs[0] as usize, cs[1] as usize);
            let (fa, fb) = (topo.corner_face[ka] as usize, topo.corner_face[kb] as usize);
            let (na, nb) = (self.next_corner(fa, ka), self.next_corner(fb, kb));
            let (mut sharp, mut seam) = (false, false);
            for (x, y) in [(ka, nb), (na, kb)] {
                sharp |= self.corner_nrm[x].distance(self.corner_nrm[y]) > 1e-5;
                seam |= self.corner_uv[x] != self.corner_uv[y];
            }
            // entre duas faces chapadas a normal muda de qualquer jeito: não precisa marcar
            sharp &= self.faces[fa].smooth || self.faces[fb].smooth;
            if sharp || seam {
                self.edges.insert(topo.edges[e], EdgeData { sharp, seam, ..Default::default() });
            }
        }
    }

    /// Face com vértice repetido (lasca de área zero, como os polos da esfera UV).
    pub fn is_degenerate(&self, f: usize) -> bool {
        let r = self.face_corners(f);
        r.clone().any(|i| r.clone().filter(|&j| j > i).any(|j| self.corner_vert[i] == self.corner_vert[j]))
    }

    fn push_face(&mut self, vs: &[Vertex], w: &[u32]) {
        let start = self.corner_vert.len() as u32;
        for (v, &wi) in vs.iter().zip(w) {
            self.corner_vert.push(wi);
            self.corner_uv.push(Vec2::from(v.uv));
            self.corner_nrm.push(Vec3::from(v.nrm));
        }
        self.faces.push(Face { start, len: vs.len() as u32, mat: 0, smooth: true });
    }

    /// Adiciona uma face (vértices já existentes) com UV/normal por canto.
    pub fn add_face(&mut self, verts: &[u32], uv: &[Vec2], nrm: &[Vec3], mat: u32, smooth: bool) {
        let start = self.corner_vert.len() as u32;
        self.corner_vert.extend_from_slice(verts);
        self.corner_uv.extend_from_slice(uv);
        self.corner_nrm.extend_from_slice(nrm);
        self.faces.push(Face { start, len: verts.len() as u32, mat, smooth });
    }

    /// Triângulos (cantos) de uma face: leque a partir do 1º canto se a face for convexa, senão recorte de orelhas.
    pub fn triangulate_face(&self, f: usize) -> Vec<[u32; 3]> {
        let r = self.face_corners(f);
        let cs: Vec<u32> = r.clone().map(|c| c as u32).collect();
        if cs.len() == 3 {
            return vec![[cs[0], cs[1], cs[2]]];
        }
        let p: Vec<Vec3> = cs.iter().map(|&c| self.pos[self.corner_vert[c as usize] as usize]).collect();
        let n = newell(&p);
        if is_convex(&p, n) {
            return (1..cs.len() - 1).map(|i| [cs[0], cs[i], cs[i + 1]]).collect();
        }
        ear_clip(&p, n).into_iter().map(|t| [cs[t[0]], cs[t[1]], cs[t[2]]]).collect()
    }

    /// Volta para triângulos com vértices separados por canto (cada combinação vértice+UV+normal vira um vértice).
    pub fn to_meshdata(&self) -> MeshData {
        self.to_meshdata_where(None)
    }

    /// Materiais (`Face.mat`) usados, em ordem crescente.
    pub fn mat_slots(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.faces.iter().map(|f| f.mat).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Como `to_meshdata`, só com as faces do material `mat` (`None` = todas).
    pub fn to_meshdata_where(&self, mat: Option<u32>) -> MeshData {
        let mut md = MeshData::default();
        let mut seen: HashMap<(u32, [u32; 2], [u32; 3]), u32> = HashMap::new();
        for f in 0..self.faces.len() {
            if mat.is_some_and(|m| self.faces[f].mat != m) {
                continue;
            }
            for t in self.triangulate_face(f) {
                for c in t {
                    let c = c as usize;
                    let (vi, uv, nr) = (self.corner_vert[c], self.corner_uv[c], self.corner_nrm[c]);
                    let k = (vi, [uv.x.to_bits(), uv.y.to_bits()], [nr.x.to_bits(), nr.y.to_bits(), nr.z.to_bits()]);
                    let idx = *seen.entry(k).or_insert_with(|| {
                        let p = self.pos[vi as usize];
                        md.v.push(Vertex { pos: p.into(), nrm: nr.into(), uv: uv.into(), gen: self.gen[vi as usize].into(), opos: p.into() });
                        (md.v.len() - 1) as u32
                    });
                    md.i.push(idx);
                }
            }
        }
        md
    }

    pub fn topo(&self) -> Topo {
        let mut map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut t = Topo { edges: Vec::new(), corner_edge: vec![u32::MAX; self.corner_vert.len()], edge_corners: Vec::new(), corner_face: vec![0; self.corner_vert.len()] };
        for f in 0..self.faces.len() {
            for c in self.face_corners(f) {
                t.corner_face[c] = f as u32;
                let (a, b) = (self.corner_vert[c], self.corner_vert[self.next_corner(f, c)]);
                if a == b {
                    continue;
                }
                let e = *map.entry(ekey(a, b)).or_insert_with(|| {
                    t.edges.push(ekey(a, b));
                    t.edge_corners.push(Vec::new());
                    (t.edges.len() - 1) as u32
                });
                t.corner_edge[c] = e;
                t.edge_corners[e as usize].push(c as u32);
            }
        }
        t
    }

    pub fn face_normal(&self, f: usize) -> Vec3 {
        let p: Vec<Vec3> = self.face_corners(f).map(|c| self.pos[self.corner_vert[c] as usize]).collect();
        newell(&p).normalize_or_zero()
    }

    /// Normais por canto: chapada em face não suave; nas suaves, média (pelo ângulo do canto) das faces em volta do
    /// vértice que se ligam sem atravessar quina (`sharp`) nem ângulo acima de `auto_smooth` (radianos).
    pub fn recompute_normals(&mut self, auto_smooth: Option<f32>) {
        let topo = self.topo();
        let fnrm: Vec<Vec3> = (0..self.faces.len()).map(|f| self.face_normal(f)).collect();
        let nc = self.corner_vert.len();
        // une cantos do mesmo vértice em faces vizinhas suaves pela aresta comum
        let mut parent: Vec<u32> = (0..nc as u32).collect();
        fn find(p: &mut [u32], x: u32) -> u32 {
            let mut r = x;
            while p[r as usize] != r {
                r = p[r as usize];
            }
            let mut y = x;
            while p[y as usize] != r {
                let n = p[y as usize];
                p[y as usize] = r;
                y = n;
            }
            r
        }
        let cos_lim = auto_smooth.map(|a| a.cos());
        // lascas com vértice repetido não ligam as vizinhas (a aresta delas tem 3+ cantos e travaria a suavização)
        let degen: Vec<bool> = (0..self.faces.len()).map(|f| self.is_degenerate(f)).collect();
        for (e, cs) in topo.edge_corners.iter().enumerate() {
            let cs: Vec<u32> = cs.iter().copied().filter(|&c| !degen[topo.corner_face[c as usize] as usize]).collect();
            if cs.len() != 2 {
                continue;
            }
            let (ka, kb) = (cs[0] as usize, cs[1] as usize);
            let (fa, fb) = (topo.corner_face[ka] as usize, topo.corner_face[kb] as usize);
            if degen[fa] || degen[fb] || !self.faces[fa].smooth || !self.faces[fb].smooth || self.edges.get(&topo.edges[e]).is_some_and(|d| d.sharp) {
                continue;
            }
            if let Some(cl) = cos_lim {
                if fnrm[fa].dot(fnrm[fb]) < cl {
                    continue;
                }
            }
            // ka vai de a para b na face fa; na face fb a aresta vai de b para a (kb começa em b)
            let (na, nb) = (self.next_corner(fa, ka), self.next_corner(fb, kb));
            for (x, y) in [(ka, nb), (na, kb)] {
                if self.corner_vert[x] == self.corner_vert[y] {
                    let (rx, ry) = (find(&mut parent, x as u32), find(&mut parent, y as u32));
                    parent[rx as usize] = ry;
                }
            }
        }
        let mut acc = vec![Vec3::ZERO; nc];
        let mut wn = vec![Vec3::ZERO; nc];
        for f in 0..self.faces.len() {
            let r = self.face_corners(f);
            let len = r.len();
            for (i, c) in r.clone().enumerate() {
                let prev = r.start + (i + len - 1) % len;
                let next = r.start + (i + 1) % len;
                let p = self.pos[self.corner_vert[c] as usize];
                let (a, b) = (self.pos[self.corner_vert[prev] as usize] - p, self.pos[self.corner_vert[next] as usize] - p);
                let ang = a.normalize_or_zero().dot(b.normalize_or_zero()).clamp(-1.0, 1.0).acos();
                wn[c] = fnrm[f] * ang;
            }
        }
        for c in 0..nc {
            let r = find(&mut parent, c as u32) as usize;
            acc[r] += wn[c];
        }
        // cantos das lascas: média (por ângulo) das faces boas em volta do vértice
        let mut vavg = vec![Vec3::ZERO; self.pos.len()];
        for c in 0..nc {
            if !degen[topo.corner_face[c] as usize] {
                vavg[self.corner_vert[c] as usize] += wn[c];
            }
        }
        for f in 0..self.faces.len() {
            for c in self.face_corners(f) {
                self.corner_nrm[c] = if degen[f] {
                    vavg[self.corner_vert[c] as usize].normalize_or_zero()
                } else if self.faces[f].smooth {
                    let r = find(&mut parent, c as u32) as usize;
                    let n = acc[r].normalize_or_zero();
                    if n == Vec3::ZERO { fnrm[f] } else { n }
                } else {
                    fnrm[f]
                };
            }
        }
    }

    /// Problemas estruturais (índices fora, faces com menos de 3 cantos, atributos de tamanho errado).
    pub fn validate(&self) -> Result<(), String> {
        let nc = self.corner_vert.len();
        if self.corner_uv.len() != nc || self.corner_nrm.len() != nc {
            return Err(format!("atributos por canto com tamanho errado ({} cantos)", nc));
        }
        let mut next = 0u32;
        for (i, f) in self.faces.iter().enumerate() {
            if f.len < 3 {
                return Err(format!("face {i} com {} cantos", f.len));
            }
            if f.start != next {
                return Err(format!("face {i} fora de ordem nos cantos"));
            }
            next = f.start + f.len;
        }
        if next as usize != nc {
            return Err("cantos sobrando depois da última face".into());
        }
        if self.gen.len() != self.pos.len() {
            return Err(format!("{} coordenadas generated para {} vértices", self.gen.len(), self.pos.len()));
        }
        if let Some(c) = self.corner_vert.iter().find(|&&v| v as usize >= self.pos.len()) {
            return Err(format!("canto aponta para o vértice {c}, mas há {}", self.pos.len()));
        }
        for g in &self.groups {
            if g.w.len() != self.pos.len() {
                return Err(format!("grupo \"{}\" com {} pesos para {} vértices", g.name, g.w.len(), self.pos.len()));
            }
        }
        Ok(())
    }
}

/// Normal (não normalizada) de um polígono pelo método de Newell.
pub fn newell(p: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        n += Vec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    n
}

fn is_convex(p: &[Vec3], n: Vec3) -> bool {
    let k = p.len();
    (0..k).all(|i| (p[(i + 1) % k] - p[i]).cross(p[(i + 2) % k] - p[(i + 1) % k]).dot(n) >= -1e-12)
}

/// Recorte de orelhas no plano da face; devolve índices locais.
fn ear_clip(p: &[Vec3], n: Vec3) -> Vec<[usize; 3]> {
    let n = n.normalize_or_zero();
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let q: Vec<Vec2> = p.iter().map(|x| Vec2::new(x.dot(u), x.dot(v))).collect();
    let cross = |a: Vec2, b: Vec2, c: Vec2| (b - a).perp_dot(c - a);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::new();
    let mut guard = 0;
    while idx.len() > 3 && guard < 10_000 {
        guard += 1;
        let k = idx.len();
        let mut cut = None;
        for i in 0..k {
            let (a, b, c) = (idx[(i + k - 1) % k], idx[i], idx[(i + 1) % k]);
            if cross(q[a], q[b], q[c]) <= 0.0 {
                continue; // vértice reflexo
            }
            let inside = idx.iter().any(|&j| {
                j != a && j != b && j != c && cross(q[a], q[b], q[j]) >= 0.0 && cross(q[b], q[c], q[j]) >= 0.0 && cross(q[c], q[a], q[j]) >= 0.0
            });
            if !inside {
                cut = Some(i);
                break;
            }
        }
        let i = cut.unwrap_or(0); // polígono ruim: corta mesmo assim, sem travar
        let k2 = idx.len();
        out.push([idx[(i + k2 - 1) % k2], idx[i], idx[(i + 1) % k2]]);
        idx.remove(i);
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn same(a: &MeshData, b: &MeshData) {
        assert_eq!(a.i.len(), b.i.len(), "nº de índices");
        for (k, (x, y)) in a.i.iter().zip(&b.i).enumerate() {
            let (va, vb) = (a.v[*x as usize], b.v[*y as usize]);
            assert_eq!(bytemuck::bytes_of(&va), bytemuck::bytes_of(&vb), "canto {k}: {va:?} != {vb:?}");
        }
    }

    #[test]
    fn ida_e_volta_das_primitivas_e_identica() {
        for md in [
            geom::make_box([1.0, 2.0, 3.0]),
            geom::make_plane([4.0, 2.0]),
            geom::make_cyl(0.5, 0.2, 1.5, 12),
            geom::make_cyl(0.5, 0.0, 1.0, 8),
            geom::make_sphere(0.7, 24),
            geom::make_drop(0.01, 0.2),
            geom::make_grass([2.0, 2.0], 50, 0.3, 0.01, 3),
        ] {
            let m = Mesh::from_meshdata(&md);
            m.validate().unwrap();
            same(&md, &m.to_meshdata());
        }
    }

    #[test]
    fn caixa_vira_8_vertices_e_6_quadrilateros_fechados() {
        let m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        assert_eq!((m.pos.len(), m.faces.len()), (8, 6));
        assert!(m.faces.iter().all(|f| f.len == 4));
        let t = m.topo();
        assert_eq!(t.edges.len(), 12);
        assert_eq!((t.boundary_edges(), t.nonmanifold_edges()), (0, 0));
        assert_eq!(m.pos.len() as i64 - t.edges.len() as i64 + m.faces.len() as i64, 2); // Euler
        for c in 0..m.corner_vert.len() as u32 {
            let tw = t.twin(c).unwrap();
            assert_eq!(t.twin(tw), Some(c));
        }
        // a esfera NÃO fecha com a soldagem exata: cos(2π) ≠ 1 e sin(π) ≠ 0 em f32 deixam a costura e o polo de cima
        // com posições que diferem no último bit (juntar por distância é um modificador à parte)
    }

    #[test]
    fn normais_recalculadas() {
        // a caixa importada sabe que é chapada: recalcular (com ou sem ângulo) devolve as normais das faces
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        assert!(m.faces.iter().all(|f| !f.smooth));
        let orig = m.corner_nrm.clone();
        for a in [None, Some(30f32.to_radians())] {
            m.recompute_normals(a);
            for (x, y) in orig.iter().zip(&m.corner_nrm) {
                assert!(x.distance(*y) < 1e-5, "{x} {y}");
            }
        }
        // toda suave e sem quinas: normal na diagonal do canto; com limite de 30° volta a ser chapada
        for f in &mut m.faces {
            f.smooth = true;
        }
        m.edges.clear();
        m.recompute_normals(None);
        let c = m.corner_nrm[0];
        assert!((c.x.abs() - c.y.abs()).abs() < 1e-5 && (c.y.abs() - c.z.abs()).abs() < 1e-5, "{c}");
        m.recompute_normals(Some(30f32.to_radians()));
        assert!(orig.iter().zip(&m.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // quinas marcadas separam do mesmo jeito
        for e in m.topo().edges {
            m.edges.insert(e, EdgeData { sharp: true, ..Default::default() });
        }
        m.recompute_normals(None);
        assert!(orig.iter().zip(&m.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // cilindro: lateral suave, tampas chapadas, aresta da tampa vira quina na importação
        let mut cy = Mesh::from_meshdata(&geom::make_cyl(1.0, 1.0, 2.0, 16));
        let before = cy.corner_nrm.clone();
        cy.recompute_normals(None);
        for (c, (x, y)) in before.iter().zip(&cy.corner_nrm).enumerate() {
            let p = cy.pos[cy.corner_vert[c] as usize];
            if p.x > 0.0 && p.y.abs() < 1e-5 {
                continue; // costura em ângulo 0/2π: cos(2π) ≠ 1 em f32, a soldagem exata não fecha
            }
            assert!(x.distance(*y) < 1e-4, "{x} {y}");
        }
        // esfera suave: normal ≈ posição normalizada, incluindo o polo de baixo e as lascas dele (cantos de face
        // degenerada recebem a média do vértice); o polo de cima fica de fora: sin(π) ≠ 0 em f32 deixa 33 vértices
        // quase iguais e lascas sem área útil. (O de baixo também não solda num só: 0·cos θ dá +0 e −0.)
        let mut s = Mesh::from_meshdata(&geom::make_sphere(1.0, 32));
        s.recompute_normals(None);
        for (c, n) in s.corner_nrm.iter().enumerate() {
            let p = s.pos[s.corner_vert[c] as usize];
            if p.z > 0.99 {
                continue;
            }
            assert!(p.normalize().dot(*n) > 0.99, "{p} {n}");
        }
    }

    #[test]
    fn malha_bruta_fora_do_centro_volta_identica() {
        // formato de load_raw: nv, ni, nv × (pos, nrm, uv), ni × índice; caixa deslocada e não cúbica
        let src = geom::make_box([0.3, 2.0, 0.7]).transformed(&glam::Mat4::from_translation(Vec3::new(5.3, -1.7, 0.21)));
        let mut b = Vec::new();
        b.extend((src.v.len() as u32).to_le_bytes());
        b.extend((src.i.len() as u32).to_le_bytes());
        for v in &src.v {
            for x in v.pos.iter().chain(&v.nrm).chain(&v.uv) {
                b.extend(x.to_le_bytes());
            }
        }
        for i in &src.i {
            b.extend(i.to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("lampiao_mesh_raw_{}.bin", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let md = geom::load_raw(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        let m = Mesh::from_meshdata(&md);
        m.validate().unwrap();
        assert_eq!(m.faces.len(), 6);
        same(&md, &m.to_meshdata());
    }

    #[test]
    fn ngono_concavo_triangula_com_a_mesma_area() {
        // L de 6 vértices
        let pts = [[0., 0.], [2., 0.], [2., 1.], [1., 1.], [1., 2.], [0., 2.]];
        let mut m = Mesh { pos: pts.iter().map(|p| Vec3::new(p[0], p[1], 0.0)).collect(), gen: vec![Vec3::ZERO; 6], ..Default::default() };
        m.add_face(&[0, 1, 2, 3, 4, 5], &[Vec2::ZERO; 6], &[Vec3::Z; 6], 0, false);
        m.validate().unwrap();
        let tris = m.triangulate_face(0);
        assert_eq!(tris.len(), 4);
        let area: f32 = tris
            .iter()
            .map(|t| {
                let p = t.map(|c| m.pos[m.corner_vert[c as usize] as usize]);
                (p[1] - p[0]).cross(p[2] - p[0]).z * 0.5
            })
            .sum();
        assert!((area - 3.0).abs() < 1e-5, "{area}");
        assert!(tris.iter().all(|t| {
            let p = t.map(|c| m.pos[m.corner_vert[c as usize] as usize]);
            (p[1] - p[0]).cross(p[2] - p[0]).z > 0.0
        }));
    }

    #[test]
    fn validate_acusa_problemas() {
        let mut m = Mesh::from_meshdata(&geom::make_plane([1.0, 1.0]));
        m.corner_vert[0] = 99;
        assert!(m.validate().unwrap_err().contains("99"));
        let mut m = Mesh::from_meshdata(&geom::make_plane([1.0, 1.0]));
        m.groups.push(VertexGroup { name: "g".into(), w: vec![1.0] });
        assert!(m.validate().is_err());
    }
}
