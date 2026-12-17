//! Polygon mesh: welded vertices, n-sided faces and per-corner attributes (UV, normal),
//! per-edge (crease, bevel weight, sharp, seam), per-face (material, smooth) and weighted vertex groups.
//! It is the base of the modifiers, geometry nodes, importers and UV. It stores data like Blender does (corners/"loops");
//! adjacency (half-edge, edges, borders) comes from `topo()` when an operation needs it.
//!
//! Round trip: `from_meshdata` + `to_meshdata` return the same triangles, in the same order, with the same attributes
//! (tested), so passing a mesh through here does not change the image.

use crate::geom::{MeshData, Vertex};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// first corner in `corner_*`
    pub start: u32,
    pub len: u32,
    pub mat: u32,
    /// smooth shading (per-corner normals) or flat (face normal)
    pub smooth: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeData {
    /// subdivision crease (0..1)
    pub crease: f32,
    /// bevel weight (0..1)
    pub bevel: f32,
    /// sharp edge: splits the smooth normals
    pub sharp: bool,
    /// UV unwrap seam
    pub seam: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VertexGroup {
    pub name: String,
    /// per-vertex weight (0 = outside the group)
    pub w: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub pos: Vec<Vec3>,
    pub faces: Vec<Face>,
    /// vertex of each corner
    pub corner_vert: Vec<u32>,
    /// UV of each corner (origin at the top, like `Vertex.uv`)
    pub corner_uv: Vec<Vec2>,
    /// normal of each corner (recomputed by `recompute_normals` after changing the shape)
    pub corner_nrm: Vec<Vec3>,
    /// per-edge data, by key (lower vertex, higher vertex); absent = default
    pub edges: HashMap<(u32, u32), EdgeData>,
    pub groups: Vec<VertexGroup>,
    /// "generated" coordinate per vertex (0..1 in the original mesh box; deforming does not change it, as in Blender;
    /// new vertices from a modifier interpolate their neighbours')
    pub gen: Vec<Vec3>,
}

/// With `LAMPIAO_MESH_ROUNDTRIP=1`, passes the mesh through the polygon mesh and back (check: the golden images
/// must come out identical). Primitives, raw mesh and grass; GLB is left out because skin and shape keys index the
/// original vertices.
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

/// Derived adjacency: unique edges, the twin half-edge of each corner and the faces of each edge.
#[derive(Debug)]
pub struct Topo {
    /// edges (a < b)
    pub edges: Vec<(u32, u32)>,
    /// edge leaving each corner (corner → next corner of the face); u32::MAX if degenerate (a == b)
    pub corner_edge: Vec<u32>,
    /// (starting) corners that use each edge
    pub edge_corners: Vec<Vec<u32>>,
    /// face of each corner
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
    /// Twin of a corner: the corner of the neighbouring face that runs along the same edge (only on edges with 2 faces).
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

    /// Exact weld by position; neighbouring triangles in the (a,b,c),(a,c,d) pattern that `geom::quad` produces become a
    /// quad (a,b,c,d) when the 4 vertices are distinct and the attributes of the shared corners match.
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
                // same corner (MeshData vertex index) at a and c: equal attributes by construction
                if t1[0] == t0[0] && t1[1] == t0[2] {
                    let q = [t0[0], t0[1], t0[2], t1[2]];
                    let w: Vec<u32> = q.iter().map(|&i| vmap[i as usize]).collect();
                    let distinct = (0..4).all(|i| (i + 1..4).all(|j| w[i] != w[j]));
                    // only merge if `triangulate_face` would redo the same fan (convex by the same test)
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

    /// Reads from the per-corner normals/UVs what the triangle mesh only kept implicitly: flat face (all corners with the
    /// face normal), sharp edge (different normals on both sides) and seam (different UVs on both sides).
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
            // between two flat faces the normal changes anyway: no need to mark it
            sharp &= self.faces[fa].smooth || self.faces[fb].smooth;
            if sharp || seam {
                self.edges.insert(topo.edges[e], EdgeData { sharp, seam, ..Default::default() });
            }
        }
    }

    /// Face with a repeated vertex (zero-area sliver, like the UV sphere poles).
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

    /// Adds a face (existing vertices) with per-corner UV/normal.
    pub fn add_face(&mut self, verts: &[u32], uv: &[Vec2], nrm: &[Vec3], mat: u32, smooth: bool) {
        let start = self.corner_vert.len() as u32;
        self.corner_vert.extend_from_slice(verts);
        self.corner_uv.extend_from_slice(uv);
        self.corner_nrm.extend_from_slice(nrm);
        self.faces.push(Face { start, len: verts.len() as u32, mat, smooth });
    }

    /// Triangles (corners) of a face: a fan from the 1st corner if the face is convex, otherwise ear clipping.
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

    /// Back to triangles with vertices split per corner (each vertex+UV+normal combination becomes a vertex).
    pub fn to_meshdata(&self) -> MeshData {
        self.to_meshdata_where(None)
    }

    /// Materials (`Face.mat`) in use, in ascending order.
    pub fn mat_slots(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.faces.iter().map(|f| f.mat).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Like `to_meshdata`, only with the faces of material `mat` (`None` = all).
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

    /// Per-corner normals: flat on non-smooth faces; on smooth ones, the (corner-angle weighted) mean of the faces around the
    /// vertex that connect without crossing a sharp edge (`sharp`) or an angle above `auto_smooth` (radians).
    pub fn recompute_normals(&mut self, auto_smooth: Option<f32>) {
        let topo = self.topo();
        let fnrm: Vec<Vec3> = (0..self.faces.len()).map(|f| self.face_normal(f)).collect();
        let nc = self.corner_vert.len();
        // join corners of the same vertex on smooth neighbouring faces through the shared edge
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
        // slivers with a repeated vertex do not link their neighbours (their edge has 3+ corners and would block smoothing)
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
            // ka goes from a to b on face fa; on face fb the edge goes from b to a (kb starts at b)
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
        // sliver corners: (angle-weighted) mean of the good faces around the vertex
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

    /// Structural problems (out-of-range indices, faces with fewer than 3 corners, wrongly sized attributes).
    pub fn validate(&self) -> Result<(), String> {
        let nc = self.corner_vert.len();
        if self.corner_uv.len() != nc || self.corner_nrm.len() != nc {
            return Err(format!("per-corner attributes with the wrong size ({} corners)", nc));
        }
        let mut next = 0u32;
        for (i, f) in self.faces.iter().enumerate() {
            if f.len < 3 {
                return Err(format!("face {i} with {} corners", f.len));
            }
            if f.start != next {
                return Err(format!("face {i} out of order in the corners"));
            }
            next = f.start + f.len;
        }
        if next as usize != nc {
            return Err("leftover corners after the last face".into());
        }
        if self.gen.len() != self.pos.len() {
            return Err(format!("{} generated coordinates for {} vertices", self.gen.len(), self.pos.len()));
        }
        if let Some(c) = self.corner_vert.iter().find(|&&v| v as usize >= self.pos.len()) {
            return Err(format!("corner points to vertex {c}, but there are {}", self.pos.len()));
        }
        for g in &self.groups {
            if g.w.len() != self.pos.len() {
                return Err(format!("group \"{}\" with {} weights for {} vertices", g.name, g.w.len(), self.pos.len()));
            }
        }
        Ok(())
    }
}

/// Normal (unnormalized) of a polygon by Newell's method.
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

/// Ear clipping in the face plane; returns local indices.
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
                continue; // reflex vertex
            }
            let inside = idx.iter().any(|&j| {
                j != a && j != b && j != c && cross(q[a], q[b], q[j]) >= 0.0 && cross(q[b], q[c], q[j]) >= 0.0 && cross(q[c], q[a], q[j]) >= 0.0
            });
            if !inside {
                cut = Some(i);
                break;
            }
        }
        let i = cut.unwrap_or(0); // bad polygon: clip anyway, without hanging
        let k2 = idx.len();
        out.push([idx[(i + k2 - 1) % k2], idx[i], idx[(i + 1) % k2]]);
        idx.remove(i);
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

/// Computes per-vertex geometric masks `(curv, cavity, edges)` from 1-ring edge-normal divergence:
/// - `curv`: signed mean curvature estimate (`1/m`, > 0 on convex ridges/corners, < 0 in concave creases/valleys, ~0 on flat planes)
/// - `cavity`: normalized `[0, 1]` concavity / crease mask (high in valleys/crevices, 0 on flat/convex surfaces)
/// - `edges`: normalized `[0, 1]` convex edge mask (high on sharp convex edges, 0 on flat/concave surfaces)
pub fn compute_vertex_geometric_masks(mesh: &Mesh) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = mesh.pos.len();
    if nv == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    // 1. Area-weighted smooth vertex normals (using welded positions so flat-shaded boxes/creases still have smooth ring normals)
    let mut vnrm = vec![Vec3::ZERO; nv];
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for f in 0..mesh.faces.len() {
        let r = mesh.face_corners(f);
        let len = r.end - r.start;
        if len < 3 {
            continue;
        }
        let p0 = mesh.pos[mesh.corner_vert[r.start] as usize];
        let mut area_n = Vec3::ZERO;
        for k in 1..len - 1 {
            let p1 = mesh.pos[mesh.corner_vert[r.start + k] as usize];
            let p2 = mesh.pos[mesh.corner_vert[r.start + k + 1] as usize];
            area_n += (p1 - p0).cross(p2 - p0);
        }
        for k in 0..len {
            let va = mesh.corner_vert[r.start + k] as usize;
            let vb = mesh.corner_vert[r.start + (k + 1) % len] as usize;
            vnrm[va] += area_n;
            if va != vb {
                nbrs[va].push(vb);
                nbrs[vb].push(va);
            }
        }
    }
    for n in &mut vnrm {
        let l = n.length();
        if l > 1e-8 {
            *n /= l;
        } else {
            *n = Vec3::Z;
        }
    }
    for nb in &mut nbrs {
        nb.sort_unstable();
        nb.dedup();
    }

    let mut curv = vec![0.0f32; nv];
    let mut cavity = vec![0.0f32; nv];
    let mut edges = vec![0.0f32; nv];
    for i in 0..nv {
        if nbrs[i].is_empty() {
            continue;
        }
        let pi = mesh.pos[i];
        let ni = vnrm[i];
        let mut sum_metric = 0.0f32;
        let mut sum_ang = 0.0f32;
        let mut cnt = 0.0f32;
        for &j in &nbrs[i] {
            let e = mesh.pos[j] - pi;
            let len = e.length();
            if len < 1e-7 {
                continue;
            }
            let e_hat = e / len;
            let dn = vnrm[j] - ni;
            let proj = dn.dot(e_hat);
            sum_metric += proj / len;
            sum_ang += proj;
            cnt += 1.0;
        }
        if cnt > 0.0 {
            let k_m = sum_metric / cnt;
            let k_a = sum_ang / cnt;
            curv[i] = k_m;
            cavity[i] = (-k_a * 1.6).clamp(0.0, 1.0);
            edges[i] = (k_a * 1.6).clamp(0.0, 1.0);
        }
    }
    (curv, cavity, edges)
}

/// Computes per-vertex `(curv, cavity)` masks for `mesh`.
#[allow(dead_code)]
pub fn compute_vertex_curvature_cavity(mesh: &Mesh) -> (Vec<f32>, Vec<f32>) {
    let (curv, cavity, _) = compute_vertex_geometric_masks(mesh);
    (curv, cavity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn same(a: &MeshData, b: &MeshData) {
        assert_eq!(a.i.len(), b.i.len(), "index count");
        for (k, (x, y)) in a.i.iter().zip(&b.i).enumerate() {
            let (va, vb) = (a.v[*x as usize], b.v[*y as usize]);
            assert_eq!(bytemuck::bytes_of(&va), bytemuck::bytes_of(&vb), "canto {k}: {va:?} != {vb:?}");
        }
    }

    #[test]
    fn primitive_round_trip_is_identical() {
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
    fn box_becomes_8_vertices_and_6_closed_quads() {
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
        // the sphere does NOT close with exact welding: cos(2π) ≠ 1 and sin(π) ≠ 0 in f32 leave the seam and the top pole
        // with positions that differ in the last bit (merging by distance is a separate modifier)
    }

    #[test]
    fn recomputed_normals() {
        // the imported box knows it is flat: recomputing (with or without an angle) returns the face normals
        let mut m = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        assert!(m.faces.iter().all(|f| !f.smooth));
        let orig = m.corner_nrm.clone();
        for a in [None, Some(30f32.to_radians())] {
            m.recompute_normals(a);
            for (x, y) in orig.iter().zip(&m.corner_nrm) {
                assert!(x.distance(*y) < 1e-5, "{x} {y}");
            }
        }
        // all smooth and without sharp edges: diagonal normal at the corner; with a 30° limit it becomes flat again
        for f in &mut m.faces {
            f.smooth = true;
        }
        m.edges.clear();
        m.recompute_normals(None);
        let c = m.corner_nrm[0];
        assert!((c.x.abs() - c.y.abs()).abs() < 1e-5 && (c.y.abs() - c.z.abs()).abs() < 1e-5, "{c}");
        m.recompute_normals(Some(30f32.to_radians()));
        assert!(orig.iter().zip(&m.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // marked sharp edges split the same way
        for e in m.topo().edges {
            m.edges.insert(e, EdgeData { sharp: true, ..Default::default() });
        }
        m.recompute_normals(None);
        assert!(orig.iter().zip(&m.corner_nrm).all(|(x, y)| x.distance(*y) < 1e-5));
        // cylinder: smooth side, flat caps, the cap edge becomes sharp on import
        let mut cy = Mesh::from_meshdata(&geom::make_cyl(1.0, 1.0, 2.0, 16));
        let before = cy.corner_nrm.clone();
        cy.recompute_normals(None);
        for (c, (x, y)) in before.iter().zip(&cy.corner_nrm).enumerate() {
            let p = cy.pos[cy.corner_vert[c] as usize];
            if p.x > 0.0 && p.y.abs() < 1e-5 {
                continue; // seam at angle 0/2π: cos(2π) ≠ 1 in f32, exact welding does not close it
            }
            assert!(x.distance(*y) < 1e-4, "{x} {y}");
        }
        // smooth sphere: normal ≈ normalized position, including the bottom pole and its slivers (corners of a degenerate
        // face get the vertex mean); the top pole is left out: sin(π) ≠ 0 in f32 leaves 33 nearly equal vertices
        // and slivers with no useful area. (The bottom one does not weld into one either: 0·cos θ gives +0 and −0.)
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
    fn off_center_raw_mesh_round_trips_identically() {
        // load_raw format: nv, ni, nv × (pos, nrm, uv), ni × index; a shifted, non-cubic box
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
    fn concave_ngon_triangulates_with_the_same_area() {
        // L shape with 6 vertices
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
    fn validate_reports_problems() {
        let mut m = Mesh::from_meshdata(&geom::make_plane([1.0, 1.0]));
        m.corner_vert[0] = 99;
        assert!(m.validate().unwrap_err().contains("99"));
        let mut m = Mesh::from_meshdata(&geom::make_plane([1.0, 1.0]));
        m.groups.push(VertexGroup { name: "g".into(), w: vec![1.0] });
        assert!(m.validate().is_err());
    }

    #[test]
    fn curvature_cavity_edges_distinguish_plane_convex_and_concave_crease() {
        // 1. Flat plane: curv ≈ 0, cavity == 0, edges == 0
        let plane = Mesh::from_meshdata(&geom::make_plane([2.0, 2.0]));
        let (pc, pcav, pedge) = compute_vertex_geometric_masks(&plane);
        assert!(pc.iter().all(|&c| c.abs() < 1e-5), "plane curv: {pc:?}");
        assert!(pcav.iter().all(|&c| c.abs() < 1e-5), "plane cavity: {pcav:?}");
        assert!(pedge.iter().all(|&c| c.abs() < 1e-5), "plane edges: {pedge:?}");

        // 2. Convex cube: curv > 0, edges > 0, cavity == 0
        let cube = Mesh::from_meshdata(&geom::make_box([1.0, 1.0, 1.0]));
        let (bc, bcav, bedge) = compute_vertex_geometric_masks(&cube);
        assert!(bc.iter().all(|&c| c > 0.5), "cube curv should be positive: {bc:?}");
        assert!(bedge.iter().all(|&e| e > 0.5), "cube edges should be positive: {bedge:?}");
        assert!(bcav.iter().all(|&c| c < 1e-5), "cube cavity should be zero: {bcav:?}");

        // 3. Convex unit sphere: curv ≈ +1.0 > 0
        let sph = Mesh::from_meshdata(&geom::make_sphere(1.0, 24));
        let (sc, scav) = compute_vertex_curvature_cavity(&sph);
        let eq_curv: Vec<f32> = sph
            .pos
            .iter()
            .zip(&sc)
            .filter(|(p, _)| p.z.abs() < 0.3)
            .map(|(_, &c)| c)
            .collect();
        let mean_eq = eq_curv.iter().sum::<f32>() / eq_curv.len() as f32;
        assert!(mean_eq > 0.7 && mean_eq < 1.3, "unit sphere mean curv ≈ 1.0, got {mean_eq}");
        assert!(scav.iter().all(|&c| c < 0.05), "sphere should have ~0 cavity");

        // 4. Concave L-bracket inner crease (two perpendicular quads meeting along x=0, z=0)
        // Face A on z=0 (normal +Z): (0,0,0), (1,0,0), (1,1,0), (0,1,0)
        // Face B on x=0 (normal +X): (0,0,0), (0,1,0), (0,1,1), (0,0,1)
        let mut lmesh = Mesh {
            pos: vec![
                Vec3::new(0.0, 0.0, 0.0), // 0: crease
                Vec3::new(1.0, 0.0, 0.0), // 1
                Vec3::new(1.0, 1.0, 0.0), // 2
                Vec3::new(0.0, 1.0, 0.0), // 3: crease
                Vec3::new(0.0, 1.0, 1.0), // 4
                Vec3::new(0.0, 0.0, 1.0), // 5
            ],
            gen: vec![Vec3::ZERO; 6],
            ..Default::default()
        };
        lmesh.add_face(&[0, 1, 2, 3], &[Vec2::ZERO; 4], &[Vec3::Z; 4], 0, false);
        lmesh.add_face(&[0, 3, 4, 5], &[Vec2::ZERO; 4], &[Vec3::X; 4], 0, false);
        let (lc, lcav, ledge) = compute_vertex_geometric_masks(&lmesh);
        assert!(lc[0] < -0.2 && lc[3] < -0.2, "L-bracket crease curv should be negative: {lc:?}");
        assert!(lcav[0] > 0.5 && lcav[3] > 0.5, "L-bracket crease cavity should be > 0.5: {lcav:?}");
        assert!(ledge[0] < 1e-5 && ledge[3] < 1e-5, "L-bracket crease edges should be 0: {ledge:?}");
    }
}
