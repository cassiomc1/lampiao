//! Modo de Edição de Malha (`Tab` — Fase G3): opera diretamente sobre `crate::mesh::Mesh` (SoA),
//! com seleção de vértices (`1`), arestas (`2`) e faces (`3`), overlay wireframe e operadores interativos
//! (`G`/`R`/`S`, `E` extrude, `I` inset, `Ctrl+B` bevel, subdividir, `M` weld, `X` delete, `U` UV unwrap)
//! e gravação limpa em `prim: "raw"`.
use crate::mesh::{Face, Mesh};
use crate::ui::theme;
use crate::ui::viewport::OrbitCam;
use egui::{Color32, Pos2, Rect, Stroke};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::HashSet;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SubSelMode {
    Vertex,
    Edge,
    Face,
}

/// Sessão ativa de edição de malha para um objeto `kind: "mesh"`.
pub struct MeshEditSession {
    pub obj_idx: usize,
    pub mesh: Mesh,
    pub world_mat: Mat4,
    pub mode: SubSelMode,
    pub sel_verts: HashSet<usize>,
    pub sel_faces: HashSet<usize>,
    pub undo_meshes: Vec<Mesh>,
}

impl MeshEditSession {
    /// Abre uma sessão de edição carregando a malha base do objeto selecionado.
    pub fn from_object(obj_idx: usize, obj: &serde_json::Value, base_dir: &Path) -> anyhow::Result<Self> {
        let loc = crate::ui::state::arr3(obj.get("loc"), [0.0; 3]);
        let rot = crate::ui::state::arr3(obj.get("rot"), [0.0; 3]);
        let scale = crate::ui::state::arr3(obj.get("scale"), [1.0; 3]);
        let world_mat = Mat4::from_scale_rotation_translation(
            scale,
            Quat::from_euler(EulerRot::ZYX, rot.z, rot.y, rot.x),
            loc,
        );
        let mesh = load_base_mesh(obj, base_dir)?;
        Ok(Self {
            obj_idx,
            mesh,
            world_mat,
            mode: SubSelMode::Vertex,
            sel_verts: HashSet::new(),
            sel_faces: HashSet::new(),
            undo_meshes: Vec::new(),
        })
    }

    fn push_undo(&mut self) {
        self.undo_meshes.push(self.mesh.clone());
        if self.undo_meshes.len() > 32 {
            self.undo_meshes.remove(0);
        }
    }

    pub fn undo(&mut self) -> bool {
        if let Some(m) = self.undo_meshes.pop() {
            self.mesh = m;
            self.sel_verts.clear();
            self.sel_faces.clear();
            true
        } else {
            false
        }
    }

    pub fn select_all(&mut self) {
        if !self.sel_verts.is_empty() || !self.sel_faces.is_empty() {
            self.sel_verts.clear();
            self.sel_faces.clear();
        } else {
            for i in 0..self.mesh.pos.len() {
                self.sel_verts.insert(i);
            }
            for f in 0..self.mesh.faces.len() {
                self.sel_faces.insert(f);
            }
        }
    }

    /// Seleciona vértice ou face mais próximo do clique no viewport.
    pub fn pick(&mut self, cam: &OrbitCam, rect: Rect, mouse: Pos2, additive: bool) {
        if !additive {
            self.sel_verts.clear();
            self.sel_faces.clear();
        }
        match self.mode {
            SubSelMode::Vertex | SubSelMode::Edge => {
                let mut best: Option<(usize, f32)> = None;
                for (i, &p) in self.mesh.pos.iter().enumerate() {
                    let wp = self.world_mat.transform_point3(p);
                    if let Some(sp) = cam.project(wp, rect) {
                        let d = sp.distance(mouse);
                        if d < 18.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                            best = Some((i, d));
                        }
                    }
                }
                if let Some((vi, _)) = best {
                    if !self.sel_verts.insert(vi) && additive {
                        self.sel_verts.remove(&vi);
                    }
                }
            }
            SubSelMode::Face => {
                let mut best: Option<(usize, f32)> = None;
                for (fi, f) in self.mesh.faces.iter().enumerate() {
                    let c = self.face_center(fi);
                    let wp = self.world_mat.transform_point3(c);
                    if let Some(sp) = cam.project(wp, rect) {
                        let d = sp.distance(mouse);
                        if d < 24.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) && f.len > 0 {
                            best = Some((fi, d));
                        }
                    }
                }
                if let Some((fi, _)) = best {
                    if !self.sel_faces.insert(fi) && additive {
                        self.sel_faces.remove(&fi);
                    }
                    // sincroniza vértices da face selecionada
                    let f = &self.mesh.faces[fi];
                    for k in 0..f.len as usize {
                        let vi = self.mesh.corner_vert[f.start as usize + k] as usize;
                        self.sel_verts.insert(vi);
                    }
                }
            }
        }
    }

    fn face_center(&self, fi: usize) -> Vec3 {
        let f = &self.mesh.faces[fi];
        let mut sum = Vec3::ZERO;
        for k in 0..f.len as usize {
            let vi = self.mesh.corner_vert[f.start as usize + k] as usize;
            sum += self.mesh.pos[vi];
        }
        sum / (f.len.max(1) as f32)
    }

    fn face_normal(&self, fi: usize) -> Vec3 {
        let f = &self.mesh.faces[fi];
        if f.len < 3 {
            return Vec3::Z;
        }
        let v0 = self.mesh.pos[self.mesh.corner_vert[f.start as usize] as usize];
        let v1 = self.mesh.pos[self.mesh.corner_vert[f.start as usize + 1] as usize];
        let v2 = self.mesh.pos[self.mesh.corner_vert[f.start as usize + 2] as usize];
        (v1 - v0).cross(v2 - v0).normalize_or_zero()
    }

    /// Move os vértices selecionados por `delta` (em espaço local).
    pub fn translate_selected(&mut self, delta_local: Vec3) {
        if self.sel_verts.is_empty() {
            return;
        }
        self.push_undo();
        for &vi in &self.sel_verts {
            if let Some(p) = self.mesh.pos.get_mut(vi) {
                *p += delta_local;
            }
        }
        self.mesh.recompute_normals(None);
    }

    /// Extruda as faces selecionadas (ou todas se nenhuma selecionada) ao longo da normal (`E`).
    pub fn extrude(&mut self, dist: f32) {
        self.push_undo();
        let targets: Vec<usize> = if self.sel_faces.is_empty() {
            (0..self.mesh.faces.len()).collect()
        } else {
            self.sel_faces.iter().copied().collect()
        };
        for fi in targets {
            if fi >= self.mesh.faces.len() {
                continue;
            }
            let n = self.face_normal(fi);
            let f = self.mesh.faces[fi];
            let old_vs: Vec<u32> = (0..f.len as usize)
                .map(|k| self.mesh.corner_vert[f.start as usize + k])
                .collect();
            let mut new_vs = Vec::with_capacity(old_vs.len());
            for &vi in &old_vs {
                let p = self.mesh.pos[vi as usize] + n * dist;
                let nv = self.mesh.pos.len() as u32;
                self.mesh.pos.push(p);
                new_vs.push(nv);
            }
            // move face original para o topo extrudado
            for (k, &nv) in new_vs.iter().enumerate() {
                self.mesh.corner_vert[f.start as usize + k] = nv;
            }
            // cria paredes laterais
            let m = old_vs.len();
            for k in 0..m {
                let a = old_vs[k];
                let b = old_vs[(k + 1) % m];
                let c = new_vs[(k + 1) % m];
                let d = new_vs[k];
                let first = self.mesh.corner_vert.len() as u32;
                self.mesh.corner_vert.extend_from_slice(&[a, b, c, d]);
                self.mesh.corner_uv.extend_from_slice(&[glam::Vec2::ZERO; 4]);
                self.mesh.corner_nrm.extend_from_slice(&[Vec3::Z; 4]);
                self.mesh.faces.push(Face { start: first, len: 4, mat: f.mat, smooth: f.smooth });
            }
        }
        self.mesh.recompute_normals(None);
    }

    /// Inset das faces selecionadas (`I`).
    pub fn inset(&mut self, factor: f32) {
        self.push_undo();
        let t = factor.clamp(0.05, 0.9);
        let targets: Vec<usize> = if self.sel_faces.is_empty() {
            (0..self.mesh.faces.len()).collect()
        } else {
            self.sel_faces.iter().copied().collect()
        };
        for fi in targets {
            if fi >= self.mesh.faces.len() {
                continue;
            }
            let c = self.face_center(fi);
            let f = self.mesh.faces[fi];
            let old_vs: Vec<u32> = (0..f.len as usize)
                .map(|k| self.mesh.corner_vert[f.start as usize + k])
                .collect();
            let mut new_vs = Vec::with_capacity(old_vs.len());
            for &vi in &old_vs {
                let p = self.mesh.pos[vi as usize].lerp(c, t);
                let nv = self.mesh.pos.len() as u32;
                self.mesh.pos.push(p);
                new_vs.push(nv);
            }
            for (k, &nv) in new_vs.iter().enumerate() {
                self.mesh.corner_vert[f.start as usize + k] = nv;
            }
            let m = old_vs.len();
            for k in 0..m {
                let first = self.mesh.corner_vert.len() as u32;
                self.mesh.corner_vert.extend_from_slice(&[old_vs[k], old_vs[(k + 1) % m], new_vs[(k + 1) % m], new_vs[k]]);
                self.mesh.corner_uv.extend_from_slice(&[glam::Vec2::ZERO; 4]);
                self.mesh.corner_nrm.extend_from_slice(&[Vec3::Z; 4]);
                self.mesh.faces.push(Face { start: first, len: 4, mat: f.mat, smooth: f.smooth });
            }
        }
        self.mesh.recompute_normals(None);
    }

    /// Bevel na malha (`Ctrl+B`), delegando para `crate::bevel::bevel`.
    pub fn bevel(&mut self, width: f32, segments: u32) {
        self.push_undo();
        self.mesh = crate::bevel::bevel(
            &self.mesh,
            &crate::bevel::BevelOpts {
                width,
                segments: segments.clamp(1, 8),
                profile: 0.5,
                angle: 0.5236,
                clamp_overlap: true,
                smooth: None,
                selector: None,
            },
        );
        self.sel_verts.clear();
        self.sel_faces.clear();
    }

    /// Subdivide a malha (`Ctrl+R`), delegando para `crate::subdiv::subdivide`.
    pub fn subdivide(&mut self) {
        self.push_undo();
        let _ = crate::subdiv::subdivide(
            &mut self.mesh,
            crate::subdiv::Opts {
                levels: 1,
                simple: false,
                limit: true,
                creases: true,
                keep_corners: false,
                uv_smooth: true,
                quality: 3,
            },
        );
        self.sel_verts.clear();
        self.sel_faces.clear();
    }

    /// Solda vértices próximos (`M`), delegando para `crate::modifiers`.
    pub fn weld(&mut self, dist: f32) {
        self.push_undo();
        let _ = crate::modifiers::apply(&mut self.mesh, &[crate::modifiers::Modifier::Weld { distance: dist }]);
        self.sel_verts.clear();
        self.sel_faces.clear();
    }

    /// Remove faces selecionadas (`X`).
    pub fn delete_selected_faces(&mut self) {
        if self.sel_faces.is_empty() {
            return;
        }
        self.push_undo();
        let mut keep = Vec::new();
        for (fi, f) in self.mesh.faces.iter().enumerate() {
            if !self.sel_faces.contains(&fi) {
                keep.push(*f);
            }
        }
        self.mesh.faces = keep;
        self.sel_faces.clear();
        self.sel_verts.clear();
    }

    /// UV Unwrap na malha (`U`), delegando para `crate::uv_bake::uv_unwrap`.
    pub fn uv_unwrap(&mut self) {
        self.push_undo();
        crate::uv_bake::uv_unwrap(&mut self.mesh, 1.15, 0.02);
    }

    /// Grava a malha editada como arquivo binário `raw` do Lampião (little-endian: u32 nv, u32 ni, verts, idx).
    pub fn save_raw(&self, out_path: &Path) -> anyhow::Result<()> {
        let md = self.mesh.to_meshdata();
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut buf: Vec<u8> = Vec::with_capacity(8 + md.v.len() * 32 + md.i.len() * 4);
        buf.extend_from_slice(&(md.v.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(md.i.len() as u32).to_le_bytes());
        for v in &md.v {
            for x in v.pos { buf.extend_from_slice(&x.to_le_bytes()); }
            for x in v.nrm { buf.extend_from_slice(&x.to_le_bytes()); }
            for x in v.uv { buf.extend_from_slice(&x.to_le_bytes()); }
        }
        for &ix in &md.i {
            buf.extend_from_slice(&ix.to_le_bytes());
        }
        std::fs::write(out_path, buf)?;
        Ok(())
    }

    /// Desenha o overlay wireframe + vértices + centro de faces no viewport.
    pub fn draw_overlay(&self, painter: &egui::Painter, cam: &OrbitCam, rect: Rect) {
        let proj: Vec<Option<Pos2>> = self
            .mesh
            .pos
            .iter()
            .map(|&p| cam.project(self.world_mat.transform_point3(p), rect))
            .collect();
        let edge_col = Color32::from_rgba_unmultiplied(230, 230, 240, 140);
        let sel_col = theme::ACCENT;
        for (fi, f) in self.mesh.faces.iter().enumerate() {
            let fsel = self.sel_faces.contains(&fi);
            let col = if fsel { sel_col } else { edge_col };
            let n = f.len as usize;
            for k in 0..n {
                let a = self.mesh.corner_vert[f.start as usize + k] as usize;
                let b = self.mesh.corner_vert[f.start as usize + (k + 1) % n] as usize;
                if let (Some(pa), Some(pb)) = (proj[a], proj[b]) {
                    painter.line_segment([pa, pb], Stroke::new(if fsel { 2.0_f32 } else { 1.1_f32 }, col));
                }
            }
            if self.mode == SubSelMode::Face {
                let c = self.world_mat.transform_point3(self.face_center(fi));
                if let Some(cp) = cam.project(c, rect) {
                    painter.circle_filled(cp, if fsel { 4.2 } else { 2.5 }, if fsel { sel_col } else { theme::TEXT_MUTED });
                }
            }
        }
        if self.mode != SubSelMode::Face {
            for (i, p) in proj.iter().enumerate() {
                if let Some(sp) = *p {
                    let vsel = self.sel_verts.contains(&i);
                    painter.circle_filled(sp, if vsel { 4.2 } else { 2.6 }, if vsel { sel_col } else { Color32::WHITE });
                }
            }
        }
    }
}

fn load_base_mesh(obj: &serde_json::Value, base_dir: &Path) -> anyhow::Result<Mesh> {
    let m = obj.get("mesh").ok_or_else(|| anyhow::anyhow!("objeto não possui campo 'mesh'"))?;
    let prim = m.get("prim").and_then(|v| v.as_str()).unwrap_or("box");
    match prim {
        "box" => {
            let s = crate::ui::state::arr3(m.get("size"), [1.0, 1.0, 1.0]);
            Ok(Mesh::from_meshdata(&crate::geom::make_box(s.to_array())))
        }
        "plane" => {
            let sz = m.get("size").and_then(|v| v.as_array());
            let sx = sz.and_then(|a| a.first()).and_then(|x| x.as_f64()).unwrap_or(2.0) as f32;
            let sy = sz.and_then(|a| a.get(1)).and_then(|x| x.as_f64()).unwrap_or(2.0) as f32;
            Ok(Mesh::from_meshdata(&crate::geom::make_plane([sx, sy])))
        }
        "sphere" => {
            let r = m.get("r").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let segs = m.get("segs").and_then(|v| v.as_u64()).unwrap_or(24) as u32;
            Ok(Mesh::from_meshdata(&crate::geom::make_sphere(r, segs)))
        }
        "cyl" => {
            let r = m.get("r").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
            let r2 = m.get("r2").and_then(|v| v.as_f64()).unwrap_or(r as f64) as f32;
            let h = m.get("h").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let v = m.get("v").and_then(|v| v.as_u64()).unwrap_or(24) as u32;
            Ok(Mesh::from_meshdata(&crate::geom::make_cyl(r, r2, h, v)))
        }
        "raw" => {
            let rel = m.get("path").and_then(|v| v.as_str()).ok_or_else(|| anyhow::anyhow!("prim raw sem path"))?;
            let p = base_dir.join(rel);
            let md = crate::geom::load_raw(&p.to_string_lossy())?;
            Ok(Mesh::from_meshdata(&md))
        }
        _ => Ok(Mesh::from_meshdata(&crate::geom::make_box([1.0, 1.0, 1.0]))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_mesh_extrude_inset_bevel_e_save_raw() {
        let obj = serde_json::json!({
            "name": "Cube",
            "kind": "mesh",
            "loc": [0.0, 0.0, 0.5],
            "mesh": {"prim": "box", "size": [1.0, 1.0, 1.0]}
        });
        let mut sess = MeshEditSession::from_object(1, &obj, Path::new(".")).unwrap();
        let f0 = sess.mesh.faces.len();
        sess.sel_faces.insert(0);
        sess.extrude(0.3);
        assert!(sess.mesh.faces.len() > f0);
        sess.inset(0.2);
        sess.bevel(0.05, 2);
        sess.uv_unwrap();
        assert!(sess.undo());
        let tmp = std::env::temp_dir().join("lampiao_gui_test_mesh.bin");
        sess.save_raw(&tmp).unwrap();
        let md = crate::geom::load_raw(&tmp.to_string_lossy()).unwrap();
        assert!(!md.v.is_empty() && !md.i.is_empty());
        let _ = std::fs::remove_file(&tmp);
    }
}
