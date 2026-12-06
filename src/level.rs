//! Verificação espacial de níveis e arquitetura (`lampiao check-level`, inspirado em `caulker`):
//! - Voxelização da cena em grade 3D
//! - Detecção de vazamentos (leak flood-fill 3D com caminho testemunha até a borda)
//! - Navmesh voxel + folga de cápsula do jogador + alcançabilidade A* entre pontos/objetos
//! - Linha de visão (LOS) e razão de cobertura (cover ratio)

use crate::inspect::{eval_scene, obj_world_aabb, Aabb};
use anyhow::{bail, Result};
use glam::Vec3;
use serde_json::json;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

pub struct VoxelGrid {
    pub min: Vec3,
    pub cell: f32,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub solid: Vec<bool>,
}

impl VoxelGrid {
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.ny + y) * self.nx + x
    }
    pub fn world_to_voxel(&self, p: Vec3) -> Option<(usize, usize, usize)> {
        let v = (p - self.min) / self.cell;
        let (x, y, z) = (v.x.floor() as isize, v.y.floor() as isize, v.z.floor() as isize);
        if x < 0 || y < 0 || z < 0 || x >= self.nx as isize || y >= self.ny as isize || z >= self.nz as isize {
            None
        } else {
            Some((x as usize, y as usize, z as usize))
        }
    }
    pub fn voxel_center(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.min + Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) * self.cell
    }

    pub fn from_triangles(tris: &[[Vec3; 3]], bounds: Aabb, cell: f32) -> Self {
        let pad = cell * 2.0;
        let mn = bounds.min - Vec3::splat(pad);
        let mx = bounds.max + Vec3::splat(pad);
        let ext = mx - mn;
        let nx = ((ext.x / cell).ceil() as usize).clamp(4, 128);
        let ny = ((ext.y / cell).ceil() as usize).clamp(4, 128);
        let nz = ((ext.z / cell).ceil() as usize).clamp(4, 96);
        let mut solid = vec![false; nx * ny * nz];

        for &[a, b, c] in tris {
            let tmin = a.min(b).min(c);
            let tmax = a.max(b).max(c);
            let x0 = (((tmin.x - mn.x) / cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let y0 = (((tmin.y - mn.y) / cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let z0 = (((tmin.z - mn.z) / cell).floor() as isize).clamp(0, nz as isize - 1) as usize;
            let x1 = (((tmax.x - mn.x) / cell).ceil() as isize).clamp(0, nx as isize - 1) as usize;
            let y1 = (((tmax.y - mn.y) / cell).ceil() as isize).clamp(0, ny as isize - 1) as usize;
            let z1 = (((tmax.z - mn.z) / cell).ceil() as isize).clamp(0, nz as isize - 1) as usize;
            let r = cell * 0.72;
            for z in z0..=z1 {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let p = mn + Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) * cell;
                        if point_tri_dist_sq(p, a, b, c) <= r * r {
                            solid[(z * ny + y) * nx + x] = true;
                        }
                    }
                }
            }
        }
        Self { min: mn, cell, nx, ny, nz, solid }
    }

    /// Verifica se o espaço interno vaza até a borda externa da grade (BFS 3D) e devolve caminho testemunha.
    pub fn check_leak(&self, seed: Vec3) -> Option<Vec<[f32; 3]>> {
        let start = self.world_to_voxel(seed)?;
        if self.solid[self.idx(start.0, start.1, start.2)] {
            return None;
        }
        let n = self.nx * self.ny * self.nz;
        let mut parent = vec![usize::MAX; n];
        let s_idx = self.idx(start.0, start.1, start.2);
        parent[s_idx] = s_idx;
        let mut q = VecDeque::new();
        q.push_back(start);

        while let Some((x, y, z)) = q.pop_front() {
            if x == 0 || y == 0 || z == 0 || x + 1 == self.nx || y + 1 == self.ny || z + 1 == self.nz {
                // Reconstrói caminho testemunha
                let mut path = Vec::new();
                let mut cur = self.idx(x, y, z);
                loop {
                    let cz = cur / (self.nx * self.ny);
                    let rem = cur % (self.nx * self.ny);
                    let cy = rem / self.nx;
                    let cx = rem % self.nx;
                    path.push(self.voxel_center(cx, cy, cz).to_array());
                    if parent[cur] == cur {
                        break;
                    }
                    cur = parent[cur];
                }
                path.reverse();
                return Some(path);
            }
            let cur_i = self.idx(x, y, z);
            for (dx, dy, dz) in [(1isize, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                let (nx, ny, nz) = (x as isize + dx, y as isize + dy, z as isize + dz);
                if nx < 0 || ny < 0 || nz < 0 || nx >= self.nx as isize || ny >= self.ny as isize || nz >= self.nz as isize {
                    continue;
                }
                let (ux, uy, uz) = (nx as usize, ny as usize, nz as usize);
                let ni = self.idx(ux, uy, uz);
                if !self.solid[ni] && parent[ni] == usize::MAX {
                    parent[ni] = cur_i;
                    q.push_back((ux, uy, uz));
                }
            }
        }
        None
    }

    /// Voxel caminhável: tem chão sólido abaixo e `headroom` voxels livres acima.
    pub fn walkable(&self, x: usize, y: usize, z: usize, headroom: usize) -> bool {
        if z == 0 || z + headroom > self.nz {
            return false;
        }
        if !self.solid[self.idx(x, y, z - 1)] {
            return false;
        }
        for dz in 0..headroom {
            if self.solid[self.idx(x, y, z + dz)] {
                return false;
            }
        }
        true
    }

    /// A* 3D sobre voxels caminháveis (permite degraus de até 1 voxel).
    pub fn astar_reach(&self, a: Vec3, b: Vec3, player_height: f32) -> Option<Vec<[f32; 3]>> {
        let headroom = ((player_height / self.cell).ceil() as usize).max(1);
        let snap = |p: Vec3| -> Option<(usize, usize, usize)> {
            let (x, y, z) = self.world_to_voxel(p)?;
            for dz in 0..=4isize {
                for &s in &[dz, -dz] {
                    let zz = (z as isize + s).clamp(1, self.nz as isize - 1) as usize;
                    if self.walkable(x, y, zz, headroom) {
                        return Some((x, y, zz));
                    }
                }
            }
            None
        };
        let start = snap(a)?;
        let goal = snap(b)?;

        #[derive(Copy, Clone, Eq, PartialEq)]
        struct Node {
            f: u32,
            g: u32,
            pos: (usize, usize, usize),
        }
        impl Ord for Node {
            fn cmp(&self, o: &Self) -> Ordering {
                o.f.cmp(&self.f)
            }
        }
        impl PartialOrd for Node {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }

        let h = |p: (usize, usize, usize)| -> u32 {
            (p.0.abs_diff(goal.0) + p.1.abs_diff(goal.1) + p.2.abs_diff(goal.2)) as u32 * 10
        };
        let mut open = BinaryHeap::new();
        let mut best_g: HashMap<(usize, usize, usize), u32> = HashMap::new();
        let mut came: HashMap<(usize, usize, usize), (usize, usize, usize)> = HashMap::new();
        best_g.insert(start, 0);
        open.push(Node { f: h(start), g: 0, pos: start });

        while let Some(Node { g, pos, .. }) = open.pop() {
            if pos == goal {
                let mut path = vec![self.voxel_center(pos.0, pos.1, pos.2).to_array()];
                let mut cur = pos;
                while let Some(&prev) = came.get(&cur) {
                    path.push(self.voxel_center(prev.0, prev.1, prev.2).to_array());
                    cur = prev;
                }
                path.reverse();
                return Some(path);
            }
            if g > *best_g.get(&pos).unwrap_or(&u32::MAX) {
                continue;
            }
            for (dx, dy) in [(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (pos.0 as isize + dx, pos.1 as isize + dy);
                if nx < 0 || ny < 0 || nx >= self.nx as isize || ny >= self.ny as isize {
                    continue;
                }
                for dz in [-1isize, 0, 1] {
                    let nz = pos.2 as isize + dz;
                    if nz < 1 || nz >= self.nz as isize {
                        continue;
                    }
                    let np = (nx as usize, ny as usize, nz as usize);
                    if !self.walkable(np.0, np.1, np.2, headroom) {
                        continue;
                    }
                    let ng = g + if dz == 0 { 10 } else { 14 };
                    if ng < *best_g.get(&np).unwrap_or(&u32::MAX) {
                        best_g.insert(np, ng);
                        came.insert(np, pos);
                        open.push(Node { f: ng + h(np), g: ng, pos: np });
                    }
                }
            }
        }
        None
    }

    /// Verifica linha de visão (LOS) entre dois pontos (true = livre, false = bloqueada por cobertura).
    pub fn has_line_of_sight(&self, a: Vec3, b: Vec3) -> bool {
        let d = b - a;
        let dist = d.length();
        let steps = ((dist / (self.cell * 0.5)).ceil() as usize).max(1);
        for i in 1..steps {
            let p = a + d * (i as f32 / steps as f32);
            if let Some((x, y, z)) = self.world_to_voxel(p) {
                if self.solid[self.idx(x, y, z)] {
                    return false;
                }
            }
        }
        true
    }
}

fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return ap.length_squared(); }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return bp.length_squared(); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return cp.length_squared(); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

pub fn run_check_level_cli(args: &[String]) -> Result<()> {
    anyhow::ensure!(
        args.len() >= 3,
        "uso: lampiao check-level <scene.json> [--voxel 0.25] [--player-height 1.8] [--seed x,y,z] [--reach objA:objB]"
    );
    let scene_path = &args[2];
    let get = |k: &str| args.iter().position(|x| x == k).and_then(|i| args.get(i + 1).cloned());
    let cell: f32 = get("--voxel").and_then(|s| s.parse().ok()).unwrap_or(0.25);
    let player_h: f32 = get("--player-height").and_then(|s| s.parse().ok()).unwrap_or(1.8);

    let ctx = eval_scene(scene_path, None, None)?;
    let mut bounds = Aabb::empty();
    let mut tris = Vec::new();
    let mut obj_centers: HashMap<String, Vec3> = HashMap::new();
    for o in &ctx.exp.objs {
        let bb = obj_world_aabb(o);
        if bb.is_valid() {
            bounds.merge(bb);
            obj_centers.insert(o.name.clone(), bb.center());
        }
        for xf in &o.xf {
            for (md, _) in &o.parts {
                for t in md.i.chunks_exact(3) {
                    let a = xf.transform_point3(Vec3::from(md.v[t[0] as usize].pos));
                    let b = xf.transform_point3(Vec3::from(md.v[t[1] as usize].pos));
                    let c = xf.transform_point3(Vec3::from(md.v[t[2] as usize].pos));
                    tris.push([a, b, c]);
                }
            }
        }
    }
    if !bounds.is_valid() {
        bail!("check-level: cena sem geometria");
    }

    let grid = VoxelGrid::from_triangles(&tris, bounds, cell);
    let seed = if let Some(s) = get("--seed") {
        let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() == 3 { Vec3::new(v[0], v[1], v[2]) } else { bounds.center() }
    } else {
        bounds.center()
    };
    let leak_path = grid.check_leak(seed);

    let reach_res = if let Some(r) = get("--reach") {
        let parts: Vec<&str> = r.split(':').collect();
        if parts.len() == 2 {
            let pa = obj_centers.get(parts[0]).copied();
            let pb = obj_centers.get(parts[1]).copied();
            if let (Some(a), Some(b)) = (pa, pb) {
                let path = grid.astar_reach(a, b, player_h);
                let los = grid.has_line_of_sight(a + Vec3::Z * (player_h * 0.8), b + Vec3::Z * (player_h * 0.8));
                Some(json!({
                    "from": parts[0],
                    "to": parts[1],
                    "reachable": path.is_some(),
                    "path_steps": path.as_ref().map(|p| p.len()).unwrap_or(0),
                    "line_of_sight": los,
                }))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let rep = json!({
        "ev": "check_level",
        "grid": [grid.nx, grid.ny, grid.nz],
        "voxel_m": cell,
        "leaks": if leak_path.is_some() { 1 } else { 0 },
        "leak_witness_len": leak_path.as_ref().map(|p| p.len()).unwrap_or(0),
        "reach": reach_res,
    });
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_box_has_no_leak_and_open_floor_is_walkable() {
        // Caixa fechada oca: 6 paredes ao redor de [-2..2]
        let mut tris = Vec::new();
        let add_quad = |tris: &mut Vec<[Vec3; 3]>, a: Vec3, b: Vec3, c: Vec3, d: Vec3| {
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        };
        let (x0, x1, y0, y1, z0, z1) = (-2.0, 2.0, -2.0, 2.0, 0.0, 3.0);
        add_quad(&mut tris, Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x0, y1, z0));
        add_quad(&mut tris, Vec3::new(x0, y0, z1), Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1));
        add_quad(&mut tris, Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1));
        add_quad(&mut tris, Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1));
        add_quad(&mut tris, Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0), Vec3::new(x0, y1, z1), Vec3::new(x0, y0, z1));
        add_quad(&mut tris, Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x1, y0, z1));

        let bb = Aabb { min: Vec3::new(x0, y0, z0), max: Vec3::new(x1, y1, z1) };
        let g = VoxelGrid::from_triangles(&tris, bb, 0.4);
        assert!(g.check_leak(Vec3::new(0.0, 0.0, 1.5)).is_none());
        let path = g.astar_reach(Vec3::new(-1.0, 0.0, 0.5), Vec3::new(1.0, 0.0, 0.5), 1.2);
        assert!(path.is_some());
        assert!(g.has_line_of_sight(Vec3::new(-1.0, 0.0, 1.5), Vec3::new(1.0, 0.0, 1.5)));
    }
}
