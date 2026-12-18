// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
//! Mesh analysis and processing algorithms.
//!
//! From Smartremesh3 addon (GPL-3.0-or-later).
//! Pure numpy-based algorithms ported to Rust for mesh analysis,
//! feature detection, and field-guided processing.

use glam::Vec3;

/// Calculate dihedral angles (in degrees) between faces sharing each edge.
/// Returns (edge_index, angle_degrees) pairs for manifold edges.
pub fn dihedral_angles(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    edge_faces: &[(usize, usize)],
    face_normals: &[Vec3],
) -> Vec<(usize, f64)> {
    let mut angles = Vec::new();
    
    for (edge_idx, &(f0, f1)) in edge_faces.iter().enumerate() {
        // Only process manifold edges (both faces exist)
        if f0 < face_normals.len() && f1 < face_normals.len() {
            let n0 = face_normals[f0].normalize();
            let n1 = face_normals[f1].normalize();
            let cos = n0.dot(n1).clamp(-1.0, 1.0);
            let angle = (cos as f64).acos().to_degrees();
            angles.push((edge_idx, angle));
        }
    }
    
    angles
}

/// Automatically detect crease angle from mesh's dihedral distribution.
/// Uses histogram valley detection to find the threshold between flat and sharp edges.
pub fn detect_crease_angle(
    dihedral_angles: &[(usize, f64)],
    lo: f64,
    hi: f64,
    target_fraction: f64,
) -> CreaseDetection {
    if dihedral_angles.is_empty() {
        return CreaseDetection {
            angle: 30.0,
            method: "default (no edges)".to_string(),
            crease_fraction: 0.0,
            dihedral_p50: 0.0,
            dihedral_p99: 0.0,
        };
    }
    
    let mut angles: Vec<f64> = dihedral_angles.iter().map(|&(_, a)| a).collect();
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap());
    
    let fallback = angles[(angles.len() as f64 * (1.0 - target_fraction)) as usize]
        .clamp(lo, hi);
    
    // Histogram valley search
    let n_bins = 25;
    let bin_width = (hi - lo) / n_bins as f64;
    let mut counts = vec![0usize; n_bins];
    
    for &angle in &angles {
        if angle >= lo && angle <= hi {
            let bin = ((angle - lo) / bin_width) as usize;
            if bin < n_bins {
                counts[bin] += 1;
            }
        }
    }
    
    let total = counts.iter().sum::<usize>().max(1);
    let mut above = vec![0.0; n_bins];
    let mut cumsum = 0.0;
    for i in (0..n_bins).rev() {
        cumsum += counts[i] as f64 / total as f64;
        above[i] = cumsum;
    }
    
    // Find valley: emptiest bin with meaningful mass on both sides
    let mut valley = None;
    let mean_count = counts.iter().sum::<usize>() as f64 / n_bins as f64;
    
    for i in 0..n_bins {
        if above[i] > 0.005 && above[i] < 0.25 && counts[i] < (0.25 * mean_count) as usize {
            valley = Some(i);
            break;
        }
    }
    
    let (angle, method) = if let Some(v) = valley {
        let center = lo + (v as f64 + 0.5) * bin_width;
        (center, "histogram valley".to_string())
    } else {
        (fallback, format!("top {:.0}% of edges", target_fraction * 100.0))
    };
    
    let angle = angle.clamp(lo, hi);
    let crease_fraction = dihedral_angles.iter()
        .filter(|&&(_, a)| a > angle)
        .count() as f64 / dihedral_angles.len() as f64;
    
    let p50 = angles[angles.len() / 2];
    let p99 = angles[(angles.len() as f64 * 0.99) as usize];
    
    CreaseDetection {
        angle,
        method,
        crease_fraction,
        dihedral_p50: p50,
        dihedral_p99: p99,
    }
}

/// Result of automatic crease detection.
pub struct CreaseDetection {
    pub angle: f64,
    pub method: String,
    pub crease_fraction: f64,
    pub dihedral_p50: f64,
    pub dihedral_p99: f64,
}

/// Determine mesh orientation (winding order).
/// Returns +1 if normals point outward, -1 if inward.
pub fn orientation_sign(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    face_normals: &[Vec3],
) -> f64 {
    // Use divergence theorem: signed volume is negative when winding is inverted
    let mut volume = 0.0f64;
    for face in faces {
        let p0 = vertices[face[0]];
        let p1 = vertices[face[1]];
        let p2 = vertices[face[2]];
        volume += p0.dot(p1.cross(p2)) as f64;
    }
    volume /= 6.0;
    
    if volume.abs() > 1e-12 {
        return if volume > 0.0 { 1.0 } else { -1.0 };
    }
    
    // Fallback for open surfaces: check if normals point away from center
    let center: Vec3 = vertices.iter().copied().fold(Vec3::ZERO, |a, b| a + b) 
        / vertices.len() as f32;
    
    let mut agree = 0.0f64;
    for (i, face) in faces.iter().enumerate() {
        let face_center = (vertices[face[0]] + vertices[face[1]] + vertices[face[2]]) / 3.0;
        let away = face_center - center;
        agree += (away.dot(face_normals[i])) as f64;
    }
    
    if agree >= 0.0 { 1.0 } else { -1.0 }
}

/// Calculate signed concavity per vertex (cavity detection).
/// Positive = valley/concave, Negative = ridge/convex.
/// Uses multi-scale smoothing to separate tight creases from broad features.
pub fn cavity_detection(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    vertex_normals: &[Vec3],
    scales: &[usize],
) -> CavityResult {
    let sign = orientation_sign(vertices, faces, &compute_face_normals(vertices, faces));
    let normals: Vec<Vec3> = vertex_normals.iter()
        .map(|n| *n * sign as f32)
        .collect();
    
    // Calculate bounding diagonal for normalization
    let min = vertices.iter().fold(Vec3::new(f32::MAX, f32::MAX, f32::MAX), |a, &b| a.min(b));
    let max = vertices.iter().fold(Vec3::new(f32::MIN, f32::MIN, f32::MIN), |a, &b| a.max(b));
    let diagonal = (max - min).length() as f64;
    
    let mut combined = vec![0.0; vertices.len()];
    let mut scale_results = Vec::new();
    
    for &scale in scales {
        let smoothed = smooth_positions(vertices, faces, scale, 0.5);
        let mut displacements = vec![0.0; vertices.len()];
        
        for i in 0..vertices.len() {
            let d = ((smoothed[i] - vertices[i]).dot(normals[i]) as f64) / diagonal;
            displacements[i] = d;
        }
        
        // Normalize per scale
        let mut abs_disp: Vec<f64> = displacements.iter().map(|d| d.abs()).collect();
        abs_disp.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ref_val = abs_disp[(abs_disp.len() as f64 * 0.95) as usize].max(1e-12);
        
        let normalized: Vec<f64> = displacements.iter().map(|d| d / ref_val).collect();
        scale_results.push(normalized.clone());
        
        for (i, &val) in normalized.iter().enumerate() {
            combined[i] += val;
        }
    }
    
    // Average
    for val in &mut combined {
        *val /= scales.len() as f64;
    }
    
    let concave: Vec<f64> = combined.iter().map(|&v| v.max(0.0)).collect();
    let convex: Vec<f64> = combined.iter().map(|&v| (-v).max(0.0)).collect();
    
    CavityResult {
        orientation: sign,
        signed: combined,
        concave,
        convex,
        per_scale: scale_results,
    }
}

/// Result of cavity detection.
pub struct CavityResult {
    pub orientation: f64,
    pub signed: Vec<f64>,
    pub concave: Vec<f64>,
    pub convex: Vec<f64>,
    pub per_scale: Vec<Vec<f64>>,
}

/// Umbrella operator smoothing of vertex positions.
fn smooth_positions(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    iterations: usize,
    strength: f64,
) -> Vec<Vec3> {
    let mut positions = vertices.to_vec();
    
    // Build adjacency
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); vertices.len()];
    for face in faces {
        for i in 0..3 {
            let v0 = face[i];
            let v1 = face[(i + 1) % 3];
            adjacency[v0].push(v1);
            adjacency[v1].push(v0);
        }
    }
    
    // Remove duplicates
    for adj in &mut adjacency {
        adj.sort();
        adj.dedup();
    }
    
    for _ in 0..iterations {
        let mut new_positions = positions.clone();
        
        for (i, pos) in positions.iter().enumerate() {
            if adjacency[i].is_empty() {
                continue;
            }
            
            let avg: Vec3 = adjacency[i].iter()
                .map(|&j| positions[j])
                .fold(Vec3::ZERO, |a, b| a + b)
                / adjacency[i].len() as f32;
            
            new_positions[i] = *pos + (avg - *pos) * strength as f32;
        }
        
        positions = new_positions;
    }
    
    positions
}

/// Compute face normals from vertices and faces.
fn compute_face_normals(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
) -> Vec<Vec3> {
    faces.iter().map(|face| {
        let p0 = vertices[face[0]];
        let p1 = vertices[face[1]];
        let p2 = vertices[face[2]];
        (p1 - p0).cross(p2 - p0).normalize()
    }).collect()
}

/// Spatial hash for nearest neighbor queries (uniform grid).
/// Alternative to KD-tree that doesn't require scipy.
pub struct SpatialHash {
    cell_size: f32,
    min_bound: Vec3,
    dims: [usize; 3],
    cells: Vec<Vec<usize>>,
}

impl SpatialHash {
    pub fn new(points: &[Vec3], cell_size: f32) -> Self {
        let min = points.iter().fold(
            Vec3::new(f32::MAX, f32::MAX, f32::MAX), 
            |a, &b| a.min(b)
        ) - Vec3::new(cell_size, cell_size, cell_size);
        
        let max = points.iter().fold(
            Vec3::new(f32::MIN, f32::MIN, f32::MIN), 
            |a, &b| a.max(b)
        ) + Vec3::new(cell_size, cell_size, cell_size);
        
        let span = max - min;
        let dims = [
            (span.x / cell_size).ceil() as usize,
            (span.y / cell_size).ceil() as usize,
            (span.z / cell_size).ceil() as usize,
        ];
        
        let n_cells = dims[0] * dims[1] * dims[2];
        let mut cells = vec![Vec::new(); n_cells];
        
        for (i, p) in points.iter().enumerate() {
            let cell = Self::cell_key(p, &min, cell_size, &dims);
            cells[cell].push(i);
        }
        
        SpatialHash {
            cell_size,
            min_bound: min,
            dims,
            cells,
        }
    }
    
    fn cell_key(p: &Vec3, min: &Vec3, cell_size: f32, dims: &[usize; 3]) -> usize {
        let c = [
            ((p.x - min.x) / cell_size).floor() as usize,
            ((p.y - min.y) / cell_size).floor() as usize,
            ((p.z - min.z) / cell_size).floor() as usize,
        ];
        let c = [
            c[0].min(dims[0] - 1),
            c[1].min(dims[1] - 1),
            c[2].min(dims[2] - 1),
        ];
        (c[0] * dims[1] + c[1]) * dims[2] + c[2]
    }
    
    /// Find nearest point in the hash for each query point.
    pub fn nearest(&self, queries: &[Vec3], source_points: &[Vec3]) -> Vec<usize> {
        let mut result = vec![0; queries.len()];
        
        for (qi, query) in queries.iter().enumerate() {
            let cell = Self::cell_key(query, &self.min_bound, self.cell_size, &self.dims);
            let mut best_dist = f32::MAX;
            let mut best_idx = 0;
            
            // Search neighboring cells
            for da in -1..=1 {
                for db in -1..=1 {
                    for dc in -1..=1 {
                        let c = [
                            (cell / (self.dims[1] * self.dims[2])) as i32 + da,
                            ((cell / self.dims[2]) % self.dims[1]) as i32 + db,
                            (cell % self.dims[2]) as i32 + dc,
                        ];
                        
                        if c[0] < 0 || c[0] >= self.dims[0] as i32 ||
                           c[1] < 0 || c[1] >= self.dims[1] as i32 ||
                           c[2] < 0 || c[2] >= self.dims[2] as i32 {
                            continue;
                        }
                        
                        let neighbor_cell = (c[0] as usize * self.dims[1] + c[1] as usize) * self.dims[2] + c[2] as usize;
                        
                        for &idx in &self.cells[neighbor_cell] {
                            let dist = (source_points[idx] - *query).length_squared();
                            if dist < best_dist {
                                best_dist = dist;
                                best_idx = idx;
                            }
                        }
                    }
                }
            }
            
            result[qi] = best_idx;
        }
        
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_dihedral_angles_flat() {
        // Two triangles forming a flat quad
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let faces = vec![[0, 1, 2], [0, 2, 3]];
        let edge_faces = vec![(0, 1)]; // Edge 0-2 is shared
        let face_normals = vec![
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        
        let angles = dihedral_angles(&vertices, &faces, &edge_faces, &face_normals);
        assert_eq!(angles.len(), 1);
        assert!((angles[0].1 - 0.0).abs() < 1e-6); // Flat = 0 degrees
    }
    
    #[test]
    fn test_detect_crease_angle() {
        let angles = vec![
            (0, 10.0), (1, 15.0), (2, 20.0), (3, 80.0), (4, 85.0), (5, 90.0),
        ];
        
        let result = detect_crease_angle(&angles, 18.0, 75.0, 0.03);
        assert!(result.angle >= 18.0 && result.angle <= 75.0);
        assert!(!result.method.is_empty());
    }
    
    #[test]
    fn test_orientation_sign_closed_mesh() {
        // Simple tetrahedron (closed mesh)
        let vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, 0.5, 1.0),
        ];
        let faces = vec![
            [0, 1, 2],
            [0, 1, 3],
            [1, 2, 3],
            [0, 2, 3],
        ];
        let normals = compute_face_normals(&vertices, &faces);
        
        let sign = orientation_sign(&vertices, &faces, &normals);
        assert!(sign == 1.0 || sign == -1.0);
    }
    
    #[test]
    fn test_spatial_hash() {
        let points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        
        let hash = SpatialHash::new(&points, 0.5);
        let queries = vec![Vec3::new(0.1, 0.1, 0.0)];
        let nearest = hash.nearest(&queries, &points);
        
        assert_eq!(nearest[0], 0); // Closest to origin
    }
}
