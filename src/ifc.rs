//! IFC import in pure Rust (`lampiao import file.ifc`): metadata for every product and the geometry of the
//! common representations, written as a Lampião scene (one object per product, with `props`).
//!
//! Metadata: `ifc_class`, `guid`, `name`, `object_type`, `tag`, `predefined_type`, `storey` (spatial
//! containment, following aggregation), `building`, `material`, `type` (type object), `psets` (property sets
//! and quantity sets, `{set: {property: value}}`) and `ifc_id`. Units: the length unit of the project
//! (`IfcSIUnit` with prefix or a conversion-based unit) becomes meters; models far from the origin are recentered
//! and the offset is reported.
//!
//! Geometry (the `Body` representation): extrusions (`IfcExtrudedAreaSolid` with rectangle, circle, ellipse,
//! I/L/T/U shapes, hollow rectangle/circle, arbitrary profiles with voids, composite and derived profiles; curves
//! as polylines, indexed poly curves with arcs, composite curves and trimmed circles), revolutions, swept disks,
//! faceted B-reps, shell/face based surface models, triangulated and polygonal face sets, CSG blocks and
//! cylinders, mapped items, and boolean results (the first operand; differences are not cut). Openings are
//! not cut either: the report counts them, and `--engine ifcconvert` (IfcOpenShell) gives exact geometry.
//! Colors come from `IfcStyledItem` surface styles, then from the material's styled representation, then from
//! a default per class.

use crate::geom::MeshData;
use crate::step21::{File, P};
use anyhow::{Context, Result};
use glam::{DMat4, DVec2, DVec3, Vec2, Vec3};
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

// ------------------------------------------------------------------ IFC class names

/// IFC entity names in their schema casing (STEP files store them upper case).
pub const CLASSES: &[&str] = &[
    "IfcActuator", "IfcAirTerminal", "IfcAirTerminalBox", "IfcAlarm", "IfcAnnotation", "IfcAudioVisualAppliance",
    "IfcBeam", "IfcBeamStandardCase", "IfcBearing", "IfcBoiler", "IfcBuilding", "IfcBuildingElementPart",
    "IfcBuildingElementProxy", "IfcBuildingStorey", "IfcBurner", "IfcCableCarrierFitting", "IfcCableCarrierSegment",
    "IfcCableFitting", "IfcCableSegment", "IfcCaissonFoundation", "IfcChiller", "IfcChimney", "IfcCivilElement",
    "IfcCoil", "IfcColumn", "IfcColumnStandardCase", "IfcCommunicationsAppliance", "IfcCompressor", "IfcCondenser",
    "IfcController", "IfcCooledBeam", "IfcCoolingTower", "IfcCourse", "IfcCovering", "IfcCurtainWall", "IfcDamper",
    "IfcDeepFoundation", "IfcDiscreteAccessory", "IfcDistributionChamberElement", "IfcDistributionControlElement",
    "IfcDistributionElement", "IfcDistributionFlowElement", "IfcDistributionPort", "IfcDoor", "IfcDoorStandardCase",
    "IfcDuctFitting", "IfcDuctSegment", "IfcDuctSilencer", "IfcEarthworksCut", "IfcEarthworksFill",
    "IfcElectricAppliance", "IfcElectricDistributionBoard", "IfcElectricFlowStorageDevice", "IfcElectricGenerator",
    "IfcElectricMotor", "IfcElectricTimeControl", "IfcElementAssembly", "IfcElementComponent", "IfcEnergyConversionDevice",
    "IfcEngine", "IfcEvaporativeCooler", "IfcEvaporator", "IfcFacility", "IfcFan", "IfcFastener", "IfcFilter",
    "IfcFireSuppressionTerminal", "IfcFlowController", "IfcFlowFitting", "IfcFlowInstrument", "IfcFlowMeter",
    "IfcFlowMovingDevice", "IfcFlowSegment", "IfcFlowStorageDevice", "IfcFlowTerminal", "IfcFlowTreatmentDevice",
    "IfcFooting", "IfcFurnishingElement", "IfcFurniture", "IfcGeographicElement", "IfcGrid", "IfcHeatExchanger",
    "IfcHumidifier", "IfcInterceptor", "IfcJunctionBox", "IfcKerb", "IfcLamp", "IfcLightFixture", "IfcMarineFacility",
    "IfcMechanicalFastener", "IfcMedicalDevice", "IfcMember", "IfcMemberStandardCase", "IfcMotorConnection",
    "IfcOpeningElement", "IfcOpeningStandardCase", "IfcOutlet", "IfcPavement", "IfcPile", "IfcPipeFitting",
    "IfcPipeSegment", "IfcPlate", "IfcPlateStandardCase", "IfcProtectiveDevice", "IfcProtectiveDeviceTrippingUnit",
    "IfcProxy", "IfcPump", "IfcRail", "IfcRailing", "IfcRamp", "IfcRampFlight", "IfcReinforcedSoil",
    "IfcReinforcingBar", "IfcReinforcingElement", "IfcReinforcingMesh", "IfcRoad", "IfcRoof", "IfcSanitaryTerminal",
    "IfcSensor", "IfcShadingDevice", "IfcSign", "IfcSignal", "IfcSite", "IfcSlab", "IfcSlabElementedCase",
    "IfcSlabStandardCase", "IfcSolarDevice", "IfcSpace", "IfcSpaceHeater", "IfcStackTerminal", "IfcStair",
    "IfcStairFlight", "IfcSwitchingDevice", "IfcSystemFurnitureElement", "IfcTank", "IfcTendon", "IfcTendonAnchor",
    "IfcTransformer", "IfcTransportElement", "IfcTubeBundle", "IfcUnitaryControlElement", "IfcUnitaryEquipment",
    "IfcValve", "IfcVibrationIsolator", "IfcVirtualElement", "IfcVoidingFeature", "IfcWall", "IfcWallElementedCase",
    "IfcWallStandardCase", "IfcWasteTerminal", "IfcWindow", "IfcWindowStandardCase", "IfcBridge", "IfcBridgePart",
    "IfcAlignment", "IfcTrackElement", "IfcBorehole", "IfcGeomodel", "IfcGeoslice", "IfcSpatialZone", "IfcExternalSpatialElement",
];

/// `IFCWALLSTANDARDCASE` → `IfcWallStandardCase` (unknown names keep a readable `Ifc` + lower-case form).
pub fn class_name(upper: &str) -> String {
    CLASSES
        .iter()
        .find(|c| c.eq_ignore_ascii_case(upper))
        .map(|c| c.to_string())
        .unwrap_or_else(|| {
            let rest = upper.strip_prefix("IFC").unwrap_or(upper).to_ascii_lowercase();
            let mut s = String::from("Ifc");
            let mut cs = rest.chars();
            if let Some(f) = cs.next() {
                s.push(f.to_ascii_uppercase());
                s.extend(cs);
            }
            s
        })
}

fn default_color(class: &str) -> ([f32; 3], f32) {
    let c = class.to_ascii_lowercase();
    let rgb = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    if c.contains("window") || c.contains("curtainwall") || c.contains("plate") {
        (rgb(170, 200, 220), 0.6)
    } else if c.contains("door") {
        (rgb(150, 110, 75), 0.0)
    } else if c.contains("slab") || c.contains("footing") || c.contains("pile") {
        (rgb(170, 170, 165), 0.0)
    } else if c.contains("roof") {
        (rgb(150, 75, 60), 0.0)
    } else if c.contains("beam") || c.contains("column") || c.contains("member") {
        (rgb(150, 155, 165), 0.0)
    } else if c.contains("stair") || c.contains("ramp") || c.contains("railing") {
        (rgb(185, 180, 170), 0.0)
    } else if c.contains("duct") || c.contains("pipe") || c.contains("cable") || c.contains("flow") {
        (rgb(120, 160, 190), 0.0)
    } else if c.contains("furni") {
        (rgb(190, 160, 120), 0.0)
    } else if c.contains("space") {
        (rgb(120, 200, 140), 0.8)
    } else if c.contains("site") || c.contains("geographic") {
        (rgb(120, 140, 95), 0.0)
    } else {
        (rgb(220, 218, 212), 0.0)
    }
}

// ------------------------------------------------------------------ polygon triangulation (with holes)

fn signed_area(p: &[DVec2]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i].perp_dot(p[(i + 1) % n])).sum::<f64>() * 0.5
}

fn clean_ring(p: &[DVec2]) -> Vec<DVec2> {
    let mut out: Vec<DVec2> = Vec::with_capacity(p.len());
    for q in p {
        if out.last().map(|l: &DVec2| l.distance_squared(*q) > 1e-18).unwrap_or(true) {
            out.push(*q);
        }
    }
    while out.len() > 1 && out[0].distance_squared(*out.last().unwrap()) <= 1e-18 {
        out.pop();
    }
    out
}

fn seg_cross(a: DVec2, b: DVec2, c: DVec2, d: DVec2) -> bool {
    let o = |p: DVec2, q: DVec2, r: DVec2| (q - p).perp_dot(r - p);
    let (d1, d2, d3, d4) = (o(c, d, a), o(c, d, b), o(a, b, c), o(a, b, d));
    ((d1 > 1e-12 && d2 < -1e-12) || (d1 < -1e-12 && d2 > 1e-12)) && ((d3 > 1e-12 && d4 < -1e-12) || (d3 < -1e-12 && d4 > 1e-12))
}

fn in_tri(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let d1 = (b - a).perp_dot(p - a);
    let d2 = (c - b).perp_dot(p - b);
    let d3 = (a - c).perp_dot(p - c);
    d1 >= -1e-12 && d2 >= -1e-12 && d3 >= -1e-12
}

/// Triangulates a polygon with holes: holes are bridged into the outer ring, then ear clipping.
/// Returns the merged points and the triangles (CCW).
pub fn triangulate(outer: &[DVec2], holes: &[Vec<DVec2>]) -> (Vec<DVec2>, Vec<[u32; 3]>) {
    let mut ring = clean_ring(outer);
    if ring.len() < 3 {
        return (ring, vec![]);
    }
    if signed_area(&ring) < 0.0 {
        ring.reverse();
    }
    let mut hs: Vec<Vec<DVec2>> = holes
        .iter()
        .map(|h| {
            let mut h = clean_ring(h);
            if signed_area(&h) > 0.0 {
                h.reverse();
            }
            h
        })
        .filter(|h| h.len() >= 3)
        .collect();
    hs.sort_by(|a, b| {
        let mx = |h: &Vec<DVec2>| h.iter().map(|p| p.x).fold(f64::MIN, f64::max);
        mx(b).total_cmp(&mx(a))
    });
    for (hi, h) in hs.iter().enumerate() {
        let m = (0..h.len()).max_by(|&i, &j| h[i].x.total_cmp(&h[j].x)).unwrap();
        let hp = h[m];
        // closest ring vertex whose bridge crosses no edge of the ring or of the remaining holes
        let mut order: Vec<usize> = (0..ring.len()).collect();
        order.sort_by(|&i, &j| ring[i].distance_squared(hp).total_cmp(&ring[j].distance_squared(hp)));
        let ok = |k: usize| -> bool {
            let q = ring[k];
            let n = ring.len();
            for i in 0..n {
                if seg_cross(hp, q, ring[i], ring[(i + 1) % n]) {
                    return false;
                }
            }
            for other in hs.iter().skip(hi) {
                let n = other.len();
                for i in 0..n {
                    if seg_cross(hp, q, other[i], other[(i + 1) % n]) {
                        return false;
                    }
                }
            }
            true
        };
        let k = order.iter().copied().find(|&k| ok(k)).unwrap_or(order[0]);
        let mut merged = Vec::with_capacity(ring.len() + h.len() + 2);
        merged.extend_from_slice(&ring[..=k]);
        for t in 0..=h.len() {
            merged.push(h[(m + t) % h.len()]);
        }
        merged.extend_from_slice(&ring[k..]);
        ring = merged;
    }
    let n = ring.len();
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    if n > 3000 {
        for i in 1..n - 1 {
            tris.push([0, i as u32, (i + 1) as u32]);
        }
        return (ring, tris);
    }
    let mut guard = 0usize;
    while idx.len() > 3 && guard < n * n {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for i in 0..m {
            let (ia, ib, ic) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (a, b, c) = (ring[ia], ring[ib], ring[ic]);
            if (b - a).perp_dot(c - b) <= 1e-14 {
                continue;
            }
            let blocked = idx.iter().any(|&j| {
                j != ia && j != ib && j != ic && {
                    let p = ring[j];
                    p.distance_squared(a) > 1e-18 && p.distance_squared(b) > 1e-18 && p.distance_squared(c) > 1e-18 && in_tri(p, a, b, c)
                }
            });
            if !blocked {
                tris.push([ia as u32, ib as u32, ic as u32]);
                idx.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // degenerate remainder: drop a collinear vertex, or fan the rest
            if let Some(i) = (0..idx.len()).find(|&i| {
                let m = idx.len();
                let (a, b, c) = (ring[idx[(i + m - 1) % m]], ring[idx[i]], ring[idx[(i + 1) % m]]);
                (b - a).perp_dot(c - b).abs() <= 1e-14
            }) {
                idx.remove(i);
            } else {
                for i in 1..idx.len() - 1 {
                    tris.push([idx[0] as u32, idx[i] as u32, idx[i + 1] as u32]);
                }
                idx.clear();
            }
        }
    }
    if idx.len() == 3 {
        let (a, b, c) = (ring[idx[0]], ring[idx[1]], ring[idx[2]]);
        if (b - a).perp_dot(c - b).abs() > 1e-14 {
            tris.push([idx[0] as u32, idx[1] as u32, idx[2] as u32]);
        }
    }
    (ring, tris)
}

// ------------------------------------------------------------------ mesh accumulation

#[derive(Default, Clone)]
pub struct Soup {
    pub pos: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
}

impl Soup {
    fn tri(&mut self, a: DVec3, b: DVec3, c: DVec3) {
        let n = self.pos.len() as u32;
        self.pos.extend([a, b, c]);
        self.tris.push([n, n + 1, n + 2]);
    }
    /// A planar polygon (outer + holes) in 3D, triangulated in its own plane, facing `normal` (or its Newell normal).
    fn polygon(&mut self, outer: &[DVec3], holes: &[Vec<DVec3>], normal: Option<DVec3>) {
        if outer.len() < 3 {
            return;
        }
        let mut nrm = DVec3::ZERO;
        for i in 0..outer.len() {
            let (a, b) = (outer[i], outer[(i + 1) % outer.len()]);
            nrm += DVec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
        }
        let nrm = match normal {
            Some(n) => n.normalize_or_zero(),
            None => nrm.normalize_or_zero(),
        };
        if nrm == DVec3::ZERO {
            return;
        }
        let u = if nrm.x.abs() < 0.9 { DVec3::X.cross(nrm).normalize() } else { DVec3::Y.cross(nrm).normalize() };
        let v = nrm.cross(u);
        let o = outer[0];
        let to2 = |p: &DVec3| DVec2::new((*p - o).dot(u), (*p - o).dot(v));
        let o2: Vec<DVec2> = outer.iter().map(to2).collect();
        let h2: Vec<Vec<DVec2>> = holes.iter().map(|h| h.iter().map(to2).collect()).collect();
        let (pts, tris) = triangulate(&o2, &h2);
        let base = self.pos.len() as u32;
        self.pos.extend(pts.iter().map(|p| o + u * p.x + v * p.y));
        self.tris.extend(tris.iter().map(|t| [base + t[0], base + t[1], base + t[2]]));
    }
    fn transform(&mut self, m: &DMat4) {
        for p in &mut self.pos {
            *p = m.transform_point3(*p);
        }
        if m.determinant() < 0.0 {
            for t in &mut self.tris {
                t.swap(1, 2);
            }
        }
    }
    fn append(&mut self, o: &Soup) {
        let base = self.pos.len() as u32;
        self.pos.extend_from_slice(&o.pos);
        self.tris.extend(o.tris.iter().map(|t| [base + t[0], base + t[1], base + t[2]]));
    }
}

/// Flat-shaded mesh (vertices split per triangle, so normals are exact face normals).
pub fn soup_to_mesh(s: &Soup, offset: DVec3) -> MeshData {
    let mut md = MeshData::default();
    for t in &s.tris {
        let p: Vec<Vec3> = t.iter().map(|&i| (s.pos[i as usize] - offset).as_vec3()).collect();
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        for q in &p {
            md.push_vertex(*q, n, Vec2::new(q.x + q.z, q.y + q.z));
        }
        let k = md.v.len() as u32;
        md.i.extend([k - 3, k - 2, k - 1]);
    }
    md
}

/// Binary raw mesh as `Prim::Raw` reads it: u32 nv, u32 ni, nv×(pos3, nrm3, uv2), ni×u32.
pub fn raw_bytes(md: &MeshData) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + md.v.len() * 32 + md.i.len() * 4);
    b.extend((md.v.len() as u32).to_le_bytes());
    b.extend((md.i.len() as u32).to_le_bytes());
    for v in &md.v {
        for x in v.pos.iter().chain(v.nrm.iter()).chain(v.uv.iter()) {
            b.extend(x.to_le_bytes());
        }
    }
    for i in &md.i {
        b.extend(i.to_le_bytes());
    }
    b
}

// ------------------------------------------------------------------ geometry from IFC entities

struct Geo<'a> {
    f: &'a File,
    /// meters per model length unit
    len: f64,
    /// radians per model plane angle unit
    ang: f64,
    place_cache: RefCell<HashMap<u32, DMat4>>,
    warns: RefCell<BTreeMap<String, usize>>,
    /// representation item → style (palette index)
    styles: HashMap<u32, usize>,
}

impl<'a> Geo<'a> {
    fn warn(&self, w: &str) {
        *self.warns.borrow_mut().entry(w.to_string()).or_insert(0) += 1;
    }
    fn num(&self, p: &P) -> f64 {
        p.as_f64().unwrap_or(0.0)
    }
    fn coords(&self, p: &P) -> DVec3 {
        let c: Vec<f64> = p.as_list().iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
        DVec3::new(*c.first().unwrap_or(&0.0), *c.get(1).unwrap_or(&0.0), *c.get(2).unwrap_or(&0.0))
    }
    fn point(&self, p: &P) -> DVec3 {
        match self.f.deref(p) {
            Some(e) if e.ty == "IFCCARTESIANPOINT" => self.coords(e.arg(0)) * self.len,
            _ => DVec3::ZERO,
        }
    }
    fn dir(&self, p: &P, default: DVec3) -> DVec3 {
        match self.f.deref(p) {
            Some(e) if e.ty == "IFCDIRECTION" => {
                let d = self.coords(e.arg(0));
                if d.length_squared() > 1e-20 { d.normalize() } else { default }
            }
            _ => default,
        }
    }
    /// IfcAxis2Placement3D / 2D as a matrix.
    fn axis(&self, p: &P) -> DMat4 {
        let Some(e) = self.f.deref(p) else { return DMat4::IDENTITY };
        match e.ty.as_str() {
            "IFCAXIS2PLACEMENT3D" => {
                let o = self.point(e.arg(0));
                let z = self.dir(e.arg(1), DVec3::Z);
                let xr = self.dir(e.arg(2), if z.x.abs() > 0.9 { DVec3::Y } else { DVec3::X });
                let mut x = xr - z * xr.dot(z);
                if x.length_squared() < 1e-12 {
                    x = if z.x.abs() < 0.9 { DVec3::X.cross(z) } else { DVec3::Y.cross(z) };
                }
                let x = x.normalize();
                let y = z.cross(x);
                DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), o.extend(1.0))
            }
            "IFCAXIS2PLACEMENT2D" => {
                let o = self.point(e.arg(0));
                let x = self.dir(e.arg(1), DVec3::X);
                let x = DVec3::new(x.x, x.y, 0.0).normalize_or_zero();
                let x = if x == DVec3::ZERO { DVec3::X } else { x };
                let y = DVec3::Z.cross(x);
                DMat4::from_cols(x.extend(0.0), y.extend(0.0), DVec3::Z.extend(0.0), o.extend(1.0))
            }
            "IFCAXIS1PLACEMENT" => {
                let o = self.point(e.arg(0));
                let z = self.dir(e.arg(1), DVec3::Z);
                let x = if z.x.abs() < 0.9 { DVec3::X.cross(z).normalize() } else { DVec3::Y.cross(z).normalize() };
                DMat4::from_cols(x.extend(0.0), z.cross(x).extend(0.0), z.extend(0.0), o.extend(1.0))
            }
            _ => DMat4::IDENTITY,
        }
    }
    fn placement(&self, p: &P) -> DMat4 {
        let Some(id) = p.as_ref() else { return DMat4::IDENTITY };
        if let Some(m) = self.place_cache.borrow().get(&id) {
            return *m;
        }
        let m = match self.f.get(id) {
            Some(e) if e.ty == "IFCLOCALPLACEMENT" => self.placement(e.arg(0)) * self.axis(e.arg(1)),
            Some(e) if e.ty == "IFCLINEARPLACEMENT" || e.ty == "IFCGRIDPLACEMENT" => {
                self.warn("placement_unsupported");
                DMat4::IDENTITY
            }
            _ => DMat4::IDENTITY,
        };
        self.place_cache.borrow_mut().insert(id, m);
        m
    }
    /// IfcCartesianTransformationOperator (2D/3D, uniform or not).
    fn operator(&self, p: &P) -> DMat4 {
        let Some(e) = self.f.deref(p) else { return DMat4::IDENTITY };
        let three = e.ty.contains("3D");
        let x = self.dir(e.arg(0), DVec3::X);
        let yd = self.dir(e.arg(1), DVec3::Y);
        let o = self.point(e.arg(2));
        let s = e.arg(3).as_f64().unwrap_or(1.0);
        let (z, s2, s3) = if three {
            let z = self.dir(e.arg(4), x.cross(yd).normalize_or_zero());
            let nonuni = e.ty.contains("NONUNIFORM");
            (
                if z == DVec3::ZERO { DVec3::Z } else { z },
                if nonuni { e.arg(5).as_f64().unwrap_or(s) } else { s },
                if nonuni { e.arg(6).as_f64().unwrap_or(s) } else { s },
            )
        } else {
            let nonuni = e.ty.contains("NONUNIFORM");
            (DVec3::Z, if nonuni { e.arg(4).as_f64().unwrap_or(s) } else { s }, 1.0)
        };
        let x = (x - z * x.dot(z)).normalize_or_zero();
        let x = if x == DVec3::ZERO { DVec3::X } else { x };
        let y = z.cross(x);
        DMat4::from_cols((x * s).extend(0.0), (y * s2).extend(0.0), (z * s3).extend(0.0), o.extend(1.0))
    }

    /// Points of a curve (polyline, indexed poly curve, composite, circle, trimmed circle/ellipse).
    fn curve(&self, p: &P) -> Vec<DVec3> {
        let Some(e) = self.f.deref(p) else { return vec![] };
        match e.ty.as_str() {
            "IFCPOLYLINE" => e.arg(0).as_list().iter().map(|q| self.point(q)).collect(),
            "IFCINDEXEDPOLYCURVE" => {
                let Some(pl) = self.f.deref(e.arg(0)) else { return vec![] };
                let pts: Vec<DVec3> = pl.arg(0).as_list().iter().map(|c| self.coords(c) * self.len).collect();
                let at = |i: &P| -> Option<DVec3> { i.as_f64().and_then(|k| pts.get(k as usize - 1).copied()) };
                let segs = e.arg(1).as_list();
                if segs.is_empty() {
                    return pts;
                }
                let mut out: Vec<DVec3> = Vec::new();
                for s in segs {
                    if let P::Typed(kind, inner) = s {
                        let ids: Vec<DVec3> = inner.as_list().iter().filter_map(at).collect();
                        if kind == "IFCARCINDEX" && ids.len() == 3 {
                            out.extend(arc3(ids[0], ids[1], ids[2], 12));
                        } else {
                            out.extend(ids);
                        }
                    }
                }
                out
            }
            "IFCCOMPOSITECURVE" | "IFCCOMPOSITECURVEONSURFACE" => {
                let mut out: Vec<DVec3> = Vec::new();
                for s in e.arg(0).as_list() {
                    let Some(seg) = self.f.deref(s) else { continue };
                    let (curve, same) = match seg.ty.as_str() {
                        "IFCCOMPOSITECURVESEGMENT" | "IFCREPARAMETRISEDCOMPOSITECURVESEGMENT" => (seg.arg(2), seg.arg(1).as_enum() != Some("F")),
                        _ => {
                            self.warn("curve_segment_unsupported");
                            continue;
                        }
                    };
                    let mut c = self.curve(curve);
                    if !same {
                        c.reverse();
                    }
                    out.extend(c);
                }
                out
            }
            "IFCCIRCLE" => {
                let m = self.axis(e.arg(0));
                let r = self.num(e.arg(1)) * self.len;
                (0..32).map(|k| {
                    let t = k as f64 / 32.0 * std::f64::consts::TAU;
                    m.transform_point3(DVec3::new(r * t.cos(), r * t.sin(), 0.0))
                }).collect()
            }
            "IFCELLIPSE" => {
                let m = self.axis(e.arg(0));
                let (a, b) = (self.num(e.arg(1)) * self.len, self.num(e.arg(2)) * self.len);
                (0..32).map(|k| {
                    let t = k as f64 / 32.0 * std::f64::consts::TAU;
                    m.transform_point3(DVec3::new(a * t.cos(), b * t.sin(), 0.0))
                }).collect()
            }
            "IFCTRIMMEDCURVE" => {
                let Some(basis) = self.f.deref(e.arg(0)) else { return vec![] };
                let sense = e.arg(3).as_enum() != Some("F");
                let param = |t: &P| -> Option<f64> {
                    t.as_list().iter().find_map(|x| match x {
                        P::Typed(k, v) if k == "IFCPARAMETERVALUE" => v.as_f64(),
                        _ => None,
                    })
                };
                let cart = |t: &P| -> Option<DVec3> { t.as_list().iter().find_map(|x| x.as_ref().map(|_| self.point(x))) };
                match basis.ty.as_str() {
                    "IFCCIRCLE" | "IFCELLIPSE" => {
                        let m = self.axis(basis.arg(0));
                        let (ra, rb) = if basis.ty == "IFCCIRCLE" {
                            let r = self.num(basis.arg(1)) * self.len;
                            (r, r)
                        } else {
                            (self.num(basis.arg(1)) * self.len, self.num(basis.arg(2)) * self.len)
                        };
                        let inv = m.inverse();
                        let angle_of = |t: &P| -> f64 {
                            if let Some(pv) = param(t) {
                                pv * self.ang
                            } else if let Some(c) = cart(t) {
                                let l = inv.transform_point3(c);
                                (l.y / rb.max(1e-12)).atan2(l.x / ra.max(1e-12))
                            } else {
                                0.0
                            }
                        };
                        let (mut t0, mut t1) = (angle_of(e.arg(1)), angle_of(e.arg(2)));
                        if sense {
                            while t1 <= t0 {
                                t1 += std::f64::consts::TAU;
                            }
                        } else {
                            while t0 <= t1 {
                                t0 += std::f64::consts::TAU;
                            }
                        }
                        let n = (((t1 - t0).abs() / std::f64::consts::TAU * 32.0).ceil() as usize).max(2);
                        (0..=n)
                            .map(|k| {
                                let t = t0 + (t1 - t0) * k as f64 / n as f64;
                                m.transform_point3(DVec3::new(ra * t.cos(), rb * t.sin(), 0.0))
                            })
                            .collect()
                    }
                    "IFCLINE" | "IFCPOLYLINE" => {
                        let a = cart(e.arg(1));
                        let b = cart(e.arg(2));
                        match (a, b) {
                            (Some(a), Some(b)) => if sense { vec![a, b] } else { vec![b, a] },
                            _ => self.curve(e.arg(0)),
                        }
                    }
                    _ => {
                        self.warn("trimmed_curve_basis_unsupported");
                        vec![]
                    }
                }
            }
            "IFCLINE" => vec![],
            t => {
                self.warn(&format!("curve_unsupported:{t}"));
                vec![]
            }
        }
    }

    /// A profile as (outer, holes) rings in its 2D plane (meters).
    fn profile(&self, p: &P) -> Vec<(Vec<DVec2>, Vec<Vec<DVec2>>)> {
        let Some(e) = self.f.deref(p) else { return vec![] };
        let flat = |pts: Vec<DVec3>| -> Vec<DVec2> { pts.into_iter().map(|q| q.truncate()).collect() };
        let pos = |i: usize| self.axis(e.arg(i));
        let place = |m: DMat4, ring: Vec<DVec2>| -> Vec<DVec2> { ring.into_iter().map(|q| m.transform_point3(q.extend(0.0)).truncate()).collect() };
        let d = |i: usize| self.num(e.arg(i)) * self.len;
        let rect = |w: f64, h: f64| vec![DVec2::new(-w / 2.0, -h / 2.0), DVec2::new(w / 2.0, -h / 2.0), DVec2::new(w / 2.0, h / 2.0), DVec2::new(-w / 2.0, h / 2.0)];
        let circle = |r: f64, ry: f64| -> Vec<DVec2> {
            (0..32).map(|k| {
                let t = k as f64 / 32.0 * std::f64::consts::TAU;
                DVec2::new(r * t.cos(), ry * t.sin())
            }).collect()
        };
        match e.ty.as_str() {
            "IFCRECTANGLEPROFILEDEF" | "IFCROUNDEDRECTANGLEPROFILEDEF" => vec![(place(pos(2), rect(d(3), d(4))), vec![])],
            "IFCRECTANGLEHOLLOWPROFILEDEF" => {
                let (w, h, t) = (d(3), d(4), d(5));
                vec![(place(pos(2), rect(w, h)), vec![place(pos(2), rect(w - 2.0 * t, h - 2.0 * t))])]
            }
            "IFCCIRCLEPROFILEDEF" => vec![(place(pos(2), circle(d(3), d(3))), vec![])],
            "IFCCIRCLEHOLLOWPROFILEDEF" => {
                let (r, t) = (d(3), d(4));
                vec![(place(pos(2), circle(r, r)), vec![place(pos(2), circle(r - t, r - t))])]
            }
            "IFCELLIPSEPROFILEDEF" => vec![(place(pos(2), circle(d(3), d(4))), vec![])],
            "IFCISHAPEPROFILEDEF" | "IFCASYMMETRICISHAPEPROFILEDEF" => {
                let (w, h, tw, tf) = (d(3), d(4), d(5), d(6));
                let (x, y) = (w / 2.0, h / 2.0);
                let ring = vec![
                    DVec2::new(-x, -y), DVec2::new(x, -y), DVec2::new(x, -y + tf), DVec2::new(tw / 2.0, -y + tf),
                    DVec2::new(tw / 2.0, y - tf), DVec2::new(x, y - tf), DVec2::new(x, y), DVec2::new(-x, y),
                    DVec2::new(-x, y - tf), DVec2::new(-tw / 2.0, y - tf), DVec2::new(-tw / 2.0, -y + tf), DVec2::new(-x, -y + tf),
                ];
                vec![(place(pos(2), ring), vec![])]
            }
            "IFCLSHAPEPROFILEDEF" => {
                let (h, w, t) = (d(3), if e.arg(4).as_f64().is_some() { d(4) } else { d(3) }, d(5));
                let (x, y) = (w / 2.0, h / 2.0);
                let ring = vec![DVec2::new(-x, -y), DVec2::new(x, -y), DVec2::new(x, -y + t), DVec2::new(-x + t, -y + t), DVec2::new(-x + t, y), DVec2::new(-x, y)];
                vec![(place(pos(2), ring), vec![])]
            }
            "IFCTSHAPEPROFILEDEF" => {
                let (h, w, tw, tf) = (d(3), d(4), d(5), d(6));
                let (x, y) = (w / 2.0, h / 2.0);
                let ring = vec![
                    DVec2::new(-tw / 2.0, -y), DVec2::new(tw / 2.0, -y), DVec2::new(tw / 2.0, y - tf), DVec2::new(x, y - tf),
                    DVec2::new(x, y), DVec2::new(-x, y), DVec2::new(-x, y - tf), DVec2::new(-tw / 2.0, y - tf),
                ];
                vec![(place(pos(2), ring), vec![])]
            }
            "IFCUSHAPEPROFILEDEF" | "IFCCSHAPEPROFILEDEF" => {
                let (h, w, tw, tf) = (d(3), d(4), d(5), if e.ty == "IFCCSHAPEPROFILEDEF" { d(5) } else { d(6) });
                let (x, y) = (w / 2.0, h / 2.0);
                let ring = vec![
                    DVec2::new(-x, -y), DVec2::new(x, -y), DVec2::new(x, -y + tf), DVec2::new(-x + tw, -y + tf),
                    DVec2::new(-x + tw, y - tf), DVec2::new(x, y - tf), DVec2::new(x, y), DVec2::new(-x, y),
                ];
                vec![(place(pos(2), ring), vec![])]
            }
            "IFCZSHAPEPROFILEDEF" => {
                let (h, w, tw, tf) = (d(3), d(4), d(5), d(6));
                let y = h / 2.0;
                let ring = vec![
                    DVec2::new(-tw / 2.0 - (w - tw), -y), DVec2::new(tw / 2.0, -y), DVec2::new(tw / 2.0, y - tf), DVec2::new(tw / 2.0 + (w - tw), y - tf),
                    DVec2::new(tw / 2.0 + (w - tw), y), DVec2::new(-tw / 2.0, y), DVec2::new(-tw / 2.0, -y + tf), DVec2::new(-tw / 2.0 - (w - tw), -y + tf),
                ];
                vec![(place(pos(2), ring), vec![])]
            }
            "IFCARBITRARYCLOSEDPROFILEDEF" => vec![(flat(self.curve(e.arg(2))), vec![])],
            "IFCARBITRARYPROFILEDEFWITHVOIDS" => {
                let holes = e.arg(3).as_list().iter().map(|c| flat(self.curve(c))).collect();
                vec![(flat(self.curve(e.arg(2))), holes)]
            }
            "IFCCOMPOSITEPROFILEDEF" => e.arg(2).as_list().iter().flat_map(|q| self.profile(q)).collect(),
            "IFCDERIVEDPROFILEDEF" => {
                let m = self.operator(e.arg(3));
                self.profile(e.arg(2)).into_iter().map(|(o, hs)| (place(m, o), hs.into_iter().map(|h| place(m, h)).collect())).collect()
            }
            "IFCMIRROREDPROFILEDEF" => {
                let m = DMat4::from_scale(DVec3::new(-1.0, 1.0, 1.0));
                self.profile(e.arg(2)).into_iter().map(|(o, hs)| (place(m, o), hs.into_iter().map(|h| place(m, h)).collect())).collect()
            }
            t => {
                self.warn(&format!("profile_unsupported:{t}"));
                vec![]
            }
        }
    }

    fn extrude(&self, prof: &[(Vec<DVec2>, Vec<Vec<DVec2>>)], dir: DVec3, depth: f64, out: &mut Soup) {
        let off = dir * depth;
        for (o, hs) in prof {
            let mut ring = clean_ring(o);
            if ring.len() < 3 {
                continue;
            }
            if signed_area(&ring) < 0.0 {
                ring.reverse();
            }
            let up = dir.z * depth >= 0.0;
            let (pts, tris) = triangulate(&ring, hs);
            let base = out.pos.len() as u32;
            out.pos.extend(pts.iter().map(|p| p.extend(0.0)));
            out.tris.extend(tris.iter().map(|t| if up { [base + t[0], base + t[2], base + t[1]] } else { [base + t[0], base + t[1], base + t[2]] }));
            let base = out.pos.len() as u32;
            out.pos.extend(pts.iter().map(|p| p.extend(0.0) + off));
            out.tris.extend(tris.iter().map(|t| if up { [base + t[0], base + t[1], base + t[2]] } else { [base + t[0], base + t[2], base + t[1]] }));
            let mut rings = vec![ring];
            rings.extend(hs.iter().map(|h| {
                let mut h = clean_ring(h);
                if signed_area(&h) > 0.0 {
                    h.reverse();
                }
                h
            }));
            for r in rings.iter().filter(|r| r.len() >= 2) {
                for i in 0..r.len() {
                    let (a, b) = (r[i].extend(0.0), r[(i + 1) % r.len()].extend(0.0));
                    if up {
                        out.tri(a, b, b + off);
                        out.tri(a, b + off, a + off);
                    } else {
                        out.tri(a, b + off, b);
                        out.tri(a, a + off, b + off);
                    }
                }
            }
        }
    }

    fn faces(&self, list: &P, out: &mut Soup) {
        for fp in list.as_list() {
            let Some(face) = self.f.deref(fp) else { continue };
            let mut outer: Option<Vec<DVec3>> = None;
            let mut holes = Vec::new();
            for bp in face.arg(0).as_list() {
                let Some(b) = self.f.deref(bp) else { continue };
                let Some(lp) = self.f.deref(b.arg(0)) else { continue };
                if lp.ty != "IFCPOLYLOOP" {
                    self.warn("face_bound_unsupported");
                    continue;
                }
                let mut pts: Vec<DVec3> = lp.arg(0).as_list().iter().map(|q| self.point(q)).collect();
                if b.arg(1).as_enum() == Some("F") {
                    pts.reverse();
                }
                if b.ty == "IFCFACEOUTERBOUND" && outer.is_none() {
                    outer = Some(pts);
                } else {
                    holes.push(pts);
                }
            }
            let outer = match outer {
                Some(o) => o,
                None if !holes.is_empty() => holes.remove(0),
                None => continue,
            };
            out.polygon(&outer, &holes, None);
        }
    }

    fn point_list(&self, p: &P) -> Vec<DVec3> {
        self.f.deref(p).map(|e| e.arg(0).as_list().iter().map(|c| self.coords(c) * self.len).collect()).unwrap_or_default()
    }

    /// One representation item into `parts` (by style), transformed by `xf`.
    fn item(&self, id: u32, xf: DMat4, style: Option<usize>, parts: &mut Vec<(Option<usize>, Soup)>, depth: usize) {
        if depth > 32 {
            return;
        }
        let Some(e) = self.f.get(id) else { return };
        let style = self.styles.get(&id).copied().or(style);
        let mut s = Soup::default();
        match e.ty.as_str() {
            "IFCEXTRUDEDAREASOLID" | "IFCEXTRUDEDAREASOLIDTAPERED" => {
                let prof = self.profile(e.arg(0));
                let pos = self.axis(e.arg(1));
                let dir = self.dir(e.arg(2), DVec3::Z);
                self.extrude(&prof, dir, self.num(e.arg(3)) * self.len, &mut s);
                s.transform(&pos);
            }
            "IFCREVOLVEDAREASOLID" => {
                let prof = self.profile(e.arg(0));
                let pos = self.axis(e.arg(1));
                let ax = self.f.deref(e.arg(2));
                let (o, a) = ax.map(|x| (self.point(x.arg(0)), self.dir(x.arg(1), DVec3::Y))).unwrap_or((DVec3::ZERO, DVec3::Y));
                let mut angle = self.num(e.arg(3)) * self.ang;
                if angle.abs() < 1e-9 {
                    angle = std::f64::consts::TAU;
                }
                let n = ((angle.abs() / std::f64::consts::TAU * 32.0).ceil() as usize).max(3);
                for (ring, _) in &prof {
                    let ring = clean_ring(ring);
                    for k in 0..n {
                        let r0 = DMat4::from_axis_angle(a, angle * k as f64 / n as f64);
                        let r1 = DMat4::from_axis_angle(a, angle * (k + 1) as f64 / n as f64);
                        for i in 0..ring.len() {
                            let (p, q) = (ring[i].extend(0.0) - o, ring[(i + 1) % ring.len()].extend(0.0) - o);
                            let (a0, b0, a1, b1) = (r0.transform_point3(p) + o, r0.transform_point3(q) + o, r1.transform_point3(p) + o, r1.transform_point3(q) + o);
                            s.tri(a0, b0, b1);
                            s.tri(a0, b1, a1);
                        }
                    }
                    if angle.abs() < std::f64::consts::TAU - 1e-6 {
                        let cap0: Vec<DVec3> = ring.iter().map(|p| p.extend(0.0)).collect();
                        let r = DMat4::from_axis_angle(a, angle);
                        let cap1: Vec<DVec3> = ring.iter().map(|p| r.transform_point3(p.extend(0.0) - o) + o).collect();
                        let mut c0 = cap0.clone();
                        c0.reverse();
                        s.polygon(&c0, &[], None);
                        s.polygon(&cap1, &[], None);
                    }
                }
                s.transform(&pos);
            }
            "IFCSWEPTDISKSOLID" | "IFCSWEPTDISKSOLIDPOLYGONAL" => {
                let path = self.curve(e.arg(0));
                let r = self.num(e.arg(1)) * self.len;
                tube(&path, r, 12, &mut s);
            }
            "IFCFACETEDBREP" | "IFCFACETEDBREPWITHVOIDS" => {
                if let Some(sh) = self.f.deref(e.arg(0)) {
                    self.faces(sh.arg(0), &mut s);
                }
            }
            "IFCCLOSEDSHELL" | "IFCOPENSHELL" | "IFCCONNECTEDFACESET" => self.faces(e.arg(0), &mut s),
            "IFCSHELLBASEDSURFACEMODEL" | "IFCFACEBASEDSURFACEMODEL" => {
                for sh in e.arg(0).as_list() {
                    if let Some(sh) = self.f.deref(sh) {
                        self.faces(sh.arg(0), &mut s);
                    }
                }
            }
            "IFCTRIANGULATEDFACESET" | "IFCTRIANGULATEDIRREGULARNETWORK" => {
                let pts = self.point_list(e.arg(0));
                let pn: Vec<usize> = e.arg(4).as_list().iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
                let map = |k: usize| -> Option<DVec3> {
                    let k = if pn.is_empty() { k } else { *pn.get(k.checked_sub(1)?)? };
                    pts.get(k.checked_sub(1)?).copied()
                };
                for t in e.arg(3).as_list() {
                    let ix: Vec<usize> = t.as_list().iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
                    if let (Some(a), Some(b), Some(c)) = (ix.first().and_then(|&k| map(k)), ix.get(1).and_then(|&k| map(k)), ix.get(2).and_then(|&k| map(k))) {
                        s.tri(a, b, c);
                    }
                }
            }
            "IFCPOLYGONALFACESET" => {
                let pts = self.point_list(e.arg(0));
                let pn: Vec<usize> = e.arg(3).as_list().iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
                let map = |k: usize| -> Option<DVec3> {
                    let k = if pn.is_empty() { k } else { *pn.get(k.checked_sub(1)?)? };
                    pts.get(k.checked_sub(1)?).copied()
                };
                let ring = |p: &P| -> Vec<DVec3> { p.as_list().iter().filter_map(|x| x.as_f64()).filter_map(|k| map(k as usize)).collect() };
                for fp in e.arg(2).as_list() {
                    let Some(face) = self.f.deref(fp) else { continue };
                    let outer = ring(face.arg(0));
                    let holes: Vec<Vec<DVec3>> = if face.ty == "IFCINDEXEDPOLYGONALFACEWITHVOIDS" { face.arg(1).as_list().iter().map(ring).collect() } else { vec![] };
                    s.polygon(&outer, &holes, None);
                }
            }
            "IFCMAPPEDITEM" => {
                let Some(src) = self.f.deref(e.arg(0)) else { return };
                let m = xf * self.operator(e.arg(1)) * self.axis(src.arg(0));
                if let Some(rep) = self.f.deref(src.arg(1)) {
                    for it in rep.arg(3).refs() {
                        self.item(it, m, style, parts, depth + 1);
                    }
                }
                return;
            }
            "IFCBOOLEANRESULT" | "IFCBOOLEANCLIPPINGRESULT" => {
                let op = e.arg(0).as_enum().unwrap_or("");
                if let Some(a) = e.arg(1).as_ref() {
                    self.item(a, xf, style, parts, depth + 1);
                }
                if op == "UNION" {
                    if let Some(b) = e.arg(2).as_ref() {
                        self.item(b, xf, style, parts, depth + 1);
                    }
                } else {
                    self.warn(&format!("boolean_{}_not_cut", op.to_ascii_lowercase()));
                }
                return;
            }
            "IFCCSGSOLID" => {
                if let Some(a) = e.arg(0).as_ref() {
                    self.item(a, xf, style, parts, depth + 1);
                }
                return;
            }
            "IFCBLOCK" => {
                let pos = self.axis(e.arg(0));
                let (x, y, z) = (self.num(e.arg(1)) * self.len, self.num(e.arg(2)) * self.len, self.num(e.arg(3)) * self.len);
                let r = vec![DVec2::new(0.0, 0.0), DVec2::new(x, 0.0), DVec2::new(x, y), DVec2::new(0.0, y)];
                self.extrude(&[(r, vec![])], DVec3::Z, z, &mut s);
                s.transform(&pos);
            }
            "IFCRIGHTCIRCULARCYLINDER" => {
                let pos = self.axis(e.arg(0));
                let (h, r) = (self.num(e.arg(1)) * self.len, self.num(e.arg(2)) * self.len);
                let ring: Vec<DVec2> = (0..32).map(|k| {
                    let t = k as f64 / 32.0 * std::f64::consts::TAU;
                    DVec2::new(r * t.cos(), r * t.sin())
                }).collect();
                self.extrude(&[(ring, vec![])], DVec3::Z, h, &mut s);
                s.transform(&pos);
            }
            "IFCBOUNDINGBOX" => {
                let c = self.point(e.arg(0));
                let (x, y, z) = (self.num(e.arg(1)) * self.len, self.num(e.arg(2)) * self.len, self.num(e.arg(3)) * self.len);
                let r = vec![DVec2::new(0.0, 0.0), DVec2::new(x, 0.0), DVec2::new(x, y), DVec2::new(0.0, y)];
                self.extrude(&[(r, vec![])], DVec3::Z, z, &mut s);
                s.transform(&DMat4::from_translation(c));
            }
            t => {
                self.warn(&format!("item_unsupported:{t}"));
                return;
            }
        }
        s.transform(&xf);
        match parts.iter_mut().find(|(k, _)| *k == style) {
            Some((_, acc)) => acc.append(&s),
            None => parts.push((style, s)),
        }
    }
}

/// Circle through three points, sampled from `a` to `c` passing by `b`.
fn arc3(a: DVec3, b: DVec3, c: DVec3, n: usize) -> Vec<DVec3> {
    let (ab, ac) = (b - a, c - a);
    let nrm = ab.cross(ac);
    if nrm.length_squared() < 1e-24 {
        return vec![a, b, c];
    }
    let center = a + (nrm.cross(ab) * ac.length_squared() + ac.cross(nrm) * ab.length_squared()) / (2.0 * nrm.length_squared());
    let u = (a - center).normalize();
    let w = nrm.normalize();
    let v = w.cross(u);
    let r = (a - center).length();
    let ang = |p: DVec3| {
        let d = p - center;
        let t = d.dot(v).atan2(d.dot(u));
        if t < 0.0 { t + std::f64::consts::TAU } else { t }
    };
    let tc = ang(c);
    (0..=n).map(|k| center + (u * (tc * k as f64 / n as f64).cos() + v * (tc * k as f64 / n as f64).sin()) * r).collect()
}

fn tube(path: &[DVec3], r: f64, sides: usize, out: &mut Soup) {
    if path.len() < 2 || r <= 0.0 {
        return;
    }
    let mut prev_n: Option<DVec3> = None;
    let mut rings: Vec<Vec<DVec3>> = Vec::new();
    for i in 0..path.len() {
        let t = if i == 0 { path[1] - path[0] } else if i == path.len() - 1 { path[i] - path[i - 1] } else { (path[i + 1] - path[i - 1]) * 0.5 };
        let t = t.normalize_or_zero();
        if t == DVec3::ZERO {
            continue;
        }
        let n = match prev_n {
            Some(pn) => (pn - t * pn.dot(t)).normalize_or_zero(),
            None => if t.z.abs() < 0.9 { DVec3::Z.cross(t).normalize() } else { DVec3::X.cross(t).normalize() },
        };
        let n = if n == DVec3::ZERO { if t.z.abs() < 0.9 { DVec3::Z.cross(t).normalize() } else { DVec3::X.cross(t).normalize() } } else { n };
        prev_n = Some(n);
        let b = t.cross(n);
        rings.push((0..sides).map(|k| {
            let a = k as f64 / sides as f64 * std::f64::consts::TAU;
            path[i] + (n * a.cos() + b * a.sin()) * r
        }).collect());
    }
    for w in rings.windows(2) {
        for k in 0..sides {
            let (a0, b0, a1, b1) = (w[0][k], w[0][(k + 1) % sides], w[1][k], w[1][(k + 1) % sides]);
            out.tri(a0, b0, b1);
            out.tri(a0, b1, a1);
        }
    }
    if let (Some(f), Some(l)) = (rings.first(), rings.last()) {
        let mut f = f.clone();
        f.reverse();
        out.polygon(&f, &[], None);
        out.polygon(l, &[], None);
    }
}

// ------------------------------------------------------------------ model-level data

fn length_unit(f: &File) -> (f64, f64) {
    let mut len = 1.0;
    let mut ang = 1.0;
    for id in f.of_type("IFCUNITASSIGNMENT") {
        for u in f.get(id).unwrap().arg(0).refs() {
            let Some(e) = f.get(u) else { continue };
            match e.ty.as_str() {
                "IFCSIUNIT" => {
                    let factor = match e.arg(2).as_enum() {
                        Some("MILLI") => 1e-3,
                        Some("CENTI") => 1e-2,
                        Some("DECI") => 1e-1,
                        Some("KILO") => 1e3,
                        Some("MICRO") => 1e-6,
                        _ => 1.0,
                    };
                    match e.arg(1).as_enum() {
                        Some("LENGTHUNIT") => len = factor,
                        Some("PLANEANGLEUNIT") => ang = 1.0,
                        _ => {}
                    }
                }
                "IFCCONVERSIONBASEDUNIT" => {
                    let ut = e.arg(1).as_enum().unwrap_or("");
                    let mwu = f.deref(e.arg(3));
                    let v = mwu.and_then(|m| m.arg(0).as_f64()).unwrap_or(1.0);
                    let base = mwu.and_then(|m| f.deref(m.arg(1))).map(|si| match si.arg(2).as_enum() {
                        Some("MILLI") => 1e-3,
                        Some("CENTI") => 1e-2,
                        _ => 1.0,
                    }).unwrap_or(1.0);
                    match ut {
                        "LENGTHUNIT" => len = v * base,
                        "PLANEANGLEUNIT" => ang = v,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    (len, ang)
}

/// A color palette entry: linear RGB, transparency, style name.
#[derive(Clone, Debug)]
struct Style {
    rgb: [f32; 3],
    transparency: f32,
    name: String,
}

fn srgb_to_linear(c: f64) -> f32 {
    let c = c.clamp(0.0, 1.0);
    (if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }) as f32
}

fn surface_style(f: &File, sid: u32) -> Option<Style> {
    let e = f.get(sid)?;
    match e.ty.as_str() {
        "IFCPRESENTATIONSTYLEASSIGNMENT" => e.arg(0).refs().into_iter().find_map(|s| surface_style(f, s)),
        "IFCSURFACESTYLE" => {
            let name = e.arg(0).as_str().unwrap_or("").to_string();
            for s in e.arg(2).refs() {
                let Some(r) = f.get(s) else { continue };
                if r.ty == "IFCSURFACESTYLERENDERING" || r.ty == "IFCSURFACESTYLESHADING" {
                    let c = f.deref(r.arg(0))?;
                    let rgb = [srgb_to_linear(c.arg(1).as_f64()?), srgb_to_linear(c.arg(2).as_f64()?), srgb_to_linear(c.arg(3).as_f64()?)];
                    let t = r.arg(1).as_f64().unwrap_or(0.0) as f32;
                    return Some(Style { rgb, transparency: t, name });
                }
            }
            None
        }
        _ => None,
    }
}

/// Options of the native importer.
pub struct Opts {
    pub spaces: bool,
    pub openings: bool,
}

pub struct Product {
    pub id: u32,
    pub class: String,
    pub props: Map<String, Value>,
    /// (palette index, triangles) in meters, world space
    pub parts: Vec<(Option<usize>, Soup)>,
}

pub struct Model {
    pub schema: String,
    pub products: Vec<Product>,
    styles: Vec<Style>,
    pub warns: BTreeMap<String, usize>,
    pub openings: usize,
    pub unit_m: f64,
}

fn is_product(e: &crate::step21::Entity) -> bool {
    e.args.len() >= 7
        && e.ty.starts_with("IFC")
        && matches!(e.arg(0), P::Str(s) if s.len() == 22)
        && matches!(e.arg(5), P::Ref(_) | P::Null)
        && matches!(e.arg(6), P::Ref(_) | P::Null)
        && !e.ty.starts_with("IFCREL")
        && !e.ty.ends_with("TYPE")
        && !e.ty.ends_with("STYLE")
        && e.ty != "IFCPROJECT"
}

/// Reads metadata and geometry of every product.
pub fn read(text: &str, opts: &Opts) -> Result<Model> {
    let f = crate::step21::parse(text)?;
    anyhow::ensure!(f.schema.to_ascii_uppercase().starts_with("IFC"), "not an IFC file (schema \"{}\")", f.schema);
    let (len, ang) = length_unit(&f);

    // styles: item → palette; material → palette
    let mut palette: Vec<Style> = Vec::new();
    let mut key: HashMap<String, usize> = HashMap::new();
    let mut intern = |s: Style| -> usize {
        let k = format!("{:?}{}", s.rgb, s.transparency);
        *key.entry(k).or_insert_with(|| {
            palette.push(s);
            palette.len() - 1
        })
    };
    let mut item_style: HashMap<u32, usize> = HashMap::new();
    for id in f.of_type("IFCSTYLEDITEM") {
        let e = f.get(id).unwrap();
        if let Some(item) = e.arg(0).as_ref() {
            if let Some(s) = e.arg(1).refs().into_iter().find_map(|s| surface_style(&f, s)) {
                item_style.insert(item, intern(s));
            }
        }
    }
    let mut material_style: HashMap<u32, usize> = HashMap::new();
    for id in f.of_type("IFCMATERIALDEFINITIONREPRESENTATION") {
        let e = f.get(id).unwrap();
        let Some(mat) = e.arg(3).as_ref() else { continue };
        'reps: for r in e.arg(2).refs() {
            let Some(rep) = f.get(r) else { continue };
            for it in rep.arg(3).refs() {
                if let Some(si) = f.get(it) {
                    if let Some(s) = si.arg(1).refs().into_iter().find_map(|s| surface_style(&f, s)) {
                        material_style.insert(mat, intern(s));
                        break 'reps;
                    }
                }
            }
        }
    }

    // relations
    let mut container: HashMap<u32, u32> = HashMap::new();
    for id in f.of_type("IFCRELCONTAINEDINSPATIALSTRUCTURE") {
        let e = f.get(id).unwrap();
        if let Some(s) = e.arg(5).as_ref() {
            for el in e.arg(4).refs() {
                container.insert(el, s);
            }
        }
    }
    let mut parent: HashMap<u32, u32> = HashMap::new();
    for ty in ["IFCRELAGGREGATES", "IFCRELNESTS"] {
        for id in f.of_type(ty) {
            let e = f.get(id).unwrap();
            if let Some(p) = e.arg(4).as_ref() {
                for c in e.arg(5).refs() {
                    parent.insert(c, p);
                }
            }
        }
    }
    let mut psets: HashMap<u32, Map<String, Value>> = HashMap::new();
    let add_props = |obj: u32, def: u32, psets: &mut HashMap<u32, Map<String, Value>>| {
        let Some(d) = f.get(def) else { return };
        let set_name = d.arg(2).as_str().unwrap_or("Pset").to_string();
        let mut m = Map::new();
        match d.ty.as_str() {
            "IFCPROPERTYSET" => {
                for p in d.arg(4).refs() {
                    let Some(pe) = f.get(p) else { continue };
                    let name = pe.arg(0).as_str().unwrap_or("").to_string();
                    let v = match pe.ty.as_str() {
                        "IFCPROPERTYSINGLEVALUE" => pe.arg(2).to_json(),
                        "IFCPROPERTYENUMERATEDVALUE" | "IFCPROPERTYLISTVALUE" => pe.arg(2).to_json(),
                        "IFCPROPERTYBOUNDEDVALUE" => json!({"upper": pe.arg(2).to_json(), "lower": pe.arg(3).to_json()}),
                        _ => continue,
                    };
                    m.insert(name, v);
                }
            }
            "IFCELEMENTQUANTITY" => {
                for q in d.arg(5).refs() {
                    let Some(qe) = f.get(q) else { continue };
                    let name = qe.arg(0).as_str().unwrap_or("").to_string();
                    let raw = qe.arg(3).as_f64();
                    let v = match qe.ty.as_str() {
                        "IFCQUANTITYLENGTH" => raw.map(|x| x * len),
                        "IFCQUANTITYAREA" => raw.map(|x| x * len * len),
                        "IFCQUANTITYVOLUME" => raw.map(|x| x * len * len * len),
                        _ => raw,
                    };
                    if let Some(v) = v {
                        m.insert(name, json!(v));
                    }
                }
            }
            _ => return,
        }
        psets.entry(obj).or_default().insert(set_name, Value::Object(m));
    };
    for id in f.of_type("IFCRELDEFINESBYPROPERTIES") {
        let e = f.get(id).unwrap();
        if let Some(def) = e.arg(5).as_ref() {
            for o in e.arg(4).refs() {
                add_props(o, def, &mut psets);
            }
        }
    }
    let mut type_of: HashMap<u32, u32> = HashMap::new();
    for id in f.of_type("IFCRELDEFINESBYTYPE") {
        let e = f.get(id).unwrap();
        if let Some(t) = e.arg(5).as_ref() {
            for o in e.arg(4).refs() {
                type_of.insert(o, t);
            }
        }
    }
    let mut material_of: HashMap<u32, u32> = HashMap::new();
    for id in f.of_type("IFCRELASSOCIATESMATERIAL") {
        let e = f.get(id).unwrap();
        if let Some(m) = e.arg(5).as_ref() {
            for o in e.arg(4).refs() {
                material_of.insert(o, m);
            }
        }
    }
    // the first IfcMaterial behind any material select
    fn first_material(f: &File, id: u32, depth: usize) -> Option<u32> {
        if depth > 6 {
            return None;
        }
        let e = f.get(id)?;
        match e.ty.as_str() {
            "IFCMATERIAL" => Some(id),
            "IFCMATERIALLAYERSETUSAGE" | "IFCMATERIALPROFILESETUSAGE" => first_material(f, e.arg(0).as_ref()?, depth + 1),
            "IFCMATERIALLAYERSET" | "IFCMATERIALPROFILESET" | "IFCMATERIALLIST" => e.arg(if e.ty == "IFCMATERIALPROFILESET" { 2 } else { 0 }).refs().into_iter().find_map(|m| first_material(f, m, depth + 1)),
            "IFCMATERIALCONSTITUENTSET" => e.arg(2).refs().into_iter().find_map(|m| first_material(f, m, depth + 1)),
            "IFCMATERIALLAYER" => first_material(f, e.arg(0).as_ref()?, depth + 1),
            "IFCMATERIALPROFILE" => first_material(f, e.arg(2).as_ref()?, depth + 1),
            "IFCMATERIALCONSTITUENT" => first_material(f, e.arg(2).as_ref()?, depth + 1),
            _ => None,
        }
    }
    let openings = f.of_type("IFCRELVOIDSELEMENT").len();

    let geo = Geo { f: &f, len, ang, place_cache: RefCell::new(HashMap::new()), warns: RefCell::new(BTreeMap::new()), styles: item_style };
    let mut ids: Vec<u32> = f.ents.iter().filter(|(_, e)| is_product(e)).map(|(k, _)| *k).collect();
    ids.sort_unstable();
    let mut products = Vec::new();
    for id in ids {
        let e = f.get(id).unwrap();
        let class = class_name(&e.ty);
        if (e.ty == "IFCSPACE" && !opts.spaces) || (e.ty.starts_with("IFCOPENING") && !opts.openings) || e.ty == "IFCVIRTUALELEMENT" {
            continue;
        }
        let mut props = Map::new();
        props.insert("ifc_class".into(), json!(class));
        props.insert("guid".into(), json!(e.arg(0).as_str().unwrap_or("")));
        props.insert("ifc_id".into(), json!(id));
        for (k, i) in [("name", 2), ("description", 3), ("object_type", 4)] {
            if let Some(s) = e.arg(i).as_str().filter(|s| !s.is_empty()) {
                props.insert(k.into(), json!(s));
            }
        }
        if let Some(t) = e.arg(7).as_str().filter(|s| !s.is_empty()) {
            props.insert("tag".into(), json!(t));
        }
        if let Some(P::Enum(pt)) = e.args.last() {
            if pt != "NOTDEFINED" {
                props.insert("predefined_type".into(), json!(pt));
            }
        }
        // spatial containment, following aggregation up to a container
        let mut cur = id;
        let mut storey = None;
        let mut building = None;
        for _ in 0..16 {
            let next = container.get(&cur).copied().or_else(|| parent.get(&cur).copied());
            let Some(n) = next else { break };
            if let Some(ne) = f.get(n) {
                let nm = ne.arg(2).as_str().unwrap_or("").to_string();
                match ne.ty.as_str() {
                    "IFCBUILDINGSTOREY" if storey.is_none() => {
                        storey = Some(nm);
                        if let Some(el) = ne.args.get(9).and_then(|p| p.as_f64()) {
                            props.insert("storey_elevation".into(), json!((el * len * 1e4).round() / 1e4));
                        }
                    }
                    "IFCBUILDING" if building.is_none() => building = Some(nm),
                    _ => {}
                }
            }
            cur = n;
        }
        if e.ty == "IFCBUILDINGSTOREY" {
            storey = e.arg(2).as_str().map(String::from);
        }
        if let Some(s) = storey {
            props.insert("storey".into(), json!(s));
        }
        if let Some(b) = building {
            props.insert("building".into(), json!(b));
        }
        let mat = material_of.get(&id).or_else(|| type_of.get(&id).and_then(|t| material_of.get(t))).and_then(|m| first_material(&f, *m, 0));
        if let Some(m) = mat {
            if let Some(n) = f.get(m).and_then(|me| me.arg(0).as_str()) {
                props.insert("material".into(), json!(n));
            }
        }
        if let Some(t) = type_of.get(&id).and_then(|t| f.get(*t)) {
            if let Some(n) = t.arg(2).as_str() {
                props.insert("type".into(), json!(n));
            }
        }
        let mut ps = Map::new();
        if let Some(t) = type_of.get(&id) {
            // type property sets (HasPropertySets, arg 5 of IfcTypeObject), overridden by the occurrence's
            if let Some(te) = f.get(*t) {
                for def in te.arg(5).refs() {
                    let mut tmp = HashMap::new();
                    add_props(0, def, &mut tmp);
                    if let Some(m) = tmp.remove(&0) {
                        ps.extend(m);
                    }
                }
            }
        }
        if let Some(m) = psets.remove(&id) {
            ps.extend(m);
        }
        if !ps.is_empty() {
            props.insert("psets".into(), Value::Object(ps));
        }

        // geometry
        let mut parts = Vec::new();
        if let Some(pds) = f.deref(e.arg(6)) {
            let xf = geo.placement(e.arg(5));
            let reps: Vec<u32> = pds.arg(2).refs();
            let body = |r: &u32| f.get(*r).map(|re| {
                let ident = re.arg(1).as_str().unwrap_or("");
                let ty = re.arg(2).as_str().unwrap_or("");
                (matches!(ident, "Body" | "Facetation" | "Mesh" | "Body-Fallback"), !matches!(ty, "Curve2D" | "Curve3D" | "GeometricCurveSet" | "Annotation2D" | "Point" | "PointCloud" | "BoundingBox"))
            });
            let mut chosen: Vec<u32> = reps.iter().filter(|r| body(r).map(|(b, ok)| b && ok).unwrap_or(false)).copied().collect();
            if chosen.is_empty() {
                chosen = reps.iter().filter(|r| body(r).map(|(_, ok)| ok).unwrap_or(false)).copied().collect();
                chosen.truncate(1);
            }
            let base_style = mat.and_then(|m| material_style.get(&m).copied());
            for r in chosen {
                for it in f.get(r).unwrap().arg(3).refs() {
                    geo.item(it, xf, base_style, &mut parts, 0);
                }
            }
        }
        parts.retain(|(_, s): &(Option<usize>, Soup)| !s.tris.is_empty());
        products.push(Product { id, class, props, parts });
    }
    let warns = geo.warns.into_inner();
    Ok(Model { schema: f.schema.clone(), products, styles: palette, warns, openings, unit_m: len })
}

/// A model from already tessellated parts (STEP/IGES via FreeCAD): `(name, props, sRGB color, triangles in m)`.
pub fn model_from_parts(schema: &str, parts: Vec<(String, Value, Option<[f32; 3]>, Soup)>) -> Model {
    let mut styles = Vec::new();
    let mut products = Vec::new();
    for (i, (name, props, rgb, soup)) in parts.into_iter().enumerate() {
        let style = rgb.map(|c| {
            styles.push(Style { rgb: [srgb_to_linear(c[0] as f64), srgb_to_linear(c[1] as f64), srgb_to_linear(c[2] as f64)], transparency: 0.0, name: String::new() });
            styles.len() - 1
        });
        let mut pm = props.as_object().cloned().unwrap_or_default();
        pm.insert("name".into(), json!(name));
        pm.entry("guid".to_string()).or_insert_with(|| json!(format!("part{}", i + 1)));
        products.push(Product { id: i as u32 + 1, class: "Part".into(), props: pm, parts: vec![(style, soup)] });
    }
    Model { schema: schema.into(), products, styles, warns: BTreeMap::new(), openings: 0, unit_m: 1.0 }
}

fn slug(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    let t = t.trim_matches('_').to_string();
    if t.is_empty() { "mat".into() } else { t.chars().take(40).collect() }
}

/// Writes the scene: `scene.json`, `frames.jsonl` (an iso camera on the model) and `meshes/*.raw`.
/// `extra` replaces the native geometry of a product (by GUID) — used by the IfcConvert path.
pub fn write_scene(model: &Model, out_dir: &std::path::Path, extra: &HashMap<String, Soup>) -> Result<Value> {
    let mesh_dir = out_dir.join("meshes");
    std::fs::create_dir_all(&mesh_dir).with_context(|| format!("creating {}", mesh_dir.display()))?;
    // recenter far models (georeferenced coordinates break f32)
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let geom_of = |p: &Product| -> Vec<(Option<usize>, Soup)> {
        let g = p.props.get("guid").and_then(|g| g.as_str()).unwrap_or("");
        match extra.get(g) {
            Some(s) => vec![(p.parts.first().and_then(|x| x.0), s.clone())],
            None => p.parts.clone(),
        }
    };
    for p in &model.products {
        for (_, s) in geom_of(p) {
            for q in &s.pos {
                lo = lo.min(*q);
                hi = hi.max(*q);
            }
        }
    }
    let has_geo = lo.x.is_finite();
    let center = if has_geo { (lo + hi) * 0.5 } else { DVec3::ZERO };
    let offset = if has_geo && center.truncate().length() > 1000.0 { DVec3::new(center.x, center.y, 0.0) } else { DVec3::ZERO };

    let mut materials = Map::new();
    let mut objects = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    let mut tris = 0usize;
    let mut no_geo = 0usize;
    for p in &model.products {
        let geom = geom_of(p);
        if geom.is_empty() {
            no_geo += 1;
            continue;
        }
        let base = p.props.get("name").and_then(|n| n.as_str()).map(String::from).unwrap_or_else(|| format!("{}_{}", p.class, p.id));
        let n = names.entry(base.clone()).or_insert(0);
        *n += 1;
        let name = if *n == 1 { base } else { format!("{base} #{n}") };
        for (k, (style, soup)) in geom.iter().enumerate() {
            let md = soup_to_mesh(soup, offset);
            if md.i.is_empty() {
                continue;
            }
            tris += md.i.len() / 3;
            let (rgb, transp, label) = match style.and_then(|s| model.styles.get(s)) {
                Some(s) => (
                    s.rgb,
                    s.transparency,
                    p.props.get("material").and_then(|m| m.as_str()).map(String::from).unwrap_or_else(|| if s.name.is_empty() { p.class.clone() } else { s.name.clone() }),
                ),
                None => {
                    let (c, t) = default_color(&p.class);
                    let label = p.props.get("material").and_then(|m| m.as_str()).map(String::from).unwrap_or_else(|| p.class.clone());
                    ([srgb_to_linear(c[0] as f64), srgb_to_linear(c[1] as f64), srgb_to_linear(c[2] as f64)], t, label)
                }
            };
            let mkey = format!("{}_{:02x}{:02x}{:02x}{}", slug(&label), (rgb[0] * 255.0) as u8, (rgb[1] * 255.0) as u8, (rgb[2] * 255.0) as u8, if transp > 0.01 { "_t" } else { "" });
            materials.entry(mkey.clone()).or_insert_with(|| {
                if transp > 0.01 {
                    json!({"base": rgb, "rough": 0.05, "transm": transp.clamp(0.0, 1.0), "ior": 1.5})
                } else {
                    json!({"base": rgb, "rough": 0.7})
                }
            });
            // ids, not GUIDs: GUIDs differ only by case, and some file systems ignore case
            let file = format!("meshes/e{}_{k}.raw", p.id);
            std::fs::write(out_dir.join(&file), raw_bytes(&md))?;
            let mut props = p.props.clone();
            let oname = if k == 0 { name.clone() } else { format!("{name}.part{}", k + 1) };
            if k > 0 {
                props.insert("part_of".into(), json!(name));
            }
            objects.push(json!({"name": oname, "kind": "mesh", "mesh": {"prim": "raw", "path": file}, "mat": mkey, "props": Value::Object(props)}));
        }
    }
    // camera and light
    let (lo32, hi32) = ((lo - offset).as_vec3(), (hi - offset).as_vec3());
    let bb = crate::inspect::Aabb { min: if has_geo { lo32 } else { Vec3::splat(-1.0) }, max: if has_geo { hi32 } else { Vec3::splat(1.0) } };
    let (cam_pos, target) = crate::inspect::frame_camera(bb, crate::inspect::angle_dir("iso").unwrap_or(Vec3::new(1.0, -1.0, 0.7)), 35.0, 1.15);
    let diag = bb.size().length().max(1.0);
    objects.push(json!({"name": "Sun", "kind": "light", "type": "SUN", "energy": 4.0, "rot": [0.75, 0.0, 0.9], "size": 0.02}));
    let scene = json!({
        "width": 1280, "height": 720, "units": "m",
        "world": {"sky": {"sun_elevation": 0.75, "sun_rotation": 0.9}},
        "materials": materials,
        "objects": objects,
    });
    std::fs::write(out_dir.join("scene.json"), serde_json::to_string_pretty(&scene)?)?;
    let frame = json!({"f": 1, "cam": {"pos": cam_pos, "target": target, "lens": 35, "clip": [0.05, (diag * 6.0).max(100.0)]}});
    std::fs::write(out_dir.join("frames.jsonl"), format!("{frame}\n"))?;
    let mut classes: BTreeMap<String, usize> = BTreeMap::new();
    for p in &model.products {
        *classes.entry(p.class.clone()).or_insert(0) += 1;
    }
    Ok(json!({
        "schema": model.schema,
        "unit_m": model.unit_m,
        "products": model.products.len(),
        "objects": scene["objects"].as_array().map(|a| a.len() - 1).unwrap_or(0),
        "without_geometry": no_geo,
        "triangles": tris,
        "classes": classes,
        "openings_not_cut": if extra.is_empty() { model.openings } else { 0 },
        "offset_m": [offset.x, offset.y, offset.z],
        "unsupported": model.warns,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const SAMPLE: &str = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('t.ifc','2026-01-01T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'P',$,$,$,$,(#20),#7);
#5=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#7=IFCUNITASSIGNMENT((#5));
#10=IFCCARTESIANPOINT((0.,0.,0.));
#11=IFCAXIS2PLACEMENT3D(#10,$,$);
#12=IFCLOCALPLACEMENT($,#11);
#20=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#11,$);
#30=IFCBUILDINGSTOREY('2YvctVUKr0kugbFTf53O9L',$,'Level 1',$,$,#12,$,$,.ELEMENT.,3000.);
#40=IFCCARTESIANPOINT((0.,0.));
#41=IFCAXIS2PLACEMENT2D(#40,$);
#42=IFCRECTANGLEPROFILEDEF(.AREA.,$,#41,4000.,200.);
#43=IFCDIRECTION((0.,0.,1.));
#44=IFCEXTRUDEDAREASOLID(#42,#11,#43,3000.);
#45=IFCSHAPEREPRESENTATION(#20,'Body','SweptSolid',(#44));
#46=IFCPRODUCTDEFINITIONSHAPE($,$,(#45));
#47=IFCCARTESIANPOINT((0.,0.,3000.));
#48=IFCAXIS2PLACEMENT3D(#47,$,$);
#49=IFCLOCALPLACEMENT(#12,#48);
#50=IFCWALL('1YvctVUKr0kugbFTf53O9L',$,'Wall A',$,$,#49,#46,$,.STANDARD.);
#60=IFCRELCONTAINEDINSPATIALSTRUCTURE('3YvctVUKr0kugbFTf53O9L',$,$,$,(#50),#30);
#70=IFCPROPERTYSINGLEVALUE('IsExternal',$,IFCBOOLEAN(.T.),$);
#71=IFCPROPERTYSET('4YvctVUKr0kugbFTf53O9L',$,'Pset_WallCommon',$,(#70));
#72=IFCRELDEFINESBYPROPERTIES('5YvctVUKr0kugbFTf53O9L',$,$,$,(#50),#71);
#80=IFCMATERIAL('Concrete',$,$);
#81=IFCRELASSOCIATESMATERIAL('6YvctVUKr0kugbFTf53O9L',$,$,$,(#50),#80);
#90=IFCCOLOURRGB($,1.,0.,0.);
#91=IFCSURFACESTYLERENDERING(#90,0.,$,$,$,$,$,$,.NOTDEFINED.);
#92=IFCSURFACESTYLE('Red',.BOTH.,(#91));
#93=IFCSTYLEDITEM(#44,(#92),$);
#100=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(1000.,0.,0.),(0.,1000.,0.)));
#101=IFCTRIANGULATEDFACESET(#100,$,$,((1,2,3)),$);
#102=IFCSHAPEREPRESENTATION(#20,'Body','Tessellation',(#101));
#103=IFCPRODUCTDEFINITIONSHAPE($,$,(#102));
#104=IFCFURNITURE('7YvctVUKr0kugbFTf53O9L',$,'Table',$,$,#12,#103,$,$);
#105=IFCRELVOIDSELEMENT('8YvctVUKr0kugbFTf53O9L',$,$,$,#50,#106);
ENDSEC;
END-ISO-10303-21;
"#;

    #[test]
    fn reads_metadata_and_extrusion() {
        let m = read(SAMPLE, &Opts { spaces: false, openings: false }).unwrap();
        assert_eq!(m.unit_m, 1e-3);
        let w = m.products.iter().find(|p| p.class == "IfcWall").unwrap();
        assert_eq!(w.props["storey"], "Level 1");
        assert_eq!(w.props["material"], "Concrete");
        assert_eq!(w.props["psets"]["Pset_WallCommon"]["IsExternal"], true);
        assert_eq!(w.props["predefined_type"], "STANDARD");
        let (style, soup) = &w.parts[0];
        assert!(style.is_some());
        let (lo, hi) = soup.pos.iter().fold((DVec3::splat(1e9), DVec3::splat(-1e9)), |(a, b), p| (a.min(*p), b.max(*p)));
        assert!((hi - lo - DVec3::new(4.0, 0.2, 3.0)).length() < 1e-9, "{lo} {hi}");
        assert!((lo.z - 3.0).abs() < 1e-9);
        let pos: Vec<Vec3> = soup.pos.iter().map(|p| p.as_vec3()).collect();
        let (area, vol, closed) = crate::qto::measure_tris(&pos, &soup.tris);
        assert!(closed);
        assert!((vol - 2.4).abs() < 1e-3, "{vol} {area}");
        assert_eq!(m.openings, 1);
        let t = m.products.iter().find(|p| p.class == "IfcFurniture").unwrap();
        assert_eq!(t.parts[0].1.tris.len(), 1);
    }

    #[test]
    fn triangulates_polygon_with_hole() {
        let o = vec![DVec2::new(0.0, 0.0), DVec2::new(4.0, 0.0), DVec2::new(4.0, 4.0), DVec2::new(0.0, 4.0)];
        let h = vec![DVec2::new(1.0, 1.0), DVec2::new(3.0, 1.0), DVec2::new(3.0, 3.0), DVec2::new(1.0, 3.0)];
        let (p, t) = triangulate(&o, &[h]);
        let area: f64 = t.iter().map(|t| (p[t[1] as usize] - p[t[0] as usize]).perp_dot(p[t[2] as usize] - p[t[0] as usize]) * 0.5).sum();
        assert!((area - 12.0).abs() < 1e-9, "{area}");
        assert!(t.iter().all(|t| (p[t[1] as usize] - p[t[0] as usize]).perp_dot(p[t[2] as usize] - p[t[0] as usize]) > 0.0));
    }

    #[test]
    fn class_names_restore_casing() {
        assert_eq!(class_name("IFCWALLSTANDARDCASE"), "IfcWallStandardCase");
        assert_eq!(class_name("IFCSOMETHINGNEW"), "IfcSomethingnew");
    }
}
