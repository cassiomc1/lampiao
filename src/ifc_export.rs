//! IFC4 export (`lampiao export scene.json --out model.ifc`): geometry and class per object, no parametric model.
//!
//! Each evaluated mesh object (each copy of an instance) becomes one product of the class in `props.ifc_class`
//! (`IfcBuildingElementProxy` when absent or unknown), with its `props.guid` when it is a valid IFC GUID (else a
//! deterministic one from the name), `Name`, `ObjectType`, `Tag` and `PredefinedType`. The body is an
//! `IfcTriangulatedFaceSet` per material in world coordinates (meters), colored by an `IfcStyledItem`.
//! Products are contained in storeys named by `props.storey` (with `props.storey_elevation`), under one site and
//! one building. `props.material` becomes an associated `IfcMaterial`; `props.psets` become property sets (sets
//! named `Qto_*` become element quantities); the other simple props go to `Lampiao_Props`; measured area and
//! volume go to `Qto_LampiaoBaseQuantities`.

use crate::export::ExpScene;
use crate::step21::{encode_str, fmt_real};
use anyhow::Result;
use glam::Vec3;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

const B64: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";

/// 128-bit value → the 22-character IFC GUID encoding.
pub fn compress_guid(v: u128) -> String {
    let mut s = String::with_capacity(22);
    s.push(B64[(v >> 126) as usize & 3] as char);
    for i in 0..21 {
        s.push(B64[((v >> (120 - 6 * i)) & 63) as usize] as char);
    }
    s
}

/// The inverse of `compress_guid` (None when the text is not an IFC GUID).
pub fn expand_guid(s: &str) -> Option<u128> {
    if s.len() != 22 {
        return None;
    }
    let mut v: u128 = 0;
    for (i, c) in s.bytes().enumerate() {
        let d = B64.iter().position(|&b| b == c)? as u128;
        if i == 0 && d > 3 {
            return None;
        }
        v = (v << if i == 0 { 2 } else { 6 }) | d;
    }
    Some(v)
}

/// Deterministic GUID from text (UUID v4 layout bits).
pub fn guid_from(text: &str) -> String {
    let h = crate::sha256::hex(text.as_bytes());
    let mut v = u128::from_str_radix(&h[..32], 16).unwrap_or(0);
    v = (v & !(0xF000u128 << 64)) | (0x4000u128 << 64); // version 4
    v = (v & !(0xC000u128 << 48)) | (0x8000u128 << 48); // variant
    compress_guid(v)
}

/// IFC4 attribute count of a product entity and the index of its `PredefinedType` (so the line is valid).
fn layout(class: &str) -> (usize, Option<usize>) {
    match class {
        "IfcDoor" | "IfcWindow" => (13, Some(10)),
        "IfcStairFlight" => (13, Some(12)),
        "IfcSpace" => (11, Some(9)),
        "IfcMechanicalFastener" => (11, Some(10)),
        "IfcElementAssembly" => (10, Some(9)),
        "IfcPile" => (10, Some(8)),
        "IfcFurnishingElement" | "IfcDistributionElement" | "IfcDistributionFlowElement" | "IfcDistributionControlElement"
        | "IfcFlowSegment" | "IfcFlowTerminal" | "IfcFlowFitting" | "IfcFlowController" | "IfcFlowMovingDevice"
        | "IfcFlowStorageDevice" | "IfcFlowTreatmentDevice" | "IfcEnergyConversionDevice" | "IfcCivilElement" => (8, None),
        _ => (9, Some(8)),
    }
}

/// Classes that can be written (products; not spatial structure, openings or abstract ones).
fn writable(class: &str) -> bool {
    crate::ifc::CLASSES.contains(&class)
        && !matches!(
            class,
            "IfcSite" | "IfcBuilding" | "IfcBuildingStorey" | "IfcOpeningElement" | "IfcOpeningStandardCase" | "IfcGrid"
                | "IfcAnnotation" | "IfcProxy" | "IfcFacility" | "IfcBridge" | "IfcRoad" | "IfcRail" | "IfcMarineFacility"
                | "IfcAlignment" | "IfcDistributionPort" | "IfcVirtualElement" | "IfcVoidingFeature" | "IfcSpatialZone"
                | "IfcExternalSpatialElement" | "IfcBridgePart" | "IfcGeomodel" | "IfcGeoslice" | "IfcBorehole" | "IfcCourse"
                | "IfcKerb" | "IfcPavement" | "IfcTrackElement" | "IfcEarthworksCut" | "IfcEarthworksFill" | "IfcReinforcedSoil"
                | "IfcCaissonFoundation" | "IfcDeepFoundation" | "IfcSign" | "IfcSignal" | "IfcBearing"
                // abstract in IFC4, or with long attribute lists not written here
                | "IfcProduct" | "IfcElement" | "IfcBuildingElement" | "IfcBuiltElement" | "IfcElementComponent" | "IfcFeatureElement"
                | "IfcFeatureElementAddition" | "IfcFeatureElementSubtraction" | "IfcSpatialElement" | "IfcSpatialStructureElement"
                | "IfcReinforcingElement" | "IfcReinforcingBar" | "IfcReinforcingMesh" | "IfcTendon" | "IfcTendonAnchor"
                | "IfcTendonConduit" | "IfcLinearElement" | "IfcPositioningElement" | "IfcFacilityPart" | "IfcMobileTelecommunicationsAppliance"
        )
}

fn linear_to_srgb(c: f32) -> f64 {
    let c = c.clamp(0.0, 1.0) as f64;
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

struct W {
    out: String,
    next: u32,
}

impl W {
    fn add(&mut self, body: String) -> u32 {
        self.next += 1;
        let _ = writeln!(self.out, "#{}={};", self.next, body);
        self.next
    }
}

fn refs(ids: &[u32]) -> String {
    format!("({})", ids.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(","))
}

fn opt_str(v: Option<&Value>) -> String {
    match v.and_then(|x| x.as_str()) {
        Some(s) if !s.is_empty() => encode_str(s),
        _ => "$".into(),
    }
}

fn typed_value(v: &Value) -> Option<String> {
    Some(match v {
        Value::Bool(b) => format!("IFCBOOLEAN(.{}.)", if *b { "T" } else { "F" }),
        Value::Number(n) if n.is_i64() => format!("IFCINTEGER({})", n.as_i64()?),
        Value::Number(n) => format!("IFCREAL({})", fmt_real(n.as_f64()?)),
        Value::String(s) if s.len() > 255 => format!("IFCTEXT({})", encode_str(s)),
        Value::String(s) => format!("IFCLABEL({})", encode_str(s)),
        _ => return None,
    })
}

const KNOWN_KEYS: &[&str] = &[
    "ifc_class", "guid", "name", "psets", "storey", "storey_elevation", "building", "material", "type", "ifc_id",
    "object_type", "tag", "predefined_type", "description", "part_of",
];

/// Writes the IFC4 text of an evaluated scene; `props` is the `props` of each scene object by name.
pub fn write(es: &ExpScene, props: &HashMap<String, Value>, title: &str) -> Result<(Vec<u8>, crate::export::Stats)> {
    let mut w = W { out: String::new(), next: 0 };
    let mut st = crate::export::Stats::default();
    let origin = w.add("IFCCARTESIANPOINT((0.,0.,0.))".into());
    let zdir = w.add("IFCDIRECTION((0.,0.,1.))".into());
    let xdir = w.add("IFCDIRECTION((1.,0.,0.))".into());
    let axis = w.add(format!("IFCAXIS2PLACEMENT3D(#{origin},#{zdir},#{xdir})"));
    let ctx = w.add(format!("IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#{axis},$)"));
    let body_ctx = w.add(format!("IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#{ctx},$,.MODEL_VIEW.,$)"));
    let u_len = w.add("IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)".into());
    let u_area = w.add("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)".into());
    let u_vol = w.add("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)".into());
    let u_ang = w.add("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)".into());
    let units = w.add(format!("IFCUNITASSIGNMENT({})", refs(&[u_len, u_area, u_vol, u_ang])));
    let project = w.add(format!("IFCPROJECT('{}',$,{},$,$,$,$,(#{ctx}),#{units})", guid_from(&format!("project|{title}")), encode_str(title)));
    let site_pl = w.add(format!("IFCLOCALPLACEMENT($,#{axis})"));
    let site = w.add(format!("IFCSITE('{}',$,'Site',$,$,#{site_pl},$,$,.ELEMENT.,$,$,$,$,$)", guid_from(&format!("site|{title}"))));
    let bldg_pl = w.add(format!("IFCLOCALPLACEMENT(#{site_pl},#{axis})"));
    let building = w.add(format!("IFCBUILDING('{}',$,'Building',$,$,#{bldg_pl},$,$,.ELEMENT.,$,$,$)", guid_from(&format!("building|{title}"))));
    w.add(format!("IFCRELAGGREGATES('{}',$,$,$,#{project},(#{site}))", guid_from(&format!("agg1|{title}"))));
    w.add(format!("IFCRELAGGREGATES('{}',$,$,$,#{site},(#{building}))", guid_from(&format!("agg2|{title}"))));

    // storeys
    let storey_of = |name: &str| -> (String, f64) {
        let p = props.get(name);
        let s = p.and_then(|p| p.get("storey")).and_then(|s| s.as_str()).unwrap_or("Level 0").to_string();
        let e = p.and_then(|p| p.get("storey_elevation")).and_then(|e| e.as_f64()).unwrap_or(0.0);
        (s, e)
    };
    let mut storey_elev: BTreeMap<String, f64> = BTreeMap::new();
    for o in &es.objs {
        let (s, e) = storey_of(&o.name);
        storey_elev.entry(s).or_insert(e);
    }
    let mut storeys: HashMap<String, u32> = HashMap::new();
    let mut storey_ids = Vec::new();
    for (name, elev) in &storey_elev {
        let p = w.add(format!("IFCCARTESIANPOINT((0.,0.,{}))", fmt_real(*elev)));
        let a = w.add(format!("IFCAXIS2PLACEMENT3D(#{p},$,$)"));
        let pl = w.add(format!("IFCLOCALPLACEMENT(#{bldg_pl},#{a})"));
        let id = w.add(format!("IFCBUILDINGSTOREY('{}',$,{},$,$,#{pl},$,$,.ELEMENT.,{})", guid_from(&format!("storey|{title}|{name}")), encode_str(name), fmt_real(*elev)));
        storeys.insert(name.clone(), id);
        storey_ids.push(id);
    }
    w.add(format!("IFCRELAGGREGATES('{}',$,$,$,#{building},{})", guid_from(&format!("agg3|{title}")), refs(&storey_ids)));

    // styles per material
    let mut style_of: HashMap<usize, u32> = HashMap::new();
    let mut contained: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut spaces: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut by_material: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut used_guids: HashMap<String, usize> = HashMap::new();
    for o in &es.objs {
        let p = props.get(&o.name).cloned().unwrap_or(Value::Null);
        let class_in = p.get("ifc_class").and_then(|c| c.as_str()).map(crate::ifc::class_name).unwrap_or_default();
        let class = if writable(&class_in) { class_in.clone() } else { "IfcBuildingElementProxy".to_string() };
        for (copy, xf) in o.xf.iter().enumerate() {
            // geometry: one face set per material, world coordinates
            let mut items = Vec::new();
            let mut area = 0.0f64;
            let mut vol = 0.0f64;
            let flip = xf.determinant() < 0.0;
            for (md, mi) in &o.parts {
                if md.i.len() < 3 {
                    continue;
                }
                let pts: Vec<Vec3> = md.v.iter().map(|v| xf.transform_point3(Vec3::from(v.pos))).collect();
                let mut coord = String::new();
                for (k, q) in pts.iter().enumerate() {
                    if k > 0 {
                        coord.push(',');
                    }
                    let _ = write!(coord, "({},{},{})", fmt_real(q.x as f64), fmt_real(q.y as f64), fmt_real(q.z as f64));
                }
                let list = w.add(format!("IFCCARTESIANPOINTLIST3D(({coord}))"));
                let mut idx = String::new();
                for (k, t) in md.i.chunks_exact(3).enumerate() {
                    if k > 0 {
                        idx.push(',');
                    }
                    let (a, b, c) = if flip { (t[0], t[2], t[1]) } else { (t[0], t[1], t[2]) };
                    let _ = write!(idx, "({},{},{})", a + 1, b + 1, c + 1);
                    let (pa, pb, pc) = (pts[a as usize].as_dvec3(), pts[b as usize].as_dvec3(), pts[c as usize].as_dvec3());
                    area += (pb - pa).cross(pc - pa).length() * 0.5;
                    vol += pa.dot(pb.cross(pc)) / 6.0;
                }
                st.triangles += md.i.len() / 3;
                st.vertices += md.v.len();
                let fs = w.add(format!("IFCTRIANGULATEDFACESET(#{list},$,$,({idx}),$)"));
                let sid = match style_of.get(mi) {
                    Some(s) => *s,
                    None => {
                        let m = es.mats.get(*mi);
                        let base = m.map(|m| m.base).unwrap_or([0.8, 0.8, 0.8, 1.0]);
                        let transp = m.map(|m| m.transm.max(1.0 - base[3])).unwrap_or(0.0).clamp(0.0, 1.0);
                        let col = w.add(format!(
                            "IFCCOLOURRGB($,{},{},{})",
                            fmt_real(linear_to_srgb(base[0])),
                            fmt_real(linear_to_srgb(base[1])),
                            fmt_real(linear_to_srgb(base[2]))
                        ));
                        let rend = w.add(format!("IFCSURFACESTYLERENDERING(#{col},{},$,$,$,$,$,$,.NOTDEFINED.)", fmt_real(transp as f64)));
                        let name = m.map(|m| m.name.as_str()).unwrap_or("material");
                        let s = w.add(format!("IFCSURFACESTYLE({},.BOTH.,(#{rend}))", encode_str(name)));
                        style_of.insert(*mi, s);
                        s
                    }
                };
                w.add(format!("IFCSTYLEDITEM(#{fs},(#{sid}),$)"));
                items.push(fs);
            }
            if items.is_empty() {
                continue;
            }
            st.objects += 1;
            let rep = w.add(format!("IFCSHAPEREPRESENTATION(#{body_ctx},'Body','Tessellation',{})", refs(&items)));
            let pds = w.add(format!("IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep}))"));
            let (storey, _) = storey_of(&o.name);
            let pl = w.add(format!("IFCLOCALPLACEMENT($,#{axis})"));
            let base_name = p.get("name").and_then(|n| n.as_str()).unwrap_or(&o.name).to_string();
            let name = if o.xf.len() > 1 { format!("{base_name} #{}", copy + 1) } else { base_name };
            let guid = match p.get("guid").and_then(|g| g.as_str()).filter(|g| expand_guid(g).is_some()) {
                Some(g) if o.xf.len() == 1 && p.get("part_of").is_none() => g.to_string(),
                _ => guid_from(&format!("{}|{}|{copy}", o.name, title)),
            };
            let n = used_guids.entry(guid.clone()).or_insert(0);
            *n += 1;
            let guid = if *n == 1 { guid } else { guid_from(&format!("{guid}|dup{n}")) };
            let (nargs, pt_slot) = layout(&class);
            let mut args = vec![
                format!("'{guid}'"),
                "$".into(),
                encode_str(&name),
                opt_str(p.get("description")),
                opt_str(p.get("object_type")),
                format!("#{pl}"),
                format!("#{pds}"),
                opt_str(p.get("tag")),
            ];
            while args.len() < nargs {
                args.push("$".into());
            }
            if let (Some(slot), Some(pt)) = (pt_slot, p.get("predefined_type").and_then(|x| x.as_str())) {
                if class == class_in && pt.chars().all(|c| c.is_ascii_uppercase() || c == '_') {
                    args[slot] = format!(".{pt}.");
                }
            }
            if class == "IfcSpace" {
                args[7] = "$".into(); // LongName, not Tag
                args[8] = ".ELEMENT.".into();
            }
            let prod = w.add(format!("{}({})", class.to_ascii_uppercase(), args.join(",")));
            // spaces are parts of the storey (aggregation), elements are contained in it
            if class == "IfcSpace" { spaces.entry(storey).or_default().push(prod) } else { contained.entry(storey).or_default().push(prod) }
            if let Some(m) = p.get("material").and_then(|m| m.as_str()) {
                by_material.entry(m.to_string()).or_default().push(prod);
            }
            // property sets
            let mut psets: Vec<(String, Vec<(String, Value)>)> = Vec::new();
            if let Some(ps) = p.get("psets").and_then(|x| x.as_object()) {
                for (set, vals) in ps {
                    let kv: Vec<(String, Value)> = vals.as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
                    psets.push((set.clone(), kv));
                }
            }
            if let Some(m) = p.as_object() {
                let extra: Vec<(String, Value)> = m
                    .iter()
                    .filter(|(k, v)| !KNOWN_KEYS.contains(&k.as_str()) && (v.is_string() || v.is_number() || v.is_boolean()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                if !extra.is_empty() {
                    psets.push(("Lampiao_Props".into(), extra));
                }
            }
            psets.push((
                "Qto_LampiaoBaseQuantities".into(),
                vec![("GrossSurfaceArea".into(), serde_json::json!(area)), ("GrossVolume".into(), serde_json::json!(vol.abs()))],
            ));
            for (set, kv) in psets {
                let mut pids = Vec::new();
                let is_qto = set.starts_with("Qto_");
                for (k, v) in kv {
                    if is_qto {
                        let Some(x) = v.as_f64() else { continue };
                        let lk = k.to_ascii_lowercase();
                        let (ent, extra) = if lk.contains("area") {
                            ("IFCQUANTITYAREA", "")
                        } else if lk.contains("volume") {
                            ("IFCQUANTITYVOLUME", "")
                        } else if lk.contains("weight") || lk.contains("mass") {
                            ("IFCQUANTITYWEIGHT", "")
                        } else if lk.contains("count") {
                            ("IFCQUANTITYCOUNT", "")
                        } else {
                            ("IFCQUANTITYLENGTH", "")
                        };
                        pids.push(w.add(format!("{ent}({},$,$,{},${extra})", encode_str(&k), fmt_real(x))));
                    } else if let Some(tv) = typed_value(&v) {
                        pids.push(w.add(format!("IFCPROPERTYSINGLEVALUE({},$,{tv},$)", encode_str(&k))));
                    }
                }
                if pids.is_empty() {
                    continue;
                }
                let g = guid_from(&format!("pset|{guid}|{set}"));
                let def = if is_qto {
                    w.add(format!("IFCELEMENTQUANTITY('{g}',$,{},$,$,{})", encode_str(&set), refs(&pids)))
                } else {
                    w.add(format!("IFCPROPERTYSET('{g}',$,{},$,{})", encode_str(&set), refs(&pids)))
                };
                w.add(format!("IFCRELDEFINESBYPROPERTIES('{}',$,$,$,(#{prod}),#{def})", guid_from(&format!("rel|{g}"))));
            }
        }
    }
    for (storey, prods) in &contained {
        w.add(format!("IFCRELCONTAINEDINSPATIALSTRUCTURE('{}',$,$,$,{},#{})", guid_from(&format!("cont|{title}|{storey}")), refs(prods), storeys[storey]));
    }
    for (storey, prods) in &spaces {
        w.add(format!("IFCRELAGGREGATES('{}',$,$,$,#{},{})", guid_from(&format!("spaces|{title}|{storey}")), storeys[storey], refs(prods)));
    }
    for (m, prods) in &by_material {
        let mid = w.add(format!("IFCMATERIAL({},$,$)", encode_str(m)));
        w.add(format!("IFCRELASSOCIATESMATERIAL('{}',$,$,$,{},#{mid})", guid_from(&format!("mat|{title}|{m}")), refs(prods)));
    }
    let header = format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\nFILE_NAME({},'',(''),(''),'lampiao {}','lampiao','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n",
        encode_str(title),
        env!("CARGO_PKG_VERSION")
    );
    let text = format!("{header}{}ENDSEC;\nEND-ISO-10303-21;\n", w.out);
    Ok((text.into_bytes(), st))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guid_round_trip_and_alphabet() {
        for v in [0u128, 1, u128::MAX, 0x0123_4567_89ab_cdef_0123_4567_89ab_cdef] {
            let g = compress_guid(v);
            assert_eq!(g.len(), 22);
            assert_eq!(expand_guid(&g), Some(v));
        }
        assert_eq!(expand_guid("2O2Fr$t4X7Zf8NOew3FLOH").map(compress_guid).as_deref(), Some("2O2Fr$t4X7Zf8NOew3FLOH"));
        assert!(expand_guid("not-a-guid").is_none());
        assert_eq!(guid_from("a"), guid_from("a"));
        assert_ne!(guid_from("a"), guid_from("b"));
    }

    #[test]
    fn export_then_import_keeps_class_guid_storey_and_volume() {
        use crate::export::{ExpMat, ExpObj};
        use std::rc::Rc;
        let md = crate::geom::make_box([2.0, 1.0, 3.0]);
        let es = ExpScene {
            objs: vec![ExpObj { name: "Wall A".into(), parts: vec![(Rc::new(md), 0)], xf: vec![glam::Mat4::from_translation(Vec3::new(5.0, 0.0, 1.5))] }],
            mats: vec![ExpMat { name: "concrete".into(), base: [0.5, 0.5, 0.5, 1.0], rough: 0.7, metal: 0.0, emit: [0.0; 3], transm: 0.0, blend: false, mask: false, nearest: false, img: [None; 4], pbr: Default::default() }],
            imgs: vec![],
        };
        let mut props = HashMap::new();
        props.insert(
            "Wall A".to_string(),
            serde_json::json!({"ifc_class": "IfcWall", "guid": "2O2Fr$t4X7Zf8NOew3FLOH", "storey": "L2", "storey_elevation": 3.0,
                               "material": "Concrete", "psets": {"Pset_WallCommon": {"IsExternal": true}}, "fire_rating": "EI60"}),
        );
        let (bytes, st) = write(&es, &props, "test").unwrap();
        assert_eq!(st.objects, 1);
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("IFCWALL('2O2Fr$t4X7Zf8NOew3FLOH'"));
        let m = crate::ifc::read(&text, &crate::ifc::Opts { spaces: false, openings: false }).unwrap();
        let w = m.products.iter().find(|p| p.class == "IfcWall").expect("wall");
        assert_eq!(w.props["guid"], "2O2Fr$t4X7Zf8NOew3FLOH");
        assert_eq!(w.props["storey"], "L2");
        assert_eq!(w.props["material"], "Concrete");
        assert_eq!(w.props["psets"]["Pset_WallCommon"]["IsExternal"], true);
        assert_eq!(w.props["psets"]["Lampiao_Props"]["fire_rating"], "EI60");
        let vol = w.props["psets"]["Qto_LampiaoBaseQuantities"]["GrossVolume"].as_f64().unwrap();
        assert!((vol - 6.0).abs() < 1e-3, "{vol}");
        let soup = &w.parts[0].1;
        let pos: Vec<Vec3> = soup.pos.iter().map(|p| p.as_vec3()).collect();
        let (_, v, closed) = crate::qto::measure_tris(&pos, &soup.tris);
        assert!(closed && (v.abs() - 6.0).abs() < 1e-3);
    }
}
