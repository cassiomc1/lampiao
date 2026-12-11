//! `lampiao edit edit.json --otio cut.otio`: the edit as an OpenTimelineIO timeline (JSON, `Timeline.1`), to finish
//! it in an editor that imports OTIO (directly or through an OTIO adapter). Checked by reading it back with the
//! OpenTimelineIO library.
//!
//! - Video clips are stacked on tracks V1, V2, … the way they layer in `edit` (a later clip is never on a lower track
//!   than an earlier clip it overlaps), with gaps between them. Image sequences become `ImageSequenceReference`,
//!   images `ExternalReference`, solid colours a `SolidColor` `GeneratorReference`; text clips have no media
//!   (`MissingReference`) and carry their text in `metadata.lampiao`. Fades and wipes go in `metadata.lampiao` too
//!   (OTIO transitions need overlapping clips, which `edit` does not have).
//! - Audio tracks with a WAV `path` become clips on A1, A2, … (synthesized `sfx`/`tone_hz` tracks keep their
//!   settings in metadata, as `MissingReference`). Subtitles become markers on V1.
//! - Paths become absolute `file://` URLs. Frame `f` of the edit is time `f / fps`.

use crate::sequencer::{Clip, EditSpec};
use anyhow::Result;
use serde_json::{json, Value};
use std::path::Path;

fn rt(v: f64, rate: f64) -> Value {
    json!({"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": v})
}

fn range(start: f64, dur: f64, rate: f64) -> Value {
    json!({"OTIO_SCHEMA": "TimeRange.1", "start_time": rt(start, rate), "duration": rt(dur, rate)})
}

/// RFC 3986 path text: unreserved characters and '/' stay, every other byte is percent-encoded (spaces, accents, #, ?).
fn enc(p: &str) -> String {
    let mut s = String::new();
    for b in p.bytes() {
        if b.is_ascii_alphanumeric() || b"/-._~".contains(&b) {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    s
}

fn url(base: &Path, p: &str) -> String {
    let pp = Path::new(p);
    let abs = if pp.is_absolute() { pp.to_path_buf() } else { base.join(pp) };
    let abs = std::fs::canonicalize(&abs).unwrap_or(abs);
    format!("file://{}", enc(&abs.to_string_lossy()))
}

fn item(schema: &str, name: &str, src: Value, extra: Value) -> Value {
    let mut v = json!({"OTIO_SCHEMA": schema, "name": name, "source_range": src, "effects": [], "markers": [], "enabled": true, "metadata": {}});
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, x) in e {
            o.insert(k.clone(), x.clone());
        }
    }
    v
}

fn clip(name: &str, dur: f64, rate: f64, media: Value, meta: Value) -> Value {
    item(
        "Clip.2",
        name,
        range(0.0, dur, rate),
        json!({"media_references": {"DEFAULT_MEDIA": media}, "active_media_reference_key": "DEFAULT_MEDIA", "metadata": {"lampiao": meta}}),
    )
}

fn media(schema: &str, extra: Value) -> Value {
    let mut v = json!({"OTIO_SCHEMA": schema, "name": "", "available_range": null, "metadata": {}});
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, x) in e {
            o.insert(k.clone(), x.clone());
        }
    }
    v
}

fn track(name: &str, kind: &str, children: Vec<Value>) -> Value {
    json!({"OTIO_SCHEMA": "Track.1", "name": name, "kind": kind, "children": children, "source_range": null,
           "effects": [], "markers": [], "enabled": true, "metadata": {}})
}

/// Lays `(start, end_exclusive, item)` out on one track with gaps (frames).
fn fill(items: Vec<(f64, f64, Value)>, rate: f64) -> Vec<Value> {
    let mut out = Vec::new();
    let mut at = 0.0;
    for (a, z, it) in items {
        if a > at {
            out.push(item("Gap.1", "", range(0.0, a - at, rate), json!({})));
        }
        out.push(it);
        at = z;
    }
    out
}

/// `{prefix}{frame}{suffix}` split of a `{f:04}` / `%04d` pattern.
fn seq_parts(pattern: &str) -> (String, String, u32) {
    if let Some(i) = pattern.find("{f") {
        let j = pattern[i..].find('}').map(|j| i + j).unwrap_or(i + 2);
        let pad = pattern[i..j].trim_start_matches("{f").trim_start_matches(':').trim_start_matches('0').parse().unwrap_or(0);
        return (pattern[..i].to_string(), pattern[j + 1..].to_string(), pad);
    }
    if let Some(i) = pattern.find('%') {
        let j = pattern[i..].find('d').map(|j| i + j).unwrap_or(i + 1);
        let pad = pattern[i + 1..j].trim_start_matches('0').parse().unwrap_or(0);
        return (pattern[..i].to_string(), pattern[j + 1..].to_string(), pad);
    }
    (pattern.to_string(), String::new(), 0)
}

pub fn timeline(spec: &EditSpec, base: &Path, name: &str) -> Result<Value> {
    let rate = spec.fps as f64;
    // video: z-ordered track assignment
    let mut lanes: Vec<Vec<(f64, f64, Value)>> = Vec::new();
    let mut placed: Vec<(f64, f64, usize)> = Vec::new();
    for (ci, c) in spec.clips.iter().enumerate() {
        let (start, end, fi, fo, wipe, opacity) = match c {
            Clip::Color { start, end, fade_in, fade_out, wipe, opacity, .. } | Clip::Image { start, end, fade_in, fade_out, wipe, opacity, .. } => {
                (*start, *end, *fade_in, *fade_out, *wipe, *opacity)
            }
            Clip::Sequence { start, end, fade_in, fade_out, opacity, .. } | Clip::Text { start, end, fade_in, fade_out, opacity, .. } => {
                (*start, *end, *fade_in, *fade_out, None, *opacity)
            }
        };
        let (a, z) = (start as f64, end as f64 + 1.0);
        let dur = z - a;
        let mut meta = json!({"opacity": opacity, "fade_in": fi, "fade_out": fo});
        if let Some(w) = wipe {
            meta["wipe"] = json!(w);
        }
        let it = match c {
            Clip::Color { color, .. } => {
                clip(&format!("color {ci}"), dur, rate, media("GeneratorReference.1", json!({"generator_kind": "SolidColor", "parameters": {"color": color}})), meta)
            }
            Clip::Image { path, .. } => clip(path, dur, rate, media("ExternalReference.1", json!({"target_url": url(base, path)})), meta),
            Clip::Sequence { pattern, first_frame, .. } => {
                let (pre, suf, pad) = seq_parts(pattern);
                let dir_url = url(base, if pre.contains('/') { &pre[..pre.rfind('/').unwrap_or(0) + 1] } else { "." });
                let dir_url = if dir_url.ends_with('/') { dir_url } else { format!("{dir_url}/") };
                let file_pre = pre.rsplit('/').next().unwrap_or("").to_string();
                clip(
                    pattern,
                    dur,
                    rate,
                    media(
                        "ImageSequenceReference.1",
                        // the prefix and suffix are joined onto the URL base, so they are URL text too
                        json!({"target_url_base": dir_url, "name_prefix": enc(&file_pre), "name_suffix": enc(&suf), "start_frame": first_frame,
                               "available_range": range(0.0, dur, rate),
                               "frame_step": 1, "rate": rate, "frame_zero_padding": pad, "missing_frame_policy": "error"}),
                    ),
                    meta,
                )
            }
            Clip::Text { body, color, pos, .. } => {
                meta["text"] = json!(body);
                meta["color"] = json!(color);
                meta["pos"] = json!(pos.unwrap_or([0.5, 0.85]));
                clip(&format!("text: {body}"), dur, rate, media("MissingReference.1", json!({})), meta)
            }
        };
        let floor = placed.iter().filter(|p| p.0 < z && a < p.1).map(|p| p.2 + 1).max().unwrap_or(0);
        let lane = (floor..).find(|&k| k >= lanes.len() || lanes[k].iter().all(|x| x.1 <= a || z <= x.0)).unwrap_or(floor);
        while lanes.len() <= lane {
            lanes.push(Vec::new());
        }
        lanes[lane].push((a, z, it));
        placed.push((a, z, lane));
    }
    let mut tracks = Vec::new();
    for (k, mut l) in lanes.into_iter().enumerate() {
        l.sort_by(|x, y| x.0.total_cmp(&y.0));
        tracks.push(track(&format!("V{}", k + 1), "Video", fill(l, rate)));
    }
    if tracks.is_empty() {
        tracks.push(track("V1", "Video", Vec::new()));
    }
    // subtitles as markers on V1
    if let Some(sp) = &spec.subtitles {
        let cues = crate::sequencer::load_srt(&base.join(sp))?;
        let marks: Vec<Value> = cues
            .iter()
            // Marker.1 ("range"): every OTIO version upgrades it to its own marker schema
            .map(|c| json!({"OTIO_SCHEMA": "Marker.1", "name": c.text, "color": "YELLOW", "metadata": {},
                            "range": range((c.start as f64 * rate).round(), ((c.end - c.start) as f64 * rate).round().max(1.0), rate)}))
            .collect();
        tracks[0]["markers"] = json!(marks);
    }
    // audio: one track per audio entry
    for (k, a) in spec.audio.iter().enumerate() {
        let start = (a.start as f64 * rate).round();
        let secs = match (&a.path, a.duration) {
            (_, Some(d)) => d as f64,
            (Some(p), None) => crate::lipsync::read_wav_mono(&base.join(p)).map(|(sr, x)| x.len() as f64 / sr as f64).unwrap_or(spec.frames as f64 / rate),
            (None, None) => spec.frames as f64 / rate - a.start as f64,
        };
        let dur = (secs * rate).round().max(1.0);
        let meta = json!({"volume": a.volume, "pan": a.pan, "fade_in": a.fade_in, "fade_out": a.fade_out, "sfx": a.sfx, "seed": a.seed, "pitch": a.pitch, "tone_hz": a.tone_hz});
        let (nm, m) = match &a.path {
            Some(p) => (p.clone(), media("ExternalReference.1", json!({"target_url": url(base, p)}))),
            None => (a.sfx.clone().unwrap_or_else(|| "tone".into()), media("MissingReference.1", json!({}))),
        };
        tracks.push(track(&format!("A{}", k + 1), "Audio", fill(vec![(start, start + dur, clip(&nm, dur, rate, m, meta))], rate)));
    }
    Ok(json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": name,
        "global_start_time": rt(0.0, rate),
        "metadata": {"lampiao": {"width": spec.width, "height": spec.height, "fps": spec.fps, "frames": spec.frames}},
        "tracks": {"OTIO_SCHEMA": "Stack.1", "name": "tracks", "children": tracks, "source_range": null,
                   "effects": [], "markers": [], "enabled": true, "metadata": {}},
    }))
}

/// Writes the OTIO file for an edit spec.
pub fn write(spec_path: &str, out: &str) -> Result<Value> {
    let txt = std::fs::read_to_string(spec_path)?;
    let spec: EditSpec = serde_json::from_str(&txt)?;
    let base = Path::new(spec_path).parent().unwrap_or(Path::new("."));
    let name = Path::new(spec_path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "edit".into());
    let v = timeline(&spec, base, &name)?;
    std::fs::write(out, serde_json::to_string_pretty(&v)?)?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_becomes_layered_tracks_with_gaps() {
        let spec: EditSpec = serde_json::from_str(
            r#"{"width": 64, "height": 36, "fps": 24, "frames": 48,
               "clips": [{"type": "sequence", "start": 0, "end": 47, "pattern": "renders/f{f:04}.png", "first_frame": 1},
                         {"type": "text", "start": 10, "end": 20, "body": "Hello", "fade_in": 4},
                         {"type": "color", "start": 30, "end": 35, "color": [1, 0, 0]}],
               "audio": [{"tone_hz": 440, "start": 0.5, "duration": 1.0}]}"#,
        )
        .unwrap();
        let v = timeline(&spec, Path::new("/tmp/x"), "cut").unwrap();
        let tr = v["tracks"]["children"].as_array().unwrap();
        assert_eq!(tr.len(), 3, "V1, V2, A1");
        assert_eq!(tr[0]["children"][0]["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"], "ImageSequenceReference.1");
        assert_eq!(tr[0]["children"][0]["media_references"]["DEFAULT_MEDIA"]["frame_zero_padding"], 4);
        // text and colour layer above the sequence, with a gap before each
        let v2: Vec<&str> = tr[1]["children"].as_array().unwrap().iter().map(|c| c["OTIO_SCHEMA"].as_str().unwrap()).collect();
        assert_eq!(v2, ["Gap.1", "Clip.2", "Gap.1", "Clip.2"]);
        assert_eq!(tr[1]["children"][0]["source_range"]["duration"]["value"], 10.0);
        assert_eq!(tr[1]["children"][1]["metadata"]["lampiao"]["fade_in"], 4);
        assert_eq!(tr[2]["kind"], "Audio");
        assert_eq!(tr[2]["children"][0]["source_range"]["duration"]["value"], 12.0);
        assert_eq!(seq_parts("a/f%04d.png"), ("a/f".into(), ".png".into(), 4));
        assert_eq!(url(Path::new("/no such/dir"), "p\u{e3}o #1.png"), "file:///no%20such/dir/p%C3%A3o%20%231.png");
    }
}
