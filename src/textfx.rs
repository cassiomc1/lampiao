//! Split text: a `text` object with `"split"` becomes one object per letter, so letters can enter one after another
//! (kinetic type). The text object itself turns into an empty that keeps its name, place, parent, curves and frame
//! changes; its letters are appended at the end of `objects` (indices of existing objects do not move) as its
//! children, named `<name>_g<k>` (k counts characters from 0, spaces included; spaces get no object), each a
//! one-character `CENTER`-aligned text at the exact spot `render_text` draws that letter, so at rest the split line
//! looks like the whole one.
//!
//! `"split": {"preset": "pop", "start": 1, "stagger": 2, "duration": 10, "from": "first", "seed": 0}` adds one `anim`
//! curve set per letter (keys staggered by `stagger` frames in the `from` order, see `curves::stagger_ranks`).
//! `start` is a frame or a marker (`"@w3_hello"`, `"@b4+2"`). Presets: `pop` (scale from 0 with overshoot), `rise`
//! (up from below the baseline, growing), `drop` (falls in and bounces), `flip` (turns up about the baseline),
//! `type` (appears at once, typewriter) and `none` (split only). Each letter is hidden until its own start.

use crate::scene::{Kind, Object, Scene};
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct SplitSpec {
    /// entrance per letter: pop, rise, drop, flip, type or none (default pop)
    #[serde(default)]
    pub preset: Option<String>,
    /// frame (or marker) where the first letter starts (default 1)
    #[serde(default)]
    pub start: Option<Value>,
    /// frames between one letter and the next (default 2)
    #[serde(default)]
    pub stagger: Option<f32>,
    /// frames each letter's entrance lasts (default 10)
    #[serde(default)]
    pub duration: Option<f32>,
    /// letter order: first, last, center, edges or random
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub seed: u32,
}

/// A key frame `df` frames after `start` (a number, or a marker string `"@name"` / `"@name+3"`).
fn frame_after(start: &Value, df: f32) -> Result<Value> {
    if let Some(x) = start.as_f64() {
        return Ok(json!(x as f32 + df));
    }
    let s = start.as_str().context("split start: a frame number or a marker \"@name\"")?;
    let m = s.strip_prefix('@').context("split start: a frame number or a marker \"@name\"")?;
    let (name, off) = match m.find(['+', '-']) {
        Some(p) => (&m[..p], m[p..].trim().parse::<f32>().context("split start: marker offset")?),
        None => (m, 0.0),
    };
    let o = off + df;
    Ok(json!(if o == 0.0 { format!("@{name}") } else { format!("@{name}{o:+}") }))
}

pub fn expand_split(sc: &mut Scene, base: Option<&std::path::Path>) -> Result<()> {
    let todo: Vec<usize> = (0..sc.objects.len()).filter(|&i| sc.objects[i].split.is_some()).collect();
    for i in todo {
        let o = sc.objects[i].clone();
        let sp = o.split.clone().unwrap_or_else(|| unreachable!());
        let Kind::Text { body, size, font, align_x, align_y, mat } = &o.kind else {
            bail!("object \"{}\": split works on text objects only", o.name);
        };
        let font_path = font.as_ref().map(|f| {
            let p = std::path::Path::new(f);
            match base {
                Some(b) if p.is_relative() => b.join(p).to_string_lossy().to_string(),
                _ => f.clone(),
            }
        });
        let pens = crate::geom::text_pen_positions(body, *size, font_path.as_deref(), align_x).with_context(|| format!("object \"{}\": split", o.name))?;
        let preset = sp.preset.as_deref().unwrap_or("pop");
        ensure!(
            matches!(preset, "pop" | "rise" | "drop" | "flip" | "type" | "none"),
            "object \"{}\": split preset \"{preset}\" (use pop, rise, drop, flip, type or none)",
            o.name
        );
        let start = sp.start.clone().unwrap_or(json!(1));
        let stagger = sp.stagger.unwrap_or(2.0);
        let dur = sp.duration.unwrap_or(10.0).max(1.0);
        ensure!(stagger.is_finite() && stagger >= 0.0, "object \"{}\": split stagger must be >= 0 frames", o.name);
        let letters: Vec<(usize, char, f32)> = pens.iter().enumerate().filter(|(_, p)| !p.0.is_whitespace()).map(|(k, p)| (k, p.0, p.2)).collect();
        let rank = crate::curves::stagger_ranks(letters.len(), sp.from.as_deref(), sp.seed).with_context(|| format!("object \"{}\": split", o.name))?;
        // the text object becomes the letters' parent
        sc.objects[i].kind = Kind::Empty;
        sc.objects[i].split = None;
        for (li, &(k, ch, centre)) in letters.iter().enumerate() {
            let mut g: Object = o.clone();
            g.name = format!("{}_g{k}", o.name);
            g.parent = Some(i);
            g.loc = [centre, 0.0, 0.0];
            g.rot = [0.0; 3];
            g.scale = [1.0; 3];
            g.hide = false;
            g.rigid = None;
            g.constraints = Vec::new();
            g.place = None;
            g.squash = None;
            g.split = None;
            g.kind = Kind::Text { body: ch.to_string(), size: *size, font: font.clone(), align_x: "CENTER".into(), align_y: align_y.clone(), mat: mat.clone() };
            let gname = g.name.clone();
            sc.objects.push(g);
            if preset == "none" {
                continue;
            }
            let t0 = rank[li] * stagger;
            let a = frame_after(&start, t0)?;
            let z = frame_after(&start, t0 + dur)?;
            let before = frame_after(&start, t0 - 1.0)?;
            let p = |f: &str| format!("objects.{gname}.{f}");
            let mut curves = vec![json!({"path": p("hide"), "keys": [[before, true, "constant"], [a.clone(), false]]})];
            let h = *size;
            match preset {
                "pop" => curves.push(json!({"path": p("scale"), "keys": [[a, [0.0, 0.0, 0.0], "back_out"], [z, [1.0, 1.0, 1.0]]]})),
                "rise" => {
                    curves.push(json!({"path": p("loc"), "keys": [[a.clone(), [centre, -0.45 * h, 0.0], "cubic_out"], [z.clone(), [centre, 0.0, 0.0]]]}));
                    curves.push(json!({"path": p("scale"), "keys": [[a, [1.0, 0.0, 1.0], "cubic_out"], [z, [1.0, 1.0, 1.0]]]}));
                }
                "drop" => curves.push(json!({"path": p("loc"), "keys": [[a, [centre, 1.2 * h, 0.0], "bounce_out"], [z, [centre, 0.0, 0.0]]]})),
                "flip" => curves.push(json!({"path": p("rot"), "keys": [[a, [-std::f32::consts::FRAC_PI_2, 0.0, 0.0], "back_out"], [z, [0.0, 0.0, 0.0]]]})),
                _ => {} // type: the hide curve alone
            }
            for c in curves {
                sc.anim.push(serde_json::from_value(c)?);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn font() -> Option<String> {
        crate::geom::default_fonts().into_iter().find(|p| std::path::Path::new(p).exists())
    }

    #[test]
    fn split_text_becomes_staggered_letters() {
        if font().is_none() {
            return; // no system font on this machine
        }
        let mut sc: Scene = serde_json::from_str(
            r#"{"width": 8, "height": 8, "fps": 24, "materials": {"ink": {}},
               "objects": [{"name": "title", "kind": "text", "body": "Hi yo", "size": 0.5, "mat": "ink", "loc": [0, 0, 1],
                            "split": {"preset": "pop", "start": 5, "stagger": 3, "duration": 8}}]}"#,
        )
        .unwrap();
        expand_split(&mut sc, None).unwrap();
        assert!(matches!(sc.objects[0].kind, Kind::Empty));
        let names: Vec<&str> = sc.objects[1..].iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["title_g0", "title_g1", "title_g3", "title_g4"]);
        assert!(sc.objects[1..].iter().all(|o| o.parent == Some(0)));
        // letters run left to right around the centred line
        let xs: Vec<f32> = sc.objects[1..].iter().map(|o| o.loc[0]).collect();
        assert!(xs.windows(2).all(|w| w[1] > w[0]) && xs[0] < 0.0 && xs[3] > 0.0, "{xs:?}");
        let cs = crate::curves::build(&sc).unwrap();
        assert_eq!(cs.len(), 8); // hide + scale per letter
        // the 2nd letter starts 3 frames after the 1st: scale 0 at its start, 1 at the end
        let scale_g1 = cs.iter().find(|c| c.span().0 == 8.0 && c.eval(8.0).len() == 3).unwrap();
        assert_eq!(scale_g1.eval(8.0), vec![0.0, 0.0, 0.0]);
        assert_eq!(scale_g1.eval(16.0), vec![1.0, 1.0, 1.0]);
        assert_eq!(frame_after(&json!("@w2_hi+1"), 3.0).unwrap(), json!("@w2_hi+4"));
        assert_eq!(frame_after(&json!("@b4"), -1.0).unwrap(), json!("@b4-1"));
    }
}
