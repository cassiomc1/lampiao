//! `lampiao camera-match points.json [--image photo.jpg] [--lens 50] [--out cam.jsonl]`: the camera that took a photo,
//! from points marked on it whose world positions are known, so a model can be rendered into the photo.
//!
//! `points.json`: `{"width": 1920, "height": 1080, "points": [{"name": "table corner", "px": [812, 604],
//! "world": [0.6, -0.4, 0.75]}, …]}` (pixels from the top-left; `--image` reads the size from the photo instead).
//! At least 4 points, spread over the picture and not all on one line; 6 or more, not all on one plane, pin the lens too.
//!
//! The camera is Lampião's: position, target and lens on a 36 mm sensor across the longer side, with the image's up
//! along world +Z (no roll, which a Lampião camera cannot express). Pose and lens are fitted by Levenberg–Marquardt on
//! the reprojection error from several hundred starting views around the points (in the spirit of PyTorch3D's
//! perspective-n-points, with the focal length as an unknown). The report gives each point's reprojection error and
//! plain hints when the fit is poor (points swapped, a tilted horizon, lens distortion).

use anyhow::{bail, ensure, Context, Result};
use glam::DVec3;
use serde_json::{json, Value};

/// A marked point: name, pixel (x right, y down) and world position.
#[derive(Clone, Debug)]
pub struct Mark {
    pub name: String,
    pub px: [f64; 2],
    pub world: DVec3,
}

/// A fitted camera.
#[derive(Clone, Copy, Debug)]
pub struct Fit {
    pub eye: DVec3,
    pub yaw: f64,
    pub pitch: f64,
    pub lens: f64,
}

impl Fit {
    fn forward(&self) -> DVec3 {
        DVec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
        )
    }

    /// Pixel of a world point (None behind the camera).
    pub fn project(&self, p: DVec3, w: f64, h: f64) -> Option<[f64; 2]> {
        let f = self.forward();
        // Match the renderer's alternate up axis for near-vertical cameras.
        let up = if f.z.abs() > 0.999 {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let r = f.cross(up).normalize_or(DVec3::X);
        let u = r.cross(f);
        let d = p - self.eye;
        let z = d.dot(f);
        if z <= 1e-6 {
            return None;
        }
        let fp = self.lens / 36.0 * w.max(h);
        Some([w / 2.0 + fp * d.dot(r) / z, h / 2.0 - fp * d.dot(u) / z])
    }

    fn params(&self, fixed_lens: bool) -> Vec<f64> {
        let mut v = vec![self.eye.x, self.eye.y, self.eye.z, self.yaw, self.pitch];
        if !fixed_lens {
            v.push(self.lens.ln());
        }
        v
    }

    fn from_params(v: &[f64], lens: Option<f64>) -> Fit {
        let lim = 89.5f64.to_radians();
        Fit {
            eye: DVec3::new(v[0], v[1], v[2]),
            yaw: v[3],
            pitch: v[4].clamp(-lim, lim),
            lens: lens.unwrap_or_else(|| v[5].exp().clamp(4.0, 2000.0)),
        }
    }
}

fn residuals(fit: &Fit, marks: &[Mark], w: f64, h: f64) -> Vec<f64> {
    let mut r = Vec::with_capacity(marks.len() * 2);
    for m in marks {
        match fit.project(m.world, w, h) {
            Some(p) => {
                r.push(p[0] - m.px[0]);
                r.push(p[1] - m.px[1]);
            }
            None => {
                // behind the camera: a large, smooth penalty that pushes it in front
                let d = (m.world - fit.eye).dot(fit.forward());
                r.push(10.0 * w.max(h) * (1.0 - d.min(0.0)));
                r.push(10.0 * w.max(h) * (1.0 - d.min(0.0)));
            }
        }
    }
    r
}

fn sq(r: &[f64]) -> f64 {
    r.iter().map(|x| x * x).sum()
}

/// Solves `a x = b` (small dense system, Gaussian elimination with partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-18 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let k = a[r][c] / a[c][c];
            for j in c..n {
                a[r][j] -= k * a[c][j];
            }
            b[r] -= k * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|j| a[r][j] * x[j]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Levenberg–Marquardt from one start; returns the fit and its squared error.
fn refine(
    start: Fit,
    marks: &[Mark],
    w: f64,
    h: f64,
    lens: Option<f64>,
    iters: usize,
) -> (Fit, f64) {
    let mut v = start.params(lens.is_some());
    let mut cur = Fit::from_params(&v, lens);
    let mut err = sq(&residuals(&cur, marks, w, h));
    let mut lambda = 1e-3;
    let n = v.len();
    for _ in 0..iters {
        let r0 = residuals(&cur, marks, w, h);
        let mut jac = vec![vec![0.0; n]; r0.len()];
        for k in 0..n {
            let step = 1e-6 * v[k].abs().max(1.0);
            let mut vp = v.clone();
            vp[k] += step;
            let mut vm = v.clone();
            vm[k] -= step;
            let rp = residuals(&Fit::from_params(&vp, lens), marks, w, h);
            let rm = residuals(&Fit::from_params(&vm, lens), marks, w, h);
            for i in 0..r0.len() {
                jac[i][k] = (rp[i] - rm[i]) / (2.0 * step);
            }
        }
        let mut jtj = vec![vec![0.0; n]; n];
        let mut jtr = vec![0.0; n];
        for i in 0..r0.len() {
            for a in 0..n {
                jtr[a] -= jac[i][a] * r0[i];
                for b in 0..n {
                    jtj[a][b] += jac[i][a] * jac[i][b];
                }
            }
        }
        let mut improved = false;
        for _ in 0..8 {
            let mut m = jtj.clone();
            for (a, row) in m.iter_mut().enumerate() {
                row[a] += lambda * (jtj[a][a] + 1e-9);
            }
            let Some(dx) = solve(m, jtr.clone()) else {
                lambda *= 10.0;
                continue;
            };
            let vn: Vec<f64> = v.iter().zip(&dx).map(|(a, b)| a + b).collect();
            let fit = Fit::from_params(&vn, lens);
            let e = sq(&residuals(&fit, marks, w, h));
            if e < err {
                v = vn;
                cur = fit;
                let gain = err - e;
                err = e;
                lambda = (lambda * 0.3).max(1e-12);
                improved = gain > 1e-12 * err.max(1e-9);
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    (cur, err)
}

/// Check the spread relative to the longest baseline, independent of scene units.
fn check_spread(points: &[DVec3], space: &str) -> Result<()> {
    let mut distinct = Vec::with_capacity(4);
    for p in points {
        if !distinct.contains(p) {
            distinct.push(*p);
            if distinct.len() == 4 {
                break;
            }
        }
    }
    ensure!(
        distinct.len() == 4,
        "camera-match needs 4 distinct {space} points"
    );
    let origin = points[0];
    let baseline = points
        .iter()
        .map(|p| *p - origin)
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap();
    let tolerance = 1e-8 * baseline.length_squared();
    ensure!(
        points
            .iter()
            .any(|p| baseline.cross(*p - origin).length() > tolerance),
        "camera-match: {space} points lie on one line. Mark points spread across the subject"
    );
    Ok(())
}

/// The best camera for the marks (multi-start Levenberg–Marquardt).
pub fn fit(marks: &[Mark], w: f64, h: f64, lens: Option<f64>) -> Result<Fit> {
    ensure!(
        marks.len() >= 4,
        "camera-match needs at least 4 points (fewer leave the camera ambiguous); got {}",
        marks.len()
    );
    ensure!(
        [w, h]
            .iter()
            .all(|&x| x > 0.0 && x <= u32::MAX as f64 && x.fract() == 0.0),
        "camera-match: width and height must be positive whole pixel counts"
    );
    check_spread(&marks.iter().map(|m| m.world).collect::<Vec<_>>(), "world")?;
    check_spread(
        &marks
            .iter()
            .map(|m| DVec3::new(m.px[0], m.px[1], 0.0))
            .collect::<Vec<_>>(),
        "image",
    )?;
    let c = marks.iter().map(|m| m.world).sum::<DVec3>() / marks.len() as f64;
    let size = marks
        .iter()
        .map(|m| (m.world - c).length())
        .fold(0.0, f64::max)
        .max(1e-3);
    let lenses: Vec<f64> = match lens {
        Some(l) => vec![l],
        None => vec![18.0, 35.0, 50.0, 85.0, 150.0],
    };
    let mut starts = Vec::new();
    for &l in &lenses {
        // distance at which the points' spread fills about half the frame at this lens
        let base = size * l / 18.0;
        for dist in [0.5, 1.0, 2.0] {
            for yi in 0..12 {
                for pitch in [-50.0f64, -20.0, 0.0, 25.0] {
                    let yaw = (yi as f64 * 30.0).to_radians();
                    let p = pitch.to_radians();
                    let f = DVec3::new(p.cos() * yaw.cos(), p.cos() * yaw.sin(), p.sin());
                    starts.push(Fit {
                        eye: c - f * base * dist,
                        yaw,
                        pitch: p,
                        lens: l,
                    });
                }
            }
        }
    }
    // a short run from every start, then the best few run to convergence
    let mut quick: Vec<(Fit, f64)> = starts
        .into_iter()
        .map(|s| refine(s, marks, w, h, lens, 12))
        .collect();
    quick.sort_by(|a, b| a.1.total_cmp(&b.1));
    let best = quick
        .into_iter()
        .take(8)
        .map(|(f, _)| refine(f, marks, w, h, lens, 200))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .context("camera-match: no solution")?;
    ensure!(best.1.is_finite(), "camera-match: no finite solution");
    Ok(best.0)
}

/// The JSON report of a fit: camera (as a frames.jsonl `cam`), per-point errors and hints.
fn report(fit: &Fit, marks: &[Mark], w: f64, h: f64, fixed_lens: bool) -> Value {
    let f = fit.forward();
    let c = marks.iter().map(|m| m.world).sum::<DVec3>() / marks.len() as f64;
    let d = (c - fit.eye).dot(f).max(0.1);
    let tgt = fit.eye + f * d;
    let r3 = |x: f64| (x * 1e4).round() / 1e4;
    let mut rows = Vec::new();
    let mut sum = 0.0;
    let mut worst: (f64, &str) = (0.0, "");
    let mut behind = Vec::new();
    for m in marks {
        match fit.project(m.world, w, h) {
            Some(p) => {
                let e = ((p[0] - m.px[0]).powi(2) + (p[1] - m.px[1]).powi(2)).sqrt();
                sum += e * e;
                if e > worst.0 {
                    worst = (e, &m.name);
                }
                rows.push(json!({"name": m.name, "px": m.px, "reprojected": [r3(p[0]), r3(p[1])], "error_px": r3(e)}));
            }
            None => {
                behind.push(m.name.clone());
                rows.push(
                    json!({"name": m.name, "px": m.px, "reprojected": null, "error_px": null}),
                );
            }
        }
    }
    let visible = marks.len() - behind.len();
    let rms = (sum / visible.max(1) as f64).sqrt();
    let diag = (w * w + h * h).sqrt();
    let mut hints = Vec::new();
    if !behind.is_empty() {
        hints.push(format!(
            "points behind the fitted camera: {behind:?}; check their world positions"
        ));
    }
    if rms > 0.01 * diag {
        hints.push(format!(
            "poor fit ({:.1} px rms; worst \"{}\" {:.1} px): a point may be swapped or misplaced, the horizon may be tilted (a Lampião camera has no roll), or the lens distorts; mark more points spread over the picture",
            rms, worst.1, worst.0
        ));
    } else if worst.0 > 3.0 * rms.max(0.5) && marks.len() >= 5 {
        hints.push(format!(
            "\"{}\" fits much worse than the others ({:.1} px): check that point",
            worst.1, worst.0
        ));
    }
    if !fixed_lens && marks.len() < 6 {
        hints.push("with fewer than 6 points the lens and distance trade off against each other; pass --lens if it is known".into());
    }
    json!({
        "cam": {"pos": fit.eye.to_array(), "target": tgt.to_array(), "lens": fit.lens},
        "width": w, "height": h,
        "rms_px": (visible > 0).then(|| r3(rms)),
        "max_px": (visible > 0).then(|| r3(worst.0)),
        "points": rows,
        "hints": hints,
    })
}

fn parse_marks(v: &Value) -> Result<Vec<Mark>> {
    let arr = v
        .get("points")
        .and_then(|p| p.as_array())
        .context("points.json needs \"points\": [{\"px\": [x, y], \"world\": [x, y, z]}, …]")?;
    let num = |x: &Value, what: &str| {
        x.as_f64()
            .with_context(|| format!("{what} must be a number"))
    };
    arr.iter()
        .enumerate()
        .map(|(i, p)| {
            let name = p
                .get("name")
                .and_then(|n| n.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("p{}", i + 1));
            let px = p
                .get("px")
                .and_then(|a| a.as_array())
                .filter(|a| a.len() == 2)
                .with_context(|| format!("point \"{name}\": \"px\": [x, y]"))?;
            let wd = p
                .get("world")
                .and_then(|a| a.as_array())
                .filter(|a| a.len() == 3)
                .with_context(|| format!("point \"{name}\": \"world\": [x, y, z]"))?;
            Ok(Mark {
                px: [num(&px[0], "px")?, num(&px[1], "px")?],
                world: DVec3::new(
                    num(&wd[0], "world")?,
                    num(&wd[1], "world")?,
                    num(&wd[2], "world")?,
                ),
                name,
            })
        })
        .collect()
}

/// `lampiao camera-match points.json [--image photo.jpg] [--lens mm] [--out cam.jsonl] [--frame N]`.
pub fn run_cli(args: &[String]) -> Result<()> {
    let Some(path) = args.get(2).filter(|x| !x.starts_with("--")) else {
        bail!("usage: lampiao camera-match points.json [--image photo.jpg] [--lens mm] [--out cam.jsonl] [--frame 1]");
    };
    let v: Value = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| format!("camera-match: reading {path}"))?,
    )
    .with_context(|| format!("camera-match: {path} is not JSON"))?;
    let marks = parse_marks(&v)?;
    let (w, h) = match crate::arg(args, "--image") {
        Some(img) => {
            let (w, h) = image::image_dimensions(&img)
                .with_context(|| format!("camera-match: reading {img}"))?;
            (w as f64, h as f64)
        }
        None => (
            v.get("width")
                .and_then(|x| x.as_f64())
                .context("points.json needs \"width\" and \"height\" (or pass --image)")?,
            v.get("height")
                .and_then(|x| x.as_f64())
                .context("points.json needs \"width\" and \"height\" (or pass --image)")?,
        ),
    };
    let lens = match crate::arg(args, "--lens") {
        Some(s) => Some(s.parse::<f64>().with_context(|| format!("--lens {s}"))?),
        None => v
            .get("lens")
            .filter(|x| !x.is_null())
            .map(|x| {
                x.as_f64()
                    .context("points.json: lens must be a number in millimetres")
            })
            .transpose()?,
    };
    if let Some(l) = lens {
        ensure!(
            l.is_finite() && l > 0.0,
            "--lens must be a positive number of millimetres"
        );
    }
    let f = fit(&marks, w, h, lens)?;
    let mut rep = report(&f, &marks, w, h, lens.is_some());
    if let Some(out) = crate::arg(args, "--out") {
        let frame = crate::arg(args, "--frame")
            .map(|s| s.parse::<i64>().with_context(|| format!("--frame {s}")))
            .transpose()?
            .unwrap_or(1);
        let line =
            json!({"f": frame, "cam": rep["cam"].clone(), "width": w as u32, "height": h as u32});
        std::fs::write(&out, format!("{line}\n"))
            .with_context(|| format!("camera-match: writing {out}"))?;
        rep["out"] = json!(out);
    }
    println!("{}", serde_json::to_string_pretty(&rep)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud() -> Vec<DVec3> {
        vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.2, 0.0, 0.0),
            DVec3::new(1.2, 0.8, 0.0),
            DVec3::new(0.0, 0.8, 0.0),
            DVec3::new(0.0, 0.0, 0.75),
            DVec3::new(1.2, 0.8, 0.75),
            DVec3::new(0.6, 0.4, 1.4),
        ]
    }

    fn marks(cam: &Fit, w: f64, h: f64, pts: &[DVec3]) -> Vec<Mark> {
        pts.iter()
            .enumerate()
            .map(|(i, p)| Mark {
                name: format!("p{i}"),
                px: cam.project(*p, w, h).unwrap(),
                world: *p,
            })
            .collect()
    }

    #[test]
    fn recovers_pose_and_lens_from_seven_points() {
        let truth = Fit {
            eye: DVec3::new(3.0, -2.5, 1.6),
            yaw: 0.0,
            pitch: 0.0,
            lens: 42.0,
        };
        // aim it at the cloud
        let d = DVec3::new(0.6, 0.4, 0.5) - truth.eye;
        let truth = Fit {
            yaw: d.y.atan2(d.x),
            pitch: (d.z / d.length()).asin(),
            ..truth
        };
        let (w, h) = (1920.0, 1080.0);
        let m = marks(&truth, w, h, &cloud());
        let f = fit(&m, w, h, None).unwrap();
        assert!(
            (f.eye - truth.eye).length() < 1e-3,
            "{:?} vs {:?}",
            f.eye,
            truth.eye
        );
        assert!((f.lens - 42.0).abs() < 1e-2, "{}", f.lens);
        let rep = report(&f, &m, w, h, false);
        assert!(rep["rms_px"].as_f64().unwrap() < 0.01);
        assert!(
            rep["hints"].as_array().unwrap().is_empty(),
            "{}",
            rep["hints"]
        );
    }

    #[test]
    fn rejects_ambiguous_marks_and_fractional_resolution() {
        let cam = Fit {
            eye: DVec3::new(0.0, -2.0, 0.0),
            yaw: std::f64::consts::FRAC_PI_2,
            pitch: 0.0,
            lens: 35.0,
        };
        let mut m = marks(&cam, 640.0, 480.0, &cloud()[..5]);
        assert!(fit(&m, 640.5, 480.0, None).is_err());
        for (i, mark) in m.iter_mut().enumerate() {
            mark.px = [i as f64, i as f64 * 2.0];
        }
        assert!(fit(&m, 640.0, 480.0, None)
            .unwrap_err()
            .to_string()
            .contains("image points"));
        for mark in &mut m {
            mark.world = DVec3::ZERO;
        }
        assert!(fit(&m, 640.0, 480.0, None)
            .unwrap_err()
            .to_string()
            .contains("distinct world"));
    }

    #[test]
    fn reprojection_error_excludes_points_behind_the_camera() {
        let cam = Fit {
            eye: DVec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            lens: 35.0,
        };
        let mut m = marks(&cam, 640.0, 480.0, &[DVec3::X, DVec3::X]);
        m[0].px[0] += 4.0;
        m[1].world = -DVec3::X;
        let rep = report(&cam, &m, 640.0, 480.0, true);
        assert_eq!(rep["rms_px"], 4.0);
        assert_eq!(rep["hints"].as_array().unwrap().len(), 1);
        m[0].world = -DVec3::X;
        assert!(report(&cam, &m, 640.0, 480.0, true)["rms_px"].is_null());
    }

    #[test]
    fn known_lens_with_four_points_and_a_swapped_point_is_flagged() {
        let d = DVec3::new(0.6, 0.4, 0.3) - DVec3::new(-2.0, -3.0, 2.0);
        let truth = Fit {
            eye: DVec3::new(-2.0, -3.0, 2.0),
            yaw: d.y.atan2(d.x),
            pitch: (d.z / d.length()).asin(),
            lens: 35.0,
        };
        let (w, h) = (1280.0, 960.0);
        let pts = &cloud()[..5];
        let m = marks(&truth, w, h, pts);
        let f = fit(&m[..4], w, h, Some(35.0)).unwrap();
        assert!((f.eye - truth.eye).length() < 1e-2, "{:?}", f.eye);
        // swap two pixels: the fit gets bad and says so
        let mut bad = m.clone();
        let t = bad[0].px;
        bad[0].px = bad[2].px;
        bad[2].px = t;
        let f = fit(&bad, w, h, None).unwrap();
        let rep = report(&f, &bad, w, h, false);
        assert!(
            rep["hints"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x.as_str().unwrap().contains("poor fit")),
            "{}",
            rep
        );
    }
}
