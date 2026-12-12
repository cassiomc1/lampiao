//! Check camera geometry directly, independently of GPU-specific pixel rounding.
use std::{fs, process::Command};

#[test]
#[ignore = "needs a GPU: cargo test --release --test panorama -- --ignored"]
fn panoramic_beauty_ids_and_depth_agree_with_upscaling() {
    let dir = std::env::temp_dir().join(format!("lampiao-panorama-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("scene.json"),
        r#"{
          "width":256, "height":128, "format":"png", "ss":1,
          "world":{"color":[0,0,0]},
          "post":{"engine":"path","samples":4,"denoise":false,"bloom":0,
                  "upscale":true,"aov":["object","depth"]},
          "materials":{"light":{"emit":[1,1,1],"emit_k":4,"unlit":true}},
          "objects":[
            {"kind":"mesh","name":"front","mesh":{"prim":"sphere","r":0.4},"loc":[2,2,0],"mat":"light"},
            {"kind":"mesh","name":"rear","mesh":{"prim":"sphere","r":0.4},"loc":[2,-2,0],"mat":"light"},
            {"kind":"mesh","name":"upper","mesh":{"prim":"sphere","r":0.4},"loc":[0,2.44949,1.41421],"mat":"light"}
          ]
        }"#,
    ).unwrap();
    fs::write(
        dir.join("frames.jsonl"),
        r#"{"f":1,"cam":{"pos":[0,0,0],"target":[0,1,0],"projection":"equirect"}}
{"f":2,"cam":{"pos":[0,0,0],"target":[0,1,0],"projection":"fisheye"}}
{"f":3,"cam":{"pos":[0,0,0],"target":[0,1,0],"projection":"fisheye","fov":120}}
"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_lampiao"))
        .current_dir(&dir)
        .args(["render", "scene.json", "frames.jsonl", "--out", "."])
        .output()
        .unwrap();
    let events = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{events}");
    assert!(!events.contains("raster used perspective"), "{events}");
    // Two spheres at 45 and 135 degrees azimuth, one at 30 degrees elevation.
    for (frame, x, y, id) in [
        (1, 160, 64, 1),
        (1, 224, 64, 2),
        (2, 192, 64, 1),
        (2, 128, 21, 3),
        (3, 224, 64, 1),
    ] {
        let load =
            |suffix: &str| image::open(dir.join(format!("f{frame:04}{suffix}.png"))).unwrap();
        let beauty = load("").to_rgb8();
        let ids = load(".object").to_luma16();
        let depth = load(".depth").to_luma16();
        for size in [beauty.dimensions(), ids.dimensions(), depth.dimensions()] {
            assert_eq!(size, (256, 128));
        }
        assert_eq!(ids.get_pixel(x, y)[0], id, "frame {frame}, ({x}, {y})");
        assert!(beauty.get_pixel(x, y)[0] > 150, "frame {frame}, ({x}, {y})");
        // Radial distance is sqrt(8) - 0.4 m, including the rear hemisphere.
        assert!(
            (240..=247).contains(&depth.get_pixel(x, y)[0]),
            "frame {frame}, ({x}, {y})"
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
