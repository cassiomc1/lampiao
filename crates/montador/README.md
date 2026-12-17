# lampiao-montador (`lampiao assemble`, formerly `lampiao montar`)

Final video assembly **without ffmpeg**, macOS only. It does the same as the `montar` step of
`skill-minilab-v2` (`minilab3d.py::etapa_montar`):

| step | ffmpeg today | here |
|---|---|---|
| clip demux | `-i clip.mp4` | `demux.rs` (MP4 → avcC + sample table, B-frames reordered by PTS) |
| decoding | libavcodec | VideoToolbox (`vt.rs`), `420f` output (full-range YUV 4:2:0) |
| scale + crop | `scale=W:H:force_original_aspect_ratio=increase:flags=lanczos,crop=W:H` | separable Lanczos-3 per plane (`frame.rs::Scaler`) |
| sharpening | `cas=0.25` | port of `cas_slice8` (vf_cas.c), on all 3 planes |
| trim/duration | `fps=24,tpad=stop_mode=clone,-frames:v N` | N frames per segment; repeats the last one if short |
| concatenation | concat demuxer + `-c copy` | straight into the frame queue (no intermediate encode) |
| captions | PNG concat + `overlay` | PNG → YUVA 4:2:0 cropped to the rows with alpha; switches at frame `round(round(t·25)/25·fps)` (image2 grid) |
| voice/SFX stems | `adelay`, `aresample`, `aformat`, `volume`, `amix` | `audio.rs` (symphonia + Kaiser sinc; mono→stereo at −3 dB) |
| voice chain | `highpass=80,acompressor=...` | RBJ biquad + port of `compressor()` (af_sidechaincompress.c) |
| room tone | `anoisesrc=color=brown` (random seed) | same brown filter, **fixed seed** (deterministic) |
| music | `-stream_loop -1`, `atrim`, `afade`, `adelay` (8 s with the intro sting), `sidechaincompress` | loop, linear fades from `musica.ini`, same compressor keyed by the voice |
| intro sting | `vinheta.mp3` as an extra `amix` input | `audio.extras` (gapless mp3, without the encoder delay) |
| mixing | `amix=inputs=4:normalize=0` (mono voice on the 1st input → **mono** mix: SFX/music enter as 0.5·(L+R)) | same by default (`audio.mix_mono: true`); `false` gives true stereo |
| loudness | `loudnorm=I=-14:TP=-1.5` (dynamic, 1 pass) | static gain measured with `ebur128` + lookahead peak limiter (ceiling TP−0.7 dB before AAC) |
| encoding | libx264 CRF 16 (segments) + CRF 18 (final) | VideoToolbox H.264 High, a single generation (6 Mb/s default) |
| AAC | native `aac` (hangs in ffmpeg 9.1) | AudioToolbox AAC-LC 192 kb/s; `kAudioConverterPrimeInfo` priming in `elst` + `sgpd/sbgp roll` |
| mux | mov muxer `+faststart` | `mux.rs`: `moov` before `mdat`, interleaved 0.5 s chunks, full-range `colr nclx` |

## Usage

```
lampiao assemble plan.json output.mp4 [--threads 2]   # `lampiao montar` still works
```

Events on stderr like the rest of Lampião: `{"ev":"done","relatorio":{...ms per step, lufs_pre_aac...}}`
or `{"ev":"error","msg":...}`. `--threads` = filter threads (default 2; decoding and encoding
run in hardware). For debugging: `MONTAR_PCM_DEBUG=file.f32` writes the final PCM before AAC and
`MONTAR_STEMS_DEBUG=folder` writes the voice and SFX stems.

## Plan

The plan's JSON keys are Portuguese on purpose: they are the contract with the video pipeline that writes
`plano.json`.

```json
{
  "w": 1080, "h": 1920, "fps": 24, "dur": 33.996,
  "video": {
    "segmentos": [{"src": "r3d/s1-.../clip.mp4", "quadros": 88}],
    "nitidez": 0.25,
    "camada": [{"png": "quadros/vazio.png", "dur": 0.12}, {"png": "quadros/l-bad886574f.png", "dur": 0.268}],
    "camada_grade": 25,
    "camada_faixa_limitada": false,
    "bitrate": 6000000,
    "qualidade": null
  },
  "audio": {
    "voz": [{"src": "voz/s1-b73d5f7f52.wav", "ini": 0.12}],
    "sfx": [{"src": ".../confirmation_001.ogg", "ini": 1.877, "vol": 0.34}],
    "extras": [{"src": ".../vinheta.mp3", "ini": 0.0}],
    "voz_proc": {"highpass": 80, "comp": {"threshold": 0.125893, "ratio": 2.5, "attack": 8, "release": 120, "makeup": 1.188502}},
    "room_tone": {"amp": 0.010, "lowpass": 800, "vol": 0.1, "semente": 2026},
    "musica": {"src": "musica.wav", "vol": 0.22, "fade_in": 1.0, "fade_out": 2.5, "loop": true, "ini": 0.0,
               "sidechain": {"threshold": 0.03, "ratio": 6, "attack": 40, "release": 450}},
    "lufs": -14.0, "tp": -1.5, "bitrate": 192000, "mix_mono": true
  }
}
```

| key | meaning |
|---|---|
| `segmentos[].quadros` | frames taken from each clip |
| `nitidez` | sharpening strength (CAS) |
| `camada`, `camada_grade`, `camada_faixa_limitada` | caption layer, its time grid, limited-range conversion |
| `qualidade` | 0–1: VideoToolbox quality mode instead of the average bitrate |
| `voz`, `voz_proc` | voice stems and the voice chain |
| `musica`, `semente` | music track; room-tone noise seed |

ffmpeg dB values become linear here (`-18dB` → 0.125893, `1.5dB` → 1.188502, `-20dB` → 0.1).
`camada[].dur` follows `camada.txt` (the concat's last item without `duration` is dropped).

## Development

The crate builds on its own (much lighter than the whole of Lampião):

```
nice -n 10 cargo build --release -j 2 --manifest-path crates/montador/Cargo.toml
crates/montador/target/release/montar plano.json saida.mp4
```

## Results (contar-ate-100, 2026-12-07)

| | Short 9:16 | Long 16:9 |
|---|---|---|
| frames / duration | 815 / 33.996 s | 3035 / 126.445 s |
| time (wall clock, `nice`, load 4–6) | ~15–17 s | 60.5 s |
| ffmpeg (`montar` step) | ~40 s | 249 s (`final.log`) |
| SSIM against the ffmpeg output | 0.9916 (min. 0.982) | 0.9885 (min. 0.972) |
| loudness | -14.0 LUFS, TP -2.1 | -14.0 LUFS, TP -2.1 (ffmpeg: -14.5) |
| memory (max RSS) | ~225 MB | ~480 MB |
