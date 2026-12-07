# lampiao-montador (`lampiao montar`)

Montagem final do vídeo **sem ffmpeg**, só no macOS. Faz o mesmo que o passo `montar` do
`skill-minilab-v2` (`minilab3d.py::etapa_montar`):

| etapa | ffmpeg hoje | aqui |
|---|---|---|
| demux dos clipes | `-i clip.mp4` | `demux.rs` (MP4 → avcC + tabela de amostras, B-frames reordenados por PTS) |
| decodificação | libavcodec | VideoToolbox (`vt.rs`), saída `420f` (YUV 4:2:0 full range) |
| escala + recorte | `scale=W:H:force_original_aspect_ratio=increase:flags=lanczos,crop=W:H` | Lanczos-3 separável por plano (`quadro.rs::Escala`) |
| nitidez | `cas=0.25` | porte de `cas_slice8` (vf_cas.c), nos 3 planos |
| corte/duração | `fps=24,tpad=stop_mode=clone,-frames:v N` | N quadros por segmento; repete o último se faltar |
| concatenação | concat demuxer + `-c copy` | direto na fila de quadros (sem encode intermediário) |
| legendas | concat de PNGs + `overlay` | PNG → YUVA 4:2:0 recortado nas linhas com alfa; troca no quadro `round(round(t·25)/25·fps)` (grade do image2) |
| stems voz/SFX | `adelay`, `aresample`, `aformat`, `volume`, `amix` | `audio.rs` (symphonia + sinc Kaiser; mono→estéreo a −3 dB) |
| cadeia da voz | `highpass=80,acompressor=...` | biquad RBJ + porte de `compressor()` (af_sidechaincompress.c) |
| room-tone | `anoisesrc=color=brown` (semente aleatória) | mesmo filtro marrom, **semente fixa** (determinístico) |
| música | `-stream_loop -1`, `atrim`, `afade`, `adelay` (8 s com vinheta), `sidechaincompress` | loop, fades lineares a partir de `musica.ini`, mesmo compressor com a voz de chave |
| vinheta | `vinheta.mp3` como entrada extra do `amix` | `audio.extras` (mp3 com gapless, sem o atraso do encoder) |
| mixagem | `amix=inputs=4:normalize=0` (voz mono na 1ª entrada → mix **mono**: SFX/música entram como 0,5·(L+R)) | igual por padrão (`audio.mix_mono: true`); `false` dá estéreo de verdade |
| loudness | `loudnorm=I=-14:TP=-1.5` (dinâmico, 1 passada) | ganho estático medido com `ebur128` + limitador de pico com lookahead (teto TP−0,7 dB antes do AAC) |
| codificação | libx264 CRF 16 (segmentos) + CRF 18 (final) | VideoToolbox H.264 High, 1 geração só (6 Mb/s padrão) |
| AAC | `aac` nativo (trava no ffmpeg 9.1) | AudioToolbox AAC-LC 192 kb/s; priming do `kAudioConverterPrimeInfo` no `elst` + `sgpd/sbgp roll` |
| mux | mov muxer `+faststart` | `mux.rs`: `moov` antes do `mdat`, chunks de 0,5 s intercalados, `colr nclx` full range |

## Uso

```
lampiao montar plano.json saida.mp4 [--threads 2]
```

Eventos no stderr como o resto do lampião: `{"ev":"done","relatorio":{...ms por etapa, lufs_pre_aac...}}`
ou `{"ev":"error","msg":...}`. `--threads` = threads de filtro (padrão 2; decodificação e codificação
são no hardware). Para depuração: `MONTAR_PCM_DEBUG=arq.f32` grava o PCM final antes do AAC e
`MONTAR_STEMS_DEBUG=pasta` grava os stems de voz e SFX.

## Plano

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

Valores em dB do ffmpeg viram lineares aqui (`-18dB` → 0.125893, `1.5dB` → 1.188502, `-20dB` → 0.1).
`camada[].dur` segue o `camada.txt` (o último item sem `duration` do concat é descartado).
`qualidade` (0–1) troca o bitrate médio pelo modo qualidade do VideoToolbox.

## Desenvolvimento

O crate compila sozinho (bem mais leve que o lampião inteiro):

```
nice -n 10 cargo build --release -j 2 --manifest-path crates/montador/Cargo.toml
crates/montador/target/release/montar plano.json saida.mp4
```

## Resultados (contar-ate-100, 07/12/2026)

| | Short 9:16 | Longo 16:9 |
|---|---|---|
| quadros / duração | 815 / 33,996 s | 3035 / 126,445 s |
| tempo (relógio, `nice`, carga 4–6) | ~15–17 s | 60,5 s |
| ffmpeg (passo `montar`) | ~40 s | 249 s (`final.log`) |
| SSIM contra a saída do ffmpeg | 0,9916 (mín. 0,982) | 0,9885 (mín. 0,972) |
| loudness | -14,0 LUFS, TP -2,1 | -14,0 LUFS, TP -2,1 (ffmpeg: -14,5) |
| memória (RSS máx.) | ~225 MB | ~480 MB |
