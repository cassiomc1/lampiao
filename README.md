# lampião

Renderizador 3D **headless** em Rust (wgpu: Metal no Mac, Vulkan no Linux/Colab) para **agentes**: a cena é um
arquivo, o comando é outro, e o resultado são imagens + eventos JSON no stderr. Sem interface gráfica, sem `.blend` e sem
programa com janela — substitui o Blender/Cycles onde não há mão humana no meio (quadros, vídeos, variações e conferências
em lote), com um formato próprio, determinístico: o mesmo arquivo dá a mesma imagem.

- **Entrada:** `scene.json` (cena inteira) + `frames.jsonl` (um quadro por linha, só o que muda; mudanças persistem).
  Formato completo em [`docs/FORMATO.md`](docs/FORMATO.md) ou `lampiao spec` — metros, Z para cima, radianos, lente em mm.
- **Malhas:** GLB/glTF (textura, normal map, metal/rugosidade, esqueleto, shape keys), primitivas (caixa, plano,
  cone/cilindro, esfera), malha bruta (`prim: "raw"`), texto TTF, capim, chuva e instâncias (`kind: "instance"`).
- **Saída:** `<pasta>/fNNNN.jpg` (JPEG) ou `.png` (PNG com alfa, `post.transparent`), mais eventos JSON no stderr.
- **Snapshot:** `lampiao snapshot snapshot.json --out quadro.png` renderiza um `RemoteSceneSnapshot` do DuMalEngine
  (Three.js, Y para cima) ou qualquer JSON no mesmo formato; aceita `-` para ler do stdin.
- **Agentes:** veja [`AGENTS.md`](AGENTS.md).

```bash
cargo build --release
./target/release/lampiao render scene.json frames.jsonl --out frames
./target/release/lampiao snapshot snapshot.json --out quadro.png
./target/release/lampiao spec
```

## Exemplo

`scene.json` (cena inteira; caminhos relativos à pasta dele):

```json
{
  "width": 960, "height": 540, "ss": 2,
  "post": {"gi": 0.4, "bounce": 0.02},
  "world": {"color": [0.02, 0.03, 0.05]},
  "materials": {
    "chao": {"base": [0.82, 0.82, 0.82], "rough": 0.6},
    "parede": {"base": [0.12, 0.65, 0.2], "rough": 0.6},
    "pele": {"base": [1.0, 0.74, 0.62], "rough": 0.45, "sss": 0.6, "sss_radius": 0.012}
  },
  "objects": [
    {"name": "chao", "kind": "mesh", "mesh": {"prim": "plane", "size": [16, 16]}, "mat": "chao"},
    {"name": "parede", "kind": "mesh", "mesh": {"prim": "box", "size": [10, 0.2, 4]}, "loc": [0, 3.5, 2], "mat": "parede"},
    {"name": "sol", "kind": "light", "type": "SUN", "energy": 4, "size": 0.08, "rot": [0.9, 0.2, 0.5]},
    {"name": "esfera", "kind": "mesh", "mesh": {"prim": "sphere", "r": 0.5}, "loc": [0, 0, 0.5], "mat": "pele"},
    {"name": "tronco", "kind": "mesh", "mesh": {"prim": "cyl", "r": 0.07, "h": 1.8}, "loc": [0, 0, 0.9], "hide": true},
    {"name": "arvores", "kind": "instance", "of": 4, "grid": [4, 3, 1], "spacing": [1.2, 1.2, 0],
     "jitter": 0.3, "spin": 3.14, "seed": 7, "loc": [-3.4, 1.8, 0]}
  ]
}
```

`frames.jsonl` (só o que muda, uma linha por quadro; `mat` por material e `set` por objeto):

```jsonl
{"f": 1, "cam": {"pos": [-5, -6, 2.5], "target": [0, 0, 0.9], "lens": 42}}
{"f": 2, "cam": {"pos": [0, -7, 2.5], "target": [0, 0, 0.9], "lens": 42}, "env": {"dawn": 0.3}}
```

A árvore (`of: 4`) é só um protótipo `hide`: a malha é uma e as 12 cópias são matrizes na GPU, na posição do
protótipo (`loc`), com deslocamento e giro determinísticos (`jitter`, `spin`, `seed`). `"vis": {"cam": false}` deixa
um objeto invisível à câmera mas ainda fazendo sombra (shadow catcher). Com `post.transparent`, grave `.png` (ponha
`out` terminando em `.png` em cada quadro) para o alfa 0 do fundo aparecer — `.jpg` não tem alfa.

## O que faz

| recurso | como |
|---|---|
| GLB com textura, normal map e metal/rugosidade | `gltf`, Y-up → Z-up |
| primitivas | caixa, plano, cone/cilindro, esfera, malha bruta (`prim: "raw"`) |
| materiais | PBR (GGX), textura + relevo (UV ou triplanar), reboco procedural, chão molhado, vidro/embaçado, emissão, chama pintada, subsurface (`sss`, `sss_radius`) |
| luzes | ponto, spot, sol e área em watts, sombras (cubo para pontuais, PCF) e sombra recortada pelo alfa (folhas, grades) |
| céu | HDRI equiretangular + irradiância difusa, mistura de amanhecer, giro e cor de fundo só-câmera |
| névoa volumétrica | raymarch com espalhamento de Henyey-Greenstein e sombras das luzes |
| chuva, capim e instâncias | `kind: "rain"`, `"grass"` e `"instance"`: a malha é uma só e as cópias são matrizes na GPU |
| texto 3D | letras rasterizadas (TTF) num plano |
| câmera | profundidade de campo (f/, foco no alvo), borrão de movimento por sub-quadros |
| estilo | cel/toon por material, contorno de tinta nas silhuetas |
| personagens | esqueleto/skin glTF, animação de nós, shape keys (morph targets) e pose de ossos por quadro |
| física | corpo rígido pré-calculado (rapier3d): quedas, quiques, rampas, gravidade ajustável |
| luz | oclusão do céu (interiores escuros), luz esférica com raio, indireta por tela (`gi`, um rebatimento) |
| path tracing | `post.engine: "path"`: rebatimentos reais, vidro com refração, sombras macias, DoF de lente fina, relevo e normal map, denoiser; determinístico |
| passes (AOV) | `post.aov`: profundidade (cm), normal, albedo, id de objeto e de material em PNG ao lado de cada quadro, nos dois motores |
| visibilidade aos raios | `vis` por objeto (câmera, sombra, difusa, brilho) |
| pós | bloom em cadeia de mips, exposição, AgX (LUT 3D), superamostragem 2×, film transparente (PNG com alfa) |
| saída | JPEG/PNG em paralelo, `--skip-existing`, `--only A-B`, `--every N`, `--threads N`, resolução própria por quadro |

## Velocidade (medida)

| cena | lampião (Apple M2 integrado) | ray tracer de referência (32 spp + denoise, NVIDIA L4) |
|---|---|---|
| exterior 1280×720, névoa + faróis + chuva | **0,15 s/quadro** | ~5 s/quadro |
| exterior 720×1280, mesma cena | **0,21 s/quadro** | ~3–5 s/quadro |
| exterior 1280×720 com borrão de movimento (5 sub-quadros) | ~1 s/quadro | — |

(com oclusão do céu e sombras macias ligadas; o borrão de movimento multiplica o custo pelo nº de sub-quadros; sem
denoiser — o render é determinístico, não faz falta. O `gi` custa um passe a meia resolução e uma soma no HDR, só quando
ligado.)

## Limites

- no raster, iluminação global de um rebatimento por tela (`post.gi`): só vê o que está no quadro — tetos, cantos e
  interiores fechados ficam mais escuros; use `post.engine: "path"` quando a luz rebatida importar (mais lento,
  sem névoa/borrão de movimento/contorno por enquanto — veja `docs/FORMATO.md`);
- subsurface aproximado (difusão por wrap e translucidez, não um "random walk");
- passes só de profundidade, normal, albedo e ids (sem névoa, sombra ou vetor de movimento; sem EXR); formas de luz de área (retângulo/disco), absorção
  volumétrica, deslocamento e portais de luz;
- `instance`: a cópia parte da posição do protótipo no carregamento (uma pose de esqueleto animada não vai junto);
- sem modificador procedural (bevel é ignorado) e sem nós de material arbitrários: o material é o que está no formato;
- a sombra recortada pelo alfa é binária (alfa < 0,5): o vidro faz sombra opaca;
- calibrado contra um ray tracer de referência: ponto, esfera grande, área e sol batem a ±2 níveis de 8 bits; a borda do
  cone do spot sai ~10 níveis mais clara;
- luz dentro de uma casca fina (por exemplo, a ponta de uma chama): a esfera da luz "vaza" pela casca na referência. Aqui o
  mapa de sombra ignora o que está dentro do raio da luz, e as sombras macias (PCSS) valem para qualquer raio.

## Rumo a Blender + Cycles

O plano para cobrir o que o Blender e o Cycles fazem, sem interface e sem programa externo, está em
[`docs/ROTEIRO.md`](docs/ROTEIRO.md).

## Vindo de uma cena do Blender (opcional)

Se a cena já existe como script do Blender, a ponte roda o script **no Blender instalado** (headless, `blender -b`), avalia
cada quadro e grava `scene.json` + `frames.jsonl` (transformações, câmera, luzes, materiais, mundo, ossos e shape keys); o
lampião renderiza sozinho depois. É o único ponto do projeto que usa outro programa: serve para migrar cenas prontas — uma
cena nova vai direto no `scene.json`, sem Blender.

```bash
blender -b -P py/lampiao_blender.py -- cena.py --out pasta
./target/release/lampiao render pasta/scene.json pasta/frames.jsonl --out frames
```

Limites ao migrar: modificadores animados (exceto armature/shape keys) saem congelados; texturas procedurais viram cor
média; texto 3D que muda por quadro não é seguido.

## Testes

`cargo test --release` — 36 testes: validação WGSL de todos os shaders, ordem dos campos do uniforme do quadro,
instâncias, visibilidade aos raios, PNG com alfa, BVH, shader do path tracer, codificação dos passes e derivadas de tela antes de qualquer saída nos fragment shaders.

## Colab / Linux

Precisa de Vulkan: no Colab L4 instale `libnvidia-gl-<versão do driver>` e `vulkan-tools`/`libvulkan1`.
`colab/setup.sh` faz tudo (driver Vulkan, Rust, build, `lampiao probe`) a partir de `/content/lp.tgz`.
**Ainda não testado no L4.**
