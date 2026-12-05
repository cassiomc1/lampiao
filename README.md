# lampião

Renderizador 3D **headless** em Rust (wgpu: Metal no Mac, Vulkan no Linux/Colab), feito para **agentes**:
sem interface gráfica, entrada em JSON, saída em JPEG/PNG + eventos JSON. Uma alternativa rápida ao Blender/Cycles
para quadros e vídeos que não precisam de iluminação global.

- **Entrada:** `scene.json` (cena) + `frames.jsonl` (um quadro por linha, só o que muda). Formato: [`docs/FORMATO.md`](docs/FORMATO.md) ou `lampiao spec`.
- **Ponte do Blender:** `py/lampiao_blender.py` roda um script de cena do Blender no Blender headless e exporta o estado
  de cada quadro (transformações, câmera, luzes, materiais, mundo, ossos, shape keys) em vez de renderizar.
- **DuMalEngine:** `lampiao snapshot snapshot.json --out quadro.png [--width N --height N --samples N]` renderiza direto o
  `RemoteSceneSnapshot` do DuMalEngine (Three.js, Y para cima). Aceita `-` para ler o JSON do stdin. Código em `src/snapshot.rs`.
- **Agentes:** veja [`AGENTS.md`](AGENTS.md).

```bash
cargo build --release
./target/release/lampiao render scene.json frames.jsonl --out frames
./target/release/lampiao snapshot snapshot.json --out quadro.png
```

## O que faz

| recurso | como |
|---|---|
| GLB com textura, normal map e metal/rugosidade | `gltf`, Y-up → Z-up como o importador do Blender |
| primitivas iguais às do Blender | caixa, plano, cone/cilindro, esfera |
| materiais | PBR (GGX), textura + relevo (UV ou triplanar), reboco procedural, chão molhado, vidro/embaçado, emissão, chama pintada |
| luzes | ponto, spot, sol e área em watts do Blender, sombras (cubo para pontuais, PCF) |
| céu | HDRI equiretangular + irradiância difusa, mistura de amanhecer, giro |
| névoa volumétrica | raymarch com espalhamento de Henyey-Greenstein e sombras das luzes |
| chuva e capim | instâncias calculadas no próprio lampião |
| texto 3D | letras rasterizadas (TTF) num plano |
| câmera | profundidade de campo (f/, foco no alvo), borrão de movimento por sub-quadros |
| estilo | cel/toon por material, contorno de tinta nas silhuetas |
| personagens | esqueleto/skin glTF, animação de nós, shape keys (morph targets) e pose de ossos por quadro |
| física | corpo rígido pré-calculado (rapier3d): quedas, quiques, rampas, gravidade ajustável |
| luz | oclusão do céu (interiores escuros), luz esférica com raio (como o Blender) |
| pós | bloom em cadeia de mips, exposição, AgX por LUT 3D tirada do OCIO do Blender (base, Punchy, contrastes, Standard), superamostragem 2× |
| saída | JPEG paralelo, `--skip-existing`, `--only A-B`, resolução própria por quadro |

## Velocidade (medida)

| cena | lampião (Apple M2 integrado) | Cycles 32 spp + OIDN (NVIDIA L4) |
|---|---|---|
| exterior 1280×720, névoa + faróis + chuva | **0,15 s/quadro** | ~5 s/quadro |
| exterior 720×1280, mesma cena | **0,21 s/quadro** | ~3–5 s/quadro |
| exterior 1280×720 com borrão de movimento (5 sub-quadros) | ~1 s/quadro | — |

(com oclusão do céu e sombras macias ligadas; o borrão de movimento multiplica o custo pelo nº de sub-quadros; sem denoiser)

## O que ainda NÃO faz

- iluminação global de verdade (há só um "bounce" aproximado), cáusticas, subsurface;
- na ponte do Blender: modificadores animados (exceto armature/shape keys) saem congelados; texturas procedurais
  viram cor média; texto 3D que muda por quadro;
- nós de material arbitrários, modificadores (bevel é ignorado).

## Diferenças vs. Cycles

- Calibrado contra o Cycles: ponto, esfera grande, área e sol batem a ±2 níveis de 8 bits; a curva AgX é a do OCIO do
  Blender. Spot: a borda do cone sai ~10 níveis mais clara que no Cycles.
- Sem iluminação global, tetos, cantos e interiores fechados ficam mais escuros que no Cycles.
- O Cycles não usa glare: a ponte do Blender deixa `bloom` em 0.
- Luz dentro de uma casca fina (por exemplo, a ponta de uma chama): no Cycles a esfera da luz "vaza" pela casca. Aqui o
  mapa de sombra ignora o que está dentro do raio da luz, e as sombras macias (PCSS) valem para qualquer raio.

## Colab / Linux

Precisa de Vulkan: no Colab L4 instale `libnvidia-gl-<versão do driver>` e `vulkan-tools`/`libvulkan1`.
`colab/setup.sh` faz tudo (driver Vulkan, Rust, build, `lampiao probe`) a partir de `/content/lp.tgz`.
**Ainda não testado no L4.**
