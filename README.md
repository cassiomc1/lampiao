# lampião

Renderizador 3D **headless** em Rust (wgpu: Metal no Mac, Vulkan no Linux/Colab), feito para **agentes**:
sem interface gráfica, entrada em JSON, saída em JPEG + eventos JSON. Substitui o Blender/Cycles no pipeline
realista do canal *O Último Fósforo*.

- **Entrada:** `scene.json` (cena) + `frames.jsonl` (um quadro por linha, só o que muda). Formato: [`docs/FORMATO.md`](docs/FORMATO.md) ou `lampiao spec`.
- **Ponte do fósforo:** `py/rodar.py` roda os `cenas_real.py` escritos para o Blender **sem alterá-los**, trocando `bpy`/`mathutils`/`real`.
- **Ponte universal:** `py/lampiao_blender.py` roda qualquer script de cena (blender_studio: Rolou o Dado, Roll the What If,
  Mini Mundi Lab, Nellinha Blox) no Blender headless e exporta o estado de cada quadro em vez de renderizar.
- **Agentes:** veja [`AGENTS.md`](AGENTS.md).
- **DuMalEngine:** `lampiao snapshot snapshot.json --out quadro.png [--width N --height N --samples N]` renderiza direto o
  `RemoteSceneSnapshot` do DuMalEngine (Three.js, Y para cima) e substitui o backend `blender_cycles` do `colab-renderer`
  (que abria o Blender a cada quadro). Aceita `-` para ler o JSON do stdin. Código em `src/snapshot.rs`.

```bash
cargo build --release
python3 py/rodar.py ../ricksclips/fosforo-1/porta-3h/cenas_real.py --out /tmp/porta -- --mode long --qa
./target/release/lampiao render /tmp/porta/scene.json /tmp/porta/frames.jsonl --out /tmp/porta/frames
```

## O que faz

| recurso | como |
|---|---|
| GLB (Meshy/Tripo) com textura, normal map e metal/rugosidade | `gltf`, Y-up → Z-up como o importador do Blender |
| primitivas iguais às do Blender | caixa, plano, cone/cilindro, esfera |
| materiais | PBR (GGX), textura + relevo (UV ou triplanar), reboco procedural, chão molhado, vidro/embaçado, emissão, chama pintada |
| luzes | ponto, spot, sol e área em watts do Blender, sombras (cubo para pontuais, PCF) |
| céu | HDRI equiretangular + irradiância difusa, mistura de amanhecer, giro |
| névoa volumétrica | raymarch com espalhamento de Henyey-Greenstein e sombras das luzes (feixe dos faróis) |
| chuva e capim | instâncias calculadas no próprio lampião (gotas caem com o tempo; lâminas de capim) |
| texto 3D | letras rasterizadas (TTF) num plano |
| câmera | profundidade de campo (f/, foco no alvo), borrão de movimento por sub-quadros |
| estilo | cel/toon por material, contorno de tinta nas silhuetas |
| personagens | esqueleto/skin glTF, animação de nós, shape keys (morph targets) e pose de ossos por quadro (rigs montados por código no Blender) |
| física | corpo rígido pré-calculado (rapier3d): quedas, quiques, rampas, gravidade ajustável |
| luz | oclusão do céu (interiores escuros), luz esférica com raio (como o Blender) |
| pós | bloom em cadeia de mips, exposição, AgX por LUT 3D tirada do OCIO do Blender (base, Punchy, contrastes, Standard), superamostragem 2× |
| saída | JPEG paralelo, `--skip-existing`, `--only A-B`, capas com resolução própria |

## Velocidade (medida)

| cena | lampião (Apple M2 integrado) | Cycles 32 spp + OIDN (NVIDIA L4) |
|---|---|---|
| carona-estrada, longo 1280×720, névoa + faróis + chuva | **0,15 s/quadro** | ~5 s/quadro |
| carona-estrada, Short 720×1280 | **0,21 s/quadro** | ~3–5 s/quadro |
| carona-estrada, longo, com borrão de movimento (5 sub-quadros) | ~1 s/quadro | — |
| gravidade (Rolou o Dado), Short, via ponte universal | **0,13 s/quadro** | EEVEE |
| Nellinha Blox (rig por código), Short, via ponte universal | **0,11 s/quadro** | EEVEE |

(medido em 02/12/2026 com oclusão do céu e sombras macias ligadas; borrão de movimento multiplica pelo nº de sub-quadros)

Um vídeo longo de ~4.700 quadros sai em ~12 min no Mac (o Cycles levava ~6 h no Colab). Sem denoiser.

## O que ainda NÃO faz

- iluminação global de verdade (há só um "bounce" aproximado), cáusticas, subsurface;
- na ponte universal: modificadores animados (exceto armature/shape keys) saem congelados; texturas procedurais
  (ruído, madeira do `mat_master_stylized`) viram cor média; texto 3D que muda por quadro;
- nós de material arbitrários (só os padrões usados no `real.py`), modificadores (bevel é ignorado).

## Diferenças vs. Cycles nos vídeos do fósforo

- Calibrado contra o Cycles (02/12): ponto, esfera grande, área e sol batem a ±2 níveis de 8 bits; a curva AgX é a do
  OCIO do Blender. Spot: a borda do cone sai ~10 níveis mais clara que no Cycles.
- No `real.py` o estado de cada quadro é escrito por Python, sem keyframes, então o borrão de movimento do Cycles
  não tinha efeito; aqui ele sai de verdade (obturador 0,4, como o `real.py` pede).
- O quarto do porta-3h e o piso do posto (carona) no Cycles ficam pretos por um artefato (as faces da caixa de névoa
  coincidem com as superfícies); a ponte imita (`fog_border_dark`) — conferido com quadro do Cycles nos dois.
- Mão com o fósforo: a luz da ponta fica dentro da casca da chama; no Cycles a esfera de 1,2 cm "vaza" por ela. Aqui o
  mapa de sombra ignora o que está dentro do raio da luz e as sombras macias (PCSS) valem para qualquer raio.
  Ainda fica um pouco mais escura que no Cycles (falta o rebote de GI no polegar).
- Teto da cobertura do posto e cantos de interiores: mais escuros que no Cycles (sem GI).
- Interiores fechados (carro, quarto) não têm iluminação global: o lampião fica um pouco mais escuro nos cantos.
- O Cycles não usa glare: a ponte deixa `bloom` em 0.

## Colab / Linux

Precisa de Vulkan: no Colab L4 instale `libnvidia-gl-<versão do driver>` e `vulkan-tools`/`libvulkan1`
(o mesmo pacote que o EEVEE exige). `colab/setup.sh` faz tudo (driver Vulkan, Rust, build, `lampiao probe`) a partir de `/content/lp.tgz`. **Ainda não testado no L4** (não dá para abrir uma 2ª L4 enquanto outro render roda).
