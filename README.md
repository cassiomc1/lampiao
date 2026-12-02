# lampião

Renderizador 3D **headless** em Rust (wgpu: Metal no Mac, Vulkan no Linux/Colab), feito para **agentes**:
sem interface gráfica, entrada em JSON, saída em JPEG + eventos JSON. Substitui o Blender/Cycles no pipeline
realista do canal *O Último Fósforo*.

- **Entrada:** `scene.json` (cena) + `frames.jsonl` (um quadro por linha, só o que muda). Formato: [`docs/FORMATO.md`](docs/FORMATO.md) ou `lampiao spec`.
- **Ponte:** `py/rodar.py` roda os `cenas_real.py` escritos para o Blender **sem alterá-los**, trocando `bpy`/`mathutils`/`real`.
- **Agentes:** veja [`AGENTS.md`](AGENTS.md).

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
| personagens | esqueleto/skin glTF e animação de nós (Mixamo, Meshy, Tripo, Roblox R6) |
| física | corpo rígido pré-calculado (rapier3d): quedas, quiques, rampas, gravidade ajustável |
| luz | oclusão do céu (interiores escuros), luz esférica com raio (como o Blender) |
| pós | bloom em cadeia de mips, exposição, AgX (Punchy), superamostragem 2× |
| saída | JPEG paralelo, `--skip-existing`, `--only A-B`, capas com resolução própria |

## Velocidade (medida)

| cena | lampião (Apple M2 integrado) | Cycles 32 spp + OIDN (NVIDIA L4) |
|---|---|---|
| carona-estrada, longo 1280×720, névoa + faróis + chuva | **0,15 s/quadro** | ~5 s/quadro |
| carona-estrada, Short 720×1280 | **0,21 s/quadro** | ~3–5 s/quadro |

(medido em 02/12/2026 com oclusão do céu e sombras macias ligadas; borrão de movimento multiplica pelo nº de sub-quadros)

Um vídeo longo de ~4.700 quadros sai em ~12 min no Mac (o Cycles levava ~6 h no Colab). Sem denoiser.

## O que ainda NÃO faz

- **ponte** para os scripts dos outros canais (`blender_studio.py`: Rolou o Dado, Mini Mundi Lab, Nellinha Blox).
  O motor já tem o que eles usam (esqueleto, toon, contorno, DOF, física, texto, cartões 2D), mas falta um
  `py/lampiao_studio.py` que imite aquelas funções, como `py/lampiao_real.py` faz com o `real.py`;
- rigs montados por código no Blender (o avatar do Nellinha Blox é criado com armature via `bpy.ops`): só GLB com skin;
- shape keys (morph targets) do glTF;
- iluminação global de verdade (há só um "bounce" aproximado), cáusticas, subsurface;
- nós de material arbitrários (só os padrões usados no `real.py`), modificadores (bevel é ignorado).

## Diferenças vs. Cycles nos vídeos do fósforo

- No `real.py` o estado de cada quadro é escrito por Python, sem keyframes, então o borrão de movimento do Cycles
  não tem efeito; a ponte deixa `motion_blur` desligado para bater.
- O quarto do porta-3h no Cycles tem paredes e chão pretos por um artefato (as faces da caixa de névoa coincidem com
  as paredes); a ponte imita (`fog_border_dark`). **A conferir:** o piso do posto (carona) também está na face de
  baixo de uma caixa de névoa e fica preto com a imitação; ainda não há quadro do Cycles desse plano para comparar.
- Interiores fechados (carro, quarto) não têm iluminação global: o lampião fica um pouco mais escuro nos cantos.
- O Cycles não usa glare: a ponte deixa `bloom` em 0.

## Colab / Linux

Precisa de Vulkan: no Colab L4 instale `libnvidia-gl-<versão do driver>` e `vulkan-tools`/`libvulkan1`
(o mesmo pacote que o EEVEE exige). `colab/setup.sh` faz tudo (driver Vulkan, Rust, build, `lampiao probe`) a partir de `/content/lp.tgz`. **Ainda não testado no L4** (não dá para abrir uma 2ª L4 enquanto outro render roda).
