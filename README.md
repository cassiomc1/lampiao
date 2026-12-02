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
| pós | bloom em cadeia de mips, exposição, AgX (Punchy), superamostragem 2× |
| saída | JPEG paralelo, `--skip-existing`, `--only A-B`, capas com resolução própria |

## Velocidade (medida)

| cena | lampião (Apple M2 integrado) | Cycles 32 spp + OIDN (NVIDIA L4) |
|---|---|---|
| carona-estrada, longo 1280×720, névoa + faróis + chuva | **0,26 s/quadro** | ~5 s/quadro |
| porta-3h, Short 720×1280 | ~0,4 s/quadro | ~3–5 s/quadro |

Um vídeo longo de ~4.700 quadros sai em ~20 min no Mac (o Cycles levava ~6 h no Colab). Sem denoiser.

## O que ainda NÃO faz (o Blender continua necessário para isto)

Levantado nos scripts dos outros canais (`blender_studio.py`, Rolou o Dado, Mini Mundi Lab, Nellinha Blox):

- personagens com **esqueleto/armature** e shape keys (avatares do Nellinha Blox);
- **contorno de tinta** (Solidify/Freestyle) e **cel/toon** (`mat_cel_toon`, `apply_toon_finish`);
- **profundidade de campo** (DOF) e **borrão de movimento**;
- **física** de corpo rígido (`physics_drop`);
- iluminação global de verdade (há só um "bounce" aproximado), cáusticas, subsurface;
- nós de material arbitrários (só os padrões usados no `real.py`), modificadores (bevel é ignorado).

Placas de texto 3D e cartões 2D (plano + PNG com recorte) já funcionam pelos tipos `text` e `mesh` + `alpha_test`,
mas as funções do `blender_studio.py` ainda não têm ponte.

## Diferenças conhecidas vs. Cycles

- porta-3h, quarto: a luz `b_fill` (ponto 45 W, raio 1 m) clareia as paredes aqui; no Cycles elas ficam quase pretas (a porta continua visível). Causa ainda não achada.
- chama do fósforo mais branca que no Cycles; sem borrão de movimento.

## Colab / Linux

Precisa de Vulkan: no Colab L4 instale `libnvidia-gl-<versão do driver>` e `vulkan-tools`/`libvulkan1`
(o mesmo pacote que o EEVEE exige). `lampiao probe` mostra a GPU encontrada. **Ainda não testado no L4.**
