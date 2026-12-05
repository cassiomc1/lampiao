# Formato de entrada do lampião

Dois arquivos: `scene.json` (a cena inteira, estado inicial) e `frames.jsonl` (um quadro por linha, só o que muda).
Unidades e eixos iguais aos do Blender: metros, **Z para cima**, ângulos em **radianos** (Euler XYZ), lente em mm com
sensor de 36 mm no lado maior da imagem.

```
lampiao render scene.json frames.jsonl --out <pasta> [--only A-B] [--every N] [--skip-existing] [--threads N]
lampiao probe          # GPU encontrada
lampiao spec           # este texto
```

O programa escreve `<pasta>/fNNNN.jpg` (ou o `out` do quadro) e eventos JSON no stderr, um por linha:
`{"ev":"load",...}`, `{"ev":"frame","f":..,"ms_per_frame":..}` (a cada 25), `{"ev":"done",...}`, `{"ev":"error","msg":..}`.
Se o caminho terminar em `.png`, a saída é PNG com alfa (para o `post.transparent`); senão é JPEG.
Código de saída 0 = ok.

## scene.json

```json
{
  "width": 1280, "height": 720, "ss": 2, "fps": 20, "quality": 93,
  "world": {"hdr": "/caminho/ceu.hdr", "color": [0.02,0.03,0.05], "dawn_color": [0.55,0.62,0.72], "cam_color": [0.01,0.02,0.05]},
  "post": {"bloom": 0.06, "bloom_threshold": 1.0, "look": "agx_punchy", "bounce": 0.02, "gi": 0.0,
           "transparent": false,
           "fog_steps": 48, "shadow_res": 1024, "shadow_layers": 32, "sky_probes": 8,
           "motion_blur": 0, "mb_samples": 6, "outline": 0, "outline_px": 1.5, "outline_color": [0,0,0],
           "gravity": 1.0, "fog_border_dark": false},
  "materials": { "<nome>": { ...material... } },
  "objects": [ { ...objeto... } ]
}
```

- `ss`: superamostragem (1 ou 2). 2 = renderiza no dobro e reduz (antisserrilhado).
- `look`: `agx_punchy` (padrão), `agx`, `agx_medium_high_contrast`, `agx_high_contrast`, `agx_medium_low_contrast`,
  `agx_low_contrast` ou `standard` — LUT 3D tirada do OCIO do próprio Blender (`tools/gerar_lut_agx.py`), igual ao
  Blender a ±2 níveis de 8 bits.
- `world.cam_color`: fundo visto só pela câmera (o truque Light Path "Is Camera Ray"); o HDRI/`color` segue iluminando.
- `bounce`: luz indireta aproximada (o lampião não faz rebatimentos de verdade).
- `gi`: luz indireta **por tela** (SSGI, um rebatimento como o "bounce" do Cycles): a cor já iluminada do que está
  em volta vira luz no objeto, com a cor da parede/chão vazando (0 = desliga; 0,3–0,6 é natural). Custa um passe a
  meia resolução e uma soma no HDR; não vê o que está fora do quadro.
- `transparent`: film transparente (Cycles: Film > Transparent): o fundo (céu e `cam_color`) sai com alfa 0. Só
  aparece em saída `.png` (JPEG não tem alfa).
- `shadow_layers`: orçamento de mapas de sombra por quadro (luz pontual 6, spot/área/sol 1). Menos é mais rápido.
- `sky_probes`: oclusão do céu (mapas de sombra vindos de N direções do céu): interiores deixam de receber o céu. 0 desliga.
- `motion_blur`: fração do quadro com obturador aberto (0 = desliga; 0.5 como o Blender). Renderiza `mb_samples`
  sub-quadros interpolando posição/rotação/câmera entre o quadro anterior e o atual; cortes (troca de visibilidade
  ou salto de câmera) saem sem borrão. Custo ≈ `mb_samples`×.
- `outline`: contorno de tinta nas silhuetas (limiar relativo de profundidade, ~0.05–0.1; 0 desliga).
- `gravity`: gravidade da física em múltiplos de 9,81 (0.5 metade, 0.38 Marte, 0.165 Lua).
- `fog_border_dark`: imita um artefato do Cycles — superfícies exatamente na face de uma caixa de névoa não recebem
  luz direta (a ponte liga por padrão para bater com os vídeos já feitos).

### material

| campo | padrão | o que é |
|---|---|---|
| `base` | [0.8,0.8,0.8] | cor base (linear) |
| `rough`, `metal` | 0.5, 0 | rugosidade, metal |
| `emit`, `emit_k` | [0,0,0], 0 | cor e força da emissão (força 1 = valor 1 na imagem, como no Blender) |
| `alpha`, `transm` | 1, 0 | transparência; `transm>0` = vidro (fica mais opaco quanto mais rugoso: embaçado) |
| `albedo_tex`, `bump_tex`, `emit_tex` | — | caminhos de imagem (relativos ao scene.json ou absolutos) |
| `tex_scale` | 1 | repetição da textura |
| `box` | false | projeção caixa (triplanar) nas coordenadas do objeto em vez de UV |
| `tint` | [1,1,1] | multiplica a textura de cor |
| `bump` | 0.6 | força do relevo |
| `wet` | 0 | chão molhado: poças lisas e escuras (0..1) |
| `plaster` | — | reboco procedural com manchas nesta cor |
| `alpha_test` | false | recorte pelo alfa da textura (cartões 2D, letras); a **sombra também é recortada** (sombra vazada, como as sombras Alpha do Cycles) |
| `toon` | 0 | cel/toon: nº de faixas de luz (2–4); 0 = sombreado normal |
| `unlit` | false | só emissão (material só com Emission no Blender): sem luz nem reflexo |
| `sss`, `sss_radius` | 0, 0.01 | subsurface do Cycles: `sss` = peso 0..1 (luz que entra na pele/cera e sai manchada), `sss_radius` = raio de difusão em metros (pele ~0.01, cera ~0.02) |

### objeto

Campos comuns: `name`, `kind`, `parent` (índice de outro objeto), `loc`, `rot`, `scale`, `hide`.
O índice do objeto na lista é o id usado em `frames.jsonl`.

| `kind` | campos |
|---|---|
| `empty` | — (grupo / pivô) |
| `mesh` | `mesh`: `{"prim":"box","size":[x,y,z]}` · `{"prim":"plane","size":[x,y]}` · `{"prim":"cyl","r":..,"r2":..,"h":..,"v":12}` · `{"prim":"sphere","r":..,"segs":24}` · `{"prim":"raw","path":"malhas/x.bin"}` (malha bruta: u32 nv, u32 ni, nv×(pos3, nrm3, uv2) f32, ni×u32, little-endian; UV com origem em cima); `mat` |
| `glb` | `path`; `anim` (nome ou índice da animação do arquivo: esqueleto/skin e animação de nós), `anim_speed` (1), `anim_offset` (s), `anim_loop` (true); `flame`: `[brilho0, brilho1, altura0, altura1]` faz a parte clara e alta da textura virar emissão (chama pintada) com força `emit_k` |
| `light` | `type` POINT/SPOT/SUN/AREA, `energy` (W, como no Blender), `color`, `size`, `spot` (ângulo total, rad), `blend`, `shadow` — unidades calibradas contra o Cycles (queda "soft falloff" 1/(d²+r²), área = emissor lambertiano P/π) |
| `fog` | caixa de névoa volumétrica: `size`, `dens` [mín, máx], `col`, `aniso`, `noise` |
| `text` | `body`, `size` (altura em m), `font` (.ttf), `align_x` LEFT/CENTER/RIGHT, `align_y`, `mat` — plano com as letras, de frente para +Z |
| `grass` | capim (lâminas) num retângulo: `size` [x,y], `count`, `length`, `radius`, `mat`, `seed` |
| `rain` | chuva: `drops` = lista de `[x, y, z0, altura, velocidade]`; cada gota cai com o tempo do quadro; `mat` |
| `instance` | cópia de outro objeto (Alt+D / coleção instanciada do Blender): `of` (índice de um objeto anterior), `grid` (`[nx,ny,nz]`), `spacing` (m entre cópias, centradas na origem do objeto), `jitter` (m), `spin` (rad), `seed` — a malha é uma só e as cópias são matrizes na GPU, na posição do protótipo (`loc/rot/scale` e pais, no carregamento); a origem pode ter `hide: true` e servir só de protótipo |

Visibilidade aos raios (Cycles: Object Properties > Visibility), comum a qualquer objeto:
`"vis": {"cam": true, "shadow": true, "diffuse": true, "glossy": true}` — `cam: false` esconde da câmera (o objeto
continua fazendo sombra), `shadow: false` não faz sombra, `diffuse`/`glossy: false` = o objeto não recebe luz
difusa/especular (só céu e emissão).

Física: qualquer objeto sem pai pode ter `"rigid": {"type": "active"|"passive", "size": [x,y,z] | "radius": r,
"center": [..], "bounce": 0.35, "friction": 0.5, "mass": 1, "vel": [..], "spin": [..]}`. Sem `size`/`radius` usa a
primitiva da malha (caixa, plano, esfera, cilindro). A simulação (rapier3d) é pré-calculada no carregamento para
todos os quadros do `frames.jsonl`, então `--only`/`--every` dão o mesmo resultado. Corpos ativos ignoram `loc`/`rot`
dos quadros.

GLB: Y-up é convertido para Z-up como no importador do Blender; para "apoiar no chão com altura H", use um
`empty` pai com `scale` e `loc`.

## frames.jsonl

Uma linha por quadro. Tudo que muda **persiste** nos quadros seguintes.

```json
{"f": 120, "t": 6.0,
 "cam": {"pos": [x,y,z], "target": [x,y,z], "lens": 35, "fstop": 2.8, "focus": 4.0},
 "env": {"world": 0.08, "exposure": 1.0, "dawn": 0.0, "env_rot": 2.09},
 "set": {"17": {"loc": [..], "rot": [..], "hide": false, "energy": 40, "emit_k": 28, "body": "obri", "anim_t": 1.5},
         "30": {"bones": {"Braco.L": {"rot": [0.8, 0, 0.3], "loc": [0, 0, 0], "scale": [1, 1, 1]}}, "morph": {"Sorriso": 0.7}}},
 "mat": {"m_fresta": {"emit_k": 4.2, "rough": 0.3}},
 "width": 1080, "height": 1920, "out": "/caminho/capa.jpg", "skip": false}
```

- `t`: tempo em segundos (chuva); padrão `f / fps`.
- `env.world`: força do céu; `dawn`: mistura com `dawn_color`; `env_rot`: giro do HDRI (rad); `exposure`: stops.
- `width`/`height`/`out`: só para este quadro (capas). `out` terminando em `.png` grava PNG com alfa (o resto é JPEG).
- `cam.fstop` liga a profundidade de campo (abertura f/, sensor de 36 mm); `cam.focus` = distância de foco em m
  (padrão: distância até o `target`, como o foco no alvo do Blender).
- `anim_t`: tempo da animação de um GLB (s), em vez de `t × anim_speed + anim_offset`.
- `bones` (GLB): pose por osso/nó, pelo nome, como o Pose Mode do Blender — `rot` (Euler XYZ, rad) e `loc` no espaço do
  próprio osso, somados ao repouso (ou à animação, se houver); `scale` multiplica. Persiste até mudar.
- `morph` (GLB): pesos de shape keys por nome (`extras.targetNames`, que o exportador do Blender grava) ou índice.
- `env.cam_color`: troca o fundo só-câmera neste quadro.

## Ponte com os scripts do Blender

### Qualquer script de cena do Blender

`blender -b -P py/lampiao_blender.py -- <script.py> --out <pasta> [--frames-dir <pasta> | --no-lugar] [--so-exportar] -- <args do script>`

Roda o script **no Blender de verdade** (headless), mas `bpy.ops.render.render` vira um exportador do estado avaliado
do quadro: transformações (F-Curves, restrições, drivers, parentescos), visibilidade, câmera (lente, DOF), luzes,
materiais (Principled/Emission/cel; texturas), mundo (HDRI, Light Path "Is Camera Ray"), look do AgX,
pose de ossos de qualquer armature (inclusive montada por código) e pesos de shape keys. Malhas comuns viram
`prim: raw`; armatures (com as malhas filhas) e malhas com shape keys viram GLB em repouso + `bones`/`morph` por quadro.
As cascas de contorno do `add_ink` viram o contorno de pós (`post.outline`). No caminho pedido pelo script fica um JPEG
1×1 provisório (o script pode conferir o arquivo); `--no-lugar` faz o lampião gravar os quadros reais ali.
Limites: modificadores animados que não sejam armature/shape keys saem congelados; nós de material arbitrários
(ruído, madeira procedural) viram a cor média; troca de texto 3D por quadro não é seguida.

