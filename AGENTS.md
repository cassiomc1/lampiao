# Para agentes

O lampião não tem interface: tudo é arquivo de entrada → comando → arquivos de saída + JSON no stderr.

1. `lampiao spec` imprime o formato completo (`docs/FORMATO.md`).
2. Monte `scene.json` (cena inteira) e `frames.jsonl` (uma linha por quadro, só o que muda; mudanças persistem).
   Para um script de cena do Blender: `blender -b -P py/lampiao_blender.py -- <script.py> --out <pasta> -- <args do script>`
   (aponte as saídas do próprio script para uma pasta de rascunho: ele recebe JPEGs provisórios 1×1).
3. Rode `lampiao render scene.json frames.jsonl --out <pasta>` e leia o stderr linha a linha:
   `{"ev":"load"}` → `{"ev":"frame"}`… → `{"ev":"done","ms_per_frame":..}`; `{"ev":"error","msg":..}` com código ≠ 0.
4. Confira o resultado pelas imagens (folha de contato com ffmpeg `tile`), não só pelo código de saída.

Dicas:
- Teste rápido: `--qa` na ponte (3 quadros por capítulo) ou `--only A-B` / `--every N` no render.
- Mais rápido: `post.fog_steps` 24–32, `post.shadow_layers` 8–16, `ss` 1.
- Luz rebatida de verdade (interiores, vidro, reflexos do que está fora do quadro): `post.engine: "path"` com
  `samples` 32–64 (denoiser ligado). Bem mais lento que o raster; teste com `--only` antes do lote e leia os
  `{"ev":"warn"}` do carregamento (névoa, borrão de movimento, contorno e toon ainda não entram no path).
- Conferir sem olhar pixels: `post.aov: ["object", "depth"]` grava `fNNNN.object.png` (id do objeto + 1 por pixel,
  16 bits) e `fNNNN.depth.png` (cm); a tabela de ids fica em `aov_ids.json`. Funciona nos dois motores.
- Objetos que não mudam em nenhum quadro são fundidos por material (desenho barato); qualquer mudança de
  posição/energia/emissão num quadro torna o objeto dinâmico.
- Caminhos relativos no `scene.json` são relativos à pasta dele.
- Nunca escreva saídas dentro de pastas de produção que outro processo esteja usando; use `--out` próprio.
