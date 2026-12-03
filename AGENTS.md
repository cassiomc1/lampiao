# Para agentes

O lampião não tem interface: tudo é arquivo de entrada → comando → arquivos de saída + JSON no stderr.

1. `lampiao spec` imprime o formato completo (`docs/FORMATO.md`).
2. Monte `scene.json` (cena inteira) e `frames.jsonl` (uma linha por quadro, só o que muda; mudanças persistem).
   Para cenas já escritas para o Blender com a API do `real.py`, use `python3 py/rodar.py <cenas_real.py> --out <pasta> -- --mode long|short [--qa|--capa]`.
   Para qualquer outro script de cena do Blender (blender_studio etc.): `blender -b -P py/lampiao_blender.py -- <script.py> --out <pasta> -- <args do script>`
   (aponte as saídas do próprio script para uma pasta de rascunho: ele recebe JPEGs provisórios 1×1).
3. Rode `lampiao render scene.json frames.jsonl --out <pasta>` e leia o stderr linha a linha:
   `{"ev":"load"}` → `{"ev":"frame"}`… → `{"ev":"done","ms_per_frame":..}`; `{"ev":"error","msg":..}` com código ≠ 0.
4. Confira o resultado pelas imagens (folha de contato com ffmpeg `tile`), não só pelo código de saída.

Dicas:
- Teste rápido: `--qa` na ponte (3 quadros por capítulo) ou `--only A-B` / `--every N` no render.
- Mais rápido: `post.fog_steps` 24–32, `post.shadow_layers` 8–16, `ss` 1.
- Objetos que não mudam em nenhum quadro são fundidos por material (desenho barato); qualquer mudança de
  posição/energia/emissão num quadro torna o objeto dinâmico.
- Caminhos relativos no `scene.json` são relativos à pasta dele.
- Nunca escreva saídas dentro de pastas de produção que outro processo esteja usando; use `--out` próprio.
