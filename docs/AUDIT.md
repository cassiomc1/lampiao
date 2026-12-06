# Auditoria de Engenharia do Lampião

Auditoria estruturada inspirada nas lentes de verificação formal e sistemas (`deep-audit-lenses`), cobrindo invariantes críticos do motor 3D e do servidor MCP.

## 1. Determinismo & Reprodutibilidade
- **Cenas e Seeds:** Todos os geradores procedurais (`make_grass`, `make_hair`, `make_rock`, `particles`, `pt`) usam PRNGs determinísticos baseados em `seed` explícito ou índice de quadro (`f.f`).
- **Posicionamento Relacional (`src/place.rs`):** A resolução de `Object.place` usa ordenação topológica determinística com detecção explícita de ciclos e falhas imediatas para referências ausentes.
- **Paridade Golden:** `post.gi_mode` mantém `"ssgi"` como padrão e `post.upscale` / `post.reconstruct` iniciam desativados (`false`), garantindo regressão zero nos 33 testes golden existentes.

## 2. Segurança de Parser, Validação e MCP
- **MCP `--read-only`:** Bloqueia toda ferramenta mutável (incluindo `tx rollback`, `edit_scene`, `render`, `export`, `condition`, `draw`, `trace`).
- **MCP `--compact`:** Reduz o orçamento de schema de 22+ ferramentas para 6 ferramentas coesas (< 900 tokens), mantendo compatibilidade total com o modo padrão.
- **Snapshots Transacionais (`tx`):** Operações `save`/`rollback`/`diff`/`list` isoladas por caminho de arquivo em memória com `Mutex`, sem escrita temporária fora do caminho solicitado.
- **JSON Merge Patch (`edit-scene`):** Toda cena resultante é desserializada e validada contra `scene::Scene` antes da gravação atômica em disco.

## 3. Integridade Geométrica & Física
- **Análise Topológica (`src/inspect.rs`):** `check` reporta arestas de borda, non-manifold, faces invertidas, Euler genus `g`, inércia poliédrica exata (Blow & Binstock), margem de estabilidade (`Make-It-Stand`) e grafo de contato par-a-par (`INTERSECTING`, `CONTACT`, `NEAR_GAP`).
- **Colisores Compostos (`src/physics.rs` + `src/condition.rs`):** `shape: "convex_hulls"` decompõe geometrias côncavas em cascos convexos estilo CoACD para o `rapier3d`.
- **Skinning CoR (`src/anim.rs`):** `skinning: "cor"` usa quaternions alinhados antipodalmente em torno do centro de rotação ponderado, evitando colapso de volume (*candy-wrapper*) em torções severas.

## 4. Exportação & Conformidade de Formatos
- **GLB (`KHR_mesh_quantization`):** Normais em `i8` normalizado (`byteStride: 4`) e UVs em `u16` normalizado quando `--quantize` está ativo; extensão declarada em `extensionsUsed`.
- **3MF:** Unidades normalizadas para milímetros (`unit="millimeter"`), relações OPC (`_rels/.rels` e `[Content_Types].xml`) válidas.
- **USDZ:** Arquivo ZIP sem compressão (STORE) com alinhamento obrigatório de **64 bytes** no início dos dados de `scene.usda` (exigido pelo QuickLook / OpenUSD).

## 5. Verificação Contínua
- Unitários headless: `cargo test --release`
- Unitários com GUI: `cargo test --release --features gui`
- Regressão visual GPU (33 cenas): `cargo test --release --test golden -- --ignored`
- Benchmark de agentes: `python3 tools/bench_agents.py`
