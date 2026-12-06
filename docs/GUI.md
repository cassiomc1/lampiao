# Interface Gráfica Minimalista do Lampião (`lampiao ui`)

O Lampião oferece uma interface gráfica opcional em **Rust puro** (`winit` + `egui` + `egui-wgpu` sobre o mesmo `wgpu 23` do motor), com tema escuro minimalista (**Lampião Dark**) e interoperabilidade 1:1 com `scene.json` + `frames.jsonl` (incluindo hot-reload automático quando um agente edita a cena em disco).

## Como compilar e abrir

```bash
# Cena padrão de estúdio escuro:
cargo run --release --features gui -- ui

# Abrir uma cena existente:
cargo run --release --features gui -- ui tests/golden/basico/scene.json
```

> O build padrão (`cargo build --release` sem `--features gui`) continua 100% headless e leve para agentes e CI.

## Atalhos de Teclado e Mouse

### Navegação 3D
- **Orbitar**: `Botão do meio` (ou `Alt + Botão esquerdo` no trackpad)
- **Pan**: `Shift + Botão do meio` (ou `Alt + Shift + Botão esquerdo`)
- **Zoom**: `Scroll`
- **Vistas**: `1` Frente · `3` Lado · `7` Topo · `5` Perspectiva/Ortográfica · `F` Enquadrar seleção

### Modo Objeto
- **Transformação modal**: `G` Mover · `R` Rotacionar · `S` Escalar
  - `X` / `Y` / `Z` trava eixo; `Shift+X/Y/Z` trava plano
  - Digite um número (ex.: `G`, `Z`, `1.5`, `Enter`) para precisão exata; `Esc` ou botão direito cancela
- **Criação & Edição**: `Shift+A` Adicionar objeto · `Cmd/Ctrl+K` Command Palette · `Shift+D` Duplicar · `X`/`Del` Remover · `I` Inserir keyframe · `Cmd/Ctrl+Z` / `Cmd/Ctrl+Shift+Z` Undo/Redo · `Cmd/Ctrl+S` Salvar
- **Layout**: `T` Outliner · `N` Inspector · `` ` `` Dock inferior · `Cmd/Ctrl+Space` Viewport em tela cheia

### Modo Edição de Malha (`Tab`)
- **Sub-seleção**: `1` Vértices · `2` Arestas · `3` Faces · `A` Selecionar tudo/nada
- **Operadores**: `E` Extrudar · `I` Inset · `Cmd/Ctrl+B` Bevel · `Cmd/Ctrl+R` Subdividir · `M` Soldar (Weld) · `U` UV Unwrap · `X`/`Del` Deletar faces · `↑`/`↓` mover seleção em Z
- Ao sair com `Tab`, a malha editada é salva em `meshes/edit_obj_N.bin` (`prim: "raw"`) e atualizada na GPU.

## Painéis e Recursos
- **Barra superior**: Arquivo (Novo/Abrir/Salvar/Importar GLB/OBJ/PLY/STL/USDA/FBX/Exportar), Modos (`Objeto`/`Edição`/`Pose`), Shading (`Wire`/`Raster`/`Path`/`AOV`), `Render / Vídeo`, `Bake UV`, Undo/Redo e FPS.
- **Outliner (`T`)**: árvore de objetos, filtro, alternância de visibilidade e menu de contexto.
- **Inspector (`N`)**: 5 abas cobrindo 100% do motor (`Obj` transform/vis/holdout/shadow_catcher/light_group/rigid, `Mods` pilha dos 24 modificadores, `Mat` Principled BSDF completo, `Rig` 16 constraints + drivers validados ao vivo, `Mundo` motor/AgX/bloom/outline/caustics/denoiser/noise_threshold/time_limit/AOV/compositor).
- **Dock inferior (`` ` ``)**: `Timeline & Curvas`, `Nós (Shader / Geo)` (editor visual pan/zoom com fios Bezier), `Sequencer & Áudio` e `JSON & Console`.
