# Interface Gráfica Minimalista do Lampião (`lampiao ui`)

O Lampião oferece uma interface gráfica opcional em **Rust puro** (`winit 0.30` + `egui 0.30` + `egui-wgpu 0.30` + `rfd 0.15` sobre o mesmo `wgpu 23` do motor), com tema escuro minimalista (**Lampião Dark**), suporte nativo a telas **Retina / HiDPI**, janela maximizada e interoperabilidade 1:1 com `scene.json` + `frames.jsonl` (incluindo hot-reload automático quando um agente edita a cena em disco).

![Lampião — Estúdio 3D](gui.png)

## Como compilar e abrir

```bash
# Cena padrão de estúdio escuro:
cargo run --release --features gui -- ui

# Abrir uma cena existente:
cargo run --release --features gui -- ui docs/hero/scene.json
```

> O build padrão (`cargo build --release` sem `--features gui`) continua 100% headless e leve para agentes e CI.

## Qualidade do Preview no Viewport (sem alterar o `scene.json`)

Na barra superior (canto direito) e na barra de status do rodapé há um seletor explícito de perfil de preview:
- **`Preview: Leve`**: sombras até 512 px (4 camadas), névoa 16 passos, escala 1× (4 spp no Path) — máxima fluidez mesmo quando o Mac está ocupado com outros renders.
- **`Preview: Balanceado`** *(padrão)*: sombras até 1024 px (8 camadas), névoa 24 passos, Retina nativo ao parar (8 spp no Path).
- **`Preview: Final (Cena)`**: usa exatamente os parâmetros do `scene.json` em Retina nativo.

Durante arrastes interativos (gizmo, `G`/`R`/`S` ou órbita), o viewport pula o passe `object` AOV e renderiza em escala 1× para manter resposta imediata sem fila; ao soltar o mouse, refina automaticamente para a resolução nativa com contorno âmbar.

## Atalhos de Teclado e Mouse

### Navegação 3D
- **Orbitar**: `Botão do meio` (ou `Alt + Botão esquerdo` no trackpad)
- **Pan**: `Shift + Botão do meio` (ou `Alt + Shift + Botão esquerdo`)
- **Zoom**: `Scroll`
- **Vistas**: `1` Frente · `3` Lado · `7` Topo · `5` Perspectiva/Ortográfica · `F` Enquadrar seleção · ou clique direto nos eixos `+X/-X/+Y/-Y/+Z/-Z` do **Cubo de Navegação** no canto superior direito.

### Modo Objeto
- **Seleção exata por pixel**: clique sobre qualquer objeto (usa o passe `object` da GPU) com **contorno âmbar** de seleção; `Shift+Clique` para seleção múltipla.
- **Transformação modal**: `G` Mover · `R` Rotacionar · `S` Escalar (ou arraste os eixos do gizmo 3D / toolbar lateral flutuante)
  - `X` / `Y` / `Z` trava eixo; `Shift+X/Y/Z` trava plano
  - Digite um número (ex.: `G`, `Z`, `1.5`, `Enter`) para precisão exata; `Esc` ou botão direito cancela
- **Criação & Edição**: `Shift+A` Adicionar objeto · `Cmd/Ctrl+K` Command Palette · `Shift+D` Duplicar · `X`/`Del` Remover · `I` Inserir keyframe · `Cmd/Ctrl+Z` / `Cmd/Ctrl+Shift+Z` Undo/Redo · `Cmd/Ctrl+S` Salvar
- **Layout & Preferências**: `T` Outliner · `N` Inspector · `` ` `` Dock inferior · `Cmd/Ctrl+Space` Viewport em tela cheia. O layout dos painéis, o grid 3D, a escala da UI (`90%–130%`) e o perfil de preview são salvos automaticamente em `~/.config/lampiao/ui_prefs.json`.

### Modo Edição de Malha (`Tab`)
- **Sub-seleção**: `1` Vértices · `2` Arestas · `3` Faces · `A` Selecionar tudo/nada
- **Operadores**: `E` Extrudar · `I` Inset · `Cmd/Ctrl+B` Bevel · `Cmd/Ctrl+R` Subdividir · `M` Soldar (Weld) · `U` UV Unwrap · `X`/`Del` Deletar faces · `Cmd/Ctrl+Z` Undo de malha · `↑`/`↓` mover seleção em Z
- Ao sair com `Tab`, a malha editada é salva em `meshes/edit_obj_N.bin` (`prim: "raw"`) e atualizada na GPU.

## Painéis e Recursos
- **Barra superior**: Arquivo (Novo/Abrir/Salvar/Importar GLB/OBJ/PLY/STL/USDA/FBX/Exportar), Modos (`Objeto`/`Edição`/`Pose`), Shading (`Wire`/`Raster`/`Path`/`AOV`), `Render / Vídeo`, `Bake UV`, Undo/Redo, `Grid`, `Preview` e escala da UI (`90%–130%`).
- **Toolbar flutuante & Cubo de Navegação**: ferramentas rápidas à esquerda do viewport e cubo de eixos clicável no canto superior direito.
- **Outliner (`T`)**: árvore de objetos, filtro, alternância de visibilidade e menu de contexto.
- **Inspector (`N`)**: 5 abas compactas com seções recolhíveis, grades alinhadas e unidades (`m`, `°`, `W`) cobrindo 100% do motor (`Obj`, `Mods` com 24 modificadores, `Mat` Principled BSDF, `Rig` 16 constraints + drivers validados ao vivo, `Mundo` motor/AgX/bloom/outline/caustics/denoiser/AOV/compositor).
- **Dock inferior (`` ` ``)**: `Timeline & Curvas`, `Nós (Shader / Geo)` (editor visual pan/zoom com fios Bezier), `Sequencer & Áudio` e `JSON & Console`.
- **Barra de status (rodapé)**: objeto selecionado, atalhos rápidos, perfil de preview, GPU ativa, resolução física/DPI e FPS.
