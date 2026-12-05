# Roteiro: tudo o que o Blender e o Cycles fazem, em Rust, sem interface, para agentes

Princípio: nada de janela, `.blend` ou programa externo. Cada recurso entra no formato (`scene.json` +
`frames.jsonl`), roda com `lampiao <comando>` e responde com arquivos + JSON no stderr. Determinístico: o mesmo
arquivo dá a mesma imagem. O raster atual continua o padrão (vídeos publicados dependem dele); o novo entra por
opção.

## Render (o lado Cycles)

| item | situação |
|---|---|
| path tracing com rebatimentos reais, vidro, metal, sombras macias, DoF de lente fina | **feito** (`post.engine: "path"`) |
| denoiser guiado por normal/albedo/profundidade | **feito** (à-trous; trocar por um denoiser treinado fica para depois) |
| passes/AOV em arquivo: profundidade, normal, albedo, id de objeto/material (nos dois motores) | **feito** (`post.aov`) |
| relevo (altura por UV/caixa, reboco) e normal map no `path` | **feito** |
| passes de névoa, sombra, luz direta/indireta, vetor de movimento; EXR com float | a fazer |
| texturas com mipmaps no `path` (hoje 1024² sem mips) | a fazer |
| névoa/volumes no `path` (espalhamento, absorção, emissão), fumaça e fogo volumétricos | a fazer |
| borrão de movimento no `path` (tempo por amostra) | a fazer |
| luzes de área retângulo/disco/elipse visíveis, portais, IES, luz de malha emissiva com NEE + MIS | a fazer |
| amostragem por importância do HDRI e do céu físico (Nishita) | a fazer |
| Principled BSDF completo: clearcoat, sheen, anisotropia, IOR, película fina, SSS random walk | a fazer |
| cáusticas (MNEE / caminho bidirecional), deslocamento real, cabelo/curvas | a fazer |
| cel/toon, contorno (Freestyle/line art) e cartoon no `path` | a fazer |
| render em blocos/progressivo, várias GPUs, CPU como reserva | a fazer |
| EXR multicamada, vídeo direto (ffmpeg embutido ou encoder Rust) | a fazer |

## Cena e modelagem (o lado Blender)

| item | situação |
|---|---|
| primitivas, GLB/glTF, malha bruta, texto, instâncias, capim, chuva | feito |
| esqueleto, shape keys, animação de nós, física de corpo rígido | feito |
| nós de material como grafo no JSON (ruído, Voronoi, onda, rampa, mistura, matemática) | a fazer |
| modificadores: bevel, subdivisão, solidify, array, mirror, boolean, displace, decimate | a fazer |
| geometry nodes em JSON (espalhar, instanciar, curvas, operações de malha) | a fazer |
| curvas F-Curve com interpolação/easing, restrições (track-to, follow path, child-of), drivers | a fazer |
| IK, retarget, mistura de ações (NLA) | a fazer |
| física: tecido, corpo mole, partículas, fluidos e fumaça | a fazer |
| importar/exportar OBJ, FBX, USD, PLY, STL; UV unwrap automático; bake de texturas | a fazer |
| compositor (nós de pós): máscaras, desfoque, correção de cor, mistura de passes | a fazer |
| editor de vídeo: cortes, trilhas, áudio, legendas | a fazer |
| ponte do Blender aposentada (`py/lampiao_blender.py`) quando o formato cobrir as cenas existentes | a fazer |

## Ordem proposta

1. ~~AOVs em arquivo + relevo/normal map no `path`~~ (feito).
2. Grafo de nós de material no JSON (destrava as texturas procedurais que hoje viram cor média na ponte).
3. Modificadores básicos (bevel, subdivisão, array, mirror, solidify, boolean).
4. Volumes e borrão de movimento no `path`; importância do HDRI; luzes emissivas com MIS.
5. Restrições/drivers/F-Curves com easing; IK.
6. Física além do corpo rígido; geometry nodes; compositor; editor de vídeo.
