"""Gera assets/agx_lut.bin a partir do OCIO do próprio Blender (AgX base e AgX - Punchy, sRGB).
Uso: blender -b -P tools/gerar_lut_agx.py -- <config.ocio> <saida.bin>
Formato: f16 RGBA, N×N×(K·N): uma fatia de N camadas por look, na ordem de LOOKS (mesma de src/world.rs),
entrada com shaper log2 em [LO, HI]."""
import PyOpenColorIO as OCIO, sys, struct
a = sys.argv[sys.argv.index('--') + 1:]
cfg = OCIO.Config.CreateFromFile(a[0])
N, LO, HI = 33, -12.47393, 6.5
LOOKS = [('AgX', None), ('AgX', 'AgX - Punchy'), ('AgX', 'AgX - Medium High Contrast'), ('AgX', 'AgX - High Contrast'),
         ('AgX', 'AgX - Medium Low Contrast'), ('AgX', 'AgX - Low Contrast'), ('Standard', None)]
def proc(view, look):
    dvt = OCIO.DisplayViewTransform(src="scene_linear", display="sRGB", view=view)
    pl = OCIO.LegacyViewingPipeline(); pl.setDisplayViewTransform(dvt)
    if look:
        pl.setLooksOverrideEnabled(True); pl.setLooksOverride(look)
    return pl.getProcessor(cfg).getDefaultCPUProcessor()
lin = lambda u: 2.0 ** (u * (HI - LO) + LO)
grid = []
for b in range(N):
    for g in range(N):
        for r in range(N):
            grid += [lin(r / (N - 1)), lin(g / (N - 1)), lin(b / (N - 1))]
out = []
for view, look in LOOKS:
    res = proc(view, look).applyRGB(grid)
    for i in range(0, len(res), 3):
        out += [min(max(res[i], 0.0), 1.0), min(max(res[i + 1], 0.0), 1.0), min(max(res[i + 2], 0.0), 1.0), 1.0]
open(a[1], "wb").write(struct.pack(f"<{len(out)}e", *out))
print("ok", N, len(out) * 2, "bytes")
