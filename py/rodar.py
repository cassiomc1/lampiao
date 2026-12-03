#!/usr/bin/env python3
"""Roda um `cenas_real.py` (escrito para o Blender) sem o Blender: troca `bpy`, `mathutils` e `real` pelos módulos do
lampião, grava scene.json + frames.jsonl e (por padrão) chama o binário `lampiao render`.

uso:
  python3 rodar.py <cenas_real.py> --out <pasta> [--frames-dir <pasta>] [--so-exportar] [--bin <lampiao>] -- --mode long|short [--qa] [--capa] [--start N --end N]
"""
import os, runpy, subprocess, sys, time

AQUI = os.path.dirname(os.path.abspath(__file__))


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith('-'):
        print(__doc__); sys.exit(2)
    script = os.path.abspath(a[0])
    ours = a[1:a.index('--')] if '--' in a else a[1:]
    theirs = a[a.index('--') + 1:] if '--' in a else []
    opt = lambda k, d=None: ours[ours.index(k) + 1] if k in ours else d
    out = os.path.abspath(opt('--out', 'lampiao_out'))
    frames_dir = os.path.abspath(opt('--frames-dir', os.path.join(out, 'frames')))
    os.makedirs(out, exist_ok=True)
    os.environ['LAMPIAO_OUT'] = out
    sys.argv = ['blender', '--', *theirs]
    sys.path.insert(0, AQUI)
    import lampiao_bpy, lampiao_real
    sys.modules['bpy'] = lampiao_bpy
    sys.modules['mathutils'] = lampiao_bpy
    sys.modules['real'] = lampiao_real
    t0 = time.time()
    runpy.run_path(script, run_name='__main__')
    print(f'[lampiao] cena exportada em {time.time() - t0:.1f}s', flush=True)
    if '--so-exportar' in ours or '--dry' in theirs:
        return
    binp = opt('--bin') or os.environ.get('LAMPIAO_BIN') or os.path.join(AQUI, '..', 'target', 'release', 'lampiao')
    cmd = [binp, 'render', os.path.join(out, 'scene.json'), os.path.join(out, 'frames.jsonl'), '--out', frames_dir]
    print('[lampiao] re-render: regravando os quadros selecionados, sem retomada automática. '
          '--skip-existing só no binário, após validar que os inputs e o render não mudaram.', flush=True)
    sys.exit(subprocess.call(cmd))


if __name__ == '__main__':
    main()
