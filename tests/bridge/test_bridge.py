"""Blender → Lampião bridge test with the real cases from the channels (tests/bridge/cases.py).

Runs Blender with the bridge and Lampião, checks the generated scene.json and the color of each case in the frame.
Needs Blender 5.x and the compiled binary (GPU):

  cargo build --release
  python3 tests/bridge/test_bridge.py            # or: BLENDER=/path/blender LAMPIAO_PY=<py folder> ...

Variables: BLENDER (default: /Applications/Blender.app/Contents/MacOS/Blender or `blender` on PATH),
LAMPIAO_BIN (default: target/release/lampiao), LAMPIAO_PY (folder of the bridge under test; default: py/),
LAMPIAO_BRIDGE_KEEP (keep the temporary folder).
Exits 0 when everything passes, 1 with the list of failures, 77 (skipped) without Blender.
"""
import json, os, shutil, subprocess, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def blender():
    b = os.environ.get('BLENDER') or '/Applications/Blender.app/Contents/MacOS/Blender'
    return b if os.path.isfile(b) else shutil.which('blender')


def pixel(jpg, x, y):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', jpg, '-vf', f'crop=3:3:{x - 1}:{y - 1},scale=1:1:flags=area',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return tuple(raw[:3])


def run(tmp):
    py = os.environ.get('LAMPIAO_PY', os.path.join(ROOT, 'py'))
    binp = os.environ.get('LAMPIAO_BIN', os.path.join(ROOT, 'target', 'release', 'lampiao'))
    out, q = os.path.join(tmp, 'bridge'), os.path.join(tmp, 'frames')
    # `--no-lugar` is the bridge's own flag name (part of its CLI contract)
    r = subprocess.run([blender(), '-b', '--python-exit-code', '1', '-P', os.path.join(py, 'lampiao_blender.py'), '--',
                        os.path.join(ROOT, 'tests', 'bridge', 'cases.py'), '--out', out, '--no-lugar', '--', q],
                       capture_output=True, text=True, env=dict(os.environ, LAMPIAO_BIN=binp))
    return r, out, q


def check(r, out, q):
    failures = []
    if r.returncode != 0:
        return [f'bridge exited with {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}']
    sc = json.load(open(os.path.join(out, 'scene.json')))
    mats, objs = sc['materials'], {o['name']: o for o in sc['objects']}

    # A: Noise → Mix (factor) + multiplying AO
    a = mats.get('A_noise_mix_ao', {})
    nodes = a.get('nodes', {})
    types = sorted(n['type'] for n in nodes.values())
    if types != ['ao', 'mix', 'mix', 'noise']:
        failures.append(f'A: translated nodes {types} (expected ao, mix, mix, noise: colliding node id()?)')
    noise = [k for k, n in nodes.items() if n['type'] == 'noise']
    if noise and not any(n.get('fac') in (noise[0], noise[0] + '.fac') for n in nodes.values() if n['type'] == 'mix'):
        failures.append('A: the Mix factor does not come from the Noise (a duplicated Mix input picked the wrong one)')
    if any('vector' in n for n in nodes.values() if n['type'] == 'noise'):
        failures.append('A: Noise without a linked vector got a fixed vector (the noise becomes a flat color)')
    if 'base' not in a.get('out', {}):
        failures.append('A: base color outside the graph')

    # B: reimported PBR GLB
    b = mats.get('B_pbr', {})
    if b.get('out', {}).get('base') is None:
        failures.append('B: image base color outside the graph (the object comes out almost white)')
    for k, n in b.get('nodes', {}).items():
        if n['type'] == 'image' and n.get('vector') == [0.0, 0.0, 0.0]:
            failures.append(f'B: image node {k} without a linked vector went to UV [0,0,0]')

    # C: hair with its own skeleton
    if objs.get('C_body', {}).get('kind') != 'glb':
        failures.append('C: the character did not come out as a GLB')
    if 'C_hair' not in objs:
        failures.append('C: hair on a nested skeleton vanished from the scene')

    # colors in the rendered frame
    exp = json.load(open(os.path.join(q, 'expected.json')))
    jpg = os.path.join(q, 'cases.jpg')
    ra, ga, ba = pixel(jpg, *exp['A'])
    if not (ra > 90 and ga > 70 and ba < 80 and ra - ba > 40):
        failures.append(f'A: color {ra, ga, ba} is not yellow/ochre')
    rb, gb, bb = pixel(jpg, *exp['B'])
    if not (rb > 120 and gb < 70 and bb < 70):
        failures.append(f'B: color {rb, gb, bb} is not the texture red')
    rc, gc, bc = pixel(jpg, *exp['C_hair'])
    if not (gc > 100 and rc < 90 and bc < 90):
        failures.append(f'C: color {rc, gc, bc} where the green hair should be')
    return failures


def main():
    if not blender():
        print('skipped: Blender not found')
        return 77
    tmp = tempfile.mkdtemp(prefix='lampiao-bridge-')
    try:
        failures = check(*run(tmp))
    finally:
        if not os.environ.get('LAMPIAO_BRIDGE_KEEP'):
            shutil.rmtree(tmp, ignore_errors=True)
    for f in failures:
        print('FAILED', f)
    print('ok: bridge with the channels\' materials and accessories' if not failures else f'{len(failures)} failure(s)')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
