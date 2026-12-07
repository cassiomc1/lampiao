"""Teste da ponte Blender → lampião com os casos reais dos canais (tests/ponte/casos.py).

Roda o Blender com a ponte e o lampião, confere o scene.json gerado e a cor de cada caso no quadro.
Precisa de Blender 5.x e do binário compilado (GPU):

  cargo build --release
  python3 tests/ponte/test_ponte.py            # ou: BLENDER=/caminho/blender LAMPIAO_PY=<pasta py> ...

Variáveis: BLENDER (padrão: /Applications/Blender.app/Contents/MacOS/Blender ou `blender` no PATH),
LAMPIAO_BIN (padrão: target/release/lampiao), LAMPIAO_PY (pasta da ponte a testar; padrão: py/).
Sai 0 quando tudo passa, 1 com a lista de falhas, 77 (pulado) sem Blender.
"""
import json, os, shutil, subprocess, sys, tempfile

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def blender():
    b = os.environ.get('BLENDER') or '/Applications/Blender.app/Contents/MacOS/Blender'
    return b if os.path.isfile(b) else shutil.which('blender')


def pixel(jpg, x, y):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', jpg, '-vf', f'crop=3:3:{x - 1}:{y - 1},scale=1:1:flags=area',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return tuple(raw[:3])


def rodar(tmp):
    py = os.environ.get('LAMPIAO_PY', os.path.join(RAIZ, 'py'))
    binp = os.environ.get('LAMPIAO_BIN', os.path.join(RAIZ, 'target', 'release', 'lampiao'))
    out, q = os.path.join(tmp, 'ponte'), os.path.join(tmp, 'quadros')
    r = subprocess.run([blender(), '-b', '--python-exit-code', '1', '-P', os.path.join(py, 'lampiao_blender.py'), '--',
                        os.path.join(RAIZ, 'tests', 'ponte', 'casos.py'), '--out', out, '--no-lugar', '--', q],
                       capture_output=True, text=True, env=dict(os.environ, LAMPIAO_BIN=binp))
    return r, out, q


def conferir(r, out, q):
    falhas = []
    if r.returncode != 0:
        return [f'ponte saiu com {r.returncode}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}']
    sc = json.load(open(os.path.join(out, 'scene.json')))
    mats, objs = sc['materials'], {o['name']: o for o in sc['objects']}

    # A: Noise → Mix (fator) + AO multiplicando
    a = mats.get('A_noise_mix_ao', {})
    nos = a.get('nodes', {})
    tipos = sorted(n['type'] for n in nos.values())
    if tipos != ['ao', 'mix', 'mix', 'noise']:
        falhas.append(f'A: nós traduzidos {tipos} (esperado ao, mix, mix, noise: id() de nó colidindo?)')
    ruido = [k for k, n in nos.items() if n['type'] == 'noise']
    if ruido and not any(n.get('fac') in (ruido[0], ruido[0] + '.fac') for n in nos.values() if n['type'] == 'mix'):
        falhas.append('A: o fator do Mix não vem do Noise (entrada duplicada do Mix pegou a errada)')
    if any('vector' in n for n in nos.values() if n['type'] == 'noise'):
        falhas.append('A: Noise sem vetor ligado saiu com vetor fixo (ruído vira cor lisa)')
    if 'base' not in a.get('out', {}):
        falhas.append('A: cor-base fora do grafo')

    # B: GLB PBR reimportado
    b = mats.get('B_pbr', {})
    if b.get('out', {}).get('base') is None:
        falhas.append('B: cor-base de imagem fora do grafo (objeto sai quase branco)')
    for k, n in b.get('nodes', {}).items():
        if n['type'] == 'image' and n.get('vector') == [0.0, 0.0, 0.0]:
            falhas.append(f'B: nó de imagem {k} sem vetor ligado foi para UV [0,0,0]')

    # C: cabelo com esqueleto próprio
    if objs.get('C_corpo', {}).get('kind') != 'glb':
        falhas.append('C: personagem não saiu como GLB')
    if 'C_cabelo' not in objs:
        falhas.append('C: cabelo de esqueleto aninhado sumiu da cena')

    # cores no quadro renderizado
    esp = json.load(open(os.path.join(q, 'esperado.json')))
    jpg = os.path.join(q, 'casos.jpg')
    ra, ga, ba = pixel(jpg, *esp['A'])
    if not (ra > 90 and ga > 70 and ba < 80 and ra - ba > 40):
        falhas.append(f'A: cor {ra, ga, ba} não é amarelo/ocre')
    rb, gb, bb = pixel(jpg, *esp['B'])
    if not (rb > 120 and gb < 70 and bb < 70):
        falhas.append(f'B: cor {rb, gb, bb} não é o vermelho da textura')
    rc, gc, bc = pixel(jpg, *esp['C_cabelo'])
    if not (gc > 100 and rc < 90 and bc < 90):
        falhas.append(f'C: cor {rc, gc, bc} no lugar do cabelo verde')
    return falhas


def main():
    if not blender():
        print('pulado: Blender não encontrado')
        return 77
    tmp = tempfile.mkdtemp(prefix='lampiao-ponte-')
    try:
        falhas = conferir(*rodar(tmp))
    finally:
        if not os.environ.get('LAMPIAO_PONTE_MANTER'):
            shutil.rmtree(tmp, ignore_errors=True)
    for f in falhas:
        print('FALHOU', f)
    print('ok: ponte com materiais e acessórios dos canais' if not falhas else f'{len(falhas)} falha(s)')
    return 1 if falhas else 0


if __name__ == '__main__':
    sys.exit(main())
