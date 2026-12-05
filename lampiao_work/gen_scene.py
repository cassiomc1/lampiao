import json, math, os

W = os.path.expanduser("~/Documents/Projetos/lampiao/lampiao_work")
FONT = os.path.expanduser("~/Documents/Projetos/skills-social/ricksclips-style/tools/fonts/LilitaOne.ttf")
NAME = {"garoto": "GAROTO", "garota": "GAROTA", "pai": "PAI", "mae": u"M\xc3\x83E", "avo": u"AV\xd4",
        "ava": u"AV\xd3", "tio": "TIO", "carteiro": "CARTEIRO"}
ORDER = ["garoto", "garota", "pai", "mae", "avo", "ava", "tio", "carteiro"]

# per-character staging: overall scale, hunch (Spine rot X, rad), shoulder spread, arm pose
STAGE = {
    "garoto":   dict(scale=0.80, hunch=0.00, shoulder=1.00, arm=0.00),
    "garota":   dict(scale=0.83, hunch=0.00, shoulder=0.95, arm=0.00),
    "pai":      dict(scale=1.06, hunch=0.03, shoulder=1.14, arm=0.05),
    "mae":      dict(scale=0.97, hunch=0.02, shoulder=0.96, arm=0.00),
    "avo":      dict(scale=0.94, hunch=0.26, shoulder=1.05, arm=0.10),
    "ava":      dict(scale=0.90, hunch=0.28, shoulder=0.92, arm=0.08),
    "tio":      dict(scale=1.01, hunch=0.06, shoulder=1.10, arm=0.03),
    "carteiro": dict(scale=1.00, hunch=0.05, shoulder=1.06, arm=0.00),
}

SP = 1.55
XS = {n: (i - (len(ORDER) - 1) / 2.0) * SP for i, n in enumerate(ORDER)}

objects = [
    dict(name="chao", kind="mesh", loc=[0, 0, 0],
         mesh=dict(prim="plane", size=[40, 40]), mat="m_chao"),
    dict(name="parede", kind="mesh", loc=[0, 2.9, 2.4], rot=[math.pi / 2, 0, 0],
         mesh=dict(prim="plane", size=[26, 7]), mat="m_parede"),
    dict(name="key", kind="light", type="POINT", loc=[-2.4, -2.6, 3.0], energy=950,
         color=[1.0, 0.95, 0.88], size=1.5),
    dict(name="fill", kind="light", type="POINT", loc=[3.0, -2.8, 1.9], energy=280,
         color=[0.82, 0.88, 1.0], size=2.0),
    dict(name="rim", kind="light", type="POINT", loc=[0.4, 2.3, 2.7], energy=520,
         color=[1.0, 1.0, 1.0], size=1.0),
]

IDX = {}
for n in ORDER:
    e = len(objects)
    objects.append(dict(name=f"piv_{n}", kind="empty", loc=[XS[n], 0, 0], scale=[1, 1, 1]))
    objects.append(dict(name=n, kind="glb", parent=e, path=f"chars/{n}.glb"))
    objects.append(dict(name=f"txt_{n}", kind="text", parent=e, loc=[0, 2.78, 1.75],
                        rot=[math.pi / 2, 0, 0], body=NAME[n], size=0.20,
                        font=FONT, align_x="CENTER", mat="m_nome"))
    IDX[n] = (e, e + 1, e + 2)

scene = dict(
    width=1024, height=1280, ss=2, fps=20, quality=94,
    world=dict(color=[0.055, 0.062, 0.078], dawn_color=[0.5, 0.55, 0.65],
               cam_color=[0.10, 0.12, 0.16]),
    post=dict(bloom=0.035, look="agx_punchy", bounce=0.05, shadow_res=1024,
              shadow_layers=12, sky_probes=0, motion_blur=0, outline=0),
    materials=dict(
        m_chao=dict(base=[0.16, 0.165, 0.18], rough=0.55),
        m_parede=dict(base=[0.20, 0.225, 0.28], rough=0.9),
        m_nome=dict(base=[0.92, 0.92, 0.95], rough=0.5, emit=[1, 1, 1], emit_k=0.9),
    ),
    objects=objects,
)

frames = []
KIDX, FIDX, RIDX = 2, 3, 4


def bones_for(n):
    s = STAGE[n]
    h, sh, arm = s["hunch"], s["shoulder"], s["arm"]
    b = {
        "Spine01": {"rot": [h * 0.45, 0, 0]},
        "Spine02": {"rot": [h * 0.45, 0, 0]},
        "NeckTwist01": {"rot": [max(0.0, h * 0.25), 0, 0]},
        "L_Clavicle": {"scale": [sh, 1, 1]},
        "R_Clavicle": {"scale": [sh, 1, 1]},
        "L_Upperarm": {"rot": [-arm, 0, 0]},
        "R_Upperarm": {"rot": [-arm, 0, 0]},
    }
    return b


for i, n in enumerate(ORDER):
    x = XS[n]
    sets = {str(IDX[n][0]): {"loc": [x, 0, 0], "scale": [STAGE[n]["scale"]] * 3, "hide": False},
            str(IDX[n][1]): {"bones": bones_for(n)},
            str(KIDX): {"loc": [x - 2.4, -2.6, 3.0]},
            str(FIDX): {"loc": [x + 3.0, -2.8, 1.9]}}
    for m in ORDER:
        if m != n:
            sets[str(IDX[m][0])] = {"hide": True}
    frames.append(dict(f=i + 1,
                       cam=dict(pos=[x, -2.75, 0.95 * STAGE[n]["scale"] + 0.06],
                                target=[x, 0, 0.80 * STAGE[n]["scale"]],
                                lens=55, fstop=0, focus=2.75),
                       env=dict(world=0.55, exposure=1.0, dawn=0.0),
                       set=sets,
                       width=1024, height=1280,
                       out=f"{W}/out/{i+1:02d}-{n}.jpg"))

# lineup: everyone visible
sets = {}
for n in ORDER:
    sets[str(IDX[n][0])] = {"hide": False, "loc": [XS[n], 0, 0], "scale": [STAGE[n]["scale"]] * 3}
    sets[str(IDX[n][1])] = {"bones": bones_for(n)}
sets[str(KIDX)] = {"loc": [0, -5.5, 4.2], "energy": 2600, "size": 3.0}
sets[str(FIDX)] = {"loc": [4.0, -6.5, 2.4], "energy": 900, "size": 3.0}
sets[str(RIDX)] = {"loc": [0, 3.4, 3.6], "energy": 1400, "size": 2.0}
frames.append(dict(f=len(ORDER) + 1,
                   cam=dict(pos=[0, -10.6, 1.35], target=[0, 0, 0.82], lens=32),
                   env=dict(world=0.55, exposure=1.0),
                   set=sets, width=1600, height=900, out=f"{W}/out/09-lineup.jpg"))

with open(f"{W}/scene.json", "w") as fh:
    json.dump(scene, fh, indent=1)
with open(f"{W}/frames.jsonl", "w") as fh:
    for fr in frames:
        fh.write(json.dumps(fr) + "\n")
print("objects:", len(objects), "frames:", len(frames))
for n in ORDER:
    print(" ", n, "piv/glb/txt idx", IDX[n])
