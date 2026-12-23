"""The dragon: a skeleton of 3D points, posed and wrapped in skin. It faces left (-x).

Two hind legs and two winged arms, like the dragons of the old Nordic tales.
Units are pixels; the origin is the ground under its hips. z points at the viewer.
"""
import numpy as np

from engine import Cloud, c, curve, lerp, noise, ramp, rot_y, smooth, unit

BODY, BELLY, SKIN, HORN, SNOW_M, MOUTH, EYE, CLAW, LID = range(9)
MATERIALS = [
    dict(cool=ramp("#33456f #6483b0 #9dbbd9 #cfe3f2 #f1f9fe #ffffff"), warm=ramp("#54304d #a35d55 #df955c #ffcb8a #ffecc4 #fffcf0")),
    dict(cool=ramp("#3a4673 #6e80ae #a3b6d6 #cddcee #ebf3fb #ffffff"), warm=ramp("#5a3450 #a96455 #e39d62 #ffd193 #fff0cc #fffdf4")),
    dict(cool=ramp("#6d90c2 #8bafd6 #aacbe8 #c8e0f3 #e4f2fb #fbfeff"), warm=ramp("#4c2a4c #97504f #d98a55 #ffc07c #ffe4b4 #fff8e4")),
    dict(cool=ramp("#6a6484 #a0959c #d0c2a6 #ecdfb9 #faf2d6 #fffef4"), warm=ramp("#5b3340 #9f6844 #d9a052 #ffd07a #ffe9b0 #fffbe6"), weight=1.5),
    dict(cool=ramp("#22395f #2f507a #416a95 #5987ae #78a5c7 #a2c9df"), warm=ramp("#4b2c4a #8a4c4b #c4774c #e8a560 #fbcb88 #fff0c0")),
    dict(cool=ramp("#2b1430 #571e42 #8c2f50 #c04f62 #e07e80 #f6b5ab"), warm=ramp("#3b1020 #6e1a22 #aa2f26 #dc5a2c #ff9a45 #ffd27a")),
    dict(cool=ramp("#22b8ff #22b8ff #22b8ff #38d0ff #38d0ff #5fe6ff"), warm=ramp("#35c4ff #35c4ff #35c4ff #63dcff #63dcff #b4f4ff"), weight=6, glow=True),
    dict(cool=ramp("#24345c #44608f #7596bf #a9c6e0 #d5e7f4 #f6fcff"), warm=ramp("#46284a #8a4c50 #cc8354 #f6b874 #ffe0ac #fff8e2"), weight=1.4),
    dict(cool=ramp("#131d3a #131d3a #1b2a50 #1b2a50 #24386a #24386a"), warm=ramp("#2c1530 #2c1530 #3e1d34 #3e1d34 #522a3a #522a3a"), weight=3),
]

V = lambda *a: np.array(a, float)

# spine: tail tip ... hips ... shoulders ... skull
SPINE_R = [0.8, 2.1, 3.7, 5.6, 8.4, 12.2, 14.2, 14.6, 10.4, 7.9, 6.4, 5.5]
SPAN = 1.24     # how much wider the wings are than the bones they were first drawn on


def wing_spread(inner, outer, sweep=0.0, reach=1.0):
    """Joints of an open wing as (outward, up, back). Angles in radians, 0 is level."""
    reach = reach * SPAN

    def on(a, o, b):
        return V(np.cos(a) * o, np.sin(a) * o, b * SPAN)
    e = on(inner, 25 * reach, -3 + 12 * sweep)
    w = e + on(outer, 27 * reach, -9 + 22 * sweep)
    k = lambda o, b, more=0: w + on(outer + more, o * reach, b)
    return dict(e=e, w=w, f=[k(50, 14 + 26 * sweep, .04), k(38, 40 + 18 * sweep, -.02), k(16, 53, -.08), k(-8, 54, -.10)],
                b=V(1, -1, 40))


def wing_folded(lift=0.0, press=0.0):
    """Folded along the flank, the wrist on the ground in front like a paw."""
    e = V(8, 12 + lift, 15)
    w = V(14, -11 + lift * 0.4 - 7 * press, -11)
    return dict(e=e, w=w, f=[V(9, 9 + lift, 62), V(13, 1 + lift, 58), V(16, -7 + lift, 50), V(17, -13 + lift * .7, 38)],
                b=V(17, -14 + lift * .7, 22))


def mix_wing(a, b, t):
    return dict(e=lerp(a["e"], b["e"], t), w=lerp(a["w"], b["w"], t), b=lerp(a["b"], b["b"], t),
                f=[lerp(p, q, t) for p, q in zip(a["f"], b["f"])])


def pose(spine, head_dir, near, far, legs, jaw=0.0, eye=1.0, yaw=0.0, roll=0.0, snow=0.0, head_roll=0.0):
    return dict(spine=np.array(spine, float), head=V(*head_dir), near=near, far=far,
                legs=np.array(legs, float), jaw=jaw, eye=eye, yaw=yaw, roll=roll, snow=snow, hroll=head_roll)


def mix(a, b, t):
    if t <= 0:
        return a
    if t >= 1:
        return b
    return dict(spine=lerp(a["spine"], b["spine"], t), head=unit(lerp(a["head"], b["head"], t)),
                near=mix_wing(a["near"], b["near"], t), far=mix_wing(a["far"], b["far"], t),
                legs=lerp(a["legs"], b["legs"], t),
                **{k: lerp(a[k], b[k], t) for k in ("jaw", "eye", "yaw", "roll", "snow", "hroll")})


# legs: per side (near first) hip, knee, ankle, toes
LIE = [[(4, 11, 9), (-13, 13, 15), (-1, 3, 17), (-13, 2, 18)], [(4, 11, -9), (-11, 13, -14), (0, 3, -15), (-11, 2, -16)]]
STAND = [[(3, 27, 8), (-9, 18, 12), (4, 9, 12), (-7, 1.5, 13)], [(6, 27, -8), (0, 18, -12), (13, 9, -11), (2, 1.5, -12)]]
TUCK = [[(4, -8, 7), (12, -15, 10), (24, -14, 9), (32, -18, 9)], [(4, -8, -7), (12, -15, -10), (24, -14, -9), (32, -18, -9)]]
REACH = [[(2, -8, 7), (-7, -18, 11), (3, -27, 10), (-9, -32, 11)], [(4, -8, -7), (-3, -18, -11), (7, -27, -9), (-5, -32, -10)]]


def sleeping(breath=0.0, snow=0.0):
    b = breath
    return pose([(38, 2, 47), (62, 2, 40), (80, 3, 24), (76, 5, 5), (52, 8, -4), (22, 13 + b * .4, 0), (-4, 15 + b, 0),
                 (-26, 13 + b * .8, 0), (-43, 10, 5), (-58, 7, 9), (-69, 5, 12), (-77, 5, 13)],
                (-1, -0.05, 0.10), wing_folded(-5 + b * .8, 1), wing_folded(-7 + b * .8, 1), LIE, eye=0, yaw=0.10, snow=snow)


def alert():
    return pose([(98, 5, 24), (90, 4, 14), (76, 5, 4), (58, 12, -2), (38, 22, 0), (16, 29, 0), (-6, 33, 0), (-25, 37, 0),
                 (-39, 48, 1), (-46, 61, 3), (-52, 72, 5), (-59, 78, 6)],
                (-0.95, -0.28, 0.2), wing_folded(-9), wing_folded(-6), STAND, eye=1, yaw=0.30)


def roaring(k=0.0):
    return pose([(96, 18, 16), (88, 10, 14), (74, 8, 6), (56, 13, 0), (36, 23, 0), (14, 31, 0), (-7, 37, 0), (-24, 44, 0),
                 (-33, 57, 1), (-37, 70, 3), (-43, 80, 5), (-51, 84 + k, 6)],
                (-0.90, 0.42 + 0.02 * k, 0.2), wing_spread(0.95, 0.75, 0.25), wing_spread(1.0, 0.85, 0.2), STAND,
                jaw=0.72, eye=1, yaw=0.42)


def crouch():
    return pose([(100, 14, 14), (90, 8, 10), (74, 7, 4), (56, 9, 0), (36, 16, 0), (14, 20, 0), (-7, 22, 0), (-26, 25, 0),
                 (-41, 33, 1), (-51, 42, 3), (-59, 50, 5), (-67, 53, 6)],
                (-0.96, 0.1, 0.2), wing_spread(1.15, 1.0, 0.1), wing_spread(1.2, 1.1, 0.1),
                [[(3, 18, 8), (-11, 14, 13), (4, 6, 13), (-8, 1.5, 14)], [(6, 18, -8), (-4, 14, -13), (12, 6, -12), (1, 1.5, -13)]],
                jaw=0.1, eye=1, yaw=0.38)


def flying(phase, yaw=0.45, glide=0.0, legs=None, pitch=0.0):
    """phase in turns; 0 is the top of the stroke. The outer wing trails the inner one."""
    a = 0.12 + 0.78 * np.cos(2 * np.pi * phase)
    o = 0.10 + 0.95 * np.cos(2 * np.pi * (phase - 0.14))
    a, o = lerp(a, 0.22, glide), lerp(o, 0.10, glide)
    up = 0.5 - 0.5 * np.cos(2 * np.pi * (phase - 0.05))          # 0 at the top, 1 at the bottom
    rising = max(0.0, -np.sin(2 * np.pi * phase)) * (1 - glide)  # wings half fold on the way up
    lift = lerp(4 * np.sin(2 * np.pi * (phase - 0.1)), 0, glide)
    s = 0.12 + 0.55 * rising
    w = wing_spread(a, o - 0.5 * rising, s, 1.0 - 0.18 * rising)
    body = [(104, 2, 0), (92, -2, 0), (77, -5, 0), (59, -5, 0), (39, -3, 0), (17, 0, 0), (-5, 2, 0), (-25, 3, 0),
            (-41, 6, 0), (-54, 10, 0), (-65, 12, 1), (-74, 12, 2)]
    wave = np.array([(0, 5 * np.sin(2 * np.pi * (phase - i * 0.07)) * max(0, 5 - i) / 5 + lift, 0) for i in range(12)])
    sp = np.array(body, float) + wave
    if pitch:
        r = np.array([[np.cos(pitch), np.sin(pitch), 0], [-np.sin(pitch), np.cos(pitch), 0], [0, 0, 1]])
        sp = sp @ r.T
        q = r
    lg = np.array(legs if legs is not None else TUCK, float) + (0, lift, 0)
    if pitch:
        lg = lg @ q.T
    return pose(sp, (-1, -0.08 + pitch * 0.4, 0.12), w, w, lg, eye=1, yaw=yaw)


def fire_breath():
    """Neck lowered towards the logs, jaws a little open."""
    return pose([(98, 6, 24), (90, 4, 14), (76, 5, 4), (58, 11, -2), (38, 21, 0), (16, 28, 0), (-6, 30, 0), (-25, 31, 0),
                 (-41, 36, 1), (-53, 37, 3), (-62, 32, 5), (-69, 26, 6)],
                (-0.90, -0.42, 0.2), wing_folded(-7), wing_folded(-4), STAND, jaw=0.42, eye=1, yaw=0.30)


def head_frame(p):
    f = unit(p["head"])
    side = unit(np.cross(V(0, 1, 0), f) * -1)     # towards the viewer when facing left
    up = np.cross(side, f) * -1
    if up[1] < 0:
        up = -up
    r = p["hroll"]
    return f, unit(up * np.cos(r) + side * np.sin(r)), unit(side * np.cos(r) - up * np.sin(r))


def build(p, bust=False):
    """bust: only the neck and head, for a portrait."""
    cl = Cloud()
    sp = p["spine"]

    def hide(s, a):
        """Scales on the back, plates on the belly. Angle pi/2 is up, 3pi/2 is down."""
        down = -np.sin(a)
        length = 215.0
        plates = (s * length / 3.4) % 1
        belly = down > 0.50 - 0.25 * smooth(s, 0.15, 0.35)
        row = np.floor(s * length / 3.0)
        cell = (a * 5.4 + (row % 2) * 0.5) % 1
        scale = 0.11 * (((s * length / 3.0) % 1) - 0.5) + 0.08 * (np.abs(cell - 0.5) * 2 - 0.5) - 0.10
        stripe = -0.04 * (noise(s * 34, np.sin(a) * 1.3 + 4, 3) > 0.58) * (np.sin(a) > 0.1)
        return np.where(belly, BELLY, BODY), np.where(belly, np.where(plates < 0.34, -0.24, 0.02), scale + stripe)

    cl.tube(sp, SPINE_R, BODY, flat=0.92, paint=hide)
    # the ridge of spines from skull to tail
    n = 34
    line, rad = curve(sp, 200), curve(SPINE_R, 200)[:, 0]
    tan = unit(np.gradient(line, axis=0))
    for i in range(n):
        k = int(6 + i * 188 / (n - 1))
        s = k / 199
        up = unit(V(0, 1, 0) - tan[k] * tan[k][1])
        crest = smooth(s, 0.60, 0.84) * (1 - 0.30 * smooth(s, 0.93, 1.0))
        tall = 2.6 + 9.5 * crest + 3.4 * np.exp(-((s - 0.45) / 0.14) ** 2)
        base = line[k] + up * rad[k] * 0.82
        cl.cone(base, base + up * tall * .92 - tan[k] * tall * 0.95, 1.0 + tall * 0.13, CLAW)
        if crest > .3:                      # the mane: longer, softer blades down both sides of the neck
            for sgn in (1, -1):
                side_v = unit(np.cross(tan[k], V(0, 1, 0))) * sgn
                for lean, size in ((.95, .95), (.25, .75)):
                    q = line[k] + (up * lean + side_v * 1.0) * rad[k] * .70
                    tip = q + (up * lean * .55 + side_v * .55) * tall * size - tan[k] * tall * 1.25 * size
                    cl.cone(q, tip, 1.35, CLAW, bend=up * tall * .10, tone=.05)
    # tail fan: three blades with skin between them
    t0, td = line[3], unit(-tan[3])
    tu = unit(V(0, 1, 0) - td * td[1])
    ribs = [t0 + td * 6 + tu * 11, t0 + td * 17 + tu * 6.5, t0 + td * 21, t0 + td * 16 - tu * 5.5, t0 + td * 6 - tu * 8.5]
    for tip in ribs:
        cl.tube([t0, lerp(t0, tip, .5) + tu * .4, tip], [1.3, .9, .2], CLAW)
    for q0, q1 in zip(ribs, ribs[1:]):
        u, v = np.linspace(0, 1, 70)[:, None], np.linspace(0, 1, 50)[None]
        r = u * (1 - .30 * (4 * v * (1 - v)) ** .8)
        g = t0 + (lerp(q0, q1, v[..., None]) - t0) * r[..., None]
        cl.sheet(g, SKIN, -.10 + .16 * u + 0 * v)

    # head
    f, up, side = head_frame(p)
    o = sp[-1]
    HS = 1.14
    lift = p["jaw"] * 0.28
    fu = unit(f + up * lift)
    uu = unit(up - f * lift)
    ah = lambda a, b, d=0.0: o + (fu * a + uu * b + side * d) * HS
    cl.tube([ah(-4, .4), ah(2, 1.2), ah(8, 1.2), ah(14, .5), ah(20, .2), ah(24, -.3)], [5.2, 6.6, 5.7, 4.0, 3.4, 1.9], BODY,
            up=tuple(uu), flat=0.86,
            paint=lambda s, a: (np.where(-np.sin(a) > 0.80, MOUTH, BODY), 0.10 * (np.sin(s * 40) > 0.5) * (np.sin(a) > 0) - 0.02))
    cl.ball(ah(21.5, 1.6), 2.1, BODY, squash=(1, .8, 1))                     # nose
    j = -0.10 - p["jaw"]
    fj = unit(f * np.cos(j) + up * np.sin(j))
    uj = unit(up * np.cos(j) - f * np.sin(j))
    aj = lambda a, b, d=0.0: o + (f * 1.5 - up * 2.4 + fj * a + uj * b + side * d) * HS
    cl.tube([aj(0, 0), aj(7, -.6), aj(14, -.4), aj(19.5, .2)], [3.6, 3.0, 2.2, 1.2], BELLY, up=tuple(uj),
            paint=lambda s, a: (np.where(np.sin(a) > 0.55, MOUTH, np.where(np.sin(a) > -0.1, BODY, BELLY)), 0.0))
    cl.cone(aj(3, -2), aj(-1, -7), 1.2, HORN)                                 # chin spikes
    cl.cone(aj(9, -2), aj(6.5, -5.5), 0.9, HORN)
    if p["jaw"] > 0.12:
        for d in (3, 7, 11, 15, 18):
            for sd in (1.6, -1.6):
                cl.cone(ah(d + 4, -2.0, sd * (1.25 - d / 40)), ah(d + 3.6, -4.6, sd * (1.25 - d / 40)), 0.62, HORN, tone=0.3)
                cl.cone(aj(d, 1.0, sd * (1.05 - d / 40)), aj(d + .3, 3.4, sd * (1.05 - d / 40)), 0.55, HORN, tone=0.3)
        cl.tube([aj(2, 1.6), aj(8, 2.2), aj(13, 2.9)], [1.3, 1.2, .5], MOUTH, paint=lambda s, a: (MOUTH, 0.35))
    for sd in (1, -1):                                                         # horns and brows
        ring = lambda n: (lambda s, a: (HORN, -0.16 * ((s * n) % 1 < 0.35)))
        cl.tube([ah(0, 4.4, 2.4 * sd), ah(-7, 9.0, 4.6 * sd), ah(-17, 12.0, 6.4 * sd), ah(-27, 17.5, 6.6 * sd), ah(-33, 25.5, 4.8 * sd)],
                [2.7, 2.3, 1.7, 1.0, .2], HORN, paint=ring(12))
        cl.tube([ah(-2.5, 2.6, 4.0 * sd), ah(-10, 4.6, 7.4 * sd), ah(-18, 5.0, 9.4 * sd), ah(-25, 8.4, 9.0 * sd)],
                [2.0, 1.6, 1.0, .2], HORN, paint=ring(8))
        cl.tube([ah(-2, -0.6, 4.4 * sd), ah(-8, -1.6, 7.6 * sd), ah(-15, -1.0, 9.2 * sd)], [1.6, 1.2, .2], HORN)
        cl.cone(ah(-1, -3.2, 3.6 * sd), ah(-8.5, -7.0, 6.4 * sd), 1.2, HORN)
        cl.cone(ah(3.5, 5.0, 2.2 * sd), ah(-3.5, 10.5, 3.0 * sd), 1.4, HORN)
        cl.cone(ah(9.5, 3.8, 2.8 * sd), ah(3.6, 6.8, 3.6 * sd), 1.4, CLAW)
        if p["eye"] > .45:
            cl.ball(ah(6.9, 2.6, 3.5 * sd), 2.35, LID, squash=(1.35, .95, .8))
        cl.ball(ah(6.5, 2.5, 4.5 * sd), 1.5, EYE if p["eye"] > 0.45 else LID, squash=(1.15, .9 if p["eye"] > .45 else .42, .8))
        cl.ball(ah(23, 1.6, 1.5 * sd), 0.75, LID)

    if bust:
        return cl.transform(rot_y(p["yaw"]))
    # legs
    for k, lg in enumerate(p["legs"]):
        cl.tube(lg[:3], [7.2, 5.0, 2.9], BODY, paint=lambda s, a: (BODY, 0.08 * (np.sin(s * 30 + a * 3) > .4) - .03))
        cl.tube(lg[2:], [2.9, 2.5], BODY)
        fwd = unit(lg[3] - lg[2]) * V(1, .3, 1)
        for sp_ in (-1, 0, 1):
            tip = lg[3] + fwd * 4.6 + V(0, -0.9, sp_ * 2.7)
            cl.tube([lg[3], (lg[3] + tip) / 2 + V(0, .7, 0), tip], [1.8, 1.4, .3], CLAW)

    # wings
    shoulder = curve(sp, 100)[int(99 * 6.6 / 11)]
    for sgn, w in ((1, p["near"]), (-1, p["far"])):
        root = shoulder + V(0, 6.5, 6.5 * sgn)
        J = lambda q: root + V(q[2], q[1], q[0] * sgn)
        e, wr = J(w["e"]), J(w["w"])
        tips = [J(q) for q in w["f"]]
        at_body = J(w["b"])
        cl.tube([root - V(0, 2, 0), lerp(root, e, .5) + V(0, .8, 0), e], [5.0, 3.7, 2.7], BODY)
        cl.tube([e, lerp(e, wr, .5), wr], [2.8, 2.2, 2.0], BODY)
        cl.cone(wr, wr + unit(wr - e) * 8 + V(-4, 3, 0), 1.7, HORN)
        rods = []
        for t in tips:
            bow = lerp(wr, t, .5) + unit(np.cross(t - wr, V(1, .2, .3))) * 0.0 + V(0, 0.05 * np.linalg.norm(t - wr), 0)
            rod = curve([wr, bow, t], 60)
            rods.append(rod)
            cl.tube([wr, bow, t], [1.5, 1.0, .35], BODY, paint=lambda s, a: (BODY, .06))
        rods.append(curve([e, lerp(e, at_body, .5), at_body], 60))
        rods = [curve([wr, lerp(wr, rods[0][-1], .5), rods[0][-1]], 60) if False else r for r in rods]
        for i in range(len(rods) - 1):
            a, b = rods[i], rods[i + 1]
            span = max(np.linalg.norm(a[-1] - b[-1]), np.linalg.norm(a[30] - b[30]), 4)
            nu = int(np.linalg.norm(a[-1] - a[0]) * 4.2) + 8
            nv = int(span * 4.6) + 6
            u = np.linspace(0, 1, nu)[:, None]
            v = np.linspace(0, 1, nv)[None]
            reach = 1 - 0.24 * min(1, span / 26) * (4 * v * (1 - v)) ** 0.8                          # scalloped trailing edge
            q = u * reach * 59
            i0 = np.clip(q.astype(int), 0, 58)
            fr = (q - i0)[..., None]
            pa, pb = lerp(a[i0], a[i0 + 1], fr), lerp(b[i0], b[i0 + 1], fr)
            g = lerp(pa, pb, v[..., None])
            sag = (4 * v * (1 - v)) * u * span * 0.10
            g = g + V(0, -1, 0) * sag[..., None]
            vein = -0.12 * (np.abs(((u * 2.2 + v * .7) * 2.3) % 1 - .5) > .43)
            tone = -0.34 + 0.30 * u + 0.14 * (np.abs(v - .5) * 2) ** 3 + vein * .8
            if sgn > 0:                       # the wing turned from the moon: its light comes through the skin
                tone = tone + 0.22 + 0.36 * u + 0.10 * (noise(u * 7, v * 3 + i, 8) - .5)
            cl.sheet(g, SKIN, tone)
    # turn towards the viewer
    cl.transform(rot_y(p["yaw"]))
    return cl


def lifted(p, dy):
    return dict(p, spine=p["spine"] + (0, dy, 0), legs=p["legs"] + (0, dy, 0))


def anchor(p, a, b=0.0, d=0.0):
    """Where a point of the head (forward, up, side) ends up, in model space after the turn."""
    f, up, side = head_frame(p)
    q = p["spine"][-1] + f * a + up * b + side * d
    return rot_y(p["yaw"]) @ q


KEY = [((0.62, 0.66, 0.42), 0.62)]
RIM = ((0.9, 0.35, 0.1), 0.55)


def draw(p, ox, oy, w, h, fires=()):
    return build(p).render(w, h, ox, oy, MATERIALS, KEY, fires, tilt=0.17, snow=p["snow"], snow_mat=SNOW_M,
                           ambient=0.36, rim=RIM, edge=4.0)


if __name__ == "__main__":
    import sys
    import time
    from engine import save
    sheet = np.zeros((3 * 170, 3 * 250, 3)) + c("#35597c")
    t0 = time.time()
    poses = [sleeping(0, 0), sleeping(0, 1.0), alert(), roaring(), crouch(), flying(0), flying(.3), flying(.55), fire_breath()]
    for i, q in enumerate(poses):
        fly = 5 <= i <= 7
        m, rgb, _ = draw(q, 125, 95 if fly else 150, 250, 170, [((-112, 14, 34), 80, 1.7)] if i in (0, 8) else ())
        y, x = (i // 3) * 170, (i % 3) * 250
        sheet[y:y + 170, x:x + 250][m] = rgb[m]
    print((time.time() - t0) / len(poses), "s per picture")
    save(sheet, sys.argv[1], 2)
