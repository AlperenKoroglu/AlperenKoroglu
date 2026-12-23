"""The horned warrior of the character sheet, modelled for a close portrait.

Closed iron helm with curled horns, burning eyes, a wolf-fur mantle over dark plate, and
gauntlets with real fingers that take up whichever item is chosen. The eyes sit at the origin,
he looks at the viewer (+z); one unit is about one pixel.
"""
from functools import lru_cache

import numpy as np

import items as I
from engine import DETAIL, Cloud, curve, lerp, noise, ramp, rot_x, rot_y, rot_z, smooth, unit

V = I.V
IRON, LEATHER, CLOTH, BRONZE, FUR, HORN, EMBER, CORE, VOID, PLATE, MAIL = range(16, 27)
MATERIALS = I.MATERIALS + [
    dict(cool=ramp("#0a0e1a #172034 #2a3854 #475b7d #7690b0 #bfd6e8"), warm=ramp("#190d16 #3c1c20 #753a28 #b56632 #ee9f52 #ffdc9c")),
    dict(cool=ramp("#0c0a14 #1b1622 #312735 #4d3e4b #715e66 #9c8988"), warm=ramp("#190c14 #361a1e #65342a #985536 #cf8449 #f7bf7c")),
    dict(cool=ramp("#070913 #0f1424 #1a2239 #2a3553 #415174 #64799d"), warm=ramp("#140a12 #2c141c #552824 #88472c #c0733e #efae68")),
    dict(cool=ramp("#2a1f28 #4d3830 #7b5a3c #ae854c #dab46c #f8e0a6"), warm=ramp("#381820 #6e3626 #ac622e #e4953e #ffc768 #fff0b8"), weight=1.5),
    dict(cool=ramp("#0c0d18 #1b1d2c #313546 #525868 #828a98 #bcc6cf"), warm=ramp("#1c0e16 #3f2022 #744030 #ab6a40 #e2a05e #ffd9a0")),
    dict(cool=ramp("#17131d #30282f #524541 #7d6a5c #ab967c #dccda8"), warm=ramp("#2a121a #56291f #8c4e2e #c38046 #f2b46c #ffe4ae"), weight=1.2),
    dict(cool=ramp("#ff8a24 #ff8a24"), warm=ramp("#ff8a24 #ff8a24"), weight=5, glow=True),
    dict(cool=ramp("#fff0b0 #fff0b0"), warm=ramp("#fff0b0 #fff0b0"), weight=7, glow=True),
    dict(cool=ramp("#04050b #04050b #060811 #080b16 #0b0f1c #0e1322"), warm=ramp("#0a0509 #0a0509 #12080c #1c0c0e #2a1210 #3c1a14")),
    dict(cool=ramp("#090c17 #131a2c #222d46 #3a4a69 #60779a #a0bad2"), warm=ramp("#170c14 #371a1e #6b3426 #a75c30 #e0924c #ffd08e")),
    dict(cool=ramp("#090c16 #161c2c #2b354a #4c5b75 #8093ab #cfdde8"), warm=ramp("#150a10 #35191c #6a3526 #aa6234 #e69e58 #ffe0a4")),
]


# --- the helm ----------------------------------------------------------------------------------

def helm():
    cl = Cloud()
    shell = lambda f, y, grow=0.0: (np.sin(f) * (17.2 + grow), y, np.cos(f) * (18.6 + grow))

    def dome(u, v):
        f, h = u * 2 * np.pi - np.pi, v * np.pi / 2
        r = np.cos(h) ** .86
        return np.sin(f) * 17.4 * r, 3 + 27 * np.sin(h) ** .95, np.cos(f) * 18.8 * r - 1.5 * np.sin(h)

    def etch(u, v):
        f, y = (u * 2 - 1) * np.pi, v
        dia = np.abs((np.abs(f) * 1.15 - .30) - y * .95)
        ring = np.abs(y - .20 - .10 * np.cos(np.abs(f) * 2))
        t = -.26 * (dia < .035) + .12 * ((dia >= .035) & (dia < .07)) - .22 * (ring < .02) + .10 * ((ring >= .02) & (ring < .045))
        return IRON, t + .16 * (noise(u * 46, v * 15, 3) - .5) - .02
    cl.loft(dome, 118, 42, IRON, etch, centre=(0, 5, 0))

    # brow plate: its lower edge falls towards the nose, which gives him that look
    low = lambda f: .9 + 5.4 * smooth(np.abs(f), .15, 1.25)

    def brow(u, v):
        f = (u * 2 - 1) * 2.0
        y = lerp(low(f), 9.5 + 1.2 * np.cos(f), v)
        bulge = 1.5 + .9 * np.sin(np.pi * v) + .7 * (v < .16)
        return shell(f, y, bulge)
    cl.loft(brow, 80, 9, IRON, lambda u, v: (np.where((v < .14) | (v > .88), BRONZE, IRON), .10 * (noise(u * 40, v * 4, 6) - .5) + .05), centre=(0, 5, 0))

    # cheek plates under the eyes, open in the middle
    def cheek(sg):
        def fn(u, v):
            f = lerp(.30, 1.95, u)
            top = low(f) - lerp(5.8, 3.6, u)
            y = lerp(-19.5 + 4.5 * u ** 2, top, v)
            r = 1.0 - .20 * smooth(-y, 2, 21) - .06 * smooth(-y, 10, 21)
            x, _, z = shell(f, y, .9)
            return sg * x * r, y, z * (r * .5 + .5) + 1.2 * np.sin(np.pi * v)
        return fn
    trim = lambda u, v: (np.where((u < .055) | (v > .90) | (v < .05), BRONZE, IRON),
                         np.where((np.abs(u - .30 - .18 * v) < .018), -.26, .14 * (noise(u * 18, v * 14, 7) - .5) - .02))
    for sg in (1, -1):
        cl.loft(cheek(sg), 30, 20, IRON, trim, centre=(0, -6, 0))
        for u, v in ((.12, .18), (.12, .74), (.86, .5)):
            x, y, z = (np.asarray(q, float) for q in cheek(sg)(np.array(u), np.array(v)))
            cl.ball((x, y, z), 1.0, BRONZE, tone=.08)
    cl.ball((0, -3, -1.5), 16.4, VOID, squash=(.93, 1.05, .93))

    # the ridge: a riveted band from the crown down to the end of the nose guard
    path = np.array([(0, 28.5, -12), (0, 31.3, 0), (0, 27.5, 10.5), (0, 19, 17.2), (0, 9, 20.4), (0, 1, 21.6), (0, -7, 21.4), (0, -14.5, 19.6)], float)
    line = curve(path, 160)
    tan = unit(np.gradient(line, axis=0))
    out = np.cross(np.array([1.0, 0, 0])[None], tan)
    out = out * np.sign(out[:, 2:3] * 1.0 + out[:, 1:2] * 1.0 + 1e-9)

    def ridge(u, v):
        k = np.clip(u * 159, 0, 158.99)
        i, fr = k.astype(int), (k % 1)[..., None]
        p, o = lerp(line[i], line[i + 1], fr), lerp(out[i], out[i + 1], fr)
        wide = lerp(3.9, 2.7, u) * (1 - .35 * smooth(u, .93, 1))
        x = (v * 2 - 1) * wide
        lift = 1.9 * (1 - smooth(np.abs(v * 2 - 1), .62, 1.0)) + .4
        q = p + o * lift[..., None]
        return q[..., 0] + x, q[..., 1], q[..., 2]
    cl.loft(ridge, 66, 9, IRON, lambda u, v: (np.where(np.abs(v * 2 - 1) > .74, BRONZE, IRON), .05 + .10 * (noise(u * 30, v * 3, 9) - .5)), centre=(0, 5, 0))
    for k in range(9):
        i = int(34 + k * 14.8)
        cl.ball(line[i] + out[i] * 2.5, 1.05, BRONZE, tone=.10)

    # curled horns with growth rings
    for sg in (1, -1):
        pts = [(13 * sg, 17, 1), (21 * sg, 25, 0), (31 * sg, 26.5, 1), (38.5 * sg, 19, 3), (39 * sg, 8.5, 7), (33 * sg, 1.0, 11), (26 * sg, .5, 14)]
        s = np.linspace(0, 1, 110)
        rad = np.interp(s, [0, .2, .45, .7, .88, 1], [6.6, 6.9, 6.0, 4.4, 2.6, .5]) * (1 + .075 * np.sin(s * 2 * np.pi * 17))
        cl.tube(pts, rad, HORN, up=(0, 0, 1), paint=lambda s, a: (HORN, -.20 * (np.sin(s * 2 * np.pi * 17) < -.35) + .10 * (noise(s * 70, a * 2, 4) - .5) + .14 * s))
        cl.tube([(11 * sg, 15.5, 1.2), (15.5 * sg, 19.6, .8)], [8.0, 7.7], BRONZE, paint=lambda s, a: (np.where((s > .3) & (s < .7), IRON, BRONZE), .04))
        # eyes: two slanted coals
        for size, mat, z in ((1.0, EMBER, 17.4), (.52, CORE, 18.6)):
            e = Cloud()
            e.ball((0, 0, 0), 4.3 * size, mat, squash=(1, .40, .45))
            e.transform(rot_z(.36 * sg), (7.8 * sg, .1, z - .6 * (size == 1)))
            cl.parts += e.parts
    return cl


EYES = ((-7.8, .1, 18), (7.8, .1, 18))


# --- the body ----------------------------------------------------------------------------------

def body():
    cl = Cloud()

    def torso(u, v):
        f, y = u * 2 * np.pi - np.pi, lerp(-128, -30, v)
        wide = np.interp(v, [0, .22, .55, .85, 1], [27, 26, 33, 34, 22])
        deep = np.interp(v, [0, .22, .55, .85, 1], [17, 16, 20, 18, 13])
        keel = 2.6 * np.exp(-(f / .16) ** 2) * smooth(v, .2, .45)
        return np.sin(f) * wide, y, np.cos(f) * deep + keel

    def plate(u, v):
        f = np.abs(u * 2 - 1) * np.pi
        t = .12 * (noise(u * 60, v * 34, 12) - .5) - .02
        line = np.abs(f - .34 - .75 * (v - .30) ** 1.0 * (v > .3))                   # flutes fanning over the chest
        t = np.where((line < .022) & (v > .3), -.26, t)
        t = np.where((line >= .022) & (line < .05) & (v > .3), .16, t)
        arcs = ((v * 98) % 11) < 1.1                                                 # the lames over the belly
        t = np.where((v < .33) & arcs, -.28, t)
        t = np.where((v < .33) & (((v * 98) % 11) > 9.6), .18, t)
        belt = (v > .075) & (v < .155)
        m = np.where(belt, LEATHER, np.where(np.abs(v - .335) < .012, BRONZE, PLATE))
        return m, np.where(belt, .05 - .16 * ((np.abs(v - .085) < .006) | (np.abs(v - .145) < .006)), t)
    cl.loft(torso, 180, 98, PLATE, plate, centre=(0, -80, 0))
    # belt buckle: a dragon's knot
    a = np.linspace(0, 2 * np.pi, 25)
    cl.tube(np.stack([7.5 * np.cos(a), -116.5 + 5.5 * np.sin(a), 0 * a + 19], 1), [1.3] * 25, BRONZE, cap=False)
    cl.tube(np.stack([6 * np.sin(a), -116.5 + 4 * np.sin(2 * a), 19.6 + 1.0 * np.cos(a * 2)], 1), [1.0] * 25, BRONZE, cap=False)
    # medallion on the chest: the same coals as his eyes
    cl.ball((0, -66, 23), 5.4, BRONZE, squash=(1, 1, .35))
    cl.ball((0, -66, 24.6), 3.4, IRON, squash=(1, 1, .4), tone=-.1)
    cl.ball((0, -66, 26), 1.7, EMBER, squash=(1, 1, .5))
    # straps of leather across the plate
    for sg in (1, -1):
        cl.tube([(26 * sg, -34, 13), (17 * sg, -50, 20), (4 * sg, -64, 22.6)], [2.0, 2.0, 1.8], LEATHER, flat=1.0,
                paint=lambda s, a: (LEATHER, .06 - .2 * ((s * 9) % 1 < .14)))

    # cloak: long folds behind the arms
    def cloak(u, v):
        f = lerp(.62, 2 * np.pi - .62, u)
        fold = np.sin(f * 11 + 1.5 * np.sin(v * 3)) * (1.0 + 3.2 * v) + np.sin(f * 23 + 2) * .9 * v
        wide = np.interp(v, [0, .22, 1], [20, 46, 60]) + fold
        return np.sin(f) * wide, lerp(-24, -132, v ** .9), np.cos(f) * np.interp(v, [0, .22, 1], [15, 22, 27]) - 5
    cl.loft(cloak, 270, 116, CLOTH, lambda u, v: (CLOTH, .10 * (noise(u * 60, v * 18, 21) - .5)), centre=(0, -70, 0))
    # cowl around the neck
    for k, (y, rx, rz, r) in enumerate(((-21, 16.5, 15, 5.0), (-27, 21, 18, 5.6), (-32.5, 27, 21, 5.4))):
        a = np.linspace(0, 2 * np.pi, 61)
        wob = 1.1 * np.sin(a * 5 + k * 2)
        cl.tube(np.stack([np.sin(a) * (rx + wob), y - 2.6 * np.cos(a) + .8 * np.sin(a * 7 + k), np.cos(a) * rz], 1),
                r * (1 + .10 * np.sin(np.linspace(0, 2 * np.pi, 61) * 13 + k)), CLOTH, cap=False, paint=lambda s, a: (CLOTH, .09 * np.sin(s * 90 + a * 2)))
    # wolf-fur mantle over both shoulders
    rng = np.random.default_rng(17)
    base, nor, flow, size = [], [], [], []
    for sg in (1, -1):
        for _ in range(520):
            s, f = rng.random() ** .8, rng.uniform(-1.25, 1.75)
            x, y = lerp(20, 51, s), -31 - 15 * s ** 1.7
            r = lerp(9, 12.5, np.sin(np.pi * min(1, s * .9 + .1)))
            n = np.array([.35 * s * sg, np.cos(f), np.sin(f) + .1])
            p = np.array([x * sg, y - 3, 2.0]) + n * r * np.array([1, .75, 1.35])
            base.append(p), nor.append(unit(n))
            flow.append(np.array([.75 * sg, -.55 - .5 * s, .20 + .3 * np.sin(f)]))
            size.append(rng.uniform(6, 10))
    cl.tufts(np.array(base), np.array(nor), unit(np.array(flow)), np.array(size), FUR, 1.25, 4)
    return cl


# --- arms and hands ----------------------------------------------------------------------------

def hand(cl, pos, axis, back, thumb=1, grip=2.6):
    """A gauntlet closed around `axis` at `pos`; `back` points from the grip into the palm."""
    a = unit(np.asarray(axis, float))
    n = unit(np.asarray(back, float) - a * np.dot(back, a))
    t = np.cross(a, n) * thumb
    pos = np.asarray(pos, float)
    at = lambda th, r, d: pos + a * d + (n * np.cos(th) + t * np.sin(th)) * r
    m = Cloud()
    m.ball((0, 0, 0), 1, PLATE, squash=(6.2, 3.7, 5.3), dens=7.0, paint=lambda q: (PLATE, .08 - .20 * (np.abs((q[:, 0] * 2.2) % 1 - .5) < .10)))
    m.transform(np.stack([a, n, t], 1), pos + n * (grip + 2.6))
    cl.parts += m.parts
    joint = lambda s, w: (np.where(((s * 3.2) % 1) < .22, LEATHER, PLATE), np.where(((s * 3.2) % 1) < .22, -.12, .10))
    for k in range(4):
        d = (k - 1.5) * 2.95
        ths = np.linspace(.75, 3.9 - .12 * abs(k - 1.4), 7)
        cl.tube([at(th, grip + 1.75 + .5 * np.sin((th - .7) * 1.1), d) for th in ths], np.linspace(1.95, 1.45, 7), PLATE, up=tuple(a), paint=joint)
        cl.ball(at(.75, grip + 3.0, d), 1.75, IRON, tone=.10)
    ths = np.linspace(-.5, -2.7, 5)
    cl.tube([at(th, grip + 2.0, 5.4 - .5 * i) for i, th in enumerate(ths)], [2.3, 2.1, 1.9, 1.8, 1.3], PLATE, up=tuple(a), paint=joint)
    return pos + n * (grip + 6.8) - t * .8                                          # the wrist


def rings(s, a):
    """Chain mail: rows of small rings, each row shifted by half a ring."""
    row = s * 37 / 2.7
    n = np.floor(row)
    x, y = (a / (2 * np.pi) * 19 + .5 * (n % 2)) % 1 - .5, row - n - .5
    d = np.hypot(x, y)
    return MAIL, np.where(d < .20, -.30, np.where(d < .46, .10 + .34 * y, -.16))


def arm(cl, side, wrist, pole):
    """Shoulder to wrist with a bent elbow: cloth sleeve, elbow cop, plated vambrace."""
    s = V(41 * side, -48, 1)
    d = wrist - s
    reach = min(np.linalg.norm(d), 71.0)
    la, lb = 37.0, 35.0
    x = (la ** 2 - lb ** 2 + reach ** 2) / (2 * reach)
    h = np.sqrt(max(la ** 2 - x ** 2, 0))
    dn = unit(d)
    p = np.asarray(pole, float)
    p = unit(p - dn * np.dot(p, dn))
    e = s + dn * x + p * h
    w = s + dn * reach
    k = np.linspace(0, 1, 60)
    cl.tube([s, lerp(s, e, .5) + V(1.5 * side, 0, 0), e], np.interp(k, [0, .5, 1], [11.5, 10.2, 7.8]) * (1 + .02 * np.sin(k * 17)), MAIL, paint=rings)
    cl.ball(e, 7.6, IRON, squash=(1, 1, 1), paint=lambda q: (IRON, .04 - .22 * (np.abs(np.hypot(q[:, 0], q[:, 1]) - .55) < .05)))
    fore = unit(w - e)

    def plate(s_, a):
        ring = (np.abs(s_ - .14) < .035) | (np.abs(s_ - .93) < .045)
        seam = np.abs((a % np.pi) - np.pi / 2) < .09
        rivet = (np.abs((s_ * 6.0) % 1 - .5) < .16) & (np.abs(((a / np.pi * 3) % 1) - .5) < .10)
        return np.where(ring | rivet, BRONZE, PLATE), np.where(ring, .06, np.where(seam, -.24, .08 * np.sin(s_ * 9)))
    cl.tube([lerp(e, w, .06), lerp(e, w, .5), w + fore * 1.5], [7.6, 7.0, 5.2], PLATE, paint=plate)
    return e


@lru_cache(None)
def fixed(detail):
    before, DETAIL[0] = DETAIL[0], detail
    h, b = helm(), body()
    DETAIL[0] = before

    def join(cl, least):                                    # what can never face the viewer is dropped here
        p, n, m, t, d = (np.concatenate([np.asarray(q[k]) for q in cl.parts]) for k in range(5))
        sel = n[:, 2] > least
        return p[sel], n[sel], m[sel], t[sel], d[sel]
    return join(h, -.42), join(b, -.12)


# --- how each item is held ----------------------------------------------------------------------

def basis(y, z=(0, 0, 1)):
    """Rotation whose second column is `y` and whose third is as close to `z` as it can be."""
    y = unit(np.asarray(y, float))
    z = np.asarray(z, float)
    z = unit(z - y * np.dot(z, y))
    return np.stack([np.cross(y, z), y, z], 1)


def held(i, u, t):
    """u: seconds since the item was chosen. -> (scale, rotation, grip point, hand, hands, head pose, item phase)"""
    sway = np.sin(t * 1.7)
    if i == 0:                                              # the dagger spins once in his fingers
        spin = 2 * np.pi * smooth(u, 1.0, 1.75) - 2 * np.pi * smooth(u, 2.35, 3.0)
        at = V(-15, -74 + 7 * np.sin(np.pi * np.clip((u - 1.0) / .75, 0, 1)) + 5 * np.sin(np.pi * np.clip((u - 2.35) / .65, 0, 1)), 44)
        rot = rot_z(spin) @ basis((.16 + .03 * sway, .98, .10), (.35, 0, 1))
        return dict(k=1.75, rot=rot, grip=V(0, -9.6, 0), at=at, hands=[(-1, at, (.16, .98, .10), (-.70, -.35, -.62), 2.2)], head=(.10, -.06, .05), phase=0)
    if i == 1:                                              # the axe, across his chest, tested for balance
        lift = 3.0 * np.sin(np.pi * np.clip((u - 1.1) / 1.4, 0, 1))
        ax = unit(V(.66, .75 + .03 * lift, .10))
        at = V(-20, -103 + lift, 42)
        g = V(0, -17, 0)
        other = at + ax * 14.5 * 2.25
        return dict(k=2.25, rot=basis(ax, (-.15, .1, 1)), grip=g, at=at,
                    hands=[(-1, at, ax, (-.55, .10, -.80), 3.0), (1, other, ax, (.62, -.55, -.55), 3.0)], head=(.14, -.05, -.05), phase=0)
    if i == 2:                                              # the lute: the right hand strums, the left walks the neck
        beat = np.sin(2 * np.pi * u * 1.6)
        ax = unit(V(.82, .55, .06))
        at = V(-17, -92, 36)
        g = V(0, -8.5, 0)
        neck = at + ax * (19.5 + 1.8 * np.sign(np.sin(2 * np.pi * u * .8))) * 2.05
        strum = at + V(7 + 3.0 * beat, 3 - 7.5 * beat, 17)
        return dict(k=2.05, rot=basis(ax, (0, .06, 1)), grip=g, at=at,
                    hands=[(-1, strum, (.45, .15, .88), (-.85, .30, -.1), 1.4), (1, neck, ax, (.45, -.80, -.30), 3.2)],
                    head=(-.10 + .04 * beat, -.10 + .05 * abs(beat), .10 + .06 * np.sin(2 * np.pi * u * .8)), phase=0)
    if i == 3:                                              # a mug to the visor; how he drinks remains his secret
        up = smooth(u, .75, 1.45) * (1 - smooth(u, 2.55, 3.1))
        at = lerp(V(-27, -80, 40), V(-24, -15, 45), up)
        rot = rot_x(-.62 * up) @ rot_y(np.pi - .22)
        return dict(k=1.62, rot=rot, grip=V(15.0, -.5, 0), at=at, hands=[(-1, at, (.05, 1, -.2 * up), (-.86, -.25, -.40), 2.6)],
                    head=(.05, .16 * up - .04, .0), phase=0, sip=up)
    ax = unit(V(-.05, 1, .02))                               # the staff: its serpents keep climbing
    at = V(-37, -88 + 1.5 * sway, 42)
    return dict(k=2.35, rot=basis(ax), grip=V(0, -16.5, 0), at=at, hands=[(-1, at, ax, (-.35, -.35, -.86), 3.0)], head=(-.16, -.02, -.06),
                phase=round(-u * 1.7, 3))


def build(i, u, t, long, detail=1.12):
    """The whole figure at one moment. long: how many seconds each item is held."""
    ready = smooth(u, .0, .55) * (1 - smooth(u, long - .45, long - .02))
    h = held(i, u, t)
    drop = V(0, -118 * (1 - ready), 0)
    breath = .8 * np.sin(2 * np.pi * t / 5)
    helm_pts, body_pts = fixed(detail)
    cl = Cloud()
    yaw, nod, roll = (q * ready for q in h["head"])
    r = rot_y(yaw) @ rot_x(-nod) @ rot_z(roll)
    p, n, m, tn, d = helm_pts
    pivot = V(0, -16, -2)
    lift = V(0, breath * .9, 0)
    cl.parts.append(((p - pivot) @ r.T + pivot + lift, n @ r.T, m, tn, d))
    p, n, m, tn, d = body_pts
    cl.parts.append((p + (0, breath * .5, 0), n, m, tn, d))
    before, DETAIL[0] = DETAIL[0], detail
    used = set()
    for side, at, ax, back, grip in h["hands"]:
        w = hand(cl, np.asarray(at, float) + drop, ax, back, thumb=-side if i != 2 else side, grip=grip)
        arm(cl, side, w, (side * .75, -.62, -.10))
        used.add(side)
    for side in {-1, 1} - used:                              # the free hand rests on his belt
        w = hand(cl, V(33 * side, -117 + breath * .5, 25), (.25 * side, .25, 1), (side * .8, .6, 0), thumb=side, grip=1.4)
        arm(cl, side, w, (side, -.1, -.25))
    det = round(detail * h["k"], 2)
    for p, n, m, tn, d in I.model(i, det, h["phase"], -11.0 if i == 4 else -19.0):
        cl.parts.append((((p - h["grip"]) * h["k"]) @ h["rot"].T + h["at"] + drop, n @ h["rot"].T, m, tn, d))
    DETAIL[0] = before
    eyes = [r @ (V(*e) - pivot) + pivot + lift for e in EYES]
    tip = lambda q: ((V(*q) - h["grip"]) * h["k"]) @ h["rot"].T + h["at"] + drop
    return cl, dict(eyes=eyes, tip=tip, ready=ready, sip=h.get("sip", 0.0), hands=h["hands"])


if __name__ == "__main__":
    import sys
    import time
    from engine import c, save
    sheet = np.zeros((210, 5 * 150, 3)) + c("#101828")
    for i in range(5):
        t0 = time.time()
        cl, info = build(i, 1.6 if i == 3 else .8, 1.0, 4.0)
        cl.transform(rot_y(.10))
        m, rgb, _ = cl.render(150, 210, 70, 78, MATERIALS, [((-.35, .65, .68), .50)], [((92, -40, 6), 74, 1.7), ((0, 1, 27), 6, .9)], tilt=.05,
                              ambient=.30, rim=((-.9, .4, .05), .95), edge=3.0)
        sheet[:, i * 150:i * 150 + 150][m] = rgb[m]
        print(i, round(time.time() - t0, 2), sum(len(q[0]) for q in cl.parts))
    save(sheet, sys.argv[1], 2)
