"""The horned warrior, about 46 pixels tall, facing right (+x). Same bones-and-skin approach.

He is the man of the character sheet (knight.py), drawn again for this size: closed iron helm,
curled horns, eyes like embers, wolf fur over dark plate.
"""
import numpy as np

from engine import DETAIL, Cloud, c, curve, lerp, noise, ramp, rot_y, smooth, unit

SKIN, BEARD, STEEL, HORN, FUR, MAIL, PANTS, BOOT, CAPE, WOOD, GOLD, DARK = range(12)
MATERIALS = [
    dict(cool=ramp("#3a2b40 #6b4a55 #9c6f69 #c99a86 #e6c3a6 #f7e3c8"), warm=ramp("#54263a #8f4540 #c97550 #eda56b #ffcf93 #ffe9bd"), weight=1.5),
    dict(cool=ramp("#2f1a2a #552a30 #7f4034 #a85d3c #c98350 #e2ad78"), warm=ramp("#48182a #7f2f28 #b8532c #e6833a #ffb45a #ffdc93"), weight=1.2),
    dict(cool=ramp("#141d35 #2a3a58 #4d6482 #7f9bb2 #b7cfdb #eefaff"), warm=ramp("#2b1a34 #5c3a48 #9a6656 #d8a070 #ffd698 #fff6d8"), weight=1.3),
    dict(cool=ramp("#3b3a55 #6a677c #9b988f #c9c2a8 #ebe3c6 #fdfae6"), warm=ramp("#4a2a3c #85524a #be8652 #ecb970 #ffdf9e #fff5d2"), weight=1.6),
    dict(cool=ramp("#1d1b30 #332f48 #51495f #766c7a #a1979a #cfc8bf"), warm=ramp("#2e1830 #58303e #8e564a #c48558 #ecb878 #ffe2ab")),
    dict(cool=ramp("#101a33 #1d2d4d #30476b #4a678b #6e8eac #9fbccd"), warm=ramp("#281730 #4f2a3e #855046 #bf7f55 #eab475 #ffe0a4")),
    dict(cool=ramp("#141529 #22233d #353651 #4d4d67 #6b6a80 #8e8c9a"), warm=ramp("#24122a #472538 #744440 #a66c4c #d49c60 #f3c98a")),
    dict(cool=ramp("#120f20 #211b30 #362b3f #513f4d #6f585f #917a78"), warm=ramp("#210f24 #401f2e #6b3936 #9b5d42 #ca8b57 #ecbc80")),
    dict(cool=ramp("#260d25 #4a1630 #78223a #a63342 #cc5450 #e88a72"), warm=ramp("#3d0f26 #741d2a #b0322c #e0582f #ff8c45 #ffc073")),
    dict(cool=ramp("#1e1528 #372537 #573c44 #7c5950 #a27c64 #c7a486"), warm=ramp("#331629 #5e2c32 #93513a #c67f49 #edb163 #ffdb95")),
    dict(cool=ramp("#43314a #7a5a4c #b3893f #dfb84c #f6dd7d #fff6c4"), warm=ramp("#5e2e36 #a0603a #dc9a3c #ffc84f #ffe588 #fff8d0"), weight=1.8),
    dict(cool=ramp("#0a0c1a #0a0c1a #0a0c1a #0a0c1a #10142a #10142a"), warm=ramp("#160a18 #160a18 #160a18 #160a18 #200e1c #200e1c"), weight=5),
]
# What only this figure wears. items.py and knight.py count on MATERIALS keeping its length.
IRON, CLOAK, BRONZE, EMBER, CORE, VOID, PLATE, RAM, WOLF = range(12, 21)
WORN = MATERIALS + [
    dict(cool=ramp("#080c1a #141d33 #263650 #3f5675 #6d8aa8 #c4dcea"), warm=ramp("#170c18 #381d28 #6c3a34 #a86240 #e8a45a #ffe2a8"), weight=1.4),
    dict(cool=ramp("#090c1a #131a30 #202b48 #324163 #4b5e82 #7288a8"), warm=ramp("#180c18 #381a24 #6a3030 #a35236 #d98245 #f9bd74")),
    dict(cool=ramp("#33252c #5e4538 #927041 #c99c50 #eecb74 #fdeeb8"), warm=ramp("#45202a #84452e #c47632 #f2a844 #ffd478 #fff4c6"), weight=1.9),
    dict(cool=ramp("#ff8a24 #ff8a24"), warm=ramp("#ff8a24 #ff8a24"), weight=7, glow=True),
    dict(cool=ramp("#fff0b0 #fff0b0"), warm=ramp("#fff0b0 #fff0b0"), weight=9, glow=True),
    dict(cool=ramp("#04050b #04050b #070a14 #0a0e1b"), warm=ramp("#0a0509 #0a0509 #180b0f #2a1211"), weight=2.5),
    dict(cool=ramp("#0b1020 #18223a #2a3a58 #456080 #7290ac #b6d0e0"), warm=ramp("#1a0e1a #40202a #7a4036 #ba6e40 #eeab60 #ffe0a4")),
    dict(cool=ramp("#231c30 #453a48 #75675f #a8967b #d8c8a2 #f6edcc"), warm=ramp("#38192a #6e3a30 #ac6c3e #dfa256 #ffd284 #fff0c4"), weight=1.7),
    dict(cool=ramp("#14172a #2c3246 #4c5569 #76808f #a7b1ba #dce5ea"), warm=ramp("#2a1628 #573238 #8e5a48 #c48a5c #ecbc80 #ffe6b4")),
]
V = lambda *a: np.array(a, float)


def pose(hip, chest, head, near_arm, far_arm, near_leg, far_leg, face=1.0, nod=0.0, yaw=0.42, cape=(0, 0), mouth=0.0,
         shut=False, torch=None, props=()):
    """Arms are (elbow, hand), legs (knee, heel, toe). near is the side of the viewer."""
    return dict(hip=V(*hip), chest=V(*chest), head=V(*head), na=np.array(near_arm, float), fa=np.array(far_arm, float),
                nl=np.array(near_leg, float), fl=np.array(far_leg, float), face=face, nod=nod, yaw=yaw,
                cape=np.array(cape, float), mouth=mouth, shut=shut, torch=torch, props=props)


def mix(a, b, t):
    if t <= 0:
        return a
    if t >= 1:
        return b
    out = {k: lerp(a[k], b[k], t) for k in ("hip", "chest", "head", "na", "fa", "nl", "fl", "face", "nod", "yaw", "cape", "mouth")}
    late = b if t > 0.5 else a
    return dict(out, shut=late["shut"], torch=late["torch"], props=late["props"])


def stand(wind=0.0, breath=0.0, torch=None):
    return pose((0, 18, 0), (0.6, 28 + breath * .5, 0), (2.2, 38 + breath * .6, 0),
                ((-1, 23.5, 8), (4, 19.5, 8.5)), ((7, 23.5, -8), (13.5, 24.5, -7)) if torch else ((0, 23.5, -8), (4, 19, -8)),
                ((1.4, 10, 3.6), (0, 1.8, 4), (5, 1.2, 4.6)), ((0, 10, -3.4), (-2.4, 1.8, -4), (2.6, 1.2, -4.2)),
                cape=(wind, 0), torch=torch)


def walk(ph, wind=0.0, torch=None):
    """One turn is two steps."""
    a = 2 * np.pi * ph

    def leg(p, z):
        s = np.sin(p)                                     # +1 foot in front
        lift = max(0.0, np.cos(p)) ** 1.3                 # foot in the air while it swings forward
        heel = V(8.2 * s, 1.8 + 5.2 * lift, z)
        knee = V(4.4 * s + 2.6 + 2.2 * lift, 10.2 + 1.8 * lift, z)
        toe = heel + V(4.8, -0.6 + 2.2 * max(0, s) * (1 - lift) - 2.8 * lift * (s < 0), .4)
        return np.array([knee, heel, toe])
    bob = 1.1 * abs(np.cos(a))
    swing = np.sin(a)
    return pose((0, 17.6 + bob, 0), (1.8, 27.6 + bob, 0), (4.0, 37.4 + bob * .8, 0),
                ((-1.5 - 3.2 * swing, 23 + bob, 8), (1.5 - 7.5 * swing, 18.5 + bob + abs(swing), 8.4)),
                ((9, 23.5 + bob, -8), (16, 25 + bob, -6.5)) if torch else ((-1.5 + 3.2 * swing, 23 + bob, -8), (1.5 + 7.5 * swing, 18.5 + bob, -8.4)),
                leg(a, 3.6), leg(a + np.pi, -3.6), cape=(wind + 1.5 + abs(swing), np.sin(a * 2) * 1.2), torch=torch, nod=-0.05)


def inhale(k=0.0, wind=0.0, torch=None):
    return pose((-1.5, 17.5, 0), (-3.2, 28.5 + k, 0), (-3.6, 38.8 + k, 0), ((-7, 25, 9.5), (-9, 19, 11)), ((4, 23.5, -9), (11, 24, -9)) if torch else ((-1, 24, -9), (5, 22, -10)),
                ((3.2, 10, 4.2), (4.6, 1.8, 4.6), (9.6, 1.2, 5.2)), ((-3.4, 10, -3.6), (-7.4, 1.8, -4.2), (-2.6, 1.2, -4.4)),
                nod=0.30, cape=(wind, 0), torch=torch)


def shout(k=0.0, wind=4.0, torch=None):
    return pose((1.5, 16, 0), (6.5, 25.4 + k, 0), (10.8, 34.2 + k, 0), ((-1.5, 23, 11), (-7, 17.5, 12)), ((10, 19.5, -10), (18.5, 18, -8)) if torch else ((1, 22, -11), (-4, 18.5, -13)),
                ((7.4, 9.5, 4.4), (6.4, 1.8, 4.8), (11.4, 1.2, 5.4)), ((-4.6, 9.4, -3.8), (-10.6, 2.2, -4.4), (-6.0, 1.2, -4.6)),
                nod=-0.02, mouth=1.0, cape=(wind, 1), torch=torch)


def brace(k=0.0, wind=9.0):
    """An arm across the face against the gale of the dragon's wings."""
    return pose((-2, 15.6, 0), (-0.5, 25 + k, 0), (1.5, 34 + k, 0), ((6, 29.5, 8), (9.2, 37 + k, 4.5)), ((-3, 22, -8), (-7, 18, -9)),
                ((4.4, 9.5, 4.4), (5.0, 1.8, 4.8), (10, 1.2, 5.4)), ((-5.6, 9.4, -3.8), (-10.6, 1.8, -4.4), (-5.8, 1.2, -4.6)),
                nod=-0.18, shut=True, cape=(wind, 1.5))


def look_up(k=0.0, wind=2.0):
    q = stand(wind, k)
    return dict(q, head=q["head"] + V(-0.8, 0.4, 0), nod=0.34)


def kneel(tap=0.0):
    """On one knee at the logs, striking flint. tap 0..1 brings the hands together."""
    return pose((-3, 10.4, 0), (1.6, 19.8, 0), (5.4, 29 - tap * .5, 0), ((5.2, 15.4, 8), (11.4, 12.4 + (1 - tap) * 4.5, 4.4)),
                ((6.6, 15.6, -7), (12.2, 11.4, -2.6)), ((5.6, 9.2, 4.6), (4.6, 1.8, 4.8), (9.6, 1.2, 5.2)),
                ((1.0, 2.2, -4), (-7.4, 2.4, -4), (-9.4, 1.0, -4)), nod=-0.24, cape=(0.6, 0), props=("flint",))


def startled():
    return pose((-7, 7.0, 0), (-10, 16.6, 0), (-8.4, 26.6, 0), ((-13.6, 11.5, 9), (-17, 3.0, 9.5)), ((-6, 18, -9), (-1, 24, -8)),
                ((1.4, 11.6, 5), (5.8, 2.6, 5.4), (9.4, 5.4, 5.6)), ((0.4, 10.6, -4), (6.2, 1.8, -4), (10.6, 3.6, -4)),
                nod=0.22, mouth=0.8, cape=(0.5, 0))


def sit(breath=0.0, warm=0.0, nod=0.0, shut=False):
    """Seated on the snow by the fire, hands to the warmth."""
    return pose((-5, 5.6, 0), (-6.0, 16 + breath * .5, 0), (-3.6, 26 + breath * .7 - nod * 5, 0),
                ((0.2, 12.6 + breath * .4, 7.5), lerp(V(5.4, 9.4, 6.4), V(7.6, 16.4, 5), warm)),
                ((0.6, 12.8, -7), lerp(V(5.0, 9.4, -5), V(8.0, 17.4, -4), warm)),
                ((4.6, 10.8, 5), (9.4, 1.8, 5.4), (14, 1.4, 5.6)), ((5.6, 11.6, -4), (11.0, 1.8, -4.2), (15.4, 1.6, -4.4)),
                nod=-0.08 - nod, shut=shut, cape=(-0.4, 0))


def build(p, tiny=False):
    """tiny: open horns, for a silhouette in which the curls would close up."""
    cl = Cloud()
    hip, chest, head = p["hip"], p["chest"], p["head"]
    axis = unit(chest - hip)
    fur = lambda s, a: (WOLF, 0.26 * (noise(s * 9 + 3, a * 3.2, 5) - 0.5))
    # legs
    for z, lg in ((3.0, p["nl"]), (-3.0, p["fl"])):
        knee, heel, toe = lg
        cl.tube([hip + V(0, -0.5, z), knee], [3.9, 3.1], CLOAK, paint=lambda s, a: (CLOAK, .06))
        cl.tube([knee, lerp(knee, heel, .55), heel], [2.9, 3.0, 2.4], BOOT,
                paint=lambda s, a: (np.where(s < 0.30, WOLF, BOOT), np.where(s < .30, .22 * (noise(a * 3, s * 20, 2) - .5) + .08, -0.16 * (np.abs(((s * 3.4 + a / 6.28) % 1) - .5) > .36))))
        cl.tube([heel + V(-0.8, -.2, 0), toe], [2.2, 1.7], BOOT)
    # skirt of mail, torso, belt
    cl.tube([hip + V(0, -5.6, 0), hip + V(0, -1, 0), hip + axis * 3], [6.4, 5.7, 5.0], MAIL, up=(1, 0, 0), flat=1.05, cap=False,
            paint=lambda s, a: (np.where(s < 0.16, LEATHER, PLATE), 0.16 * (((s * 5) % 1 > .5) ^ ((a * 3) % 1 > .5)) - .06))
    cl.tube([hip, lerp(hip, chest, .5), chest, chest + axis * 4.4], [5.0, 5.6, 6.3, 3.4], MAIL, up=(1, 0, 0), flat=1.06,
            paint=lambda s, a: (np.where((s > .10) & (s < .24), BOOT, np.where(np.abs(s - .30) < .035, BRONZE, PLATE)), .10 * (np.sin(a * 6) > .3) - .04))
    cl.ball(hip + axis * 1.8 + V(5.0, 0, 1.2), 1.35, BRONZE)
    cl.ball(chest + V(5.4, -.6, 3.0), 1.5, BRONZE)
    cl.ball(chest + V(6.2, -.6, 3.5), .85, EMBER)
    cl.tube([chest + V(3.6, 4, 4.8), chest + V(5.6, -2, 0), hip + V(3.5, 2, -4.6)], [0.95, 0.95, .95], BOOT)   # strap
    # cape, from the shoulders, pushed back by the wind
    top = chest + axis * 3.4
    u, v = np.meshgrid(np.linspace(0, 1, int(78 * DETAIL[0])), np.linspace(-1, 1, int(66 * DETAIL[0])), indexing="ij")
    w, wob = p["cape"]
    drop = min(24.0, top[1] - 1.5)
    back = -4.8 - (4.2 + w * 1.15) * u ** 1.15 * 1.6 - 1.4 * np.sin(u * 7 + v * 2 + wob * 2.2) * u * (0.5 + abs(w) * .12)
    fall = -drop * u * (1 - min(0.55, max(0, w) * 0.034) * u) + max(0, w - 4) * 0.55 * u * np.sin(u * 5 + wob * 3)
    width = 5.4 + 2.6 * u
    fold = 0.9 * np.sin(v * 7 + wob) * u
    g = np.stack([top[0] + back + fold + 1.8 * np.abs(v) * (1 - u), top[1] + fall, v * width], -1)
    cl.sheet(g, CLOAK, 0.13 * np.sin(v * 7 + wob + .6) * u + np.where(u > .93, -.18, 0.02))
    # round shield slung on the back
    sc = chest + V(-5.6, -2.6, 6.4)

    def shield(n):
        r = np.sqrt(n[:, 1] ** 2 + n[:, 2] ** 2)
        plank = 0.12 * (np.floor(n[:, 2] * 3.4 + 9) % 2) - 0.06
        return np.where(r > .82, STEEL, np.where(r < .27, STEEL, WOOD)), np.where((r > .82) | (r < .27), 0.06, plank)
    disc = Cloud()
    disc.ball((0, 0, 0), 6.6, WOOD, squash=(0.26, 1, 1), paint=shield)
    disc.transform(rot_y(0.95), sc)
    cl.parts += disc.parts
    # arms
    for z, arm in ((5.6, p["na"]), (-5.6, p["fa"])):
        sh = chest + V(0, 2.6, z)
        el, hand = arm
        cl.tube([sh, el], [3.3, 2.6], MAIL, paint=lambda s, a: (MAIL, .12 * ((s * 5) % 1 > .5) - .06))
        cl.tube([el, lerp(el, hand, .82)], [2.6, 2.1], PLATE,
                paint=lambda s, a: (np.where((s < .16) | (s > .86), BRONZE, PLATE), .04))
        cl.ball(hand, 2.05, IRON)
        cl.ball(sh + V(0, .8, 0), 4.5, WOLF, squash=(1.05, .85, 1), paint=lambda n: (WOLF, .34 * (noise(n[:, 0] * 4 + 5, n[:, 1] * 4 + n[:, 2] * 3, 3) - .45)))
        # loose locks break up the outline of the mantle
        rng = np.random.default_rng(7 if z > 0 else 8)
        n = unit(rng.normal(0, 1, (46, 3)) + V(-.1, .5, .5 * np.sign(z)))
        cl.tufts(sh + V(0, .6, 0) + n * V(4.2, 3.4, 4.0), n, unit(V(-.35, -.9, .35 * np.sign(z)) + n * .5), 3.4, WOLF, .85, 3)
    cl.tube([chest + V(-3.4, 3.8, 0), chest + V(-.6, 5.6, 0), chest + V(3.2, 3.6, 0)], [3.4, 3.8, 2.6], WOLF, paint=fur)
    a = np.linspace(0, 2 * np.pi, 17)                                              # cowl
    neck = lerp(chest + axis * 4, head, .35)
    cl.tube(neck + np.stack([3.3 * np.cos(a), .5 * np.sin(a * 3), 3.3 * np.sin(a)], 1), [2.1] * 17, CLOAK, cap=False, paint=lambda s, a: (CLOAK, .10 * np.sin(s * 40 + a)))

    # the helm, in its own frame so that it can turn and nod; he looks along +x
    hd = Cloud()

    def skull(n):
        side = np.abs(np.arctan2(n[:, 2], n[:, 0]))                                 # 0 in front, pi at the back
        brow = .20 + .22 * np.clip(side - .15, 0, 1)
        slit = (side < 1.15) & (n[:, 1] < brow) & (n[:, 1] > brow - .52)
        gap = (side < .34) & (n[:, 1] <= brow - .3)
        band = (n[:, 1] >= brow) & (n[:, 1] < brow + .15) & (side < 2.4)
        return np.where(slit | gap, VOID, np.where(band, BRONZE, IRON)), np.where(band, -.14, .08 * (np.sin(side * 5) > .4) - .04)
    hd.ball((0, .2, 0), 5.5, IRON, squash=(1.0, 1.12, .95), paint=skull)
    hd.tube([(1.0, -3.0, 0), (1.5, -5.6, 0)], [4.5, 3.1], IRON,                      # cheeks and chin
            paint=lambda s, a: (IRON, -.06))
    hd.tube([(-3.6, 5.2, 0), (.4, 6.7, 0), (4.4, 4.9, 0), (6.0, 1.4, 0), (6.2, -2.4, 0)], [.8, .9, .9, .75, .55], IRON,
            paint=lambda s, a: (IRON, .26))      # the ridge down to the nose
    for z in (1, -1):
        pts = np.array([(.2, 3.8, 3.6), (0, 6.4, 5.4), (.2, 7.6, 8.4), (.8, 5.9, 11.2), (1.9, 2.6, 11.6), (3.0, .2, 9.6), (3.7, .6, 7.6)]) * V(1, 1, z)
        if tiny:
            pts = np.array([(0, 3.0, 3.6), (0, 3.8, 7.0), (.4, 6.6, 10.6), (1.0, 11.0, 11.6), (1.4, 14.5, 10.4)]) * V(1, 1, z)
        k = np.linspace(0, 1, 60)
        hd.tube(pts, np.interp(k, [0, .25, .5, .75, 1], [1.95, 2.0, 1.7, 1.2, .3]), RAM, up=(1, 0, 0),
                paint=lambda s, a: (np.where(s < .10, BRONZE, RAM), .10 * s - .30 * (((s * 10) % 1) < .34)))
        if not p["shut"]:
            wide = 1.0 + .35 * p["mouth"]
            hd.ball((5.4, .1, 2.45 * z), 1.05 * wide, EMBER, squash=(.6, .60, 1))
            hd.ball((5.9, .1, 2.0 * z), .5 * wide, CORE, squash=(.6, .7, 1))
    if p["mouth"] > .3:                                                              # the Shout burns through the visor
        hd.ball((5.9, -4.0, 0), 1.5 * p["mouth"], EMBER, squash=(.6, 1.2, .8))
        hd.ball((6.6, -4.0, 0), .8 * p["mouth"], CORE, squash=(.6, 1.2, .8))
    cn, sn = np.cos(p["nod"]), np.sin(p["nod"])
    hd.transform(np.array([[cn, -sn, 0], [sn, cn, 0], [0, 0, 1]]))
    # rot_y with a negative angle brings the face towards the viewer
    hd.transform(rot_y(-(p["face"] - p["yaw"])), head)
    cl.parts += hd.parts

    # what the hands hold
    if p["torch"]:
        h = p["fa"][1]
        cl.tube([h + V(-1.2, -4.5, 0), h + V(1.6, 6.5, .3)], [.95, 1.25], WOOD)
        cl.tube([h + V(1.5, 6, .3), h + V(2.2, 8.8, .3)], [1.9, 1.7], BOOT)
    if "flint" in p["props"]:
        cl.ball(p["na"][1] + V(1.6, -.8, 0), 1.2, STEEL, tone=.2)
        cl.ball(p["fa"][1] + V(1.8, .5, 0), 1.2, STEEL, tone=.1)
    # sword on the hip
    s0, s1 = hip + V(4.4, 2.6, 6.8), hip + V(-9.5, -5.5, 8.2)
    if s1[1] > 0.5:
        cl.tube([s0, s1], [1.15, .9], BOOT, paint=lambda s, a: (np.where((s < .08) | (s > .93), GOLD, BOOT), .08))
        d = unit(s0 - s1)
        cl.tube([s0, s0 + d * 4.4], [.75, .75], WOOD)
        cl.ball(s0 + d * 5.2, 1.15, GOLD)
        q = V(-d[1], d[0], 0)
        cl.tube([s0 - q * 2.6, s0 + q * 2.6], [.75, .75], STEEL)
    cl.transform(rot_y(-p["yaw"]))
    return cl


LEATHER = BOOT


def eyes(p):
    """Where his two eyes are, near one first, in the space of build(p)."""
    cn, sn = np.cos(p["nod"]), np.sin(p["nod"])
    r = rot_y(-p["yaw"]) @ rot_y(-(p["face"] - p["yaw"])) @ np.array([[cn, -sn, 0], [sn, cn, 0], [0, 0, 1]])
    return [r @ V(5.6, .15, 2.35 * z) + rot_y(-p["yaw"]) @ p["head"] for z in (1, -1)]


def torch_tip(p):
    return rot_y(-p["yaw"]) @ (p["fa"][1] + V(2.3, 10, .3))


KEY = [((0.62, 0.62, 0.46), 0.60)]
RIM = ((0.9, 0.35, 0.1), 0.45)


def draw(p, ox, oy, w, h, fires=()):
    return build(p).render(w, h, ox, oy, WORN, KEY, fires, tilt=0.14, ambient=0.38, rim=RIM, edge=2.0)


if __name__ == "__main__":
    import sys
    import time
    from engine import save
    poses = [stand(torch=1), walk(0, torch=1), walk(.125, torch=1), walk(.25, torch=1), walk(.375, torch=1), walk(.5), inhale(), shout(),
             brace(), look_up(), kneel(0), kneel(1), startled(), sit(), sit(warm=1), sit(nod=.3, shut=True)]
    sheet = np.zeros((2 * 60, 8 * 60, 3)) + c("#35597c")
    t0 = time.time()
    for i, q in enumerate(poses):
        m, rgb, _ = draw(q, 28, 54, 60, 60, [((30, 8, 6), 26, 1.5)] if i > 12 else [((14, 38, -4), 16, 1.2)] if q["torch"] else ())
        y, x = (i // 8) * 60, (i % 8) * 60
        sheet[y:y + 60, x:x + 60][m] = rgb[m]
    print((time.time() - t0) / len(poses), "s per picture")
    save(sheet, sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
