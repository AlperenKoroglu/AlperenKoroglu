"""assets/sheet.webp: the character and his inventory. Each language is an item that turns when chosen.

    python tools/sheet.py out.png 1 4      single moments to check
"""
import sys
from functools import lru_cache

import numpy as np

import warrior as K
from engine import DETAIL, W, Cloud, bayer, c, cinzel_mask, curve, fbm, noise, ramp, rot_x, rot_y, rot_z, smooth, text, tones, unit
from skills import dot, glow
from fx import FIRE, forged as _forged

H = 206
T, FPS = 15.0, 10
N = int(T * FPS)
STILL = 5
Y, X = np.mgrid[0:H, 0:W]
V = lambda *a: np.array(a, float)

BLUE, YELLOW, BREW, RED = 12, 13, 14, 15
MATERIALS = K.MATERIALS + [
    dict(cool=ramp("#0f1c3f #19346a #265596 #3b7dbd #64a9d8 #a8d9ee"), warm=ramp("#0f1c3f #19346a #265596 #3b7dbd #64a9d8 #a8d9ee")),
    dict(cool=ramp("#4a2a20 #86511f #c4861f #f0b92e #ffdc62 #fff3b0"), warm=ramp("#4a2a20 #86511f #c4861f #f0b92e #ffdc62 #fff3b0")),
    dict(cool=ramp("#160b14 #26121a #3d1e20 #5b3028 #7f4a35 #b07a52"), warm=ramp("#160b14 #26121a #3d1e20 #5b3028 #7f4a35 #b07a52")),
    dict(cool=ramp("#2a0c1c #521226 #861f30 #bb3a3c #e2654f #ffa47a"), warm=ramp("#2a0c1c #521226 #861f30 #bb3a3c #e2654f #ffa47a")),
]
ITEMS = [("C", "IRON DAGGER", "SMALL, SHARP, AND IT TRUSTS YOU COMPLETELY"),
         ("C++", "DOUBLE-BITTED AXE", "CUTS BOTH WAYS"),
         ("C#", "LUTE", "TUNED A HALF STEP ABOVE C"),
         ("JAVA", "MUG OF DARK BREW", "RESTORES STAMINA, ONCE IT HAS WARMED UP"),
         ("PYTHON", "SERPENT STAFF", "BITES WHEN YOU MISCOUNT THE SPACES")]


@lru_cache(None)
def item(i):
    DETAIL[0] = 1.15
    cl = Cloud()
    if i == 0:
        blade = lambda s, a: (K.STEEL, .16 * (np.cos(a) > 0) - .02 - .20 * (np.abs(np.cos(a)) < .22))
        cl.tube([(0, -3, 0), (0, 6, 0), (0, 14, 0), (0, 21, 0)], [3.6, 3.9, 3.1, .2], K.STEEL, up=(0, 0, 1), flat=1, paint=blade)
        p, n, m, t, d = cl.parts[-1]
        cl.parts[-1] = (p * (1, 1, .32), unit(n * (1, 1, 3.1)), m, t, d)
        cl.tube([(-7.5, -2.6, 0), (0, -4.2, 0), (7.5, -2.6, 0)], [1.3, 1.9, 1.3], K.GOLD)
        for x in (-8, 8):
            cl.ball((x, -2.4, 0), 1.9, K.GOLD)
        cl.tube([(0, -5, 0), (0, -14, 0)], [1.9, 1.7], K.BOOT, paint=lambda s, a: (np.where(((s * 5 + a / 6.28) % 1) < .28, K.GOLD, K.WOOD), 0))
        cl.ball((0, -16.4, 0), 2.7, K.GOLD)
        cl.ball((0, -16.4, 2.0), 1.3, RED, tone=.1)
        cl.transform(rot_z(-.50))
    elif i == 1:
        cl.tube([(0, -21, 0), (0, 20, 0)], [1.5, 1.5], K.WOOD, paint=lambda s, a: (np.where((s > .12) & (s < .34) & (((s * 30 + a / 6.28) % 1) < .5), K.BOOT, K.WOOD), .04 * np.sin(s * 60)))
        cl.ball((0, -21.5, 0), 2.1, K.GOLD)
        cl.cone((0, 19, 0), (0, 25, 0), 1.5, K.STEEL)
        cl.tube([(0, 5.5, 0), (0, 15.5, 0)], [2.7, 2.7], K.STEEL)
        for sg in (1, -1):
            u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(-1, 1, 110), indexing="ij")
            half = 3.6 + 8.2 * u ** 1.7
            x = sg * (1.5 + 11.2 * u * (1 - .20 * v ** 2) + 1.6 * u * (1 - v ** 2))
            for face in (1, -1):
                g = np.stack([x, 10.5 + v * half, face * 1.5 * (1 - u) ** .8], -1)
                cl.sheet(g, K.STEEL, np.where(u > .84, .30, -.10) + np.where((np.abs(np.hypot(u - .42, v * .6) - .20) < .05), -.28, 0))
        cl.transform(rot_z(-.34), (1, -1, 0))
    elif i == 2:
        ribs = lambda n: (np.where(n[:, 2] > .30, K.HORN, K.WOOD), np.where(n[:, 2] > .30, -.14 - .10 * (np.sin(n[:, 0] * 22) > .6), .16 * (np.sin(np.arctan2(n[:, 0], n[:, 2]) * 9) > 0) - .08))
        cl.ball((0, -8.5, 0), 10.6, K.WOOD, squash=(.86, 1.05, .50), paint=ribs)
        cl.ball((0, 0, .2), 5.2, K.WOOD, squash=(.86, 1.1, .7), paint=ribs)
        cl.ball((0, -6.8, 5.0), 2.9, K.DARK, squash=(1, 1, .12))
        ang = np.linspace(0, 2 * np.pi, 13)
        cl.tube(np.stack([3.1 * np.cos(ang), 3.1 * np.sin(ang) - 6.8, 0 * ang + 5.1], 1), [.55] * 13, K.GOLD, cap=False)
        cl.tube([(0, 3, 1), (0, 17, .6)], [1.9, 1.5], K.WOOD, paint=lambda s, a: (np.where((s * 8) % 1 < .18, K.GOLD, K.WOOD), -.05))
        cl.tube([(0, 17, .6), (0, 21.5, -4)], [1.7, 1.4], K.BOOT)
        for k in range(3):
            for sg in (1, -1):
                cl.tube([(0, 17.6 + k * 1.5, -.3 - k * 1.5), (sg * 4, 17.8 + k * 1.5, -.3 - k * 1.5)], [.5, .8], K.HORN)
        for x in (-1.2, 0, 1.2):
            cl.tube([(x * 1.3, -14, 5.0), (x, 3, 3.4), (x * .7, 17, 2.2)], [.30] * 3, K.GOLD, paint=lambda s, a: (K.GOLD, .3))
        cl.tube([(-3.4, -14.4, 4.4), (3.4, -14.4, 4.4)], [1, 1], K.BOOT)
        cl.transform(rot_z(-.42), (-1, 0, 0))
    elif i == 3:
        stave = lambda s, a: (np.where(((s > .10) & (s < .22)) | ((s > .72) & (s < .84)), K.STEEL, K.WOOD),
                              np.where((s > .10) & (s < .22) | (s > .72) & (s < .84), 0, .13 * (np.floor(a / 6.283 * 14) % 2) - .05 - .2 * (((a / 6.283 * 14) % 1) < .12)))
        cl.tube([(0, -12, 0), (0, 0, 0), (0, 10, 0)], [10.2, 9.6, 9.0], K.WOOD, up=(0, 0, 1), cap=False, paint=stave)
        r, a = np.meshgrid(np.linspace(0, 1, 50), np.linspace(0, 2 * np.pi, 190), indexing="ij")
        top = lambda rad, y: np.stack([r * rad * np.cos(a), 0 * r + y, r * rad * np.sin(a)], -1)
        cl.add(top(8.3, 8.6), np.broadcast_to(V(0, 1, 0), r.shape + (3,)).copy(), BREW, (.05 + .5 * ((r > .86) & (np.sin(a * 5) > .2))).reshape(-1))
        ang = np.linspace(0, 2 * np.pi, 19)
        cl.tube(np.stack([8.8 * np.cos(ang), 0 * ang + 10.2, 8.8 * np.sin(ang)], 1), [1.05] * 19, K.WOOD, cap=False, paint=lambda s, a: (K.WOOD, .12))
        cl.tube([(8.6, 6.5, 0), (14.5, 6, 0), (15.6, -1, 0), (13, -7, 0), (9, -7.4, 0)], [1.6, 1.7, 1.7, 1.6, 1.5], K.STEEL)
    else:
        cl.tube([(0, -23, 0), (0, 17, 0)], [1.3, 1.6], K.WOOD, paint=lambda s, a: (K.WOOD, .10 * np.sin(s * 50 + a)))
        cl.ball((0, 20.4, 0), 3.4, BLUE, tone=.18)
        for k in range(4):
            q = k * np.pi / 2 + .4
            cl.tube([(1.5 * np.cos(q), 16, 1.5 * np.sin(q)), (4 * np.cos(q), 19.5, 4 * np.sin(q)), (2.2 * np.cos(q), 24.2, 2.2 * np.sin(q))], [1, .9, .2], K.GOLD)
        for off, mat in ((0, BLUE), (np.pi, YELLOW)):
            s = np.linspace(0, 1, 26)
            q = off + s * 2 * np.pi * 1.62
            rr = 4.2 + 1.2 * s
            pts = np.stack([rr * np.cos(q), -19 + 30 * s, rr * np.sin(q)], 1)
            out = unit(pts[-1] * (1, 0, 1))
            pts = np.vstack([pts, pts[-1] + out * 3.4 + V(0, 1.8, 0)])
            cl.tube(pts, np.r_[np.linspace(.4, 2.1, 7), np.full(16, 2.2), [1.9, 1.7, 1.8, 1.7]], mat, dens=1.7,
                    paint=lambda s, a, mat=mat: (mat, .10 * (np.sin(s * 150) > .3) - .12 * (np.sin(a) < -.4)))
            hd = pts[-1]
            cl.ball(hd + out * 1.8, 2.7, mat, squash=(1.05, .72, 1.05), tone=.08)
            side = np.cross(out, V(0, 1, 0))
            for sg in (1, -1):
                cl.ball(hd + out * 2.6 + side * 1.7 * sg + V(0, 1.2, 0), .75, K.DARK)
            cl.tube([hd + out * 4, hd + out * 7 + V(0, -.6, 0)], [.45, .3], RED, paint=lambda s, a: (RED, .3))
        cl.transform(rot_z(-.22))
    DETAIL[0] = 1.0
    return cl.parts


KEY = [((-.45, .72, .62), .72)]


def draw_item(img, i, cx, cy, turn, lift=0.0, scale=1.0):
    cl = Cloud()
    r = rot_y(turn)
    cl.parts = [((p @ r.T) * scale, n @ r.T, m, t, d) for p, n, m, t, d in item(i)]
    mask, rgb, _ = cl.render(60, 60, 30, 30 - lift, MATERIALS, KEY, (), tilt=.42 if i == 3 else .20, ambient=.40, rim=((.9, .2, .1), .5), edge=2.2)
    ys, xs = np.nonzero(mask)
    img[ys + cy - 30, xs + cx - 30] = rgb[ys, xs]


# --- the portrait -----------------------------------------------------------------------------

PX0, PY0, PX1, PY1 = 12, 12, 112, 194


@lru_cache(None)
def hall():
    """A dark stone hall behind him, with a hearth somewhere to the right."""
    img = np.zeros((H, W, 3))
    bricks = ramp("#0a0f20 #10182f #182542 #223557 #30496d #42618a")
    row = np.floor((Y - PY0) / 11)
    col = np.floor((X - PX0 + (row % 2) * 10) / 20)
    fx, fy = (X - PX0 + (row % 2) * 10) % 20, (Y - PY0) % 11
    v = .30 + .20 * (noise(col * 3.1, row * 5.7, 4) - .5) + .22 * (fbm(X / 7, Y / 7, 3, 6) - .5)
    v = np.where((fx < 1) | (fy < 1), v - .22, v + .07 * (fy < 2) + .05 * (fx < 2))
    v = v * (1.15 - .65 * np.abs((X - 62) / 62) ** 2) * (1.1 - .5 * ((Y - 80) / 110.0) ** 2)
    img[:] = tones(bricks, v + .06, .5)
    warm = np.clip(1.05 - np.sqrt((X - 118) ** 2 + ((Y - 120) * .8) ** 2) / 78, 0, 1)
    lev = (np.floor(warm * 5 + bayer(H, W) * .95) / 5)[..., None]
    return img * (1 + lev * V(1.9, .7, .1)) + lev * V(34, 12, 0)


KNOT = ["..##....##..", ".#..#..#..#.", "#....##....#", "#....##....#", ".#..#..#..#.", "..##....##.."]


def frame_box(img, x0, y0, x1, y1):
    """A carved frame: stone band, light edge, braided corners."""
    band = ramp("#0a1022 #1a2a48 #2c4467 #48658a #7f9fbd #c4dcea")
    for k, tone in enumerate((0, 4, 2, 1, 2, 3, 0)):
        a = x0 - 4 + k, y0 - 4 + k, x1 + 3 - k, y1 + 3 - k
        img[a[1], a[0]:a[2] + 1] = band[min(5, tone + 1) if tone else 0]
        img[a[3], a[0]:a[2] + 1] = band[max(0, tone - 1)]
        img[a[1]:a[3] + 1, a[0]] = band[tone]
        img[a[1]:a[3] + 1, a[2]] = band[max(0, tone - 1)]
    for cx, cy in ((x0 - 1, y0 - 1), (x1, y0 - 1), (x0 - 1, y1), (x1, y1)):
        for r in range(-6, 7):
            for q in range(-6, 7):
                d = abs(r) + abs(q)
                if d <= 6:
                    img[cy + r, cx + q] = band[0] if d == 6 else band[4 if q + r < 0 else 2] if d in (5, 4) else band[1] if d == 3 else c("#dfb84c") if d <= 1 else c("#8a5f34")


def portrait(img, t):
    img[PY0:PY1, PX0:PX1] = hall()[PY0:PY1, PX0:PX1]
    k = 3.75
    DETAIL[0] = 3.3
    blink = any(abs(t - b) < .11 for b in (2.6, 6.9, 7.3, 12.2))
    q = K.stand(1.2 + .9 * np.sin(2 * np.pi * t / 5), .8 * np.sin(2 * np.pi * t / 3.75))
    q = dict(q, shut=blink, nod=.03 * np.sin(2 * np.pi * t / 7.5), face=.80 + .10 * np.sin(2 * np.pi * t / 15), yaw=.55)
    cl = K.build(q)
    DETAIL[0] = 1.0
    cl.parts = [(p * k, n, m, tn, d) for p, n, m, tn, d in cl.parts]
    fl = 1 + .06 * np.sin(2 * np.pi * t * 1.6) + .05 * np.sin(2 * np.pi * t * 2.8)
    mask, rgb, _ = cl.render(W, H, 57, 221, K.MATERIALS, [((-.55, .55, .62), .62)], [((104, 84, 66), 78 * fl, 1.25)], tilt=.06, ambient=.36,
                             rim=((-.9, .3, .1), .55), edge=5)
    clip = (X >= PX0) & (X < PX1) & (Y >= PY0) & (Y < PY1)
    img[mask & clip] = rgb[mask & clip]
    for i in range(16):                                    # embers from the unseen hearth
        r = np.random.default_rng(i)
        life = 15 / int(r.integers(3, 7))
        age = ((t + r.random() * life) % life) / life
        x = 104 - r.uniform(0, 60) * age - 6 * np.sin(age * 9 + i)
        y = 180 - r.uniform(70, 170) * age
        if PX0 < x < PX1 - 1 and PY0 < y < PY1:
            dot(img, y, x, FIRE[4 if age < .4 else 3 if age < .7 else 2], 1 - .5 * (age > .8))


# --- the page ---------------------------------------------------------------------------------

SLOT, SX, SY = 50, 129, 88
STATS = [("CLASS", "COMPUTER ENGINEERING STUDENT"), ("ALIGNMENT", "CHAOTIC CURIOUS"),
         ("TRAIT", "LIKES TO KNOW WHY THINGS WORK, FROM THE CHIP UP")]


@lru_cache(None)
def page():
    v = .30 + .30 * (fbm(X / 40, Y / 26, 4, 31) - .5) + .10 * (fbm(X / 5, Y / 5, 2, 32) - .5) - .12 * ((X - 210) / 210.0) ** 2
    img = tones(ramp("#070b1a #0a1124 #0e182f #13203c #192a4a"), v + .16, .7)
    frame_box(img, PX0, PY0, PX1, PY1)
    m = cinzel_mask("CHARACTER SHEET", 17, 800, 2)
    pad = np.zeros((260, W, 3))
    pad[:H] = img
    from engine import H as FH
    _forged(pad[:FH], m, 129, 13, glow="#3f7fb0")
    img = pad[:H]
    for k in range(278):
        dot(img, 34, 129 + k, c("#a9cbe0"), round((1 - k / 278) ** .8 * 5) / 5)
    y = 42
    for label, value in STATS:
        text(img, label, 129, y, "#7fa3c2")
        text(img, value, 182, y, "#e9f4fb")
        y += 12
    return img


def slot(img, i, on):
    x0, y0 = SX + i * (SLOT + 7), SY
    yy, xx = np.mgrid[0:SLOT, 0:SLOT]
    d = np.hypot(xx - SLOT / 2, yy - SLOT / 2) / (SLOT * .62)
    pal = ramp("#060a16 #0b1326 #121e39 #1c2e52 #2b4573") if not on else ramp("#0c0f1e #1c1a2c #3a2a34 #66453a #9a6a40")
    img[y0:y0 + SLOT, x0:x0 + SLOT] = tones(pal, .95 - d, .9)
    edge = c("#ffd36a") if on else c("#3c5a80")
    img[y0, x0:x0 + SLOT] = img[y0 + SLOT - 1, x0:x0 + SLOT] = edge
    img[y0:y0 + SLOT, x0] = img[y0:y0 + SLOT, x0 + SLOT - 1] = edge
    for cy, cx in ((0, 0), (0, SLOT - 1), (SLOT - 1, 0), (SLOT - 1, SLOT - 1)):
        img[y0 + cy, x0 + cx] = c("#0a1022")
        img[y0 + cy + (1 if cy == 0 else -1), x0 + cx + (1 if cx == 0 else -1)] = edge
    return x0, y0


def frame(t):
    img = page().copy()
    portrait(img, t)
    each = T / len(ITEMS)
    chosen = int(t / each) % len(ITEMS)
    u = t - chosen * each
    for i, (lang, _, _) in enumerate(ITEMS):
        on = i == chosen
        x0, y0 = slot(img, i, on)
        turn = .38
        if on:
            turn += 2 * np.pi * smooth(u, .15, each - .25)
        up = 1.5 * np.sin(np.pi * min(1, u / each)) if on else 0
        draw_item(img, i, x0 + SLOT // 2, y0 + SLOT // 2, turn, up, .98)
        if i == 3:                                          # steam
            for k in range(3):
                q = ((t / 3 + k / 3) % 1)
                x, y = x0 + 23 + 3 * np.sin(q * 6 + k * 2), y0 + 15 - q * 13
                if y > y0 + 1:
                    for dy, dx in ((0, 0), (1, 1), (2, 0)):
                        dot(img, y + dy, x + dx, c("#cfdfe9"), round((1 - q) * 3) / 3 * .7)
        text(img, lang, x0 + SLOT // 2, y0 + SLOT + 5, "#ffe3a0" if on else "#b7cbdc", align="center")
    _, title, line = ITEMS[chosen]
    a = min(1, u / .25, (each - u) / .2)
    y = SY + SLOT + 21
    for k in range(278):
        dot(img, y - 4, 129 + k, c("#3c5a80"), .9)
    w = text(img, title, 129, y + 3, "#ffd36a", alpha=a)
    text(img, line, 129, y + 14, "#c5d8e6", alpha=a)
    text(img, "ALL ITEMS: BEGINNER TO INTERMEDIATE, LEVELLING UP", 129, y + 32, "#6f8dab")
    img[[0, -1]] = c("#2a4668")
    img[:, [0, -1]] = c("#2a4668")
    return img


def shot(i):
    return np.clip(np.round(frame(i / FPS)), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    from PIL import Image
    pics = np.vstack([shot(round(float(a) * FPS)) for a in sys.argv[2:]])
    Image.fromarray(pics).resize((W * 3, len(pics) * 3), 0).save(sys.argv[1])
