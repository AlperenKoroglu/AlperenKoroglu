"""assets/skills.webp: the interests as constellations, like the skill trees in the old game.

    python tools/skills.py out.png 0 3.5     single moments to check
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine import W, bayer, c, cinzel_mask, fbm, noise, ramp, ridged, smooth, text, text_mask, tones
from fx import forged as _forged

H = 258
T, FPS = 12.0, 10
N = int(T * FPS)
STILL = 0
Y, X = np.mgrid[0:H, 0:W]


def dot(img, y, x, col, a=1.0):
    y, x = np.atleast_1d(np.round(y).astype(int) if isinstance(y, np.ndarray) else int(round(y))), \
        np.atleast_1d(np.round(x).astype(int) if isinstance(x, np.ndarray) else int(round(x)))
    y, x = np.broadcast_arrays(y, x)
    ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    a = np.broadcast_to(np.asarray(a, float), y.shape)[ok][..., None]
    y, x = y[ok], x[ok]
    img[y, x] = img[y, x] * (1 - a) + (col if np.ndim(col) == 1 else col[ok]) * a


# Every constellation: stars (x, y, size) on a 100 x 62 field, lines between them, a colour.
SKILLS = [
    dict(name="GAME DEVELOPMENT", hue="#ffb765", stars=[
        (22, 22, 2), (36, 16, 2), (50, 19, 1), (64, 16, 2), (78, 22, 2), (87, 40, 2), (83, 53, 3), (73, 50, 1), (64, 41, 2),
        (36, 41, 2), (27, 50, 1), (17, 53, 3), (13, 40, 2),
        (31, 24, 1), (31, 34, 1), (26, 29, 1), (36, 29, 1), (69, 24, 1), (74, 29, 2), (69, 34, 1), (64, 29, 2)],
        lines=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 0),
               (13, 14), (15, 16), (17, 18), (18, 19), (19, 20), (20, 17)]),
    dict(name="AI CODE AGENTS", hue="#7fe0ff", stars=[
        (28, 20, 2), (50, 17, 1), (72, 20, 2), (75, 45, 2), (50, 48, 1), (25, 45, 2), (50, 8, 3), (39, 30, 3), (61, 30, 3),
        (40, 40, 1), (50, 42, 1), (60, 40, 1), (15, 27, 2), (15, 39, 1), (85, 27, 2), (85, 39, 1), (40, 57, 2), (60, 57, 2)],
        lines=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 6), (9, 10), (10, 11), (0, 12), (12, 13), (13, 5), (2, 14),
               (14, 15), (15, 3), (4, 16), (4, 17), (16, 17)]),
    dict(name="CYBERSECURITY", hue="#ff8d8d", stars=[
        (50, 5, 3), (68, 13, 2), (82, 14, 2), (80, 34, 2), (68, 49, 2), (50, 59, 3), (32, 49, 2), (20, 34, 2), (18, 14, 2), (32, 13, 2),
        (50, 22, 2), (57, 28, 1), (54, 35, 1), (57, 45, 2), (43, 45, 2), (46, 35, 1), (43, 28, 1)],
        lines=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 0),
               (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 10)]),
    dict(name="EMBEDDED SYSTEMS", hue="#8df0b0", stars=[
        (32, 14, 2), (68, 14, 2), (68, 50, 2), (32, 50, 2), (42, 24, 1), (58, 24, 1), (58, 40, 1), (42, 40, 1),
        (18, 21, 1), (18, 32, 2), (18, 43, 1), (82, 21, 1), (82, 32, 2), (82, 43, 1), (41, 4, 1), (50, 3, 2), (59, 4, 1),
        (41, 60, 1), (50, 61, 2), (59, 60, 1), (32, 21, 1), (32, 32, 1), (32, 43, 1), (68, 21, 1), (68, 32, 1), (68, 43, 1),
        (41, 14, 1), (50, 14, 1), (59, 14, 1), (41, 50, 1), (50, 50, 1), (59, 50, 1), (50, 32, 3)],
        lines=[(0, 26), (26, 27), (27, 28), (28, 1), (1, 23), (23, 24), (24, 25), (25, 2), (2, 31), (31, 30), (30, 29), (29, 3), (3, 22),
               (22, 21), (21, 20), (20, 0), (4, 5), (5, 6), (6, 7), (7, 4), (8, 20), (9, 21), (10, 22), (11, 23), (12, 24), (13, 25),
               (14, 26), (15, 27), (16, 28), (17, 29), (18, 30), (19, 31)]),
    dict(name="DEEP LEARNING", hue="#c9a0ff", stars=[
        (14, 16, 2), (14, 32, 2), (14, 48, 2), (38, 8, 1), (38, 24, 2), (38, 40, 2), (38, 56, 1), (62, 8, 1), (62, 24, 2),
        (62, 40, 2), (62, 56, 1), (86, 23, 3), (86, 41, 3)],
        lines=[(a, b) for a in (0, 1, 2) for b in (3, 4, 5, 6) if abs((16 + 16 * a) - (8 + 16 * (b - 3))) < 26]
        + [(a, b) for a in (3, 4, 5, 6) for b in (7, 8, 9, 10) if abs(a - 3 - (b - 7)) < 2]
        + [(7, 11), (8, 11), (9, 11), (8, 12), (9, 12), (10, 12)]),
    dict(name="LINUX", hue="#ffe08a", stars=[
        (50, 4, 2), (60, 9, 2), (62, 20, 1), (70, 33, 2), (71, 47, 2), (61, 56, 1), (50, 53, 1), (39, 56, 1), (29, 47, 2), (30, 33, 2),
        (38, 20, 1), (40, 9, 2), (46, 13, 2), (54, 13, 2), (50, 19, 2), (76, 58, 2), (24, 58, 2), (78, 40, 1), (22, 40, 1),
        (43, 32, 1), (57, 32, 1), (59, 45, 1), (41, 45, 1)],
        lines=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 0), (12, 14), (13, 14),
               (5, 15), (15, 4), (7, 16), (16, 8), (3, 17), (17, 4), (9, 18), (18, 8), (19, 20), (20, 21), (21, 22), (22, 19)]),
]
CELL_W, X0 = 132, 12
ROWS = (44, 146)                     # top of each row of constellations


def place(i):
    return X0 + (i % 3) * CELL_W + 16, ROWS[i // 3]


@lru_cache(None)
def backdrop():
    """A nebula: warped clouds in two colours, dust lanes, and a mountain rim below."""
    qx = fbm(X / 74, Y / 52, 4, 3)
    qy = fbm(X / 74 + 5, Y / 52 + 9, 4, 4)
    n = fbm(X / 62 + 2.6 * qx, Y / 44 + 2.6 * qy, 5, 5)
    m = fbm(X / 88 + 2.1 * qy + 3, Y / 60 + 2.0 * qx, 4, 6)
    dust = ridged(X / 60 + qx * 1.6, Y / 40 + qy * 1.6, 4, 7)
    v = smooth(n, .36, .80) * (1 - .55 * smooth(dust, .46, .8))
    v = v * (.62 + .38 * np.exp(-((Y - 118) / 96.0) ** 2))
    blue = ramp("#05071a #080c24 #0c1433 #112047 #18305e #204677 #2c6190 #4484ab #6fb0c8")
    rose = ramp("#05071a #0b0a24 #170f35 #281649 #40205f #5f2f74 #844585 #ad6795 #d796a8")
    mixv = smooth(m, .40, .62) + (bayer(H, W, 1, 3) - .5) * .5
    img = np.where((mixv > .5)[..., None], tones(rose, v * .92 + .03, .9), tones(blue, v * .96 + .03, .9))
    rng = np.random.default_rng(9)
    for _ in range(620):
        x, y = rng.integers(0, W), rng.integers(0, H)
        img[y, x] = img[y, x] * .4 + c(rng.choice(["#4b5f8e", "#7f93bd", "#b9cbe6", "#e8f1fb"], p=[.45, .3, .17, .08])) * .6
    return img


@lru_cache(None)
def ridge_line():
    x = np.arange(W)
    a = 247 - 9 * fbm(x / 30, 0 * x, 4, 21) - 7 * np.abs(np.sin(x / 57 + .6))
    b = 254 - 8 * fbm(x / 19 + 9, 0 * x, 4, 22)
    return a, b


@lru_cache(None)
def horizon():
    """Dark hills with pines, and two friends looking up."""
    import dragon as D
    import scenery as S
    import warrior as K
    a, b = ridge_line()
    img = np.zeros((H, W, 3)) - 1
    rng = np.random.default_rng(14)
    for line, body, edge, trees, hs in ((a, "#0b1530", "#2c4a78", 46, (7, 15)), (b, "#060b1c", "#182c52", 30, (10, 22))):
        for x in rng.integers(0, W, trees):
            if 240 < x < 330 or (170 < x < 240 and line is b):
                continue
            tmp = np.zeros((S.LAND_H, W, 3)) - 1
            h = int(rng.integers(*hs))
            S.pine(tmp, int(x), 200, h, ramp(f"{body} {body} {body}"), ramp(f"{body} {edge}"), rng, .8)
            on = tmp[..., 0] >= 0
            ys, xs = np.nonzero(on)
            yy = ys - 200 + int(line[x]) + 2
            ok = (yy >= 0) & (yy < H)
            img[yy[ok], xs[ok]] = tmp[ys[ok], xs[ok]]
        img[Y >= line[None]] = c(body)
        top = (Y >= line[None]) & (Y < line[None] + 1)
        img[top] = c(edge)
        if line is a:
            q = dict(D.alert(), head=np.array((-.86, .42, .2)))
            for cl, k, x, y in ((D.build(q), .36, 288, int(line[288]) + 2), (K.build(K.look_up()), .40, 254, int(line[254]) + 1)):
                cl.parts = [(p * k, n, m, t, d) for p, n, m, t, d in cl.parts]
                m, rgb, _ = cl.render(W, H, x, y, D.MATERIALS if x == 288 else K.MATERIALS, [((.2, 1, .1), .6)], outline=False, ambient=.1)
                up = m & ~np.roll(m, 1, 0)
                img[m] = c("#0b1530")
                img[up] = c("#3d6496")
                eye = np.argwhere(m & (rgb[..., 0] > 200) & (rgb[..., 2] < 140))
                if x == 288 and len(eye):
                    img[tuple(eye[0])] = c("#ffc84a")
    return img


def seg(p, q):
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
    return np.linspace(p[0], q[0], n), np.linspace(p[1], q[1], n)


def glow(img, x, y, r, col, k):
    x0, x1, y0, y1 = int(max(0, x - r - 1)), int(min(W, x + r + 2)), int(max(0, y - r - 1)), int(min(H, y + r + 2))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
    a = np.clip(np.floor(np.clip(1 - d, 0, 1) * 4 + BAY[yy % 4, xx % 4] * .95) / 4, 0, 1) * k
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + col * a[..., None]


BAY = bayer(4, 4)


def star(img, x, y, size, col, k):
    """k: brightness 0..1, moving in three steps."""
    white = c("#ffffff")
    x, y = int(round(x)), int(round(y))
    glow(img, x, y, 3 + size * 2.4, col, .30 + .28 * k)
    arm = {1: 1, 2: 2, 3: 3}[size] + (k > .72)
    for d in range(arm, 0, -1):
        f = 1 - (d - 1) / (arm + .5)
        for dy, dx in ((d, 0), (-d, 0), (0, d), (0, -d)):
            dot(img, y + dy, x + dx, col * .55 + white * .45, .85 * f)
    if size > 1:
        for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            dot(img, y + dy, x + dx, col, .55 if size == 2 else .85)
    dot(img, y, x, white)


def constellation(img, i, t):
    s = SKILLS[i]
    ox, oy = place(i)
    col = c(s["hue"])
    pts = [(ox + p[0], oy + p[1]) for p in s["stars"]]
    # each one has its moment: a wave of light runs through it, one after the other
    turn = ((t / T) * 6 - i) % 6
    awake = np.clip(1 - abs(turn - .75) / .95, 0, 1) if turn < 2 else 0
    awake = round(awake * 5) / 5
    glow(img, ox + 50, oy + 32, 58, col * .55, .20 + .22 * awake)
    for k, (a, b) in enumerate(s["lines"]):
        xs, ys = seg(pts[a], pts[b])
        dot(img, ys, xs, col, .34 + .34 * awake)
        front = turn * (len(s["lines"]) + 5) / 1.25 - k       # the spark that draws the lines
        if 0 <= turn < 1.6 and 0 <= front < 4:
            q = np.linspace(0, 1, len(xs))
            hot = np.clip(1 - np.abs(q * 1.4 + .0 - front * .7) * 1.4, 0, 1)
            dot(img, ys, xs, c("#ffffff"), np.round(hot * 4) / 4)
    for k, (p, st) in enumerate(zip(pts, s["stars"])):
        ph = noise(k * 3.7 + i * 11, 0.5, 5) * 6.28
        tw = .5 + .5 * np.sin(2 * np.pi * (2 + k % 3) * t / T + ph)
        star(img, p[0], p[1], st[2], col, np.clip(round((.25 + .5 * tw + .5 * awake) * 4) / 4, 0, 1))
    y = oy + 71
    w = text(img, s["name"], ox + 50, y, "#ffffff" if awake > .4 else "#dbe8f4", align="center", shadow="#04050f")
    for sgn in (-1, 1):
        for k in range(12):
            dot(img, y + 3, ox + 50 + sgn * (w // 2 + 7 + k), col, round((1 - k / 12) * 4) / 4 * .8)
        for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            dot(img, y + 3 + dy, ox + 50 + sgn * (w // 2 + 6) + dx, col, .9)


def heading(img, t):
    m = cinzel_mask("SKILLS", 17, 800, 3)
    forged(img, m, (W - m.shape[1]) // 2, 11)
    y = 17
    for sgn in (-1, 1):
        for k in range(120):
            dot(img, y, W // 2 + sgn * (m.shape[1] // 2 + 14 + k), c("#a9cbe0"), round((1 - k / 120) * 5) / 5)
        for r, wd in enumerate((0, 1, 2, 1, 0)):
            for d in range(-wd, wd + 1):
                dot(img, y - 2 + r, W // 2 + sgn * (m.shape[1] // 2 + 9) + d, c("#dff1fa"))


def forged(img, mask, x, y):
    # fx.forged writes on the tall header canvas; borrow it through a same-sized window
    from engine import H as FH
    pad = np.zeros((max(FH, H), W, 3))
    pad[:H] = img
    _forged(pad[:FH], mask, x, y, glow="#4f9fd0")
    img[:] = pad[:H]


def meteor(img, t):
    for t0, x0, y0, dx, dy in ((2.2, 300, 6, -150, 62), (8.3, 60, 4, 170, 58)):
        q = (t - t0) / .7
        if 0 <= q <= 1.25:
            for k in range(26):
                f = q - k * .012
                if 0 <= f <= 1:
                    dot(img, y0 + dy * f, x0 + dx * f, c("#eaf6fc"), round((1 - k / 26) * 4) / 4)


def frame(t):
    img = backdrop().copy()
    meteor(img, t)
    for i in range(6):
        constellation(img, i, t)
    land = horizon()
    on = land[..., 0] >= 0
    img[on] = land[on]
    for y, label in ((33, "MAIN QUESTS"), (134, "SIDE QUESTS")):
        text(img, label, W // 2, y, "#8fa9c4", gap=2, align="center", shadow="#04050f")
    heading(img, t)
    img[[0, -1]] = c("#2a4668")
    img[:, [0, -1]] = c("#2a4668")
    img[[1, -2], 1:-1] = img[[1, -2], 1:-1] * .45 + c("#0a1226") * .55
    img[1:-1, [1, -2]] = img[1:-1, [1, -2]] * .45 + c("#0a1226") * .55
    return img


def shot(i):
    return np.clip(np.round(frame(i / FPS)), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    from PIL import Image
    pics = np.vstack([shot(round(float(a) * FPS)) for a in sys.argv[2:]])
    Image.fromarray(pics).resize((W * 3, len(pics) * 3), 0).save(sys.argv[1])
