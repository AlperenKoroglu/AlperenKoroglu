"""Things that move by themselves: fire, snow, sparks, lettering, light on the snow."""
from functools import lru_cache

import numpy as np

from engine import H, W, bayer, c, cinzel_mask, fbm, grow, noise, ramp, shift, smooth, text_mask

FIRE = ramp("#5c1426 #a62622 #dc5424 #f98f2c #ffc84a #fff3b4")
WARM_SNOW = ramp("#2c1d3c #452741 #6b3646 #964b48 #c0694a #e08d54 #f3b469 #fdd690 #fff2c4")
Y, X = np.mgrid[0:H, 0:W]


def blend(img, y, x, col, a=1.0):
    y, x = np.asarray(y).astype(int), np.asarray(x).astype(int)
    ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    a = np.broadcast_to(np.asarray(a, float), ok.shape)[ok][..., None]
    col = np.broadcast_to(col, ok.shape + (3,))[ok]
    y, x = y[ok], x[ok]
    img[y, x] = img[y, x] * (1 - a) + col * a


def flame(img, x, y, w, h, t, seed=0, lean=0.0, power=1.0):
    """A flame standing on (x, y)."""
    if power <= 0.02:
        return
    h = h * (0.35 + 0.65 * power)
    yy, xx = np.mgrid[0:int(h * 1.45) + 2, -int(w) - 2:int(w) + 3].astype(float)
    k = yy / h
    sway = lean * yy + (noise(yy / 6 - t * 3.4, t * 0.7, seed + 1) - 0.5) * 5.0 * k * w / 9
    half = w * 0.60 * np.clip(1.10 - k, 0, 1) ** 0.62 * (0.80 + 0.35 * np.exp(-((k - 0.2) / 0.25) ** 2))
    d = np.abs(xx - sway) / np.maximum(half, 0.4)
    n = noise(xx * 2.3 / w * 1.6 + 7, yy * 1.9 / w - t * 5.2, seed) * 0.65 + noise(xx * 5 / w * 1.4, yy * 4 / w - t * 8.5, seed + 3) * 0.35
    v = 1.18 - 0.80 * d ** 1.6 - 0.62 * k + (n - 0.5) * (0.65 + 1.0 * k)
    lev = np.floor(np.clip(v, 0, 1.12) * 5.4 * (0.75 + 0.25 * power)).astype(int) - 1
    on = lev >= 0
    blend(img, y - yy[on], x + xx[on], FIRE[np.clip(lev[on], 0, 5)])


def light_levels(cx, cy, reach, squash=2.5):
    d = np.sqrt((X - cx) ** 2 + ((Y - cy) * squash) ** 2) / reach
    return np.clip(1.12 - d, 0, 1) ** 1.35


def warm_ground(img, tone, lights, cool):
    """Firelight on the snow and a warm tint on everything near it."""
    total = np.zeros((H, W))
    air = np.zeros((H, W))
    for cx, cy, reach, power in lights:
        total += light_levels(cx, cy, reach) * power
        air += np.clip(1 - np.sqrt((X - cx) ** 2 + ((Y - cy + 14) * 1.15) ** 2) / (reach * 0.92), 0, 1) ** 1.6 * power
    lev = np.clip(np.floor(total * 5 + (bayer(H, W) - 0.5) * 0.85 + 0.25), 0, 5).astype(int)
    snow = tone >= 0
    mix = np.array([0, .30, .52, .70, .84, .94])[lev][..., None]
    ti = np.clip(tone + lev - 1 + (lev > 3), 0, 8)
    lit = img * (1 - mix) + WARM_SNOW[ti] * mix
    img[snow] = lit[snow]
    other = ~snow
    alev = np.clip(np.floor(air * 5 + (bayer(H, W, 1, 2) - 0.5) * 0.9), 0, 5)[..., None] / 5
    tint = img * (1 + alev * np.array([.95, .42, .05])) + alev * np.array([46, 17, 4])
    img[other] = tint[other]


def shadow(img, cx, cy, rx, ry, k=0.42):
    d = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
    lev = np.clip(1.25 - d, 0, 1)
    a = np.floor(lev * 3 + bayer(H, W) * 0.95) / 3 * k
    img[:] = img * (1 - a[..., None]) + c("#0b1430") * a[..., None]


@lru_cache(None)
def flakes():
    rng = np.random.default_rng(21)
    out = []
    for n, falls, drift, kind in ((95, (5, 7), (1, 2), 0), (60, (8, 11), (2, 3), 1), (17, (14, 17), (3, 5), 2)):
        for _ in range(n):
            out.append((rng.uniform(0, W), rng.uniform(0, H + 12), int(rng.integers(falls[0], falls[1] + 1)),
                        int(rng.integers(drift[0], drift[1] + 1)), rng.uniform(1, 4), rng.random() * 6.28, kind))
    return out


def snowfall(img, u, gust=0.0, kinds=(0, 1, 2)):
    """u: 0..1 of the loop. Every flake falls a whole number of times, so the loop closes."""
    for x0, y0, falls, drift, sway, ph, kind in flakes():
        if kind not in kinds:
            continue
        y = (y0 + falls * (H + 12) * u) % (H + 12) - 6
        x = (x0 - drift * W * u - gust * (0.5 + 0.35 * kind) + sway * np.sin(2 * np.pi * falls * 2 * u + ph)) % W
        if kind == 0:
            blend(img, [y], [x], c("#8fb6d2"), .62)
        elif kind == 1:
            blend(img, [y], [x], c("#dff1fa"), .92)
        else:
            blend(img, [y, y, y + 1, y + 1], [x, x + 1, x, x + 1], c("#f4fcff"), [.95, .95, .95, .75])


def blizzard(img, t, a):
    """A wall of blown snow; a = 1 hides everything."""
    if a <= 0:
        return
    slow = np.floor(t * 6 + .01) / 6
    n = fbm(X / 58 + slow * 5.2, Y / 15 + 0.03 * X / 15, 2, 77)
    v = a * 2.0 - 0.62 + (n - 0.5) * 1.8
    lev = np.clip(np.floor(v * 5 + (bayer(H, W) - 0.5) * 0.9), 0, 5) / 5
    tone = ramp("#38608a #4a769d #608fb3 #7ba9c6")[np.clip((n * 1.5 - .25) * 4, 0, 3).astype(int)]
    lev = lev[..., None]
    img[:] = img * (1 - lev) + tone * lev
    rng = np.random.default_rng(5)
    for _ in range(int(150 * min(1, a * 1.3))):
        y, x0, sp, ln = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(260, 520), int(rng.integers(3, 10))
        x = (x0 - sp * t) % (W + 20) - 10
        k = np.arange(ln)
        blend(img, y + k * 0.22 + 0 * k, x + k, c("#e6f5fa"), np.linspace(.95, .25, ln))


# --- sparks and puffs: every particle is a function of its age, nothing is stored ---------------

def burst(img, t, t0, n, origin, speed, angle, spread, life, colours, seed, gravity=0.0, drag=1.2, size=1, box=(0, 0)):
    """n particles thrown at t0. angle in radians, 0 right, pi/2 up."""
    age = t - t0
    if age < 0 or age > life:
        return
    rng = np.random.default_rng(seed)
    a = angle + rng.normal(0, spread, n)
    v = speed * rng.uniform(0.25, 1.1, n)
    lf = life * rng.uniform(0.45, 1.0, n)
    k = (1 - np.exp(-drag * age)) / drag
    x = origin[0] + rng.uniform(-box[0], box[0], n) + np.cos(a) * v * k
    y = origin[1] + rng.uniform(-box[1], box[1], n) - np.sin(a) * v * k + 0.5 * gravity * age ** 2
    live = age < lf
    q = np.clip(age / lf, 0, 0.999)
    col = colours[(q * len(colours)).astype(int)]
    al = np.where(q > 0.75, .6, 1.0)
    blend(img, y[live], x[live], col[live], al[live])
    if size > 1:
        big = live & (rng.random(n) < 0.5) & (q < 0.6)
        for dy, dx in ((0, 1), (1, 0), (1, 1)):
            blend(img, y[big] + dy, x[big] + dx, col[big], al[big] * .85)


def embers(img, t, x, y, rate=7, height=62, seed=0, width=7):
    for i in range(int(rate * 3)):
        rng = np.random.default_rng(seed * 1000 + i)
        life = rng.uniform(1.6, 3.0)
        ph = rng.random() * life
        age = (t + ph) % life
        born = int((t + ph) // life)
        r2 = np.random.default_rng(seed * 1000 + i + born * 7919)
        q = age / life
        px = x + r2.uniform(-width, width) + 5 * np.sin(age * 3 + i) * q - 9 * q * q
        py = y - q ** 0.8 * height * r2.uniform(.5, 1.1)
        blend(img, [py], [px], FIRE[4 if q < .35 else 3 if q < .65 else 2], 1.0 if q < .8 else .6)


def puff(img, x, y, r, k, colour="#b7d4e6"):
    """A small soft cloud of breath or smoke; k = strength."""
    if r < 0.6 or k <= 0:
        return
    d = np.sqrt((X - x) ** 2 + ((Y - y) * 1.2) ** 2) / r
    d = d + (noise(X / 3.0 + x, Y / 3.0 + y, 4) - 0.5) * 0.7
    a = np.clip(np.floor((1.15 - d) * 3 + bayer(H, W) * 0.95), 0, 3) / 3 * k
    img[:] = img * (1 - a[..., None]) + c(colour) * a[..., None]


# --- lettering that looks forged ----------------------------------------------------------------

STEEL_TOP = ramp("#f7fdff #e1f3fb #c0e0f0 #98c4de #6f9fc4")
STEEL_LOW = ramp("#4d7aa4 #6b9cc2 #8fbdda #b5d9ec #d8eef8")


def forged(img, mask, x, y, glint=None, warm=0.0, alpha=1.0, glow=None):
    """Bevelled metal letters: bright upper half, a horizon line, a darker lower half."""
    h, w = mask.shape
    big = np.zeros((h + 6, w + 6), bool)
    big[3:-3, 3:-3] = mask
    face = np.zeros(big.shape + (3,))
    rows = np.clip((np.arange(h + 6) - 3) / max(h - 1, 1), 0, 1)
    for r, k in enumerate(rows):
        pal, q = (STEEL_TOP, k / 0.56) if k < 0.56 else (STEEL_LOW, (k - 0.56) / 0.44)
        q = q * 5 + (BX[r % 4] - .5) * 0.7
        face[r] = pal[np.clip(np.floor(q[np.arange(w + 6) % 4]), 0, 4).astype(int)]
    up, left = ~shift(big, 1, 0), ~shift(big, 0, 1)
    down, right = ~shift(big, -1, 0), ~shift(big, 0, -1)
    face[big & (down | right)] = face[big & (down | right)] * 0.58 + c("#1c3358") * 0.42
    face[big & (up | left)] = c("#ffffff") * .75 + face[big & (up | left)] * .25
    if glint is not None:
        yy, xx = np.mgrid[0:h + 6, 0:w + 6]
        band = np.abs(xx + yy * 0.8 - glint)
        face[big & (band < 7)] = face[big & (band < 7)] * .35 + 255 * .65
        face[big & (band < 3)] = 255
    if warm:
        face = face * (1 - warm) + np.minimum(255, face * np.array([1.25, .92, .62])) * warm
    ring = grow(big) & ~big
    drop = shift(big | ring, 1, 0) & ~big & ~ring
    if glow is not None:
        halo = big.copy()
        for i in range(3):
            nxt = grow(halo)
            sel = nxt & ~halo
            ys, xs = np.nonzero(sel)
            blend(img, ys + y - 3, xs + x - 3, c(glow), alpha * (.42, .26, .12)[i])
            halo = nxt
    for sel, col, a in ((drop, c("#040814"), .75), (ring, c("#081022"), .92)):
        ys, xs = np.nonzero(sel)
        blend(img, ys + y - 3, xs + x - 3, col, a * alpha)
    ys, xs = np.nonzero(big)
    blend(img, ys + y - 3, xs + x - 3, face[ys, xs], alpha)


BX = bayer(4, 4)


@lru_cache(None)
def snow_caps(text, size, weight, gap):
    """Where snow lies on the letters: (row, column, rank) with rank 0..1 for growing."""
    m = cinzel_mask(text, size, weight, gap)
    rng = np.random.default_rng(8)
    out = []
    top = m & ~shift(m, 1, 0)
    for y in range(m.shape[0]):
        x = 0
        while x < m.shape[1]:
            if not top[y, x]:
                x += 1
                continue
            a = x
            while x < m.shape[1] and top[y, x]:
                x += 1
            n = x - a
            if n < 2:
                continue
            for k in range(n):
                e = min(k, n - 1 - k)
                tall = 1 + (e >= 1 and n >= 4) + (e >= 3 and n >= 8 and rng.random() < .8)
                for r in range(tall):
                    out.append((y - r, a + k, (r * .33 + rng.random() * .3)))
                if rng.random() < .22 and n >= 3:
                    out.append((y + 1, a + k, .75))
    return m, np.array(out)


def stamp(img, s, x, y, colour="#ffd65a", scale=1, outline="#1a1226"):
    m = np.kron(text_mask(s), np.ones((scale, scale), bool))
    m = np.pad(m, 1)
    ys, xs = np.nonzero(grow(m) & ~m)
    blend(img, ys + y, xs + x, c(outline))
    ys, xs = np.nonzero(m)
    blend(img, ys + y, xs + x, c(colour))
