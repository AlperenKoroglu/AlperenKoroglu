"""The frozen night: sky, aurora, two moons, mountains, a barrow, pines and snow."""
from functools import lru_cache

import numpy as np

from engine import (H, W, bayer, c, fbm, grow, noise, ramp, ridged, shift, smooth, tones)

LAND_H = 236  # the land is painted this tall and set at the bottom of the picture
TOP = H - LAND_H
MOON = (340, 110, 25)
SKY = ramp("#070a18 #090f22 #0c152d #101d3a #152848 #1b3557 #234467 #2d5678 #3b6b8a #4f829b")
SNOW = ramp("#121d38 #1a2a4a #243c62 #31537d #446f9a #6190b7 #86b2d0 #b0d3e5 #dcf0f7")
WARM_SNOW = ramp("#2a1c36 #46273f #6b3645 #964b48 #c0694a #e08d54 #f3b469 #fdd690 #fff2c4")
Y, X = np.mgrid[0:H, 0:W]


def ragged(value, colours, dither, seed=0):
    return tones(colours, value, dither)


@lru_cache(None)
def sky():
    v = (Y / 178) ** 1.15
    v = v + 0.10 * np.exp(-(((X - MOON[0]) / 80) ** 2 + ((Y - MOON[1]) / 60) ** 2))
    img = tones(SKY, v * 0.94, 0.9)
    rng = np.random.default_rng(12)
    for _ in range(210):
        x, y = rng.integers(0, W), int(rng.random() ** 1.4 * 135)
        img[y, x] = c(rng.choice(["#2e4a72", "#3f6590", "#6f9cc4", "#b7d9ee"], p=[.4, .3, .2, .1]))
    return img


def twinkles(rng_seed=4, n=20):
    rng = np.random.default_rng(rng_seed)
    return [(int(rng.integers(8, W - 8)), int(rng.random() ** 1.2 * 105) + 3, rng.random(), int(rng.integers(3, 8)))
            for _ in range(n)]


STARS = twinkles()


def draw_stars(img, u):
    """u: 0..1 through the loop."""
    for x, y, phase, speed in STARS:
        k = np.sin(2 * np.pi * (u * speed * 2 + phase))
        col = c("#eaf8ff") if k > 0.2 else c("#86b2d0")
        img[y, x] = col
        if k > 0.75:
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                if 0 <= y + dy < H and 0 <= x + dx < W:
                    img[y + dy, x + dx] = c("#6190b7")


AUR = [c(h) for h in ("#12384a", "#17595f", "#22826f", "#3fb183", "#86e3a4", "#d2ffd0")]
AUR_TOP = [c(h) for h in ("#1d2450", "#2f2f6b", "#463a86", "#5f4fa0", "#7f74bd", "#a7a5da")]


def aurora(img, u):
    """Curtains of light; closed loops in time so the picture can repeat."""
    a, b = 2.2 * np.cos(2 * np.pi * u), 2.2 * np.sin(2 * np.pi * u)
    x = np.arange(W)
    total = np.zeros((H, W))
    violet = np.zeros((H, W))
    for k, (base, height, scale, power) in enumerate(((74, 60, 95, 1.0), (50, 44, 130, 0.75), (100, 52, 70, 0.55))):
        fold = noise(x / scale + a * 0.5 + 7 * k, b * 0.5 + 3 * k, 40 + k) + 0.35 * noise(x / 21 + a + 5, b + k, 50 + k)
        y0 = base + (fold - 0.65) * 58 + 10 * np.sin(x / 61 + k * 2)
        ray = 0.35 + 0.65 * noise(x / 5.0 + a * 2.5 + 11 * k, b * 1.6 + 9, 60 + k)
        body = smooth(noise(x / 60 + b * 0.6 + 19 * k, a * 0.5 + 4, 70 + k), 0.30, 0.72)
        up = (y0[None] - Y) / (height * (0.65 + 0.6 * ray[None]))
        lit = np.where(up >= 0, np.exp(-up * 2.4) * (up < 1.6), np.exp(up * 26))
        v = lit * ray[None] * body[None] * power
        total += v
        violet += v * np.clip(up, 0, 1)
    fade = smooth(X, 0, 40) * (1 - 0.65 * np.exp(-(((X - MOON[0]) / 46) ** 2 + ((Y - MOON[1]) / 40) ** 2)))
    lev = total * fade * 5.6 + (bayer(H, W) - 0.5) * 0.95
    li = np.clip(np.floor(lev), -1, 5).astype(int)
    top = violet / np.maximum(total, 1e-6) + (bayer(H, W, 2, 1) - 0.5) * 0.35 > 0.42
    strength = (0.38, 0.52, 0.64, 0.74, 0.84, 0.92)
    for i in range(6):
        for sel, pal in ((li == i) & ~top, AUR), ((li == i) & top, AUR_TOP):
            img[sel] = img[sel] * (1 - strength[i]) + pal[i] * strength[i]


@lru_cache(None)
def moons():
    out = []
    for cx, cy, r, pal, seed in (
        (MOON[0], MOON[1], MOON[2], "#3d3350 #5d4659 #835f63 #a87e72 #c9a185 #e3c39f #f4dfbf", 3),
        (385, 78, 8, "#46587c #6c86a8 #98b4cd #c4dcea #e9f7fb", 8),
    ):
        dx, dy = (X - cx + 0.0) / r, (Y - cy + 0.0) / r
        d = np.sqrt(dx ** 2 + dy ** 2)
        mask = d <= 1.0
        nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
        light = np.clip(dx * 0.42 - dy * 0.46 + nz * 0.72, 0, 1)
        sea = fbm(X / r * 1.9 + 3, Y / r * 1.9, 4, seed)
        v = 0.12 + 0.86 * light - 0.55 * smooth(sea, 0.5, 0.72)
        rng = np.random.default_rng(seed)
        for _ in range(11 if r > 10 else 2):  # craters: a dark bowl with a lit far rim
            a, q, s = rng.random() * 6.28, rng.random() ** 0.6 * 0.8, rng.uniform(0.06, 0.17)
            e = np.sqrt((dx - q * np.cos(a)) ** 2 + (dy - q * np.sin(a)) ** 2) / s
            v = v - 0.16 * (e < 1) + 0.13 * ((e >= 1) & (e < 1.45) & (dy > q * np.sin(a)))
        out.append((mask, tones(ramp(pal), v, 0.55), (cx, cy, r)))
    return out


def draw_moons(img):
    for mask, col, (cx, cy, r) in moons():
        d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        for reach, k in ((r * 1.75, .10), (r * 1.4, .12), (r * 1.16, .16)):
            ring = (d + (bayer(H, W) - 0.5) * r * 0.22 < reach) & ~mask
            img[ring] = img[ring] * (1 - k) + c("#c9b7a8" if r > 10 else "#b7d9ee") * k
        img[mask] = col[mask]


YL, XL = np.mgrid[0:LAND_H, 0:W]


def terrain(peaks, seed, rough, depth, base, tilt, light, freq=34.0):
    """A height field seen from the side: returns top line, shade and steepness per pixel."""
    zs = np.arange(depth)
    gx, gz = np.meshgrid(np.arange(-2, W + 2), zs)
    h = np.zeros(gx.shape)
    wx = gx + 14 * (noise(gx / 23, gz / 23, seed + 90) - 0.5)
    wz = gz + 14 * (noise(gx / 23 + 40, gz / 23, seed + 91) - 0.5)
    for px, pz, ph, spread in peaks:
        d = np.sqrt((wx - px) ** 2 + ((wz - pz) * 1.25) ** 2) / spread
        h = np.maximum(h, ph * np.clip(1 - d, 0, 1) ** 1.12) + 0.10 * ph * np.exp(-d * d * 2)
    rid = ridged(wx / freq, wz / freq, 4, seed, 0.48)
    h = h * (1 - rough * 0.5) + h * rough * rid * 1.25 + rough * 7 * rid
    gy, gxx = np.gradient(h)
    n = np.stack([-gxx * 0.62, np.ones_like(h) * 0.9, gy * 0.75], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lum = n @ (np.array(light) / np.linalg.norm(light))
    lum = lum + 0.30 * (rid - 0.4) + 0.10 * np.clip(lum, 0, 1)
    shade = np.full((LAND_H, W), -9.0)
    steep = np.zeros((LAND_H, W))
    height = np.zeros((LAND_H, W))
    for z in range(depth):  # far to near
        top = np.round(base - (depth - 1 - z) * tilt - h[z, 2:-2]).astype(int)
        cover = YL >= top[None]
        shade = np.where(cover, lum[z, 2:-2][None], shade)
        steep = np.where(cover, 1 - n[z, 2:-2, 1][None], steep)
        height = np.where(cover, h[z, 2:-2][None], height)
    return shade, steep, height


def tidy(mask_value):
    """Remove single stray pixels: each takes its neighbours' value when they all agree."""
    v = mask_value
    nb = [shift(v, dy, dx, -9) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    same = sum((n == v).astype(int) for n in nb)
    med = np.median(np.stack(nb), 0)
    return np.where(same == 0, med, v).astype(int)


def paint_mountain(img, field, rock, snow, line, haze, haze_col):
    shade, steep, height = field
    on = shade > -5
    snowy = height - 26 * (steep - 0.35) + 12 * (fbm(XL / 9, YL / 9, 3, 77) - 0.5) > line
    lo, hi = np.percentile(shade[on], (2, 98))
    v = np.clip((shade - lo) / (hi - lo), 0, 0.999)
    ri = tidy(np.where(on, np.floor(v * len(rock)), -1))
    si = tidy(np.where(on, np.floor(np.clip(v * 1.08, 0, .999) * len(snow)), -1))
    col = np.where(snowy[..., None], snow[np.clip(si, 0, None)], rock[np.clip(ri, 0, None)])
    fog = np.clip((YL - haze[0]) / (haze[1] - haze[0]), 0, 1) * haze[2]
    fog = np.clip(np.floor(fog * 6 + bayer(LAND_H, W)) / 6, 0, 1)[..., None]
    col = col * (1 - fog) + haze_col * fog
    img[on] = col[on]
    return on


def pine(img, x, y, h, pal, snow, rng, snowy=1.0):
    """One pine, foot at (x, y): tiers of boughs, snow on the side that faces the moon."""
    def dot(yy, xx, col):
        if 0 <= yy < LAND_H and 0 <= xx < W:
            img[yy, xx] = col
    for r in range(max(1, h // 8)):
        dot(y - r, x, pal[0])
    foot = y - max(1, h // 9)
    top = foot - h
    tiers = max(2, round(h / 5.5))
    for i in range(tiers - 1, -1, -1):          # lowest tier first, each one overlaps the next
        a = top + h * i / tiers * 0.94
        b = top + h * (i + 1) / tiers + h * 0.10
        wide = h * (0.10 + 0.20 * (i + 1) / tiers)
        for yy in range(int(a), int(b) + 1):
            q = max(0.0, (yy - a) / max(b - a, 1))
            half = wide * q ** 0.85
            lo, hi = int(round(x - half)), int(round(x + half))
            for xx in range(lo, hi + 1):
                if yy == int(b) and (xx - x + i) % 2:      # ragged hem
                    continue
                e = (xx - x) / max(half, 1)
                v = 1.2 + e * 1.1 - (q > .72) * 1.1
                col = pal[int(np.clip(v + .5, 0, len(pal) - 1))]
                rim = (hi - xx) + 1.6 * (q > .8) + .9 * (e < 0) * (xx - lo + 1)
                if rng.random() < snowy and (rim < 1.3 + h / 22 and e > .15 or (yy <= a + 1 and i < tiers)):
                    col = snow[int(np.clip(len(snow) - 1 - rim * .7, 0, len(snow) - 1))]
                dot(yy, xx, col)


def arch(img, x, y, h, w, pal, snow, side):
    """A curved stone rib of an old Nordic barrow, bending towards `side`."""
    for r in range(h):
        t = r / h
        lean = side * (t ** 2.1) * w
        thick = 6.4 - 3.2 * t + (1.6 if r < 5 else 0) + (1.0 if h * 0.30 < r < h * 0.30 + 4 else 0)
        cx, yy = x + lean, y - r
        for xx in range(int(np.floor(cx - thick)), int(np.ceil(cx + thick)) + 1):
            if not (0 <= xx < W and 0 <= yy < LAND_H):
                continue
            e = (xx - cx) / thick
            if abs(e) > 1:
                continue
            v = 2.0 + e * 1.8 + (noise(xx / 3, yy / 4, 5) - 0.5) * 1.6
            if (yy + int(xx / 5) * 3) % 9 == 0:
                v -= 1.6
            img[yy, xx] = pal[int(np.clip(v, 0, len(pal) - 1))]
    for t0 in np.linspace(0.55, 0.999, 90):  # snow lying along the top of the curve
        cx, yy = x + side * (t0 ** 2.1) * w, y - int(t0 * h)
        tk = 6.4 - 3.2 * t0
        for k in range(2):
            xx = int(round(cx - side * tk * (0.95 - 0.5 * k)))
            if 0 <= xx < W and 0 <= yy - 1 < LAND_H:
                img[yy - 1 + k, xx] = snow[-1 if k == 0 else -2]


@lru_cache(None)
def land():
    """Everything that never moves, over a transparent sky: (mask, colours)."""
    img = np.zeros((LAND_H, W, 3))
    mask = np.zeros((LAND_H, W), bool)
    light = (0.78, 0.50, 0.52)
    haze = c("#3f6b8c")

    far = terrain([(20, 14, 58, 70), (95, 24, 50, 58), (232, 18, 47, 60), (300, 10, 32, 60), (400, 20, 55, 62)],
                  21, 0.62, 44, 176, 0.35, light, 26)
    mask |= paint_mountain(img, far, ramp("#1b3150 #213b5c #294769 #345778 #426a8a"),
                           ramp("#2f5073 #416a8d #5988a8 #7ba8c1 #9fc7d6"), 20, (112, 172, 0.70), haze)
    # the great mountain, and the monastery on its shoulder
    great = terrain([(106, 30, 84, 104), (60, 44, 46, 66), (164, 44, 48, 66), (16, 56, 26, 60)],
                    35, 0.50, 124, 194, 0.25, light, 34)
    mask |= paint_mountain(img, great, ramp("#111d36 #162744 #1e3453 #2a4666 #3a5c7c #507792"),
                           ramp("#24406a #365a86 #5281a8 #7dabc7 #afd4e3 #e6f6fa"), 25, (132, 188, 0.62), c("#335c7e"))

    stone = ramp("#0d1730 #15223f #203251 #30486a #48678a #6b8dab")
    snowy = ramp("#31537d #5b89b0 #96c0d8 #dcf0f7")
    mx, my = 146, 129
    for bx, bw, bh in ((0, 17, 7), (3, 5, 13), (12, 4, 10), (-4, 5, 5)):
        for yy in range(my - bh, my + 5):
            for xx in range(mx + bx, mx + bx + bw):
                img[yy, xx] = stone[2 if xx < mx + bx + bw * 0.6 else 4]
        rise = min(5, bw // 2 + 1)                 # steep snowy roofs
        for r in range(rise):
            inset = int(round(r * bw / 2 / rise))
            img[my - bh - 1 - r, mx + bx + inset:mx + bx + bw - inset] = snowy[1]
            img[my - bh - 1 - r, mx + bx + bw // 2:mx + bx + bw - inset] = snowy[3]
        img[my - bh, mx + bx:mx + bx + bw] = stone[0]
    for wx, wy in ((2, 126), (9, 126), (14, 126), (5, 120)):
        img[wy:wy + 2, mx + wx] = c("#ffc24a")
        img[wy + 1, mx + wx] = c("#ef7d28")

    # forests, far to near
    rng = np.random.default_rng(5)
    for y0, lo, hi, n, pal, sn, k in (
        (171, 7, 12, 115, ramp("#1b3352 #213c5c #284768 #315473"), ramp("#3f6788 #5682a2 #7aa6c0"), 0.55),
        (177, 12, 20, 62, ramp("#10203b #152a48 #1b3555 #234263"), ramp("#365a86 #5281a8 #86b2d0"), 0.75),
        (182, 20, 32, 26, ramp("#0a142a #0e1c36 #142744 #1b3454"), ramp("#31537d #6190b7 #b0d3e5"), 0.85),
    ):
        xs = np.sort(rng.integers(-4, W + 4, n))
        for x in rng.permutation(xs):
            if y0 == 181 and 70 < x < 352:
                continue
            h = int(rng.integers(lo, hi))
            tmp = np.zeros((LAND_H, W, 3)) - 1
            pine(tmp, int(x), int(y0 + rng.integers(-2, 3)), h, pal, sn, rng, k)
            on = tmp[..., 0] >= 0
            img[on] = tmp[on]
            mask |= on

    # the snow field
    edge = 178 + 3.2 * np.sin(np.arange(W) / 47) + 5 * (fbm(np.arange(W) / 38, 0, 3, 8) - 0.5)
    g = YL >= np.round(edge)[None]
    t = (YL - 176) / (LAND_H - 176)
    drift = fbm(XL / 46 + YL / 30, YL / 7.5, 4, 15)
    ripple = fbm(XL / 13 + YL / 6, YL / 2.6, 3, 16)
    v = 0.60 - 0.36 * t + 0.50 * (drift - 0.5) + 0.10 * (ripple - 0.5)
    v = v + 0.16 * np.exp(-((XL - MOON[0]) / 80) ** 2) * np.clip(1 - 1.6 * t, 0, 1)
    v = np.clip(v, 0.12, 0.86)
    img[g] = tones(SNOW, v, 0.26)[g]
    tone = np.where(g, np.floor(v * 9), -1)
    crest = g & ~shift(g, 1, 0)
    img[crest] = SNOW[6]
    mask |= g
    plain = img.copy()

    # rocks, tufts of dead grass, and the barrow's ribs
    for x, y, h, w, s in ((71, 186, 58, 27, -1), (18, 188, 64, 28, 1)):
        tmp = np.zeros((LAND_H, W, 3)) - 1
        arch(tmp, x, y, h, w, stone, snowy, s)
        on = tmp[..., 0] >= 0
        ring = grow(on) & ~on
        img[ring] = c("#0a1126")
        img[on] = tmp[on]
        mask |= on | ring
    for x, y, rx, ry in ((4, 190, 8, 5), (86, 187, 6, 4), (196, 226, 15, 9), (214, 230, 9, 6), (12, 224, 17, 11),
                         (404, 222, 16, 10), (386, 229, 9, 6), (301, 231, 8, 5)):
        lump = 0.75 + 0.5 * noise(XL / 4.5 + x, YL / 4.5, 9)
        d = ((XL - x) / rx) ** 2 + ((YL - y) / ry) ** 2
        on = (d < lump) & (YL <= y + ry * 0.55)
        e = (XL - x) / rx * 0.55 - (YL - y) / ry * 0.65 + (noise(XL / 3, YL / 3, 10) - 0.5) * 0.9
        img[grow(on) & ~on & (YL <= y + ry * 0.4)] = c("#0c1530")
        img[on] = tones(stone, 0.36 + e * 0.42)[on]
        cap = on & (~shift(on, 2, 0) | (~shift(on, 3, 0) & (noise(XL / 3 + 50, YL / 3, 11) > 0.45)))
        img[cap] = tones(SNOW, 0.72 + (XL - x) / rx * 0.22)[cap]
    rng = np.random.default_rng(31)
    for _ in range(40):
        x, y = int(rng.integers(4, W - 4)), int(rng.integers(200, LAND_H - 2))
        if 100 < x < 330 and y < 212:
            continue
        for k in range(int(rng.integers(3, 6))):
            lean, tall = rng.uniform(-0.9, 0.9), int(rng.integers(3, 8))
            for r in range(tall):
                xx, yy = int(x + k - 2 + lean * r * r / 6), y - r
                if 0 <= xx < W:
                    img[yy, xx] = c("#7d7f96" if r > tall * 0.6 else "#434a6b" if r > 1 else "#28345a")
    tone = np.where((img != plain).any(-1), -1, tone)  # things standing on the snow are not snow
    pad = lambda a, fill: np.concatenate([np.full((TOP,) + a.shape[1:], fill, a.dtype), a])
    return pad(mask, False), pad(img, 0), pad(tone, -1).astype(int)


def mist(img, u):
    """A low bank of fog drifting along the forest's feet."""
    for y0, spread, speed, k, seed in ((176, 11, 1, 0.42, 3), (188, 6, -1, 0.34, 6)):
        ang = 2 * np.pi * (X / W + speed * u)
        n = fbm(np.cos(ang) * 2.2 + 9, np.sin(ang) * 2.2 + Y / 11 + 9, 3, seed)
        v = np.exp(-((Y - y0) / spread) ** 2) * smooth(n, 0.36, 0.7)
        lev = np.floor(v * 4 + bayer(H, W) * 0.95) / 4 * k
        lev = np.clip(lev, 0, 1)[..., None]
        img[:] = img * (1 - lev) + c("#6d9cba") * lev


def heavens(u):
    img = sky().copy()
    draw_stars(img, u)
    aurora(img, u)
    draw_moons(img)
    return img


def background(u):
    img = heavens(u)
    mask, col, _ = land()
    img[mask] = col[mask]
    mist(img, u)
    return img
