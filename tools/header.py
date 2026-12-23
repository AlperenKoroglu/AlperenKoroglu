"""assets/header.webp: a 36-second story in a frozen valley, told at 12 pictures a second.

A warrior with a torch looks for a warm fire and finds a cold one, next to a hill of snow. He
clears the snow with a Shout; the hill is a dragon. It roars and flies off past the moon. The
flint is damp, the dragon comes back, lights the fire itself, and both of them fall asleep.

    python tools/header.py            renders every frame and writes the picture
    python tools/header.py 9.6 14 32  writes a contact sheet of single moments to check
"""
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import dragon as D
import scenery as S
import warrior as K
from engine import H, ROOT, W, bayer, c, cinzel_mask, grow, lerp, ramp, save, shift, smooth, text, text_mask
from fx import (FIRE, X, Y, blend, blizzard, burst, embers, flame, forged, puff, shadow, snow_caps, snowfall, stamp,
                warm_ground)

T, FPS = 36.0, 12
N = int(T * FPS)
STILL = 386   # both asleep by the fire
LEAST = np.where(np.arange(H) < 150, 16, 40)   # keep the finest steps of the northern lights
GD, GK, GF = 204, 206, 208   # ground lines: dragon, warrior, fire
FIRE_X, DRAGON_X = 173, 301
FUS, RO, DAH = 8.4, 8.95, 9.55
ROAR, LEAP, LANDS, LIT = 13.4, 15.6, 26.2, 28.1
PHRASES = ["COMPUTER ENGINEERING STUDENT", "GAME DEVELOPMENT", "ROLLING FOR INITIATIVE...", "AI CODE AGENTS",
           "CYBERSECURITY", "EMBEDDED SYSTEMS & LINUX", "DEEP LEARNING"]
SNOWY = ramp("#dcf0f7 #b0d3e5 #86b2d0")


def key(t, *points):
    """Smooth interpolation through (time, value) pairs."""
    if t <= points[0][0]:
        return np.asarray(points[0][1], float) if np.ndim(points[0][1]) else points[0][1]
    for (a, p), (b, q) in zip(points, points[1:]):
        if t < b:
            k = smooth((t - a) / (b - a))
            return np.asarray(p, float) * (1 - k) + np.asarray(q, float) * k if np.ndim(p) else p * (1 - k) + q * k
    return np.asarray(points[-1][1], float) if np.ndim(points[-1][1]) else points[-1][1]


def path(t, *points):
    """Constant-flow path (Catmull-Rom) through (time, (x, y))."""
    ts = [p[0] for p in points]
    ps = np.array([p[1] for p in points], float)
    t = min(max(t, ts[0]), ts[-1])
    out = np.zeros(2)
    i = max(0, min(len(ts) - 2, int(np.searchsorted(ts, t, "right")) - 1))
    h = ts[i + 1] - ts[i]
    s = (t - ts[i]) / h
    m = [(ps[min(j + 1, len(ps) - 1)] - ps[max(j - 1, 0)]) / (ts[min(j + 1, len(ts) - 1)] - ts[max(j - 1, 0)]) for j in (i, i + 1)]
    out = (2 * s ** 3 - 3 * s ** 2 + 1) * ps[i] + (s ** 3 - 2 * s ** 2 + s) * h * m[0] \
        + (-2 * s ** 3 + 3 * s ** 2) * ps[i + 1] + (s ** 3 - s ** 2) * h * m[1]
    return out


# --- the dragon's part ------------------------------------------------------------------------

def breath_wave(t):
    return 1.1 * np.sin(2 * np.pi * t / 3.0)


def way_out(t):
    return path(t, (15.6, (DRAGON_X, GD)), (16.1, (DRAGON_X - 4, GD - 32)), (16.9, (262, 156)), (17.6, (176, 122)),
                (18.3, (52, 84)), (19.0, (-130, 6)))


def way_back(t):
    return path(t, (23.8, (585, 92)), (24.7, (462, 106)), (25.5, (360, 158)), (26.1, (308, GD - 14)), (LANDS, (DRAGON_X, GD)),
                (27.2, (DRAGON_X, GD)))


def glitter(img, t):
    """Ice crystals shaken from the wings; they hang in the air and turn as they fall."""
    for start, end, way, seed in ((15.8, 18.6, way_out, 81), (23.9, 26.0, way_back, 82)):
        if not start < t < end + 2.4:
            continue
        rng = np.random.default_rng(seed)
        for i in range(int((end - start) * 60)):
            t0 = start + i / 60
            dx, dy, life, ph, vx = rng.uniform(-70, 95), rng.uniform(-40, 14), rng.uniform(.9, 2.3), rng.random() * 6.28, rng.normal(0, 7)
            age = t - t0
            if not 0 < age < life:
                continue
            x0, y0 = way(t0)
            x, y = x0 + dx + vx * age, y0 - 26 + dy + 13 * age + 9 * age ** 2
            k = np.sin(age * 11 + ph)
            fade = 1.0 if age < life * .7 else .55
            if k > -.2:
                blend(img, [y], [x], c("#ffffff" if k > .3 else "#a9d8f4"), fade)
            if k > .82:
                blend(img, [y, y, y - 1, y + 1], [x - 1, x + 1, x, x], c("#8fd0f5"), fade * .8)


def halo(img, mask, k):
    """Moonlight caught around the white hide."""
    edge = mask
    for step, a in enumerate((.34, .24, .16, .10, .06)):
        wide = grow(edge)
        ring = wide & ~edge & ((step < 1) | (bayer(H, W, step, 2 * step) < .72 - .08 * step))
        img[ring] = img[ring] * (1 - a * k) + c("#bfe6ff") * a * k
        edge = wide


def dragon_at(t):
    """-> (pose, x, y) or None while it is away."""
    snow = 1.0 if t < DAH + .05 else key(t, (DAH + .05, 1.0), (DAH + .45, 0.0), (31, 0.0), (35.5, .5))
    asleep = D.sleeping(breath_wave(t), snow)
    fly_up = 28
    if t < 10.9 or t >= 30.7:
        if 10.35 < t < 10.9:
            asleep = dict(asleep, eye=1.0)
        return asleep, DRAGON_X, GD
    if t < 12.4:
        return D.mix(asleep if t < 10.95 else D.sleeping(0, 0), D.alert(), smooth(t, 10.9, 12.3)) | dict(eye=1.0), DRAGON_X, GD
    if t < 13.4:
        q = D.mix(D.alert(), D.crouch(), .55 * smooth(t, 12.75, 13.15))
        return D.mix(q, D.roaring(), smooth(t, 13.1, 13.45)), DRAGON_X, GD
    if t < 15.0:
        return D.roaring(2.2 * np.sin(t * 40)), DRAGON_X, GD
    if t < 15.6:
        return D.mix(D.roaring(), D.crouch(), smooth(t, 15.0, 15.45)), DRAGON_X, GD
    if t < 19.0:
        ph = (t - 15.95) * 1.45
        x, y = way_out(t)
        up = D.lifted(D.flying(ph, yaw=.45, pitch=key(t, (15.6, .45), (17.2, .30), (18.6, .12))), fly_up)
        return D.mix(D.crouch(), up, smooth(t, 15.55, 15.95)), x, y
    if t < 23.8:
        return None
    if t < 27.2:
        x, y = way_back(t)
        ph = (t - 25.2) * 1.5
        glide = 1 - smooth(t, 24.7, 25.2)
        legs = lerp(np.array(D.TUCK, float), np.array(D.REACH, float), smooth(t, 24.9, 25.8))
        air = D.lifted(D.flying(ph, yaw=.42, glide=glide, legs=legs, pitch=key(t, (24.6, -.05), (25.8, .34))), fly_up)
        land = D.mix(D.crouch(), D.alert(), smooth(t, 26.35, 27.0))
        return D.mix(air, land, smooth(t, 25.95, 26.3)), x, y
    if t < 29.1:
        q = D.mix(D.alert(), D.fire_breath(), smooth(t, 27.2, 27.75))
        if t > 28.75:
            q = dict(q, jaw=lerp(.42, 0, smooth(t, 28.75, 29.0)))
        return q, DRAGON_X, GD
    a = dict(D.fire_breath(), jaw=0.0)
    return D.mix(a, D.sleeping(breath_wave(30.7)), smooth(t, 29.1, 30.6)) | dict(eye=1.0 if t < 30.4 else 0.0), DRAGON_X, GD


def far_dragon(sky, t):
    """Small and dark, passing in front of the moon."""
    if not 19.7 < t < 23.4:
        return
    x, y = path(t, (19.7, (232, 146)), (21.0, (296, 122)), (21.9, (340, 110)), (23.4, (436, 74)))
    cl = D.build(D.flying((t - 19.7) * 1.7, yaw=.55, pitch=.12))
    k = 0.23
    cl.parts = [(p * (-k, k, k), n * (-1, 1, 1), m, tn, d) for p, n, m, tn, d in cl.parts]
    mask, rgb, _ = cl.render(W, H, x, y, D.MATERIALS, D.KEY, (), outline=False, ambient=.2)
    sky[mask] = (rgb * .30 + c("#141b38") * .6)[mask]


# --- the warrior's part -----------------------------------------------------------------------

def warrior_x(t):
    return key(t, (0.2, -26), (0.21, -26)) if t < .2 else (
        -26 + (104 + 26) * min(1, (t - .2) / 6.2) if t < 6.4 else key(t, (19.7, 104), (21.3, 145)))


def warrior_at(t):
    wind = 1.6 + 1.2 * np.sin(t * 1.9) + .6 * np.sin(t * 4.3)
    br = np.sin(t * 2.1)
    lit = t < DAH + .12
    if t < 6.4:
        return K.walk((t - .2) / 6.2 * 130 / 33.0, wind + 2, torch=1)
    if t < 7.7:
        stop = K.stand(wind, br, torch=1)
        return K.mix(K.walk(130 / 33.0, wind + 2, torch=1), stop, smooth(t, 6.4, 6.75))
    if t < FUS - .05:
        return K.mix(K.stand(wind, br, torch=1), K.inhale(.5, wind, torch=1), smooth(t, 7.7, 8.25))
    if t < 10.7:
        hit = 0.0
        for t0, deep in ((FUS, .75), (RO, .85), (DAH, 1.0)):
            nxt = {FUS: RO, RO: DAH, DAH: 99}[t0]
            if t0 - .05 <= t < nxt - .05:
                hit = deep * smooth(t, t0 - .05, t0 + .08)
                if nxt < 99:
                    hit *= 1 - .75 * smooth(t, nxt - .25, nxt - .06)
        shake = 0.5 * np.sin(t * 50) if t > DAH else 0
        return K.mix(K.inhale(.5, wind, torch=1 if lit else None), K.shout(shake, 5 + 3 * hit, torch=1 if lit else None), hit) | dict(
            torch=1 if lit else None, mouth=min(1.0, hit * 1.2))
    if t < 13.3:
        return K.mix(K.shout(0, 4), K.stand(wind, br), smooth(t, 10.7, 11.2))
    if t < 17.0:
        blow = 9 + 2.0 * np.sin(t * 17) + 3 * (LEAP < t < 17)
        q = K.mix(K.stand(wind, br), K.brace(.5 * np.sin(t * 23), blow), smooth(t, 13.3, 13.55))
        return dict(q, cape=np.array([blow, np.sin(t * 13) * 1.6]))
    if t < 19.7:
        return K.mix(K.brace(0, 7), K.look_up(br, wind + 2), smooth(t, 17.0, 17.5))
    if t < 21.3:
        return K.mix(K.look_up(br, wind), K.walk((t - 19.7) * 41 / 1.6 / 30.0, wind), smooth(t, 19.7, 19.95))
    if t < 26.05:
        tap = 0.0
        for t0 in TAPS:
            tap = max(tap, 1 - abs(t - t0) / .13)
        q = K.mix(K.stand(wind, br), K.kneel(max(0, tap)), smooth(t, 21.3, 21.75))
        if t > 25.0:   # a shadow falls on the snow; he slowly looks up
            q = dict(q, nod=lerp(q["nod"], .30, smooth(t, 25.0, 25.5)))
        return q
    if t < 29.0:
        return K.mix(K.kneel(0), K.startled(), smooth(t, 26.05, 26.25))
    drowsy = .35 * smooth(t, 32.6, 34.2)
    return K.mix(K.startled(), K.sit(br, smooth(t, 30.0, 30.8), drowsy, shut=t > 33.2), smooth(t, 29.0, 29.7))


def burning_eyes(img, m, rgb, p, x, t):
    """Fire torn from the corners of his eyes, as on the character sheet; more of it when he shouts."""
    if p["shut"]:
        return
    ember = m & (rgb[..., 0] > 240) & (rgb[..., 1] > 110) & (rgb[..., 2] < 200)
    beat = int(t * FPS)
    for e, side, long in zip(K.eyes(p), (-1, 1), (7, 4)):
        ex, ey = x + e[0], GK - e[1] * np.cos(.14) + e[2] * np.sin(.14)
        a, b = int(round(ey)), int(round(ex))
        if not (3 < b < W - 4 and ember[a - 2:a + 3, b - 2:b + 3].any()):
            continue                                                             # his arm or a horn is in the way
        rng = np.random.default_rng(beat * 2 + (side > 0))
        n = int(round(long * (1 + .9 * p["mouth"]) + rng.integers(-1, 2)))
        lift = 0.0
        for k in range(1, n + 1):
            lift += .35 + .9 * k / n * rng.random() + .25 * p["mouth"]
            q = k / n
            blend(img, [ey - lift], [ex + side * (1 + k)], FIRE[4 if q < .3 else 3 if q < .65 else 2], 1.0 if q < .8 else .7)
        if rng.random() < .55:                                                   # a spark that got away
            blend(img, [ey - lift - rng.integers(2, 6)], [ex + side * (n + rng.integers(0, 4))], FIRE[3], .9)


TAPS = (22.0, 22.45, 22.9, 23.9, 24.25, 24.6)
STEPS = [(-26 + 130 * k / 8 + 3, i % 2) for i, k in enumerate(np.linspace(.3, 7.9, 9))]


# --- light ------------------------------------------------------------------------------------

def fire_power(t):
    if t < LIT:
        return 0.0
    return key(t, (LIT, 0.0), (LIT + .15, 1.35), (LIT + .7, .9), (LIT + 1.6, 1.0), (T, 1.0))


def flicker(t, seed=0):
    t = np.floor(t * 6 + .01) / 6
    return 1 + .07 * np.sin(t * 9.1 + seed) + .05 * np.sin(t * 14.7 + seed * 2)


def torch_power(t):
    return 1.0 if t < DAH else max(0.0, 1 - (t - DAH) / .12)


# --- the interface ----------------------------------------------------------------------------

def compass(img, t):
    cx, y, half = W // 2, 5, 82
    head = 40 + 14 * np.sin(2 * np.pi * t / T) + key(t, (10.9, 0), (12, 16), (15.8, 16), (18.6, -55), (21, -10), (23.6, 24), (26.4, 6), (31, 0))
    xs = np.arange(-half, half + 1)
    fade = np.clip((half - np.abs(xs)) / 26, 0, 1)
    fade = np.round(fade * 4) / 4
    for r in range(1, 9):
        blend(img, np.full(xs.shape, y + r), cx + xs, c("#060b1a"), fade * .55)
    for r in (0, 9):
        blend(img, np.full(xs.shape, y + r), cx + xs, c("#b9cfdd"), fade * .85)
    for sgn in (-1, 1):
        for r, wd in ((3, 1), (4, 2), (5, 2), (6, 1)):
            for k in range(wd):
                blend(img, [y + r], [cx + sgn * (half + 3 + k)], c("#b9cfdd"), .9)
                blend(img, [y + r], [cx + sgn * (half + 2 - k)], c("#b9cfdd"), .9)
    for deg in range(-180, 540, 15):
        px = (deg - head) * 1.05
        if abs(px) > half - 6:
            continue
        al = fade[int(round(px)) + half]
        lab = {0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW"}.get(deg % 360)
        if lab:
            text(img, lab, cx + px, y + 1, "#eef8fd" if len(lab) == 1 else "#9db7c9", align="center", alpha=al)
        else:
            blend(img, [y + 6, y + 7], [cx + int(px)] * 2, c("#9db7c9"), al * .8)
    fx = cx + int(np.clip((78 - head) * 1.05, -half + 10, half - 10))
    if t < 28.1:   # the fire he is looking for
        for r, wd in enumerate((0, 1, 2, 1, 0)):
            blend(img, [y + 2 + r] * (2 * wd + 1), fx + np.arange(-wd, wd + 1), c("#ffd65a"))
    if 10.4 < t < 18.8 or 23.7 < t < 26.6:
        q = dragon_at(t)
        dx = cx + int(np.clip((q[1] - W / 2) * .42, -half + 8, half - 8)) if q else cx
        for r, wd in enumerate((1, 2, 2, 2, 1)):
            blend(img, [y + 2 + r] * (2 * wd + 1), dx + np.arange(-wd, wd + 1), c("#e8413c"))


def enemy_bar(img, t):
    a = key(t, (10.9, 0.0), (11.3, 1.0), (17.8, 1.0), (18.4, 0.0))
    if a <= 0:
        return
    a = round(a * 4) / 4
    w = text(img, "SEGFAULT", 143, 18, "#f3dcd2", alpha=a)
    x0, wide = 143 + w + 6, 96
    blend(img, np.full(wide, 18), x0 + np.arange(wide), c("#b9a6a6"), a * .8)
    blend(img, np.full(wide, 24), x0 + np.arange(wide), c("#b9a6a6"), a * .8)
    for r in range(19, 24):
        blend(img, np.full(wide, r), x0 + np.arange(wide), c("#170a16"), a * .75)
    full = int(wide * .985) - 2
    for r, col in ((20, "#e8574a"), (21, "#c23437"), (22, "#8c1f30")):
        blend(img, np.full(full, r), x0 + 1 + np.arange(full), c(col), a)


NOTES = [(1.7, 6.3, "◇", "FIND A WARM FIRE"), (19.9, 28.2, "◇", "LIGHT THE CAMPFIRE"), (28.2, 30.6, "◆", "LIGHT THE CAMPFIRE"),
         (31.0, 34.7, "◆", "NEW FOLLOWER: SEGFAULT")]


def notes(img, t):
    for a, b, mark, s in NOTES:
        if a <= t < b:
            quick = mark == "◆" and s.startswith("LIGHT")
            k = min(1, 1 if quick else (t - a) / .5, (b - t) / .5 if s != "LIGHT THE CAMPFIRE" or mark == "◆" else 1)
            gold = mark == "◆"
            text(img, mark, 9, 7, "#ffd65a" if gold else "#cfe2ee", alpha=k)
            text(img, s, 20, 7, "#fff0c0" if gold and t - a < .6 else "#e6f2fb", alpha=k)


NAME = ("ALPEREN KÖROĞLU", 28, 850, 2)


def name(img, t):
    m, caps = snow_caps(*NAME)
    x, y = (W - m.shape[1]) // 2, 30
    warm = .30 * min(1.0, fire_power(t)) if t > LIT else 0
    g = ((t + 1.2) % 7.2) / 1.5
    forged(img, m, x, y, glint=g * (m.shape[1] + 60) - 30 if g < 1 else None, warm=warm, glow="#4f9fd0")
    # snow lies on the letters until the Shout knocks it off, then gathers again
    amount = key(t, (0, .95), (DAH + .05, 1.0), (DAH + .25, 0.0), (17.5, 0.0), (T, .95))
    keep = caps[caps[:, 2] < amount]
    if len(keep):
        k = np.minimum((keep[:, 2] * 3).astype(int), 0)
        blend(img, keep[:, 0] + y - 1, keep[:, 1] + x, c("#f4fcff"))
    if DAH < t < DAH + 2.2:
        rng = np.random.default_rng(3)
        age = t - DAH - .05 - rng.random(len(caps)) * .35
        ok = age > 0
        age = np.maximum(age, 0)
        yy = caps[:, 0] + y + 62 * age ** 1.7 + 5 * age
        xx = caps[:, 1] + x + rng.normal(4, 5, len(caps)) * age
        ok &= yy < GD - 20
        blend(img, yy[ok], xx[ok], c("#e6f5fa"), .9)
    # the line beneath: a diamond with two fading rules
    ly, half = y + m.shape[0] + 5, 112
    xs = np.arange(8, half)
    fade = np.round((1 - xs / half) ** .7 * 5) / 5
    for sgn in (-1, 1):
        blend(img, np.full(xs.shape, ly + 1), W // 2 + sgn * xs, c("#050914"), fade * .7)
        blend(img, np.full(xs.shape, ly), W // 2 + sgn * xs, c("#a9cbe0"), fade)
        blend(img, [ly - 1, ly, ly, ly, ly + 1], W // 2 + sgn * np.array([14, 13, 14, 15, 14]), c("#dff1fa"))
    for r, wd in enumerate((0, 1, 2, 3, 2, 1, 0)):
        blend(img, [ly - 3 + r] * (2 * wd + 1), W // 2 + np.arange(-wd, wd + 1), c("#f4fcff" if r < 4 else "#98c4de"))
    slot = T / len(PHRASES)
    i = int(t / slot) % len(PHRASES)
    u = t - i * slot
    a = min(1, (slot - u) / .45)
    text(img, PHRASES[i], W // 2, ly + 7, "#ffe3a0" if i == 2 else "#eaf6fc", align="center", alpha=a, reveal=min(1.0, u / 1.0))


def words(img, t):
    for s, t0, size, x, y, end in (("FUS", FUS, 21, 84, 132, 10.2), ("RO", RO, 26, 136, 124, 10.3), ("DAH!", DAH, 44, 178, 100, 10.9)):
        if t0 <= t < end:
            m = big_word(s, size)
            a = min(1.0, (end - t) / .5)
            a = round(a * 4) / 4
            j = np.random.default_rng(int(t * FPS)).integers(-1, 2, 2) if s == "DAH!" and t < DAH + .6 else (0, 0)
            rise = int((t - t0) * 5)
            forged(img, m, x + int(j[0]), y - rise + int(j[1]), alpha=a, glow="#66c8ff",
                   glint=(t - t0) * 260 if t - t0 < .5 else None)


@lru_cache(None)
def big_word(s, size):
    return cinzel_mask(s, size, 900, 2)


def ripple(img, t, t0, centre, speed, life, toward, strength=5.0, cone=1.15, colour="#c8ecfb"):
    """A front of pressure: it bends the picture and leaves pale arcs."""
    age = t - t0
    if not 0 <= age < life:
        return
    dx, dy = X - centre[0], (Y - centre[1]) * 1.15
    d = np.sqrt(dx ** 2 + dy ** 2)
    ang = np.abs((np.arctan2(-dy, dx) - toward + np.pi) % (2 * np.pi) - np.pi)
    side = np.clip((cone - ang) / .35, 0, 1)
    r = 8 + speed * age
    k = 1 - age / life
    band = np.clip(1 - np.abs(d - r) / 11, 0, 1) * side * k
    push = np.round(band * strength).astype(int)
    sx = np.clip(X - np.round(push * dx / np.maximum(d, 1)).astype(int), 0, W - 1)
    sy = np.clip(Y - np.round(push * dy / np.maximum(d, 1)).astype(int), 0, H - 1)
    img[:] = img[sy, sx]
    for off, al in ((0, .75), (-5, .45), (-10, .25)):
        line = (np.abs(d - r - off) < .8 + .5 * (off == 0)) & (side * (.45 + .55 * k) > bayer(H, W))
        img[line] = img[line] * (1 - al * k) + c(colour) * al * k


# --- one picture ------------------------------------------------------------------------------

def frame(t):
    t = t % T
    u = t / T
    calm = np.floor(t * FPS / 5 + .01) * 5 / FPS / T        # stars and mist move more slowly than the story
    img = S.sky().copy()
    S.draw_stars(img, calm)
    S.aurora(img, u)                                        # the northern lights flow with every picture
    S.draw_moons(img)
    far_dragon(img, t)
    mask, land, tone = S.land()
    img[mask] = land[mask]
    S.mist(img, calm)
    snowfall(img, u, kinds=(0,))

    wx, wp = warrior_x(t), warrior_at(t)
    wx = float(wx)
    dr = dragon_at(t)
    fp, tp = fire_power(t), torch_power(t)
    fl = flicker(t)
    tip = K.torch_tip(wp) if tp > 0 else None

    # marks in the snow
    for i, (sx, far) in enumerate(STEPS):
        if t > .9 and sx < wx - 3:
            y = GK - 1 + (0 if far else 3)
            blend(img, [y] * 5, sx + np.arange(5), c("#243c62"), .8)
            blend(img, [y + 1] * 4, sx + 1 + np.arange(4), c("#6d9cc0"), .8)

    lights = []
    if tp > 0:
        lights.append((wx + tip[0], GK - 2, 62 * fl, .85 * tp))
    if fp > 0:
        lights.append((FIRE_X, GF, 118 * fl * (.6 + .4 * fp), 1.0 * min(1.25, fp)))
    if 27.85 < t < 28.8:
        lights.append((FIRE_X + 20, GF, 90, .8))
    spark = max([0] + [1 - (t - t0) / .12 for t0 in TAPS if 0 <= t - t0 < .12])
    if spark:
        lights.append((FIRE_X - 8, GF, 30, .7 * spark))

    if dr:
        high = np.clip((GD - dr[2]) / 130, 0, 1)
        shadow(img, dr[1] + 4 - 30 * high * (t < 20), GD + 3, 96 - 42 * high, 9 - 4 * high, .55 - .33 * high)
    shadow(img, wx - 2, GK + 1, 15, 4, .5)
    if lights:
        warm_ground(img, tone, lights, None)

    storm = max(key(t, (34.3, 0.0), (35.7, 1.0)), key(t, (0.0, 1.0), (.25, .95), (1.7, 0.0)))
    if not storm:
        name(img, t)          # up in the sky, so the dragon can pass in front of it

    fires_d, fires_w = [], []
    if fp > 0:
        fires_d.append(((FIRE_X, 15, 34), 92 * fl, 1.75 * fp))
        fires_w.append(((FIRE_X, 9, 5), 52 * fl, 1.65 * fp))
    if tp > 0:
        fires_d.append(((wx + tip[0], tip[1], 34), 38 * fl, 1.0 * tp))
        fires_w.append(((wx + tip[0] + 3, tip[1] + 2, 9), 13 * fl, 1.45 * tp))
    if 27.85 < t < 28.8:
        fires_d.append(((FIRE_X + 16, 18, 24), 40, 1.3))
        fires_w.append(((FIRE_X + 10, 16, 5), 40, 1.0))
    if spark:
        fires_w.append(((FIRE_X - 12, 11, 8), 14, 1.2 * spark))

    if dr:
        p, dx, dy = dr
        loc = [((q[0][0] - dx, q[0][1] - (GD - dy) , q[0][2]), q[1], q[2]) for q in fires_d]
        m, rgb, _ = D.draw(p, dx, dy, W, H, loc)
        proud = key(t, (11.2, 0.0), (13.4, 1.0), (28.6, 1.0), (30.4, 0.0))
        if proud > 0:
            halo(img, m, round(proud * 5) / 5)
        img[m] = rgb[m]
        if p["eye"] > .5:                                   # the eye burns a cold blue
            e = D.anchor(p, 8, 3, 5)
            ex, ey = dx + e[0], dy - e[1] * np.cos(.17) + e[2] * np.sin(.17)
            blend(img, [ey, ey, ey - 1, ey + 1], [ex - 2, ex + 2, ex, ex], c("#38d0ff"), .35)
    glitter(img, t)

    firepit(img, t, fp, fl)

    loc = [((q[0][0] - wx, q[0][1], q[0][2]), q[1], q[2]) for q in fires_w]
    m, rgb, _ = K.draw(wp, wx, GK, W, H, loc)
    img[m] = rgb[m]
    burning_eyes(img, m, rgb, wp, wx, t)
    if tp > 0:
        flame(img, wx + tip[0], GK - tip[1] + 3, 5.4, 11, t, 5, lean=-.32 if t < 6.4 else -.14, power=tp)
        embers(img, t, wx + tip[0], GK - tip[1] - 6, 2, 22, 9, 2)

    effects(img, t, dr, wx, wp, tip)
    snowfall(img, u, kinds=(1, 2))
    ripple(img, t, FUS, (wx + 14, GK - 34), 210, .5, .05, 2.5, .9)
    ripple(img, t, RO, (wx + 14, GK - 34), 230, .55, .05, 3.5, .95)
    ripple(img, t, DAH, (wx + 14, GK - 34), 330, 1.05, .08, 8.0, 1.2)
    ripple(img, t, DAH + .16, (wx + 14, GK - 34), 300, .9, .08, 4.0, 1.1)
    if dr and ROAR <= t < 15.3:
        mouth = D.anchor(dr[0], 26)
        for k in range(5):
            ripple(img, t, ROAR + .05 + k * .32, (dr[1] + mouth[0], dr[2] - mouth[1]), 190, .8, np.pi - .15, 4.0, 1.5, "#d9d2ee")
    words(img, t)
    if storm:
        blizzard(img, t, storm)
        name(img, t)
    jolt = 0
    for a, b, k in ((DAH, DAH + .5, 2.4), (ROAR, 15.0, 1.3), (LANDS, LANDS + .35, 2.6)):
        if a <= t < b:
            jolt = k * (1 - .6 * (t - a) / (b - a))
    if jolt:
        r = np.random.default_rng(int(t * FPS) + 5)
        dy, dx = np.round(r.uniform(-jolt, jolt, 2)).astype(int)
        img = np.roll(img, (dy, dx), (0, 1))
        if dy > 0:
            img[:dy] = img[dy]
        if dy < 0:
            img[dy:] = img[dy - 1]
        if dx > 0:
            img[:, :dx] = img[:, dx:dx + 1]
        if dx < 0:
            img[:, dx:] = img[:, dx - 1:dx]
    compass(img, t)
    enemy_bar(img, t)
    notes(img, t)
    return border(img)


def border(img):
    """Cut corners and a thin carved edge."""
    img[[0, -1]] = c("#2a4668")
    img[:, [0, -1]] = c("#2a4668")
    img[[1, -2], 1:-1] = img[[1, -2], 1:-1] * .45 + c("#0a1226") * .55
    img[1:-1, [1, -2]] = img[1:-1, [1, -2]] * .45 + c("#0a1226") * .55
    return img


LOG = ramp("#170f22 #33202f #573a3c #83604f #ab8a6c")
LOG_HOT = ramp("#2a0f20 #6a1f28 #b8432a #f08a34 #ffd070")


def firepit(img, t, fp, fl):
    cx, y = FIRE_X, GF
    if fp > 0:
        flame(img, cx, y - 2, 13.5, 33 * fl, t, 2, lean=-.05, power=min(1.0, fp))
        flame(img, cx - 5, y - 1, 7, 19, t + 3, 7, lean=-.02, power=min(1.0, fp))
        flame(img, cx + 5, y - 1, 7, 17, t + 9, 9, lean=-.03, power=min(1.0, fp))
    for x0, y0, x1, y1 in ((-12, 0, 7, -9), (12, 0, -7, -9), (-4, 1, 1, -10), (-13, 1, 13, 1)):
        n = 40
        for q in np.linspace(0, 1, n):
            px, py = lerp(x0, x1, q), lerp(y0, y1, q)
            for r in range(3):
                hot = fp > 0 and np.sin(q * 23 + x0 + t * 3) > .2 and abs(q - .5) < .42
                tone = 3 - r + (1 if fp > 0 else 0)
                col = (LOG_HOT if hot else LOG)[int(np.clip(tone + (1 if r == 0 else 0), 0, 4))]
                if q < .05 or q > .95:
                    col = c("#c9a27a") if fp > 0 else c("#8b7a7c")
                if r == 0 and t < 21.7 and np.sin(q * 17 + x0 * 3) > -.55:
                    col = c("#dcf0f7")
                    blend(img, [y + py - 2], [cx + px], c("#f4fcff"), .9 if np.sin(q * 17 + x0 * 3) > .1 else 0)
                blend(img, [y + py + r - 1], [cx + px], col)
    stones = ramp("#121a34 #2b3c5e #4d6687 #7c98b2")
    warm = ramp("#2a1830 #6d3f42 #c07a4e #ffc67c")
    for sx, r in ((-16, 3), (-10, 3), (-3, 4), (4, 3), (11, 4), (17, 3)):
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        on = (xx / (r + .3)) ** 2 + (yy / (r * .75)) ** 2 <= 1
        toward = -np.sign(sx) * xx / r
        v = 1.6 - yy / r * 1.1 + (toward * .9 if fp > 0 else xx / r * .6)
        pal = warm if fp > 0 else stones
        blend(img, y + 3 + yy[on], cx + sx + xx[on], pal[np.clip(v[on], 0, 3).astype(int)])
        if t < LIT:
            cap = on & (yy <= -r * .75 + 1)
            blend(img, y + 3 + yy[cap] - 1, cx + sx + xx[cap], c("#dcf0f7"))
    if t >= LIT:
        embers(img, t, cx, y - 16, 8, 74, 3, 7)


def lost_torch(img, t):
    """The Shout tears the torch out of his hand; it stays stuck in the snow."""
    if t < DAH + .12:
        return
    q = min(1.0, (t - DAH - .12) / .85)
    x, y = lerp(126, 152, q), lerp(GK - 24, GK - 2, q) - 34 * np.sin(q * np.pi)
    a = lerp(1.35, 1.35 + 2 * np.pi * 2 - .45, q)
    for k in np.linspace(-1, 9, 30):
        px, py = x + np.cos(a) * k, y - np.sin(a) * k
        if q >= 1 and py > GK - 1:
            continue
        col = c("#15101f") if k > 6.4 else c("#7c5950")
        blend(img, [py, py], [px, px + 1], np.array([col, col * .6]))
    if q >= 1:
        blend(img, [GK - 1] * 5, x - 2 + np.arange(5), c("#b0d3e5"))


def effects(img, t, dr, wx, wp, tip):
    ice = SNOWY
    lost_torch(img, t)
    # breath in the cold
    if dr and (t < 10.3 or t > 30.7):
        n = D.anchor(dr[0], 27, 2)
        b = (t % 3.0) / 3.0
        if .30 < b < .95:
            q = (b - .30) / .65
            puff(img, dr[1] + n[0] - 4 - q * 15, dr[2] - n[1] - 1 - q * 8, 2.2 + q * 5.5, .55 * (1 - q), "#cfe3ee" if t < LIT else "#e6c4a4")
        hd = D.anchor(dr[0], 0, 12)
        for k in range(3):   # and three sleepy letters
            q = ((t / 3.0 + k / 3) % 1)
            if 2.0 < t < 10 or t > 31.6:
                x, y = dr[1] + hd[0] + 6 + 14 * q + 2 * np.sin(q * 9), dr[2] - hd[1] - 8 - 30 * q
                m = text_mask("Z") if q > .4 else np.array([[1, 1, 1], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 1]], bool)
                ys, xs = np.nonzero(m)
                blend(img, ys + int(y) + 1, xs + int(x) + 1, c("#0a1226"), .5)
                blend(img, ys + int(y), xs + int(x), c("#d8eef8"), 1.0 if q < .7 else .5)
    if t < 8 or 19 < t < 26 or t > 30:
        b = ((t + .9) % 2.4) / 2.4
        if b < .5:
            head = wp["head"]
            puff(img, wx + head[0] + 9 + b * 9, GK - head[1] + 3 - b * 5, 1.4 + b * 3.4, .5 * (1 - b * 1.8), "#cfe3ee")
    if 6.7 <= t < 7.7:
        stamp(img, "!", int(wx + 1), int(GK - 62 - 3 * np.exp(-(t - 6.7) * 9) * np.cos((t - 6.7) * 22)), scale=2)
    # the Shout blows the snow off the hill
    burst(img, t, DAH + .10, 130, (FIRE_X + 8, GD - 8), 190, .35, .42, 1.6, ice, 11, 60, 1.7, 2, (26, 6))
    burst(img, t, DAH + .22, 300, (292, GD - 26), 150, .75, .55, 2.0, ice, 12, 78, 1.5, 2, (82, 11))
    burst(img, t, DAH + .30, 170, (330, GD - 26), 110, 1.2, .6, 2.3, ice, 13, 66, 1.4, 1, (60, 10))
    burst(img, t, DAH + .05, 14, (wx + 14, GK - 42), 60, .5, .6, .7, FIRE[::-1], 14, 60, 1.0)
    if tip is None and DAH + .1 < t < DAH + 1.6:
        q = (t - DAH - .1) / 1.5
        puff(img, wx - 2 + q * 16, GK - 34 - q * 24, 2 + q * 5, .4 * (1 - q), "#8b8ea6")
    burst(img, t, 11.3, 90, (250, GD - 48), 70, 2.0, 1.2, 1.4, ice, 15, 90, 1.2, 1, (42, 14))
    for k in range(4):
        burst(img, t, ROAR + .1 + k * .35, 46, (190, GD - 4), 150, np.pi - .12, .28, .9, ice, 20 + k, 0, 1.2, 1, (60, 9))
    for k, t0 in enumerate((15.75, 16.35, 16.95)):   # wing beats raise the snow
        burst(img, t, t0, 190 - 40 * k, (285 - 22 * k, GD + 2), 170, np.pi * .94, .5, 1.3, ice, 30 + k, 40, 1.6, 2, (70, 5))
        burst(img, t, t0, 110 - 30 * k, (305 - 22 * k, GD + 2), 150, .15, .5, 1.3, ice, 40 + k, 40, 1.6, 2, (60, 5))
    # flint and steel: sparks, a wisp of smoke, no fire
    for k, t0 in enumerate(TAPS):
        burst(img, t, t0, 13, (wx + 17, GK - 13), 62, -.2, .8, .42, FIRE[[5, 4, 3, 2]], 60 + k, 150, .8)
        if .1 < t - t0 < 1.3 and k in (2, 5):
            q = (t - t0 - .1) / 1.2
            puff(img, FIRE_X - 4 - q * 5, GF - 9 - q * 20, 1.6 + q * 4, .42 * (1 - q), "#8b8ea6")
    burst(img, t, LANDS, 240, (DRAGON_X - 6, GD + 2), 180, np.pi * .92, .42, 1.3, ice, 50, 46, 1.7, 2, (62, 5))
    burst(img, t, LANDS, 180, (DRAGON_X + 10, GD + 2), 160, .22, .45, 1.3, ice, 51, 46, 1.7, 2, (62, 5))
    # a small, careful breath of fire
    if dr and 27.85 <= t < 28.85:
        a = D.anchor(dr[0], 25, -3)
        sx, sy = dr[1] + a[0], dr[2] - a[1]
        rng = np.random.default_rng(int(t * FPS) + 900)
        s = rng.random(420)
        s = s[(s < (t - 27.8) / .22) & (s > (t - 28.6) / .22)]
        wide = 1.2 + 7.5 * s ** 1.3
        px = lerp(sx, FIRE_X + 3, s) + rng.normal(0, 1, len(s)) * wide * .55
        py = lerp(sy, GF - 7, s ** 1.12) + rng.normal(0, 1, len(s)) * wide * .55
        core = np.abs(rng.normal(0, .45, len(s))) + s * .55
        col = FIRE[np.clip(5 - np.floor(core * 3.6), 0, 5).astype(int)]
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            blend(img, py + dy, px + dx, col)
    burst(img, t, LIT, 70, (FIRE_X, GF - 8), 95, 1.57, .75, 1.3, FIRE[[5, 4, 4, 3, 2, 1]], 70, 26, 1.3, 2, (5, 3))


# --- output -----------------------------------------------------------------------------------

def shot(i):
    return np.clip(np.round(frame(i / FPS)), 0, 255).astype(np.uint8)


def main():
    if len(sys.argv) > 1 and sys.argv[1] != "all":
        out = Path(sys.argv[1])
        ts = [float(a) for a in sys.argv[2:]]
        with Pool(min(12, len(ts))) as pool:
            pics = pool.map(shot, [round(t * FPS) for t in ts])
        cols = 1 if len(pics) == 1 else 2
        rows = -(-len(pics) // cols)
        sheet = np.zeros((rows * (H + 4), cols * (W + 4), 3), np.uint8)
        for k, p in enumerate(pics):
            r, q = divmod(k, cols)
            sheet[r * (H + 4):r * (H + 4) + H, q * (W + 4):q * (W + 4) + W] = p
        save(sheet, out, 3 if len(pics) == 1 else 2)
        return
    with Pool(12) as pool:
        pics = np.stack(pool.map(shot, range(N), chunksize=4))
    (ROOT / "build").mkdir(exist_ok=True)
    np.save(ROOT / "build" / "header.npy", pics)
    print(pics.shape)


if __name__ == "__main__":
    main()
