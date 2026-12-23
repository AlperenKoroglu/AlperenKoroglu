"""assets/sheet.webp: the character and his inventory. He takes up whichever language is chosen.

    python tools/sheet.py out.png 1 4.9      single moments to check
"""
import sys
from functools import lru_cache

import numpy as np

import dragon as D
import items as I
import knight as N_
from engine import (DETAIL, H, W, Cloud, bayer, c, cinzel_mask, fbm, lerp, noise, ramp, ridged, rot_y, rot_z, shift, smooth, text,
                    text_mask, tones, unit)
from fx import FIRE, blend, flame, forged, puff

FPS, LONG = 12, 4.0                       # pictures a second, seconds per item
T = LONG * 5
N = int(T * FPS)
STILL = int(FPS * (LONG * 2 + 1.5))       # the lute
LEAST = 26
Y, X = np.mgrid[0:H, 0:W]
V = I.V

ITEMS = [("C", "IRON DAGGER", "SMALL, SHARP, AND IT TRUSTS YOU COMPLETELY"),
         ("C++", "DOUBLE-BITTED AXE", "CUTS BOTH WAYS"),
         ("C#", "LUTE", "TUNED A HALF STEP ABOVE C"),
         ("JAVA", "MUG OF DARK BREW", "RESTORES STAMINA, ONCE IT HAS WARMED UP"),
         ("PYTHON", "SERPENT STAFF", "BITES WHEN YOU MISCOUNT THE SPACES")]
ACCENT = ["#8fd3ff", "#ff8a6a", "#c6a4ff", "#ffc06a", "#ffe066"]    # the light each item brings with it
STATS = [("CLASS", "COMPUTER ENGINEERING STUDENT"), ("ALIGNMENT", "CHAOTIC CURIOUS"),
         ("TRAIT", "LIKES TO KNOW WHY THINGS WORK,"), ("", "FROM THE CHIP UP")]

PX0, PY0, PX1, PY1 = 14, 14, 154, 230      # the portrait
EX, EY, K = 77, 112, 1.12                  # where his eyes are, and his size
RX, SLOT, GAP, SY = 174, 42, 6, 110        # the page on the right
WIDE = 5 * SLOT + 4 * GAP


BOWL = (143, 158)                          # the fire bowl


# --- the hall behind him ------------------------------------------------------------------------

@lru_cache(None)
def hall():
    stone = ramp("#05070f #0a0f1c #11192c #1a2640 #263756 #37506f")
    row = np.floor((Y - PY0) / 13)
    col = np.floor((X - PX0 + (row % 2) * 12) / 24)
    fx, fy = (X - PX0 + (row % 2) * 12) % 24, (Y - PY0) % 13
    v = .30 + .20 * (noise(col * 3.1, row * 5.7, 4) - .5) + .24 * (fbm(X / 8, Y / 8, 3, 6) - .5)
    v = np.where((fx < 1) | (fy < 1), v - .20, v + .06 * (fy < 2) + .05 * (fx < 2))
    # a pointed arch opens on the night outside
    ax, ay, w = 50, 116, 33
    dx = np.abs(X - ax)
    top = ay - 78 + (dx / w) ** 1.6 * 34
    inside = (dx < w) & (Y > top) & (Y < 178)
    rim = (dx < w + 6) & (Y > top - 7) & (Y < 178) & ~inside
    v = np.where(rim, .50 + .22 * ((np.floor((Y + dx * .5) / 9) % 2) - .5) - .25 * ((Y + dx * .5) % 9 < 1) + .10 * (X < ax), v)
    img = tones(stone, v * (1.12 - .40 * ((Y - 90) / 120.0) ** 2), .6)
    night = tones(ramp("#070b1c #0b1430 #122045 #1b325c #2a4d76"), .15 + .7 * (Y - 40) / 140, .8)
    veil = np.exp(-((Y - 92 - 9 * np.sin(X / 9.0) - 7 * noise(X / 7, 0 * Y, 3)) / 17.0) ** 2) * (.4 + .6 * noise(X / 3.0, 0 * X, 8))
    lev = np.clip(np.floor(veil * 4 + bayer(H, W) * .9), 0, 4) / 4 * .62
    night = night * (1 - lev[..., None]) + c("#3fb183") * lev[..., None]
    hill = 142 - 16 * ridged(X / 30, 0 * X, 3, 5)
    night = np.where((Y > hill)[..., None], tones(ramp("#1b2f50 #2c4a70 #4f7898"), (Y - hill) / 60 * -1 + .75, .7), night)
    img[inside] = night[inside]
    rng = np.random.default_rng(6)
    for _ in range(26):
        x, y = int(rng.integers(ax - w, ax + w)), int(rng.integers(44, 100))
        if inside[y, x]:
            img[y, x] = c(rng.choice(["#6f9cc4", "#cfe6f5"]))
    # hearth light from the lower right
    warm = np.clip(1.12 - np.sqrt((X - BOWL[0]) ** 2 + ((Y - BOWL[1] + 14) * .86) ** 2) / 92, 0, 1)
    lev = (np.floor(warm * 6 + bayer(H, W) * .95) / 6)[..., None]
    return img * (1 + lev * V(1.7, .55, .05)) + lev * V(46, 15, 1)


def brazier(img, t, clip):
    x0, y0 = BOWL
    iron = ramp("#0b0a12 #1d1a26 #3a2f38 #6b4636 #b06a35 #f0b060")
    tmp = img.copy()
    for y in range(y0, PY1):
        k = y - y0
        w = 10.5 * np.sqrt(max(0, 1 - (k / 11.0) ** 2)) if k < 10 else 1.6
        if k in (0, 1):
            w = 12
        xs = np.arange(int(np.ceil(x0 - w)), int(x0 + w) + 1)
        tone = 3.2 - np.abs(xs - x0) / max(w, 1) * 1.6 - k * .10 + (1.6 if k == 0 else 0)
        blend(tmp, np.full(xs.shape, y), xs, iron[np.clip(np.round(tone), 0, 5).astype(int)])
    flame(tmp, x0, y0 - 1, 11, 34, t, 5)
    flame(tmp, x0 - 5, y0 - 1, 6, 19, t + 3, 9)
    flame(tmp, x0 + 5, y0 - 1, 6, 22, t + 7, 12)
    img[clip] = tmp[clip]


HEAD = dict(k=1.62, x=126, y=50)


@lru_cache(None)
def neck_cloud(blink):
    before, DETAIL[0] = DETAIL[0], 1.75
    p = D.pose([(150, -120, -60), (140, -110, -60), (130, -95, -55), (118, -78, -48), (100, -60, -40), (82, -42, -32), (62, -24, -24),
                (44, -10, -16), (28, -1, -10), (15, 2, -5), (6, 2, -2), (0, 0, 0)],
               (-.80, -.30, .52), D.wing_folded(), D.wing_folded(), D.STAND, jaw=.03, eye=0.0 if blink else 1.0, yaw=0.0)
    cl = D.build(p, bust=True)
    DETAIL[0] = before
    q = [np.concatenate([np.asarray(z[k]) for z in cl.parts]) for k in range(5)]
    sel = q[1][:, 2] > -.35
    return p, tuple(z[sel] for z in q)


def segfault(img, t, clip, fl):
    """The white dragon has followed him indoors and looks over his shoulder."""
    blink = any(abs((t % T) - b) < .13 for b in (3.4, 9.1, 9.5, 15.2))
    p, (P, n, m, tn, d) = neck_cloud(blink)
    sway = rot_z(.035 * np.sin(2 * np.pi * t / 5)) @ rot_y(.07 * np.sin(2 * np.pi * t / 10))
    cl = Cloud()
    cl.parts = [((P @ sway.T) * HEAD["k"], n @ sway.T, m, tn, d)]
    ox, oy = HEAD["x"], HEAD["y"] + 1.6 * np.sin(2 * np.pi * t / 4)
    mask, rgb, _ = cl.render(W, H, ox, oy, D.MATERIALS, [((-.30, .80, .50), .50)], [((17, -84, 46), 78 * fl, 1.25)], tilt=.05, ambient=.24,
                             rim=((-.8, .5, 0), .55), edge=6)
    sel = mask & clip
    img[sel] = rgb[sel] * .90 + c("#0c1730") * .10
    f, up, side = D.head_frame(p)
    nose = sway @ ((f * 27 + up * 1 + side * 2) * HEAD["k"])
    b = (t % 4.0) / 4.0
    if .35 < b < .9:
        q = (b - .35) / .55
        tmp = img.copy()
        puff(tmp, ox + nose[0] - 3 - 13 * q, oy - nose[1] + 1 + 6 * q, 2.5 + 7 * q, .50 * (1 - q), "#d9e6ee")
        img[clip] = tmp[clip]


# --- fire in his eyes ---------------------------------------------------------------------------

def burning(img, x, y, side, t, power, clip):
    """A streak of fire torn backwards from the corner of an eye."""
    n = int(120 * (0.8 + .5 * power))
    s = np.linspace(0, 1, n)
    long = 30 + 12 * power
    wig = (noise(s * 5.5 - t * 3.6, side * 3.0 + t * .5, 31) - .5) * 13 * s + (noise(s * 13 - t * 6.5, side * 5.0, 32) - .5) * 5 * s
    px = x + side * (2.5 + long * s)
    py = y - (1.0 + 7 * s + 13 * s ** 2 + wig)
    broken = noise(s * 9 - t * 4.2, side * 7.0 + t, 33)
    thick = (1.9 + power) * (1 - s) ** .9 * smooth(s, -.12, .16) + .35
    tmp = img.copy()
    for r in np.linspace(-1, 1, 9):
        live = (np.abs(r) * 1.0 < 1) & ((s < .42) | (broken > .30 + .42 * (s - .42)))
        heat = 5.4 - 3.4 * s - 2.6 * np.abs(r)
        blend(tmp, (py + r * thick)[live], px[live], FIRE[np.clip(heat[live], 0, 5).astype(int)], np.where(s[live] > .8, .75, 1.0))
    for i in range(7):                                                           # loose sparks
        rng = np.random.default_rng(i + 40 * (side > 0))
        life = rng.uniform(.6, 1.2)
        q = ((t + rng.random()) % life) / life
        blend(tmp, [y - 4 - (10 + 16 * rng.random()) * q - 3 * np.sin(q * 7 + i)], [x + side * (8 + 34 * q + 4 * rng.random())], FIRE[4 if q < .4 else 3 if q < .7 else 2])
    d = np.hypot(X - x, (Y - y) * 1.2)
    a = np.clip(np.floor(np.clip(1 - d / (9 + 5 * power), 0, 1) * 3 + bayer(H, W) * .9), 0, 3) / 3 * (.26 + .14 * power)
    tmp = tmp * (1 - a[..., None]) + c("#ff8a24") * a[..., None]
    img[clip] = tmp[clip]


NOTE = ["..#..", "..##.", "..#.#", "..#.#", "..#..", "###..", "###..", ".#..."]
SHARP = [".#..#.", ".#..#.", "######", ".#..#.", ".#..#.", "######", ".#..#.", ".#..#."]


def glyph(img, rows, x, y, col, a, clip):
    for r, row in enumerate(rows):
        for q, ch in enumerate(row):
            yy, xx = int(y) + r, int(x) + q
            if ch == "#" and 0 <= yy < H and 0 <= xx < W and clip[yy, xx]:
                img[yy, xx] = img[yy, xx] * (1 - a) + c(col) * a


def extras(img, i, u, t, info, clip):
    """Small wonders that belong to one item."""
    px = lambda q: (EX + q[0] * K, EY - q[1] * K)
    if info["ready"] < .6:
        return
    if i in (0, 1):                                                              # a gleam runs along the edge
        q = (u - (1.85 if i == 0 else 1.5)) / .45
        if 0 < q < 1:
            a, b = ((0, 0, 1), (0, 20, 1)) if i == 0 else ((13, 0, 0), (13, 21, 0))
            x, y = px(info["tip"](lerp(V(*a), V(*b), q)))
            r = 2 + 4 * np.sin(np.pi * q)
            for k in range(-int(r), int(r) + 1):
                blend(img, [y + k, y], [x, x + k], c("#ffffff"), 1 - abs(k) / (r + 1))
    if i == 2:
        for k in range(5):
            q = (u * .62 + k / 5) % 1
            x, y = px(info["tip"](V(6, 4, 8)))
            x, y = x - 34 + 12 * k + 5 * np.sin(q * 6 + k) - 12 * q, y - 4 - 74 * q
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1)):
                glyph(img, SHARP if k == 2 else NOTE, x + dx, y + dy, "#0a0814", .8 * min(1, 1.6 * (1 - q)), clip)
            glyph(img, SHARP if k == 2 else NOTE, x, y, "#ffe3a0" if k == 2 else "#eadbff", min(1, 1.6 * (1 - q)), clip)
    if i == 3:
        x, y = px(info["tip"](V(0, 11, 0)))
        tmp = img.copy()
        for k in range(3):
            q = (t * .55 + k / 3) % 1
            puff(tmp, x + 5 * np.sin(q * 6 + k * 2), y - 3 - 24 * q, 1.8 + 5 * q, .50 * (1 - q), "#dfe6ea")
        img[clip] = tmp[clip]
    if i == 4:
        x, y = px(info["tip"](V(0, 20.4, 0)))
        beat = .5 + .5 * np.sin(2 * np.pi * u * .9)
        d = np.hypot(X - x, Y - y)
        for col, reach, k in (("#5fb4ff", 26 + 5 * beat, .34), ("#ffe066", 15 + 4 * beat, .30)):
            a = np.clip(np.floor(np.clip(1 - d / reach, 0, 1) * 4 + bayer(H, W) * .9), 0, 4) / 4 * k
            a = np.where(clip, a, 0)[..., None]
            img[:] = img * (1 - a) + c(col) * a


def portrait(img, t, i, u):
    clip = (X >= PX0) & (X < PX1) & (Y >= PY0) & (Y < PY1)
    fl = 1 + .06 * np.sin(2 * np.pi * t * 1.6) + .05 * np.sin(2 * np.pi * t * 2.7)
    img[clip] = hall()[clip]
    segfault(img, t, clip, fl)
    brazier(img, t, clip)
    cl, info = N_.build(i, u, t, LONG)
    cl.parts = [(p * K, n, m, tn, d) for p, n, m, tn, d in cl.parts]
    flare = info["sip"] * smooth(u, 1.5, 2.1)
    lights = [((74, -36, 6), 70 * fl, 1.75), ((-13, 2, 26), 7, .55 + .5 * flare), ((13, 2, 26), 7, .55 + .5 * flare)]
    mask, rgb, _ = cl.render(W, H, EX, EY, N_.MATERIALS, [((-.42, .66, .62), .46)], lights, tilt=.05, ambient=.27,
                             rim=((-.9, .4, .05), 1.0), edge=3.2)
    sel = mask & clip
    # a pool of shadow keeps him apart from the hall
    for r in range(1, 4):
        ring = np.zeros_like(mask)
        for dy, dx in ((r, 0), (-r, 0), (0, r), (0, -r)):
            ring |= shift(mask, dy, dx)
        ring &= ~mask & clip
        img[ring] = img[ring] * (.72 + .07 * r)
    img[sel] = rgb[sel]
    for e, side in zip(info["eyes"], (-1, 1)):
        ex, ey = EX + e[0] * K, EY - e[1] * K
        if i == 3 and info["sip"] > .35 and flare < .15:
            continue                                                             # the mug is in the way of the fire
        burning(img, ex + side * 2, ey, side, t, .25 + .10 * np.sin(t * 3) + 1.0 * flare, clip)
        if info["sip"] > .35:
            continue
        for q in range(-4, 5):                                                   # the slit: dark steel, coal, white heat
            x_, y_ = int(round(ex + side * q)), int(round(ey - q * .42))
            blend(img, [y_ - 2, y_ + 2], [x_, x_], c("#1a0b10"), .85)
            h_ = 1 if abs(q) < 3 else 0
            blend(img, [y_ + d for d in range(-h_, h_ + 1)], [x_] * (2 * h_ + 1), FIRE[3 if q > -3 else 2])
            if -2 <= q <= 3:
                blend(img, [y_], [x_], c("#fff6cf"))
    extras(img, i, u, t, info, clip)
    for k in range(20):                                                          # embers from the hearth
        r = np.random.default_rng(k)
        life = T / int(r.integers(5, 9))
        age = ((t + r.random() * life) % life) / life
        x, y = BOWL[0] + 6 - r.uniform(0, 60) * age - 7 * np.sin(age * 9 + k), BOWL[1] - 8 - r.uniform(50, 135) * age
        if PX0 < x < PX1 - 1 and PY0 < y < PY1:
            blend(img, [y], [x], FIRE[4 if age < .4 else 3 if age < .7 else 2], 1 - .5 * (age > .8))


# --- carved frame -------------------------------------------------------------------------------

BONE = ramp("#0a1020 #1a2742 #30466a #54749a #8db0cc #d6eaf5")


@lru_cache(None)
def braid(n):
    """n pixels of a two-strand interlace, nine pixels wide: over, under, over, with a bead in every eye."""
    out = np.zeros((9, n, 3)) + BONE[0]
    x = np.arange(n)
    half = n / max(1, round(n / 14))                                             # one crossing to the next
    s = 3.0 * np.sin(np.pi * x / half)
    first = (np.floor(x / half + .5) % 2) == 0                                   # who lies on top at this crossing
    for turn in range(2):
        for sg in (1, -1):
            top = first if sg > 0 else ~first
            sel = top if turn else ~top
            for q, tone in ((-2, 0), (2, 0), (-1, 5), (0, 4), (1, 2)):
                y = np.clip(np.round(4 + sg * s + q), 0, 8).astype(int)
                out[y[sel], x[sel]] = BONE[tone]
    for k in range(int(round(n / half))):
        m = int(round((k + .5) * half))
        if m < n:
            out[4, max(0, m - 1):m + 1] = c("#dab46c")
    return out


def frame_box(img, x0, y0, x1, y1):
    o = 9
    img[y0 - o - 1:y1 + o + 1, x0 - o - 1:x0] = BONE[0]
    img[y0 - o - 1:y1 + o + 1, x1:x1 + o + 1] = BONE[0]
    img[y0 - o - 1:y0, x0 - o - 1:x1 + o + 1] = BONE[0]
    img[y1:y1 + o + 1, x0 - o - 1:x1 + o + 1] = BONE[0]
    h, w = braid(x1 - x0), braid(y1 - y0)
    img[y0 - o:y0, x0:x1], img[y1:y1 + o, x0:x1] = h, h[::-1]
    img[y0:y1, x0 - o:x0], img[y0:y1, x1:x1 + o] = w.transpose(1, 0, 2), w.transpose(1, 0, 2)[:, ::-1]
    for a, b, tone in ((y0 - 1, slice(x0 - 1, x1 + 1), 3), (y1, slice(x0 - 1, x1 + 1), 2)):
        img[a, b] = BONE[tone]
    img[y0 - 1:y1 + 1, x0 - 1], img[y0 - 1:y1 + 1, x1] = BONE[3], BONE[2]
    for cx, cy in ((x0 - 5, y0 - 5), (x1 + 4, y0 - 5), (x0 - 5, y1 + 4), (x1 + 4, y1 + 4)):   # bronze bosses
        yy, xx = np.mgrid[-6:7, -6:7]
        d = np.hypot(yy, xx)
        pal = ramp("#1c121c #4d3830 #7b5a3c #ae854c #dab46c #f8e0a6")
        for r, q in np.argwhere(d < 6.4):
            y, x, dd = cy + yy[r, q], cx + xx[r, q], d[r, q]
            if 0 <= y < H and 0 <= x < W:
                lit = 3 - (yy[r, q] + xx[r, q]) / 3.2
                img[y, x] = pal[0] if dd > 5.4 or 2.4 < dd < 3.3 else pal[int(np.clip(lit, 1, 5))]


# --- the page -----------------------------------------------------------------------------------

@lru_cache(None)
def page():
    v = .30 + .30 * (fbm(X / 40, Y / 26, 4, 31) - .5) + .10 * (fbm(X / 5, Y / 5, 2, 32) - .5) - .12 * ((X - 250) / 210.0) ** 2
    img = tones(ramp("#060a18 #0a1022 #0e172d #131f3a #192947"), v + .16, .7)
    # a faint knot pressed into the leather of the page
    for k in range(3):
        a = np.arctan2(Y - 122, X - 291)
        r = np.hypot(X - 291, (Y - 122) * 1.15)
        ring = np.abs(r - (88 + 12 * np.sin(a * 6 + k * 2 * np.pi / 3))) < 1.3
        img[ring] = img[ring] * .75 + c("#24385c") * .25
    frame_box(img, PX0, PY0, PX1, PY1)
    m = cinzel_mask("CHARACTER SHEET", 17, 800, 1)
    forged(img, m, RX + (WIDE - m.shape[1]) // 2, 12, glow="#3f7fb0")
    stats(img)
    return img


def rule(img, col):
    y, mid = 36, RX + WIDE // 2
    xs = np.arange(9, WIDE // 2)
    fade = np.round((1 - xs / (WIDE / 2)) ** .6 * 5) / 5
    for sg in (-1, 1):
        blend(img, np.full(xs.shape, y), mid + sg * xs, col, fade)
    for r, wd in enumerate((0, 1, 2, 3, 2, 1, 0)):
        blend(img, [y - 3 + r] * (2 * wd + 1), mid + np.arange(-wd, wd + 1), col * .35 + 255 * .65 if r < 4 else col)


def stats(img):
    y = 47
    for label, value in STATS:
        text(img, label, RX, y, "#7fa3c2")
        text(img, value, RX + 50, y, "#e9f4fb")
        y += 13 if label else 0
        y -= 2 if label == "TRAIT" else 0


def tint(i, t, u):
    """The page takes on the light of the chosen item, one colour melting into the next."""
    k = smooth(u, 0, .5)
    return c(ACCENT[i - 1]) * (1 - k) + c(ACCENT[i]) * k


def slot(img, i, on, col):
    x0, y0 = RX + i * (SLOT + GAP), SY
    yy, xx = np.mgrid[0:SLOT, 0:SLOT]
    d = np.hypot(xx - SLOT / 2, yy - SLOT / 2) / (SLOT * .62)
    if on:
        deep = np.array([c("#060a16"), col * .16 + c("#0a1020") * .5, col * .28 + c("#0a1020") * .5, col * .42 + c("#0a1020") * .4, col * .60])
        for r in range(1, 4):                                                    # a glow around the chosen slot
            a = (.34, .20, .10)[r - 1]
            for ys, xs_ in ((slice(y0 - r, y0 - r + 1), slice(x0 - r, x0 + SLOT + r)), (slice(y0 + SLOT - 1 + r, y0 + SLOT + r), slice(x0 - r, x0 + SLOT + r)),
                            (slice(y0 - r, y0 + SLOT + r), slice(x0 - r, x0 - r + 1)), (slice(y0 - r, y0 + SLOT + r), slice(x0 + SLOT - 1 + r, x0 + SLOT + r))):
                img[ys, xs_] = img[ys, xs_] * (1 - a) + col * a
    else:
        deep = ramp("#050914 #0a1121 #101b33 #182947 #243c62")
    img[y0:y0 + SLOT, x0:x0 + SLOT] = tones(deep, .95 - d, .9)
    edge = col * .8 + 255 * .2 if on else c("#3c5a80")
    img[y0, x0:x0 + SLOT] = img[y0 + SLOT - 1, x0:x0 + SLOT] = edge
    img[y0:y0 + SLOT, x0] = img[y0:y0 + SLOT, x0 + SLOT - 1] = edge
    for cy, cx in ((0, 0), (0, SLOT - 1), (SLOT - 1, 0), (SLOT - 1, SLOT - 1)):
        img[y0 + cy, x0 + cx] = c("#0a1022")
        img[y0 + cy + (1 if cy == 0 else -1), x0 + cx + (1 if cx == 0 else -1)] = edge
    return x0, y0


SLOT_LIGHT = [((-.45, .72, .62), .72)]


def lay(img, i, cx, cy, turn, lift, scale=(.86, .80, .74, .86, .74)):
    cl = Cloud()
    r = rot_y(turn)
    cl.parts = [((p @ r.T) * scale[i], n @ r.T, m, t, d) for p, n, m, t, d in I.leaning(i)]
    mask, rgb, _ = cl.render(60, 60, 30, 30 - lift, I.MATERIALS, SLOT_LIGHT, (), tilt=.42 if i == 3 else .20, ambient=.40, rim=((.9, .2, .1), .5), edge=2.2)
    ys, xs = np.nonzero(mask)
    img[ys + cy - 30, xs + cx - 30] = rgb[ys, xs]


def frame(t):
    t = t % T
    img = page().copy()
    i = int(t / LONG)
    u = t - i * LONG
    col = tint(i, t, u)
    rule(img, col)
    portrait(img, t, i, u)
    for k, (lang, _, _) in enumerate(ITEMS):
        on = k == i
        x0, y0 = slot(img, k, on, col)
        turn = .38 + (2 * np.pi * smooth(u, .2, LONG - .3) if on else 0)
        lay(img, k, x0 + SLOT // 2, y0 + SLOT // 2, turn, 1.5 * np.sin(np.pi * min(1, u / LONG)) if on else 0)
        text(img, lang, x0 + SLOT // 2, y0 + SLOT + 6, ACCENT[k] if on else "#a9bfd2", align="center")
    _, title, line = ITEMS[i]
    a = min(1, u / .3, (LONG - u) / .2)
    y = SY + SLOT + 22
    # the description plate
    img[y:y + 34, RX:RX + WIDE] = img[y:y + 34, RX:RX + WIDE] * .55 + c("#050914") * .45
    for yy, k in ((y, .85), (y + 33, .45)):
        xs = np.arange(WIDE)
        f = np.round(np.clip(np.minimum(xs, WIDE - 1 - xs) / 40, 0, 1) * 4) / 4 * k
        blend(img, np.full(WIDE, yy), RX + xs, col, f)
    text(img, "◆", RX + 8, y + 8, "#ffffff", alpha=a)
    img[y + 8:y + 15, RX + 8:RX + 15] = np.where((img[y + 8:y + 15, RX + 8:RX + 15].min(-1) > 200)[..., None], col, img[y + 8:y + 15, RX + 8:RX + 15])
    text(img, title, RX + 20, y + 8, ACCENT[i], alpha=a)
    text(img, line, RX + 20, y + 20, "#d3e2ed", alpha=a)
    text(img, "ALL ITEMS: BEGINNER TO INTERMEDIATE, LEVELLING UP", RX + WIDE // 2, y + 44, "#6f8dab", align="center")
    img[[0, -1]] = c("#2a4668")
    img[:, [0, -1]] = c("#2a4668")
    return img


def shot(i):
    return np.clip(np.round(frame(i / FPS)), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    from multiprocessing import Pool
    from PIL import Image
    ts = [round(float(a) * FPS) for a in sys.argv[2:]]
    with Pool(min(6, len(ts))) as pool:
        pics = np.vstack(pool.map(shot, ts))
    k = 3 if len(ts) < 3 else 2
    Image.fromarray(pics).resize((W * k, len(pics) * k), 0).save(sys.argv[1])
