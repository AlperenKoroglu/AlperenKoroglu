"""The little pixel-art engine behind the profile pictures (numpy + Pillow only).

Everything is drawn on a real 420-pixel-wide grid. Characters are modelled as dense clouds of
surface points; `Cloud.render` turns them into pixels with a depth buffer, picks one tone of a
hand-made colour ramp per pixel, and adds outlines, so light can move over them like in a game.
"""
import os
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # frames already run in parallel
    os.environ.setdefault(_k, "1")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 420, 244

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32


def bayer(h, w, oy=0, ox=0):
    return BAYER[(np.arange(h)[:, None] + oy) % 4, (np.arange(w)[None] + ox) % 4]


def c(hexa):
    return np.array([int(hexa[i:i + 2], 16) for i in (1, 3, 5)], float)


def ramp(text):
    return np.array([c(h) for h in text.split()])


def smooth(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# --- noise ------------------------------------------------------------------------------------

def _hash(ix, iy, seed):
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 0xFFFFFF


def noise(x, y, seed=0):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * fx * (fx * (fx * 6 - 15) + 10), fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    d, e = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy


def fbm(x, y, octaves=4, seed=0, gain=0.5):
    total, amp, norm = 0, 1, 0
    for i in range(octaves):
        total = total + amp * noise(x * 2 ** i, y * 2 ** i, seed + i * 17)
        norm += amp
        amp *= gain
    return total / norm


def ridged(x, y, octaves=4, seed=0, gain=0.5):
    total, amp, norm = 0, 1, 0
    for i in range(octaves):
        n = 1 - np.abs(2 * noise(x * 2 ** i, y * 2 ** i, seed + i * 31) - 1)
        total = total + amp * n * n
        norm += amp
        amp *= gain
    return total / norm


# --- small raster helpers ---------------------------------------------------------------------

def shift(a, dy, dx, fill=0):
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def grow(mask):
    return mask | shift(mask, 1, 0) | shift(mask, -1, 0) | shift(mask, 0, 1) | shift(mask, 0, -1)


def tones(colours, value, dither=0.0, oy=0, ox=0):
    """Pick a tone of a ramp for value 0..1, with optional ordered dithering between tones."""
    n = len(colours)
    v = np.clip(value, 0, 0.9999) * n
    if dither:
        v = v + (bayer(*v.shape, oy, ox) - 0.5) * dither
    return colours[np.clip(np.floor(v), 0, n - 1).astype(int)]


def put(img, mask, colour):
    img[mask] = colour if np.ndim(colour) == 1 else colour[mask]


def save(img, path, scale=3):
    a = np.clip(img, 0, 255).astype(np.uint8)
    Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST).save(path)


# --- letters ----------------------------------------------------------------------------------
# A condensed all-caps face for the interface, 7 pixels high, drawn for this profile.

_GLYPHS = """
A .##. #..# #..# #### #..# #..# #..#
B ###. #..# #..# ###. #..# #..# ###.
C .##. #..# #... #... #... #..# .##.
D ###. #..# #..# #..# #..# #..# ###.
E ### #.. #.. ##. #.. #.. ###
F ### #.. #.. ##. #.. #.. #..
G .##. #..# #... #.## #..# #..# .###
H #..# #..# #..# #### #..# #..# #..#
I # # # # # # #
J ..# ..# ..# ..# ..# #.# .#.
K #..# #..# #.#. ##.. #.#. #..# #..#
L #.. #.. #.. #.. #.. #.. ###
M #...# ##.## #.#.# #.#.# #...# #...# #...#
N #..# ##.# ##.# #.## #.## #..# #..#
O .##. #..# #..# #..# #..# #..# .##.
P ###. #..# #..# ###. #... #... #...
Q .##. #..# #..# #..# #..# #.#. .#.#
R ###. #..# #..# ###. #.#. #..# #..#
S .### #... #... .##. ...# ...# ###.
T ### .#. .#. .#. .#. .#. .#.
U #..# #..# #..# #..# #..# #..# .##.
V #...# #...# #...# .#.#. .#.#. ..#.. ..#..
W #...# #...# #...# #.#.# #.#.# ##.## #...#
X #..# #..# .##. .##. .##. #..# #..#
Y #.# #.# #.# .#. .#. .#. .#.
Z #### ...# ..#. ..#. .#.. #... ####
0 .##. #..# #.## #.## ##.# #..# .##.
1 .# ## .# .# .# .# .#
2 .##. #..# ...# ..#. .#.. #... ####
3 ###. ...# ...# .##. ...# ...# ###.
4 #..# #..# #..# #### ...# ...# ...#
5 #### #... ###. ...# ...# #..# .##.
. . . . . . . #
, .. .. .. .. .. .# #.
: . . # . # . .
! # # # # # . #
? ##. ..# ..# .#. .#. ... .#.
' # # . . . . .
- ... ... ... ### ... ... ...
+ ..... ..#.. ..#.. ##### ..#.. ..#.. .....
# .#.#. ##### .#.#. .#.#. .#.#. ##### .#.#.
& .#... #.#.. #.#.. .#... #.#.# #..#. .##.#
/ ..# ..# .#. .#. .#. #.. #..
( .# #. #. #. #. #. .#
) #. .# .# .# .# .# #.
> #... .#.. ..#. ...# ..#. .#.. #...
[ ## #. #. #. #. #. ##
] ## .# .# .# .# .# ##
"""
GLYPHS = {}
for _line in _GLYPHS.strip().splitlines():
    _k, *_rows = _line.split(" ")
    GLYPHS[_k] = np.array([[p == "#" for p in r] for r in _rows])
GLYPHS["·"] = np.array([[0], [0], [0], [1], [0], [0], [0]], bool)
GLYPHS["◆"] = np.array([[p == "#" for p in r] for r in
                        ["...#...", "..###..", ".#####.", "#######", ".#####.", "..###..", "...#..."]])
GLYPHS["◇"] = np.array([[p == "#" for p in r] for r in
                        ["...#...", "..#.#..", ".#...#.", "#.....#", ".#...#.", "..#.#..", "...#..."]])


def text_mask(text, gap=1, space=3):
    parts = []
    for ch in text:
        if ch == " ":
            parts.append(np.zeros((7, space), bool))
        else:
            parts.append(GLYPHS[ch])
            parts.append(np.zeros((7, gap), bool))
    return np.concatenate(parts, 1)[:, :-gap] if parts else np.zeros((7, 1), bool)


def text(img, s, x, y, colour, gap=1, align="left", shadow="#05080f", alpha=1.0, reveal=None):
    """Interface text with a one-pixel shadow. `reveal` (0..1) lets letters fade in from the left."""
    m = text_mask(s, gap)
    w = m.shape[1]
    x = int(x - (w // 2 if align == "center" else w if align == "right" else 0))
    a = np.full(w, float(alpha))
    if reveal is not None:
        a = a * np.clip((reveal * (w + 30) - np.arange(w)) / 30, 0, 1)
    a = np.round(a * 4) / 4  # fades move in steps, like the rest of the art
    for dx, dy, col, k in (((1, 1, c(shadow), 0.8),) if shadow else ()) + ((0, 0, None, 1.0),):
        ys, xs = np.nonzero(m)
        yy, xx = ys + y + dy, xs + x + dx
        ok = (yy >= 0) & (yy < img.shape[0]) & (xx >= 0) & (xx < img.shape[1])
        ys, xs, yy, xx = ys[ok], xs[ok], yy[ok], xx[ok]
        col = c(colour) if col is None else col
        al = (a[xs] * k)[:, None]
        img[yy, xx] = img[yy, xx] * (1 - al) + col * al
    return w


def cinzel_mask(s, size, weight=700, gap=1):
    """Big Roman capitals from Cinzel (SIL OFL), reduced to whole pixels letter by letter."""
    k = 8
    font = ImageFont.truetype(str(ROOT / "art" / "fonts" / "cinzel.ttf"), size * k)
    font.set_variation_by_axes([weight])
    asc = int(size * 1.35) * k
    cols = []
    for ch in s:
        if ch == " ":
            cols.append(np.zeros((asc // k + size // 3, size // 3), bool))
            continue
        l, t, r, b = font.getbbox(ch, anchor="ls")
        w = (r - l) // k + 2
        im = Image.new("L", (w * k, asc + size // 3 * k), 0)
        ImageDraw.Draw(im).text((-l + k // 2, asc), ch, font=font, fill=255, anchor="ls")
        a = np.asarray(im, float).reshape(im.height // k, k, w, k).mean((1, 3)) / 255
        m = a > 0.45
        used = np.nonzero(m.any(0))[0]
        m = m[:, used[0]:used[-1] + 1]
        cols += [m, np.zeros((m.shape[0], gap), bool)]
    m = np.concatenate(cols, 1)
    rows = np.nonzero(m.any(1))[0]
    return m[rows[0]:rows[-1] + 1]


# --- surfaces made of points ------------------------------------------------------------------

def curve(points, n):
    """Catmull-Rom through the points; also works for lists of radii."""
    p = np.asarray(points, float)
    if p.ndim == 1:
        p = p[:, None]
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, len(p) - 3 - 1e-6, n)
    i = t.astype(int)
    f = (t - i)[:, None]
    a, b, d, e = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (2 * b + (d - a) * f + (2 * a - 5 * b + 4 * d - e) * f ** 2 + (3 * b - a - 3 * d + e) * f ** 3)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


SS = 3  # samples per pixel side
DETAIL = [1.0]  # raise it before building a model that will be shown larger


class Cloud:
    def __init__(self):
        self.parts = []

    def add(self, p, n, mat, tone=0.0, two_sided=False):
        p, n = p.reshape(-1, 3), n.reshape(-1, 3)
        tone = np.broadcast_to(np.asarray(tone, float), p.shape[:1] if np.ndim(tone) < 2 else tone.shape).reshape(-1)
        mat = np.broadcast_to(np.asarray(mat), (len(p),)) if np.ndim(mat) == 0 else np.asarray(mat).reshape(-1)
        self.parts.append((p, n, mat, tone, np.full(len(p), two_sided)))

    def tube(self, pts, radii, mat, up=(0, 1, 0), flat=1.0, cap=True, paint=None, dens=1.25):
        """A soft tube along a curve. `flat` squeezes it sideways; `paint(s, a)` -> (mat, tone)."""
        pts = np.asarray(pts, float)
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        rmax = float(np.max(radii))
        dens = dens * DETAIL[0]
        n = max(4, int(length * SS * dens * 1.15))
        m = max(8, int(2 * np.pi * rmax * SS * dens))
        cen, rad = curve(pts, n), np.maximum(curve(radii, n)[:, 0], 0.05)
        tan = unit(np.gradient(cen, axis=0))
        up = np.asarray(up, float)
        if np.abs(tan @ unit(up)).max() > 0.985:     # running along `up`: measure the angle from elsewhere
            up = np.array([0.08, 0.0, 1.0]) if abs(up[2]) < .9 else np.array([1.0, 0.08, 0.0])
        side = unit(np.cross(tan, up))
        upv = np.cross(side, tan)
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        ca, sa = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
        off = side[:, None] * ca * flat + upv[:, None] * sa
        nor = side[:, None] * ca / flat + upv[:, None] * sa
        slope = np.gradient(rad) / np.maximum(np.linalg.norm(np.gradient(cen, axis=0), axis=1), 1e-6)
        nor = unit(unit(nor) - tan[:, None] * np.clip(slope, -2, 2)[:, None, None])
        p = cen[:, None] + off * rad[:, None, None]
        s = np.linspace(0, 1, n)[:, None] * np.ones((1, m))
        ang = np.ones((n, 1)) * a[None]
        mt, tn = (mat, 0.0) if paint is None else paint(s, ang)
        mt = np.broadcast_to(mt, s.shape)
        tn = np.broadcast_to(tn, s.shape)
        self.add(p, nor, mt, tn.reshape(-1))
        if cap:
            for q, r, tdir in ((cen[0], rad[0], -tan[0]), (cen[-1], rad[-1], tan[-1])):
                if r > 0.6:
                    self.ball(q, r, int(mt[0, 0]) if tdir is not None and np.allclose(q, cen[0]) else int(mt[-1, 0]), dens=dens / DETAIL[0])

    def ball(self, centre, r, mat, squash=(1, 1, 1), tone=0.0, dens=1.25, paint=None):
        r3 = np.asarray(squash, float) * r
        m = max(24, int(4 * np.pi * (r3.max() * SS * dens * DETAIL[0]) ** 2))
        i = np.arange(m) + 0.5
        phi, th = np.arccos(1 - 2 * i / m), np.pi * (1 + 5 ** 0.5) * i
        n = np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)
        mt, tn = (mat, tone) if paint is None else paint(n)
        self.add(np.asarray(centre, float) + n * r3, unit(n / r3), mt, np.broadcast_to(tn, (m,)))

    def cone(self, base, tip, r, mat, bend=(0, 0, 0), tone=0.0):
        base, tip = np.asarray(base, float), np.asarray(tip, float)
        mid = (base + tip) / 2 + np.asarray(bend, float)
        self.tube([base, mid, tip], [r, r * 0.62, 0.15], mat, cap=False,
                  up=(0.13, 0.2, 0.97) if abs(unit(tip - base)[1]) > 0.8 else (0, 1, 0),
                  paint=lambda s, a: (mat, tone + (s - 0.4) * 0.25))

    def sheet(self, grid, mat, tone=0.0):
        """A two-sided skin through a (u, v, 3) grid of points."""
        g = np.asarray(grid, float)
        du = np.gradient(g, axis=0)
        dv = np.gradient(g, axis=1)
        self.add(g, unit(np.cross(du, dv)), mat, np.broadcast_to(tone, g.shape[:2]).reshape(-1), True)

    def loft(self, fn, size_u, size_v, mat, paint=None, keep=None, centre=(0, 0, 0), u=(0, 1), v=(0, 1)):
        """Any surface fn(u, v) -> (x, y, z). Its normals are measured, so engraving catches the light."""
        k = SS * 1.3 * DETAIL[0]
        U, V_ = np.meshgrid(np.linspace(*u, int(size_u * k) + 4), np.linspace(*v, int(size_v * k) + 4), indexing="ij")
        g = np.stack(np.broadcast_arrays(*fn(U, V_)), -1).astype(float)
        n = unit(np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)))
        if np.einsum("ijk,ijk->", n, g - np.asarray(centre, float)) < 0:
            n = -n
        mt, tn = (mat, 0.0) if paint is None else paint(U, V_)
        mt, tn = np.broadcast_to(mt, U.shape).reshape(-1), np.broadcast_to(tn, U.shape).reshape(-1)
        g, n = g.reshape(-1, 3), n.reshape(-1, 3)
        if keep is not None:
            sel = np.broadcast_to(keep(U, V_), U.shape).reshape(-1)
            g, n, mt, tn = g[sel], n[sel], mt[sel], tn[sel]
        self.add(g, n, mt.copy(), tn)

    def tufts(self, base, nor, flow, length, mat, r=1.1, seed=0):
        """Locks of fur: small bent, tapering strands, all at once."""
        rng = np.random.default_rng(seed)
        m = len(base)
        length = np.broadcast_to(length, (m,)) * rng.uniform(.7, 1.25, m)
        flow = unit(flow + rng.normal(0, .22, (m, 3)))
        k = DETAIL[0]
        s = np.linspace(0, 1, int(float(length.max()) * SS * 1.1 * k) + 4)
        a = np.linspace(0, 2 * np.pi, int(2 * np.pi * r * SS * 1.1 * k) + 3, endpoint=False)
        cen = base[:, None] + flow[:, None] * (s[None, :, None] * length[:, None, None]) \
            + nor[:, None] * ((1.6 * s * (1 - s) + .25)[None, :, None] * length[:, None, None] * .42)
        side = unit(np.cross(flow, nor))
        up = np.cross(side, flow)
        ring = side[:, None, None] * np.cos(a)[None, None, :, None] + up[:, None, None] * np.sin(a)[None, None, :, None]
        rad = (r * (1 - s) ** .7)[None, :, None, None]
        p = cen[:, :, None] + ring * rad
        tone = rng.uniform(-.10, .10, m)[:, None, None] + (.24 * s - .12)[None, :, None]
        self.add(p.reshape(-1, 3), np.broadcast_to(ring, p.shape).reshape(-1, 3), mat, np.broadcast_to(tone, p.shape[:3]).reshape(-1))

    def transform(self, rot=None, move=(0, 0, 0)):
        self.parts = [((p @ rot.T if rot is not None else p) + np.asarray(move, float),
                       n @ rot.T if rot is not None else n, m, t, d) for p, n, m, t, d in self.parts]
        return self

    def render(self, w, h, ox, oy, materials, key, fires=(), tilt=0.16, snow=0.0, ambient=0.34,
               outline=True, edge=3.2, snow_mat=None, rim=None):
        """-> (mask, rgb, depth). (ox, oy) is the pixel of the model's origin."""
        P = np.concatenate([q[0] for q in self.parts])
        N = np.concatenate([q[1] for q in self.parts])
        M = np.concatenate([q[2] for q in self.parts]).astype(int)
        T = np.concatenate([q[3] for q in self.parts])
        D = np.concatenate([q[4] for q in self.parts])
        ct, st = np.cos(tilt), np.sin(tilt)
        facing = N[:, 2] * ct + N[:, 1] * st
        N = np.where((D & (facing < 0))[:, None], -N, N)
        keep = D | (facing > -0.05)
        sx = np.floor((ox + P[:, 0]) * SS).astype(int)
        sy = np.floor((oy - P[:, 1] * ct + P[:, 2] * st) * SS).astype(int)
        keep &= (sx >= 0) & (sx < w * SS) & (sy >= 0) & (sy < h * SS)
        empty = np.zeros((h, w), bool)
        if not keep.any():
            return empty, np.zeros((h, w, 3)), np.zeros((h, w))
        # work only inside the box the model covers
        bx0, bx1 = max(0, sx[keep].min() // SS - 2), min(w, sx[keep].max() // SS + 3)
        by0, by1 = max(0, sy[keep].min() // SS - 2), min(h, sy[keep].max() // SS + 3)
        full_w, full_h = w, h
        w, h = int(bx1 - bx0), int(by1 - by0)
        sx, sy = sx - bx0 * SS, sy - by0 * SS
        P, N, M, T, sx, sy = P[keep], N[keep], M[keep], T[keep], sx[keep], sy[keep]
        z = P[:, 2] * ct + P[:, 1] * st
        order = np.argsort(z, kind="stable")
        flat = (sy * w * SS + sx)[order]
        buf = np.full(w * h * SS * SS, -1, int)
        buf[flat] = order
        hit = np.nonzero(buf >= 0)[0]
        idx = buf[hit]
        p, n, m, tone, zz = P[idx], N[idx], M[idx], T[idx], z[idx]

        if snow and snow_mat is not None:  # fresh snow settles on whatever faces the sky
            settle = n[:, 1] + (noise(p[:, 0] * 0.22, p[:, 2] * 0.22 + 9, 5) - 0.5) * 0.7
            take = settle > 1.05 - snow + 0.25 * D[keep][idx]
            m = np.where(take, snow_mat, m)
            tone = np.where(take, 0.12, tone)

        L = ambient * (0.55 + 0.45 * n[:, 1])
        for d, power in key:
            d = unit(np.asarray(d, float))
            facing_light = n @ d
            L = L + power * np.clip(facing_light, 0, 1)
            L = L + power * 0.62 * np.clip(-facing_light, 0, 1) * D[keep][idx]     # light shining through thin skin
        if rim is not None:
            d, power = rim
            graze = 1 - np.clip(n[:, 2] * ct + n[:, 1] * st, 0, 1)
            L = L + power * graze ** 2 * np.clip(n @ unit(np.asarray(d, float)) + 0.15, 0, 1)
        L = L + tone
        F = np.zeros(len(p))
        for pos, reach, power in fires:
            v = np.asarray(pos, float) - p
            dist = np.linalg.norm(v, axis=1)
            F += power * np.clip((np.einsum("ij,ij->i", n, v) / np.maximum(dist, 1e-6) + 0.25) / 1.25, 0, 1) \
                / (1 + (dist / reach) ** 2)
        F = F + tone * np.clip(F * 2, 0, 1) * 0.8

        # gather the samples of each pixel: the commonest material wins, its light is averaged
        px = (hit // (w * SS)) // SS * w + (hit % (w * SS)) // SS
        nm = len(materials)
        cell = px * nm + m
        gather = lambda v: np.bincount(cell, v, h * w * nm).reshape(h * w, nm)
        count, sumL, sumF, sumZ = gather(None), gather(L), gather(F), gather(zz)
        total = count.sum(1)
        mask = total >= SS * SS * 0.45
        weight = count * np.array([mt.get("weight", 1.0) for mt in materials])
        best = weight.argmax(1)
        rows = np.arange(h * w)
        cnt = np.maximum(count[rows, best], 1)
        L, F, Z = sumL[rows, best] / cnt, sumF[rows, best] / cnt, sumZ[rows, best] / cnt
        mask, best = mask.reshape(h, w), best.reshape(h, w)
        L, F, Z = L.reshape(h, w), F.reshape(h, w), Z.reshape(h, w)

        far = np.where(mask, Z, -1e9)
        near = np.max([shift(far, dy, dx, -1e9) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))], 0)
        crease = mask & (near - far > edge)

        rgb = np.zeros((h, w, 3))
        fl = np.clip(np.floor(F * 4 + 0.35), 0, 4).astype(int)
        for i, mt in enumerate(materials):
            sel = mask & (best == i)
            if not sel.any():
                continue
            cool, warm = mt["cool"], mt["warm"]
            k = len(cool)
            if mt.get("glow"):
                rgb[sel] = cool[-1]
                continue
            li = np.clip(np.floor(np.clip(L, 0, 0.999) * k), 0, k - 1).astype(int)
            li = np.where(crease, np.maximum(li - 2, 0), li)
            wi = np.clip(np.floor(np.clip(F * 1.05 + L * 0.25, 0, 0.999) * k), 0, k - 1).astype(int)
            wi = np.where(crease, np.maximum(wi - 2, 0), wi)
            mix = np.array([0, .4, .7, .88, 1.0])[fl][..., None]
            col = cool[li] * (1 - mix) + warm[wi] * mix
            rgb[sel] = col[sel]
        if outline:
            ring = grow(mask) & ~mask
            line = np.zeros((h, w, 3))
            got = np.zeros((h, w))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = shift(mask, dy, dx)
                line += np.where(nb[..., None], shift(rgb, dy, dx), 0)
                got += nb
            tint = line / np.maximum(got, 1)[..., None]
            col = tint * 0.13 + c("#080c18") * 0.87
            rgb[ring] = col[ring]
            mask = mask | ring
        box = slice(by0, by1), slice(bx0, bx1)
        big_mask, big_rgb, big_z = np.zeros((full_h, full_w), bool), np.zeros((full_h, full_w, 3)), np.zeros((full_h, full_w))
        big_mask[box], big_rgb[box], big_z[box] = mask, rgb, Z
        return big_mask, big_rgb, big_z


def rot_y(a):
    s, k = np.sin(a), np.cos(a)
    return np.array([[k, 0, s], [0, 1, 0], [-s, 0, k]])


def rot_z(a):
    s, k = np.sin(a), np.cos(a)
    return np.array([[k, -s, 0], [s, k, 0], [0, 0, 1]])


def rot_x(a):
    s, k = np.sin(a), np.cos(a)
    return np.array([[1, 0, 0], [0, k, -s], [0, s, k]])
