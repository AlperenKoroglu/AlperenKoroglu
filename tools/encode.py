"""Packs rendered frames into a lossless animated WebP on one shared palette.

The pictures are 420 pixels wide and are stored at 840, the width GitHub shows them at, so every
art pixel covers exactly 2 x 2 screen pixels. Storing them larger looks almost the same, but a
browser decodes every frame of all three pictures at full size, and phones could not keep up.
"""
import numpy as np
from PIL import Image

SCALE = 2


def pack(a):
    a = a.astype(np.uint32)
    return a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]


def unpack(v):
    return np.stack([v >> 16 & 255, v >> 8 & 255, v & 255], -1).astype(np.uint8)


def space(rgb):
    """A cheap perceptual space: more weight on brightness, none of the camera maths."""
    r, g, b = (np.asarray(rgb, float) / 255).T ** 1.0
    y = .30 * r + .59 * g + .11 * b
    return np.stack([y * 1.7, (r - y) * 1.0, (b - y) * .75], -1)


def palette(codes, counts, n=256, rounds=9):
    """k-means over the used colours; the square root keeps small accents like an eye or a spark."""
    pts, w = space(unpack(codes)), np.sqrt(counts)
    keep = np.argsort(-w)[:24000]
    pts, w, src = pts[keep], w[keep], unpack(codes)[keep]
    rng = np.random.default_rng(1)
    cen = pts[:1]
    d = np.full(len(pts), 9.0)
    for _ in range(n - 1):       # spread the first guesses out
        d = np.minimum(d, ((pts - cen[-1]) ** 2).sum(1))
        cen = np.vstack([cen, pts[rng.choice(len(pts), p=d * w / (d * w).sum())]])
    for _ in range(rounds):
        near = nearest(pts, cen)
        for i in range(n):
            s = near == i
            if s.any():
                cen[i] = np.average(pts[s], 0, w[s])
    near = nearest(pts, cen)
    out = []
    for i in range(n):
        s = np.nonzero(near == i)[0]
        out.append(src[s[np.argmin(((pts[s] - cen[i]) ** 2).sum(1))]] if len(s) else src[0])
    return np.array(out, np.uint8)


def nearest(pts, cen):
    out = np.empty(len(pts), int)
    for a in range(0, len(pts), 4096):
        q = pts[a:a + 4096]
        out[a:a + 4096] = ((q ** 2).sum(1)[:, None] - 2 * q @ cen.T + (cen ** 2).sum(1)[None]).argmin(1)
    return out


def index(frames, n=256):
    """-> (palette, index frames)"""
    v = pack(frames)
    codes, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    pal = palette(codes, counts, n)
    lut = nearest(space(unpack(codes)), space(pal)).astype(np.uint8)
    return pal, lut[inv].reshape(v.shape)


def settle(pal, idx, least=40):
    """Leave a pixel alone while its new colour is too close to the shown one to be noticed."""
    rgb, out = pal.astype(int), idx.copy()
    least = np.broadcast_to(np.reshape(least, (-1, 1)), idx.shape[1:])     # one number, or one per row
    for k in range(1, len(out)):
        small = np.abs(rgb[out[k]] - rgb[out[k - 1]]).sum(-1) < least
        out[k] = np.where(small, out[k - 1], out[k])
    return out


def write(path, pal, idx, ms, scale=SCALE, method=4, quality=80):
    def pic(f):
        return Image.fromarray(np.repeat(np.repeat(pal[f], scale, 0), scale, 1))
    first, rest = pic(idx[0]), (pic(f) for f in idx[1:])
    first.save(path, "WEBP", save_all=True, append_images=rest, duration=ms, loop=0, lossless=True,
               quality=quality, method=method, minimize_size=False, kmin=119, kmax=120)


def still(path, pal, f, scale=SCALE):
    """One frame as a PNG, for people who have asked their system for less motion."""
    im = Image.fromarray(np.repeat(np.repeat(f, scale, 0), scale, 1), "P")
    im.putpalette(pal.tobytes())
    im.save(path, optimize=True)
