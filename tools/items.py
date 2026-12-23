"""One item per language, modelled upright around the origin (about 45 units tall)."""
from functools import lru_cache

import numpy as np

import warrior as K
from engine import DETAIL, Cloud, ramp, rot_z, unit

V = lambda *a: np.array(a, float)
BLUE, YELLOW, BREW, RED = 12, 13, 14, 15
MATERIALS = K.MATERIALS + [
    dict(cool=ramp("#0f1c3f #19346a #265596 #3b7dbd #64a9d8 #a8d9ee"), warm=ramp("#1a1c3a #2c3a62 #4a6590 #7a96b0 #b8c8c4 #ffeec8")),
    dict(cool=ramp("#4a2a20 #86511f #c4861f #f0b92e #ffdc62 #fff3b0"), warm=ramp("#5a2a1c #9a501c #dc8420 #ffb838 #ffdc6c #fff6c0")),
    dict(cool=ramp("#160b14 #26121a #3d1e20 #5b3028 #7f4a35 #b07a52"), warm=ramp("#1c0b12 #331418 #55241d #7f3c26 #b06238 #e09a5c")),
    dict(cool=ramp("#2a0c1c #521226 #861f30 #bb3a3c #e2654f #ffa47a"), warm=ramp("#3a0c18 #6a1422 #a42a28 #da5534 #ff8a4c #ffc48a")),
]
TILT = (-.50, -.34, -.42, 0.0, -.22)      # how each one leans in its slot
SHIFT = ((0, 0, 0), (1, -1, 0), (-1, 0, 0), (0, 0, 0), (0, 0, 0))


@lru_cache(None)
def model(i, detail=1.15, phase=0.0, low=-19.0):
    """-> points of item i. `phase` lets the serpents climb; `low` is where their tails begin."""
    before, DETAIL[0] = DETAIL[0], detail
    q = lambda n: int(n * detail / 1.15)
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
    elif i == 1:
        cl.tube([(0, -21, 0), (0, 20, 0)], [1.5, 1.5], K.WOOD, paint=lambda s, a: (np.where((s > .06) & (s < .34) & (((s * 30 + a / 6.28) % 1) < .5), K.BOOT, K.WOOD), .04 * np.sin(s * 60)))
        cl.ball((0, -21.5, 0), 2.1, K.GOLD)
        cl.cone((0, 19, 0), (0, 25, 0), 1.5, K.STEEL)
        cl.tube([(0, 5.5, 0), (0, 15.5, 0)], [2.7, 2.7], K.STEEL, paint=lambda s, a: (np.where((s < .12) | (s > .88), K.GOLD, K.STEEL), 0))
        for sg in (1, -1):
            u, v = np.meshgrid(np.linspace(0, 1, q(60)), np.linspace(-1, 1, q(120)), indexing="ij")
            half = 3.6 + 8.2 * u ** 1.7
            x = sg * (1.5 + 11.2 * u * (1 - .20 * v ** 2) + 1.6 * u * (1 - v ** 2))
            for face in (1, -1):
                g = np.stack([x, 10.5 + v * half, face * 1.5 * (1 - u) ** .8], -1)
                cl.sheet(g, K.STEEL, np.where(u > .84, .30, -.10) + np.where((np.abs(np.hypot(u - .42, v * .6) - .20) < .05), -.28, 0))
    elif i == 2:
        ribs = lambda n: (K.WOOD, np.where(n[:, 2] > .30, .24 - .07 * (np.sin(n[:, 0] * 22) > .6), .16 * (np.sin(np.arctan2(n[:, 0], n[:, 2]) * 9) > 0) - .08))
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
        for x in (-1.7, 0, 1.7):
            cl.tube([(x * 1.2, -14, 5.0), (x * .8, 3, 3.6), (x * .6, 17, 2.4)], [.22] * 3, K.GOLD, paint=lambda s, a: (K.GOLD, .3))
        cl.tube([(-3.4, -14.4, 4.4), (3.4, -14.4, 4.4)], [1, 1], K.BOOT)
    elif i == 3:
        band = lambda s: ((s > .10) & (s < .22)) | ((s > .72) & (s < .84))
        stave = lambda s, a: (np.where(band(s), K.STEEL, K.WOOD),
                              np.where(band(s), 0, .13 * (np.floor(a / 6.283 * 14) % 2) - .05 - .2 * (((a / 6.283 * 14) % 1) < .12)))
        cl.tube([(0, -12, 0), (0, 0, 0), (0, 10, 0)], [10.2, 9.6, 9.0], K.WOOD, up=(0, 0, 1), cap=False, paint=stave)
        r, a = np.meshgrid(np.linspace(0, 1, q(50)), np.linspace(0, 2 * np.pi, q(190)), indexing="ij")
        for rad, y, mat, ny in ((8.3, 8.6, BREW, 1), (10.0, -12, K.WOOD, -1)):
            g = np.stack([r * rad * np.cos(a), 0 * r + y, r * rad * np.sin(a)], -1)
            cl.add(g, np.broadcast_to(V(0, ny, 0), r.shape + (3,)).copy(), mat, (.05 + .5 * ((r > .86) & (np.sin(a * 5) > .2)) * (ny > 0)).reshape(-1))
        ang = np.linspace(0, 2 * np.pi, 19)
        cl.tube(np.stack([8.8 * np.cos(ang), 0 * ang + 10.2, 8.8 * np.sin(ang)], 1), [1.05] * 19, K.WOOD, cap=False, paint=lambda s, a: (K.WOOD, .12))
        cl.tube([(8.6, 6.5, 0), (14.5, 6, 0), (15.6, -1, 0), (13, -7, 0), (9, -7.4, 0)], [1.6, 1.7, 1.7, 1.6, 1.5], K.STEEL)
    else:
        cl.tube([(0, -23, 0), (0, 17, 0)], [1.3, 1.6], K.WOOD, paint=lambda s, a: (K.WOOD, .10 * np.sin(s * 50 + a)))
        cl.ball((0, 20.4, 0), 3.4, BLUE, tone=.18)
        for k in range(4):
            w = k * np.pi / 2 + .4
            cl.tube([(1.5 * np.cos(w), 16, 1.5 * np.sin(w)), (4 * np.cos(w), 19.5, 4 * np.sin(w)), (2.2 * np.cos(w), 24.2, 2.2 * np.sin(w))], [1, .9, .2], K.GOLD)
        for off, mat in ((0, BLUE), (np.pi, YELLOW)):
            s = np.linspace(0, 1, 26)
            w = off + phase + s * 2 * np.pi * 1.62 * (11 - low) / 30
            rr = 4.2 + 1.2 * s
            pts = np.stack([rr * np.cos(w), low + (11 - low) * s, rr * np.sin(w)], 1)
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
    DETAIL[0] = before
    return cl.parts


def leaning(i):
    """The item as it lies in its slot."""
    cl = Cloud()
    cl.parts = list(model(i))
    return cl.transform(rot_z(TILT[i]), SHIFT[i]).parts
