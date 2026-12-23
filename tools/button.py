"""assets/linkedin.png: the prompt that appears when you may talk to somebody."""
import numpy as np
from PIL import Image

from engine import ROOT, bayer, c, ramp, text, text_mask, tones
import engine

WB, HB = 161, 30


def main():
    img = np.zeros((HB, WB, 3))
    y, x = np.mgrid[0:HB, 0:WB]
    img[:] = tones(ramp("#0a1124 #0e182f #13203c #1b2d50"), .75 - y / HB * .6, .8)
    for k, col in ((0, "#0a1022"), (1, "#7f9fbd"), (2, "#2c4467")):
        img[k, k:WB - k] = img[HB - 1 - k, k:WB - k] = c(col)
        img[k:HB - k, k] = img[k:HB - k, WB - 1 - k] = c(col)
    for cy, cx in ((1, 1), (1, WB - 2), (HB - 2, 1), (HB - 2, WB - 2)):
        for r in range(-1, 2):
            for q in range(-1, 2):
                if abs(r) + abs(q) < 2 and 0 <= cy + r < HB and 0 <= cx + q < WB:
                    img[cy + r, cx + q] = c("#dfb84c" if r == q == 0 else "#8a5f34")
    # the key cap
    img[7:23, 9:25] = c("#c4dcea")
    img[8:20, 10:24] = c("#eef8fd")
    img[20:23, 9:25] = c("#7f9fbd")
    for cy, cx in ((7, 9), (7, 24), (22, 9), (22, 24)):
        img[cy, cx] = c("#13203c")
    m = np.kron(text_mask("E"), np.ones((1, 1), bool))
    ys, xs = np.nonzero(m)
    img[ys + 11, xs + 15] = c("#0e182f")
    img[ys + 11, xs + 16] = c("#0e182f")
    text(img, "TALK TO ALPEREN", 33, 12, "#e9f4fb")
    # the mark: the letters "in" in a small square
    x0 = 33 + text_mask("TALK TO ALPEREN").shape[1] + 8
    logo = ["#########", "#.#######", "#########", "#.#.#..##", "#.#..##.#", "#.#.###.#", "#.#.###.#", "#.#.###.#", "#########"]
    for r, line in enumerate(logo):
        for q, ch in enumerate(line):
            img[11 + r, x0 + q] = c("#7fc4ee" if ch == "#" else "#0e182f")
    text(img, "LINKEDIN", x0 + 14, 12, "#9fd8ff")
    a = np.clip(img, 0, 255).astype(np.uint8)
    out = ROOT / "assets" / "linkedin.png"
    Image.fromarray(np.repeat(np.repeat(a, 4, 0), 4, 1)).save(out, optimize=True)
    print(x0 + 14 + text_mask("LINKEDIN").shape[1], out.stat().st_size)


main()
