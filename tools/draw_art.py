"""Draws the first versions of the header's pixel art and saves them as Aseprite files.

Run once to (re)create them; after that the .aseprite files in art/ are the originals, edited in
Aseprite and exported to the PNGs that make_profile.py reads:

    Aseprite -b art/scenery.aseprite --save-as art/scenery.png
    Aseprite -b art/dragon.aseprite --sheet art/dragon-sheet.png

scenery  300 x 85: moon, two mountain ranges and the snowy ground; shown 4 times its size
dragon   64 x 32, four frames: asleep, awake, fly-up, fly-down (an original frost dragon)
warrior  22 x 26, walk (4 frames) and sit; its pixel maps are in warrior.py
fire     16 x 16, logs, then burn (3 frames)

    Aseprite -b art/warrior.aseprite --sheet art/warrior-sheet.png
    Aseprite -b art/fire.aseprite --sheet art/fire-sheet.png
"""

import random
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "art"
ASEPRITE = r"C:\Program Files (x86)\Steam\steamapps\common\Aseprite\Aseprite.exe"
CW, CH = 300, 85  # the scenery canvas: 1200 x 340 on screen
GROUND = 79  # top row of the snow


def rgb(hexa: str) -> tuple[int, int, int, int]:
    return tuple(int(hexa[i:i + 2], 16) for i in (1, 3, 5)) + (255,)


# ---------------------------------------------------------------------------------------------
# scenery: one image per layer

def ridge(rng, peaks, rough):
    for x in range(peaks[0][0], CW):
        for (xa, ya), (xb, yb) in zip(peaks, peaks[1:]):
            if xa <= x <= xb:
                y = ya + (yb - ya) * (x - xa) / (xb - xa)
                yield x, round(y) + rng.randint(-rough, rough), yb > ya
                break


def mountains(rng, peaks, lit, shade, snow_line) -> Image.Image:
    img = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    run_depth = 1
    for x, top, shaded in ridge(rng, peaks, 1):
        draw.line([(x, top), (x, CH)], fill=rgb(shade if shaded else lit))
        if top < snow_line:
            # the cap changes depth gently from column to column, like drifts
            want = 1 + (snow_line - top) // 4
            run_depth = max(1, min(want + 1, run_depth + rng.choice((-1, 0, 0, 1))))
            draw.line([(x, top), (x, top + run_depth - 1)],
                      fill=rgb("#b8d2e6" if shaded else "#eaf5fd"))
    return img


def moon() -> Image.Image:
    img = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    cx, cy, r = 225, 15, 4.6
    for y in range(-5, 6):
        for x in range(-5, 6):
            if x * x + y * y <= r * r:
                crater = (x + 1.5) ** 2 + (y - 1) ** 2 < 3.5 or (x - 2) ** 2 + (y + 2) ** 2 < 1.2
                img.putpixel((cx + x, cy + y), rgb("#c4dbee" if crater else "#e3effa"))
    return img


def ground(rng) -> Image.Image:
    img = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    top = GROUND
    for x in range(CW):
        top = max(GROUND - 1, min(GROUND + 1, top + rng.choice((-1, 0, 0, 0, 1))))
        draw.line([(x, top), (x, CH)], fill=rgb("#dcebf7"))
        draw.line([(x, top + 3), (x, CH)], fill=rgb("#b6cfe3"))
        if rng.random() < 0.06:
            img.putpixel((x, top), rgb("#ffffff"))
    return img


def scenery() -> list[tuple[str, Image.Image]]:
    rng = random.Random(7)
    far = mountains(rng, [(150, 85), (172, 50), (195, 37), (215, 49), (244, 24), (272, 42),
                          (291, 30), (300, 37)], "#2b4a64", "#223d54", 50)
    near = mountains(rng, [(162, 85), (184, 64), (204, 57), (226, 67), (255, 47), (281, 62),
                           (300, 53)], "#132a3d", "#0d1f2e", 58)
    return [("moon", moon()), ("far mountains", far), ("near mountains", near),
            ("ground", ground(rng))]


# ---------------------------------------------------------------------------------------------
# the dragon: flat shapes, then light from above, shade below and an outline

DW, DH = 64, 32
OUTLINE = rgb("#0f1e2c")
SCALE, SCALE_LIGHT, SCALE_SHADE = rgb("#a9cfe8"), rgb("#dff0fb"), rgb("#7ea9c9")
BELLY, BELLY_SHADE = rgb("#e8e1c8"), rgb("#c4b99a")
WING, WING_DARK = rgb("#5f86a8"), rgb("#46698a")
HORN = rgb("#f1ead6")
EYE = rgb("#ffd65a")


def blob(draw, points, radii, fill):
    """A thick stroke: circles along a path whose radius changes from start to end."""
    (r0, r1), steps = radii, 24
    for i in range(len(points) - 1):
        (xa, ya), (xb, yb) = points[i], points[i + 1]
        for s in range(steps + 1):
            t = s / steps
            k = (i + t) / (len(points) - 1)
            r = r0 + (r1 - r0) * k
            x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
            draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def dragon(pose: str) -> Image.Image:
    """asleep, awake, or flying with the wings up or down; always facing left."""
    img = Image.new("RGBA", (DW, DH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    eye = None
    if pose.startswith("fly"):
        up = pose == "fly-up"
        if up:  # the far wing shows behind
            draw.polygon([(30, 14), (38, 0), (50, 1), (46, 9), (49, 14)], fill=WING_DARK)
        blob(draw, [(44, 20), (54, 19), (62, 14)], (3.5, 1), SCALE)  # tail streaming behind
        draw.ellipse([18, 13, 46, 25], fill=SCALE)
        draw.ellipse([22, 19, 44, 26], fill=BELLY)
        for y in (21, 23):
            draw.line([(23, y), (43, y)], fill=BELLY_SHADE)
        for x in range(24, 42, 5):
            draw.polygon([(x, 14), (x + 2, 10), (x + 4, 14)], fill=SCALE_LIGHT)
        blob(draw, [(21, 18), (12, 15)], (3.5, 3), SCALE)  # neck stretched forward
        draw.ellipse([3, 11, 14, 19], fill=SCALE)
        draw.polygon([(0, 14), (6, 12), (7, 17), (1, 17)], fill=SCALE)
        draw.line([(11, 12), (16, 8)], fill=HORN, width=2)
        draw.line([(8, 12), (10, 9)], fill=HORN)
        draw.ellipse([20, 22, 26, 28], fill=SCALE_SHADE)  # legs tucked in
        draw.ellipse([38, 22, 43, 27], fill=SCALE_SHADE)
        wing = ([(26, 15), (30, 0), (44, 0), (40, 8), (46, 14)] if up
                else [(26, 17), (33, 31), (45, 31), (41, 24), (46, 18)])
        draw.polygon(wing, fill=WING)
        for tip in (wing[1], wing[2]):
            draw.line([tip, (38, 16)], fill=WING_DARK)
        eye = (7, 13)
    else:
        awake = pose == "awake"
        # tail, curling up at the tip behind the body
        blob(draw, [(44, 25), (55, 27), (61, 22), (59, 15), (55, 14)], (4.5, 1), SCALE)
        draw.ellipse([17, 11, 50, 31], fill=SCALE)
        draw.ellipse([21, 21, 47, 32], fill=BELLY)
        for y in range(23, 31, 2):
            draw.line([(22, y), (46, y)], fill=BELLY_SHADE)
        for x in range(24, 46, 5):
            draw.polygon([(x, 12), (x + 2, 7), (x + 4, 12)], fill=SCALE_LIGHT)
        lift = 2 if awake else 0
        draw.polygon([(25, 15), (35, 4 - lift), (47, 7 - lift), (49, 15), (40, 18)], fill=WING)
        for tip in ((35, 4 - lift), (47, 7 - lift)):
            draw.line([tip, (40, 17)], fill=WING_DARK)
        draw.ellipse([15, 24, 25, 31] if not awake else [16, 22, 23, 31], fill=SCALE_SHADE)
        if awake:  # neck up and the head raised, jaws open
            blob(draw, [(22, 20), (16, 13), (12, 9)], (5, 3.5), SCALE)
            draw.ellipse([4, 4, 16, 13], fill=SCALE)
            draw.polygon([(0, 7), (6, 5), (8, 8), (1, 9)], fill=SCALE)
            draw.polygon([(2, 12), (8, 11), (9, 13), (3, 14)], fill=SCALE_SHADE)
            draw.line([(12, 6), (17, 1)], fill=HORN, width=2)
            draw.line([(9, 5), (11, 1)], fill=HORN)
            eye = (9, 7)
        else:  # head resting on the ground in front of the body
            blob(draw, [(22, 24), (15, 25)], (4.5, 4), SCALE)
            draw.ellipse([4, 21, 16, 30], fill=SCALE)
            draw.polygon([(0, 25), (6, 23), (8, 29), (1, 30)], fill=SCALE)
            draw.line([(13, 22), (19, 17)], fill=HORN, width=2)
            draw.line([(10, 22), (12, 18)], fill=HORN)
    shaded = img.copy()
    # light from above, shade below, on the scales
    for y in range(DH):
        for x in range(DW):
            if img.getpixel((x, y)) != SCALE:
                continue
            above = img.getpixel((x, y - 1))[3] if y > 0 else 0
            below = img.getpixel((x, y + 2))[3] if y + 2 < DH else 255
            if not above:
                shaded.putpixel((x, y), SCALE_LIGHT)
            elif not below:
                shaded.putpixel((x, y), SCALE_SHADE)
    # outline around everything
    out = shaded.copy()
    for y in range(DH):
        for x in range(DW):
            if shaded.getpixel((x, y))[3]:
                continue
            near = [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            if any(0 <= a < DW and 0 <= b < DH and shaded.getpixel((a, b))[3] for a, b in near):
                out.putpixel((x, y), OUTLINE)
    if eye:
        out.putpixel(eye, EYE)
        out.putpixel((eye[0] + 1, eye[1]), OUTLINE)
        if pose == "awake":  # the open mouth
            for x in (1, 2, 3):
                out.putpixel((x, 10), OUTLINE)
    else:
        for x in (8, 9, 10):  # a closed eye
            out.putpixel((x, 24), OUTLINE)
        out.putpixel((2, 26), OUTLINE)  # nostril
    return out


# ---------------------------------------------------------------------------------------------
# the campfire: stones and logs, then three flickering flames

FW, FH = 16, 16
FIRE_COLOURS = {
    "K": "#14161c", "S": "#8d99a6", "s": "#5c6773",  # outline, stones
    "L": "#7a4a26", "l": "#5a3519",  # logs
    "R": "#d9442b", "O": "#f28c28", "Y": "#ffd65a", "W": "#fff4c2",  # flame, outside in
}
LOGS = [
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "................",
    "....KK....KK....",
    "...KLLK..KLlK...",
    "..KSKLLKKLlKSK..",
    ".KSsSKLlLlKSsSK.",
    ".KKKKKKKKKKKKKK.",
]
FLAMES = [
    ["......R.........", ".....RO....R....", ".....ROR..RO....", "....ROOR.ROR....",
     "....ROYORROR....", "...ROYYOOOR.....", "...ROYWYYOR.....", "...ROYWWYOR.R...",
     "..RROYWWYOROR...", "..ROOYWWYYOOR...", "..ROYYWWWYYOR..."],
    [".........R......", "....R...RO......", "....ROR.ROR.....", "....ROOROOR.....",
     "...ROYOOOYR.....", "...ROYYOYYOR....", "..ROOYWYYYOR....", "..ROYYWWYYOR....",
     "..ROYWWWWYOR....", "..ROYYWWWYOOR...", "..ROYYWWWYYOR..."],
    ["................", "......R..R......", ".....RO.ROR.....", ".....ROROOR.....",
     "....ROOOYOR.....", "....ROYYYOOR....", "...ROYYWYYOR....", "...ROYWWWYOR.R..",
     "..ROOYWWWYOROR..", "..ROYYWWWYYOOR..", "..ROYYWWWWYYOR.."],
]


def fire_frames() -> list[tuple[str, Image.Image]]:
    def paint(rows):
        img = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c != ".":
                    img.putpixel((x, y), rgb(FIRE_COLOURS[c]))
        return img

    out = [("logs", paint(LOGS))]
    for i, flame in enumerate(FLAMES):
        rows = [list(r) for r in LOGS]
        for y, row in enumerate(flame):  # the flame sits on the logs, they show through below
            for x, c in enumerate(row):
                if c != "." and rows[y][x] == ".":
                    rows[y][x] = c
        out.append((f"burn-{i + 1}", paint(["".join(r) for r in rows])))
    return out


# ---------------------------------------------------------------------------------------------

LUA = r"""
-- params: w, h, out, names (;-separated), files (;-separated), mode = "layers" or "frames"
local names, files = {}, {}
for n in string.gmatch(app.params.names, "[^;]+") do names[#names + 1] = n end
for f in string.gmatch(app.params.files, "[^;]+") do files[#files + 1] = f end
local spr = Sprite(tonumber(app.params.w), tonumber(app.params.h), ColorMode.RGB)
for i, file in ipairs(files) do
  local img = Image{ fromFile = file }
  if app.params.mode == "layers" then
    local layer = (i == 1) and spr.layers[1] or spr:newLayer()
    layer.name = names[i]
    spr:newCel(layer, spr.frames[1], img, Point(0, 0))
  else
    if i > 1 then spr:newEmptyFrame() end
    spr:newCel(spr.layers[1], spr.frames[i], img, Point(0, 0))
    spr.frames[i].duration = tonumber(app.params.duration)
  end
end
if app.params.mode ~= "layers" then
  spr.layers[1].name = app.params.layer
  for name, a, b in string.gmatch(app.params.tags, "([^:;]+):(%d+)-(%d+)") do
    local tag = spr:newTag(tonumber(a), tonumber(b))
    tag.name = name
  end
end
spr:saveAs(app.params.out)
"""


def to_aseprite(out: Path, items: list[tuple[str, Image.Image]], mode: str, work: Path,
                tags: str = "", duration: float = 1) -> None:
    """mode "layers": one layer per item; "frames": one frame per item, tags like "walk:1-4"."""
    tags = tags or ";".join(f"{name}:{i}-{i}" for i, (name, _) in enumerate(items, 1))
    files = []
    for i, (_, image) in enumerate(items):
        path = work / f"{out.stem}-{i}.png"
        image.save(path)
        files.append(str(path))
    script = work / "build.lua"
    script.write_text(LUA, encoding="utf-8")
    w, h = items[0][1].size
    subprocess.run(
        [ASEPRITE, "-b",
         "--script-param", f"w={w}", "--script-param", f"h={h}",
         "--script-param", f"out={out}", "--script-param", f"mode={mode}",
         "--script-param", f"tags={tags}", "--script-param", f"duration={duration}",
         "--script-param", f"layer={out.stem}",
         "--script-param", "names=" + ";".join(name for name, _ in items),
         "--script-param", "files=" + ";".join(files),
         "--script", str(script)],
        check=True, capture_output=True,
    )


def sheet(items: list[tuple[str, Image.Image]], path: Path) -> None:
    w, h = items[0][1].size
    out = Image.new("RGBA", (w * len(items), h), (0, 0, 0, 0))
    for i, (_, image) in enumerate(items):
        out.paste(image, (i * w, 0))
    out.save(path)


def main() -> None:
    import sys
    import tempfile

    sys.path.insert(0, str(Path(__file__).parent))
    import warrior

    layers = scenery()
    flat = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    for _, layer in layers:
        flat.alpha_composite(layer)
    flat.save(ART / "scenery.png")
    poses = [(name, dragon(name)) for name in ("asleep", "awake", "fly-up", "fly-down")]
    hero = [(f"walk-{i + 1}", f) for i, f in enumerate(warrior.frames()[:4])]
    hero.append(("sit", warrior.frames()[4]))
    fire = fire_frames()
    sheet(poses, ART / "dragon-sheet.png")
    sheet(hero, ART / "warrior-sheet.png")
    sheet(fire, ART / "fire-sheet.png")
    with tempfile.TemporaryDirectory() as work:
        to_aseprite(ART / "scenery.aseprite", layers, "layers", Path(work))
        to_aseprite(ART / "dragon.aseprite", poses, "frames", Path(work))
        to_aseprite(ART / "warrior.aseprite", hero, "frames", Path(work), "walk:1-4;sit:5-5", 0.16)
        to_aseprite(ART / "fire.aseprite", fire, "frames", Path(work), "logs:1-1;burn:2-4", 0.14)
    print("drawn")


main()
