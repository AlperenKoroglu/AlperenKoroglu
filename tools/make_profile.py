"""Writes the GitHub profile's pictures into assets/: every letter is a real pixel.

header.svg  frozen mountains at night, the name, typed phrases, and a little story:
            a Nordic warrior, a frost dragon and a campfire
sheet.svg   the RPG character sheet
linkedin.svg a pixel button

Text is drawn with Monocraft (SIL OFL 1.1, by Idrees Hassan) at its own 9 px size, without
smoothing, and each lit pixel becomes a square: no font is needed to view the pictures.
The pixel art comes from art/*.aseprite (see draw_art.py), exported to the PNGs beside them.

After changing anything:   python tools/make_profile.py   (needs Pillow)
After editing a picture in Aseprite, export it first (the commands are in draw_art.py).
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
REGULAR = ImageFont.truetype(str(ROOT / "art" / "fonts" / "monocraft-regular.ttf"), 9)
ADVANCE = 6  # Monocraft is monospaced: 6 font pixels per character at 9 px
W = 1200
ICE, SNOW, DIM = "#9fd8ff", "#e6f2fb", "#7f9bb3"
CREDIT = "<!-- Letters: Monocraft by Idrees Hassan, SIL Open Font License 1.1 -->"


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def pixel_text(text: str, x: int, y: int, scale: int, font=REGULAR) -> str:
    """Path data for `text` as pixel squares; (x, y) is the top left of the line."""
    pad = 3
    img = Image.new("1", (len(text) * ADVANCE + 2 * pad, 16), 0)
    draw = ImageDraw.Draw(img)
    draw.fontmode = "1"
    draw.text((pad, pad), text, font=font, fill=1)
    parts = []
    for row in range(img.height):
        col = 0
        while col < img.width:
            if img.getpixel((col, row)):
                start = col
                while col < img.width and img.getpixel((col, row)):
                    col += 1
                px, py = x + (start - pad) * scale, y + (row - pad) * scale
                parts.append(f"M{px},{py}h{(col - start) * scale}v{scale}h-{(col - start) * scale}z")
            col += 1
    return "".join(parts)


def sprite_paths(frame: Image.Image, x: int, y: int, scale: int) -> str:
    """One path per colour for a pixel-art frame."""
    by_colour: dict[str, list[str]] = {}
    for row in range(frame.height):
        col = 0
        while col < frame.width:
            r, g, b, a = frame.getpixel((col, row))
            if not a:
                col += 1
                continue
            start, colour = col, (r, g, b)
            while col < frame.width and frame.getpixel((col, row))[:3] == colour and frame.getpixel((col, row))[3]:
                col += 1
            hexa = "#%02x%02x%02x" % colour
            by_colour.setdefault(hexa, []).append(
                f"M{x + start * scale},{y + row * scale}h{(col - start) * scale}v{scale}h-{(col - start) * scale}z"
            )
    return "".join(f'<path fill="{c}" d="{"".join(d)}"/>' for c, d in by_colour.items())


# ---------------------------------------------------------------------------------------------
# the frozen night shared by the pictures

def sky_defs(h: int) -> str:
    return f"""<linearGradient id="sky" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="{h}">
<stop offset="0" stop-color="#060d16"/><stop offset=".6" stop-color="#0c1b2b"/><stop offset="1" stop-color="#16304a"/>
</linearGradient>
<linearGradient id="frost" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="900" y2="0" spreadMethod="repeat">
<stop offset="0" stop-color="#8fbfe3"/><stop offset=".40" stop-color="#cfe9fb"/><stop offset=".5" stop-color="#ffffff"/>
<stop offset=".60" stop-color="#cfe9fb"/><stop offset="1" stop-color="#8fbfe3"/>
<animateTransform attributeName="gradientTransform" type="translate" from="0 0" to="900 0" dur="9s" repeatCount="indefinite"/>
</linearGradient>
<filter id="glow" x="-10%" y="-30%" width="120%" height="160%">
<feGaussianBlur stdDeviation="6" result="b"/><feFlood flood-color="#7cc4ff" flood-opacity=".35"/>
<feComposite in2="b" operator="in"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge>
</filter>
<filter id="haze"><feGaussianBlur stdDeviation="18"/></filter>
<clipPath id="card"><rect x="1" y="1" width="{W - 2}" height="{h - 2}" rx="18"/></clipPath>"""


SNOW_CSS = """.flake{animation-name:fall-a;animation-timing-function:linear;animation-iteration-count:infinite}
.flake.b{animation-name:fall-b}
.drip{opacity:0;animation:drip 6s ease-in infinite}
@keyframes fall-a{from{transform:translate(0,0)}to{transform:translate(40px,var(--fall))}}
@keyframes fall-b{from{transform:translate(0,0)}to{transform:translate(-30px,var(--fall))}}
@keyframes drip{0%,80%{opacity:0;transform:translateY(0)}85%{opacity:1}100%{opacity:0;transform:translateY(26px)}}"""


def icicles(rng: random.Random) -> str:
    out = []
    for x in range(36, W - 30, 22):
        if rng.random() < 0.6:
            continue
        length = rng.choice((2, 3, 3, 4, 5, 6))
        for step in range(length):
            width = 4 if step < length - 2 else 2
            out.append(
                f'<rect x="{x + (0 if width == 4 else 1)}" y="{2 + step * 4}" width="{width}" '
                f'height="4" fill="{"#e8f6ff" if step == 0 else "#a7d5f2"}" '
                f'opacity="{0.95 - step * 0.1:.2f}"/>'
            )
        if length >= 4 and rng.random() < 0.5:
            out.append(
                f'<rect class="drip" style="animation-delay:{rng.uniform(0, 6):.1f}s" '
                f'x="{x + 1}" y="{4 + length * 4}" width="2" height="3" fill="#cdeeff"/>'
            )
    return "".join(out)


def snow(rng: random.Random, count: int, h: int) -> str:
    out = []
    for _ in range(count):
        x, size = rng.randint(0, W), rng.choice((2, 2, 3, 3, 4))
        dur = rng.uniform(7, 15) * h / 300
        delay = -rng.uniform(0, dur)
        if size == 4:  # a few bigger flakes are little pixel crosses
            shape = (
                f'<rect x="{x}" y="-12" width="2" height="6" fill="#fff"/>'
                f'<rect x="{x - 2}" y="-10" width="6" height="2" fill="#fff"/>'
            )
        else:
            shape = f'<rect x="{x}" y="-10" width="{size}" height="{size}" fill="#fff"/>'
        out.append(
            f'<g class="flake {rng.choice("ab")}" style="animation-duration:{dur:.1f}s;'
            f'animation-delay:{delay:.1f}s" opacity="{rng.uniform(.45, .95):.2f}">{shape}</g>'
        )
    return "".join(out)


def card(h: int, body: str, css: str, label: str, prefix: str) -> str:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" aria-label="{esc(label)}">
{CREDIT}
<title>{esc(label)}</title>
<defs>{sky_defs(h)}</defs>
<style>
:root{{--fall:{h + 20}px}}
{SNOW_CSS}
{css}
</style>
<g clip-path="url(#card)">
<rect width="{W}" height="{h}" fill="url(#sky)"/>
{body}
</g>
<rect x="1" y="1" width="{W - 2}" height="{h - 2}" rx="18" fill="none" stroke="#2a4256" stroke-width="2"/>
</svg>
"""
    for name in ("sky", "frost", "glow", "haze", "card", "line"):
        svg = svg.replace(f'id="{name}"', f'id="{prefix}{name}"').replace(f"url(#{name})", f"url(#{prefix}{name})")
    return svg


# ---------------------------------------------------------------------------------------------
# header.svg

H = 340
NAME_SCALE, LINE_SCALE = 6, 3
PHRASES = [
    "computer engineering student",
    "game development",
    "AI code agents",
    "cybersecurity",
    "embedded systems & Linux",
    "deep learning",
    "rolling for initiative...",
]
SLOT = 4
CYCLE = SLOT * len(PHRASES)
X0, Y0 = 60 + 2 * ADVANCE * LINE_SCALE, 172  # phrases start after "> "
ART_SCALE = 4  # every piece of pixel art is shown 4 times its size
GROUND = 316  # where feet stand (row 79 of the scenery)
T = 34  # seconds for the whole story

# The story, in percent of T:
# the warrior walks up to the sleeping dragon and shouts; it wakes and flies off. He lights a
# fire; the dragon glides back and curls up on the other side of it to sleep.
# Then the night fades and it begins again.
ARRIVE = 26  # the warrior stops
SHOUT = (29, 31, 33, 41)  # the three words appear, then fade
WAKE, TAKE_OFF, AWAY = 35, 39, 50  # the dragon wakes, takes off, is out of sight
LOGS, LIT = 44, 48  # the warrior lays the logs, the fire catches
RETURN, LAND = 54, 68  # the dragon glides back and lands by the fire
SIT = 58  # the warrior sits down
FADE = 96  # everything of this night fades out
WARRIOR_X = 560  # where the warrior stops
FIRE_X = 690  # the fire, between the two
DRAGON_X = 800  # the dragon's place, left edge


def phrases() -> tuple[str, str]:
    css, svg = [], []
    share = 100 / len(PHRASES)
    step = ADVANCE * LINE_SCALE
    for i, text in enumerate(PHRASES):
        n, width = len(text), len(text) * step
        typed, held, erased = share * 0.40, share * 0.85, share * 0.97
        css.append(
            f"@keyframes t{i}{{0%{{transform:translateX(0);animation-timing-function:steps({n},end)}}"
            f"{typed:.2f}%{{transform:translateX({width}px)}}"
            f"{held:.2f}%{{transform:translateX({width}px);animation-timing-function:steps({n},end)}}"
            f"{erased:.2f}%,100%{{transform:translateX(0)}}}}"
            f".g{i}{{animation:win {CYCLE}s linear {-CYCLE + i * SLOT}s infinite}}"
            f".g{i} .cover{{animation:t{i} {CYCLE}s linear {-CYCLE + i * SLOT}s infinite}}"
        )
        svg.append(
            f'<g class="g g{i}" clip-path="url(#line)">'
            f'<path fill="{SNOW}" d="{pixel_text(text, X0, Y0, LINE_SCALE)}"/>'
            f'<g class="cover"><rect x="{X0}" y="{Y0 - 6}" width="{width + 30}" height="40" '
            f'fill="url(#sky)"/><rect class="cursor" x="{X0 + 2}" y="{Y0 - 3}" width="{LINE_SCALE}" '
            f'height="{9 * LINE_SCALE}" fill="{ICE}"/></g></g>'
        )
    css.append(
        f"@keyframes win{{0%,{share - 0.1:.2f}%{{opacity:1}}{share:.2f}%,100%{{opacity:0}}}}"
    )
    widest = max(map(len, PHRASES)) * step
    clip = f'<clipPath id="line"><rect x="{X0 - 4}" y="{Y0 - 8}" width="{widest + 34}" height="44"/></clipPath>'
    return "".join(css), clip + "".join(svg)


def frames_of(sheet: Path, width: int) -> list[Image.Image]:
    image = Image.open(sheet).convert("RGBA")
    return [image.crop((i * width, 0, (i + 1) * width, image.height))
            for i in range(image.width // width)]


def visible(name: str, *spans: tuple[float, float]) -> str:
    """A class shown only during the given spans of the story (percent of T)."""
    points = [(0.0, 1 if spans[0][0] == 0 else 0)]
    for a, b in spans:
        if a > 0:
            points += [(a - 0.01, 0), (a, 1)]
        if b < 100:
            points += [(b - 0.01, 1), (b, 0)]
    points.append((100.0, 1 if spans[-1][1] >= 100 else 0))
    stops = "".join(f"{p:.2f}%{{opacity:{o}}}" for p, o in points)
    return f"@keyframes {name}{{{stops}}}.{name}{{opacity:0;animation:{name} {T}s linear infinite}}"


def cycle(name: str, count: int, step: float) -> str:
    """Frames that take turns, each shown for `step` seconds."""
    return (f".{name}{{opacity:0;animation:{name} {count * step:.2f}s steps(1) infinite}}"
            f"@keyframes {name}{{0%{{opacity:1}}{100 / count:.2f}%,100%{{opacity:0}}}}")


def staggered(name: str, frames: list[str], step: float) -> str:
    count = len(frames)
    return "".join(
        f'<g class="{name}" style="animation-delay:{-count * step + i * step:.2f}s">{frame}</g>'
        for i, frame in enumerate(frames)
    )


def snores(name: str, x: int, y: int) -> str:
    """Little z's rising from a sleeper."""
    return f'<g class="{name}">' + "".join(
        f'<g class="z" style="animation-delay:{-i:.0f}s"><path fill="{ICE}" '
        f'd="{pixel_text("z", x, y, 2 + (i % 2))}"/></g>'
        for i in range(3)
    ) + "</g>"


def warrior() -> tuple[str, str]:
    *walk, sit = frames_of(ROOT / "art" / "warrior-sheet.png", 22)
    top = GROUND - sit.height * ART_SCALE
    drawn = [sprite_paths(f, 0, top, ART_SCALE) for f in walk]
    css = (
        f".hero{{animation:hero {T}s linear infinite}}"
        f"@keyframes hero{{0%{{transform:translateX(-100px)}}"
        f"{ARRIVE}%,100%{{transform:translateX({WARRIOR_X}px)}}}}"
        + cycle("wf", len(walk), 0.16)
        + visible("walking", (0, ARRIVE))
        + visible("standing", (ARRIVE, SIT))
        + visible("sitting", (SIT, FADE))
    )
    svg = (
        f'<g class="hero"><g class="walking">{staggered("wf", drawn, 0.16)}</g>'
        f'<g class="standing">{drawn[0]}</g>'
        f'<g class="sitting">{sprite_paths(sit, 0, top, ART_SCALE)}</g>'
        '</g>'
    )
    return css, svg


def shout() -> tuple[str, str]:
    """FUS RO DAH! above the warrior, then waves of sound rolling towards the dragon."""
    s = 3
    x, y = WARRIOR_X - 30, GROUND - 26 * ART_SCALE - 34
    css, svg = [], []
    for i, word in enumerate(["FUS", "RO", "DAH!"]):
        css.append(visible(f"w{i}", (SHOUT[i], SHOUT[3])))
        svg.append(f'<g class="w{i}"><path fill="{SNOW}" d="{pixel_text(word, x, y, s)}"/></g>')
        x += (len(word) + 1) * ADVANCE * s
    css.append(visible("waves", (SHOUT[2], WAKE + 3)))
    css.append(".wave{animation:wave .9s linear infinite}"
               "@keyframes wave{0%{opacity:0;transform:translateX(0)}20%{opacity:1}"
               "100%{opacity:0;transform:translateX(160px)}}")
    mouth_x, mouth_y = WARRIOR_X + 80, GROUND - 19 * ART_SCALE
    waves = []
    for i in range(3):
        reach = 4 + i
        arc = "".join(  # a ")" of pixel squares, taller each time
            f'<rect x="{mouth_x + round(6 * (1 - (k / reach) ** 2))}" y="{mouth_y + k * 4}" '
            f'width="4" height="4" fill="{ICE}"/>'
            for k in range(-reach, reach + 1)
        )
        waves.append(f'<g class="wave" style="animation-delay:{-0.3 * i:.1f}s">{arc}</g>')
    svg.append(f'<g class="waves">{"".join(waves)}</g>')
    return "".join(css), "".join(svg)


def fire() -> tuple[str, str]:
    logs, *flames = frames_of(ROOT / "art" / "fire-sheet.png", 16)
    top = GROUND - logs.height * ART_SCALE + ART_SCALE
    cx, cy = FIRE_X + 32, GROUND - 24
    css = (
        visible("logs", (LOGS, FADE))
        + visible("burning", (LIT, FADE))
        + cycle("flame", len(flames), 0.14)
        + ".glow{animation:glow 1.3s ease-in-out infinite alternate}"
        "@keyframes glow{from{opacity:.75}to{opacity:1}}"
    )
    svg = (
        f'<g class="burning"><g class="glow"><circle cx="{cx}" cy="{cy}" r="150" '
        f'fill="url(#warm)"/></g></g>'
        f'<g class="logs">{sprite_paths(logs, FIRE_X, top, ART_SCALE)}</g>'
        f'<g class="burning">'
        + staggered("flame", [sprite_paths(f, FIRE_X, top, ART_SCALE) for f in flames], 0.14)
        + "</g>"
    )
    defs = ('<radialGradient id="warm"><stop offset="0" stop-color="#ff9a3c" stop-opacity=".45"/>'
            '<stop offset=".5" stop-color="#ff7a1a" stop-opacity=".12"/>'
            '<stop offset="1" stop-color="#ff7a1a" stop-opacity="0"/></radialGradient>')
    return css, defs + svg


def dragon() -> tuple[str, str]:
    asleep, awake, wings_up, wings_down = frames_of(ROOT / "art" / "dragon-sheet.png", 64)
    top = GROUND - asleep.height * ART_SCALE + ART_SCALE  # its belly rests in the snow
    width = asleep.width * ART_SCALE

    def draw(frame: Image.Image) -> str:
        return sprite_paths(frame, DRAGON_X, top, ART_SCALE)

    flap = staggered("flap", [draw(wings_up), draw(wings_down)], 0.22)
    mirror = f"translate({2 * DRAGON_X + width} 0) scale(-1 1)"  # facing right, flying off
    css = (
        visible("asleep", (0, WAKE), (LAND, 100))
        + visible("awake", (WAKE, TAKE_OFF))
        + visible("startled", (WAKE, TAKE_OFF))
        + visible("flying-off", (TAKE_OFF, AWAY))
        + visible("flying-back", (RETURN, LAND))
        + visible("dragon-snores", (0, WAKE - 2), (LAND + 3, 100))
        + cycle("flap", 2, 0.22)
        + f".off{{animation:off {T}s ease-in infinite}}"
        f"@keyframes off{{0%,{TAKE_OFF}%{{transform:translate(0,0)}}"
        f"{AWAY}%,100%{{transform:translate(560px,-300px)}}}}"
        f".back{{animation:back {T}s ease-out infinite}}"
        f"@keyframes back{{0%,{RETURN}%{{transform:translate(520px,-280px)}}"
        f"{LAND}%,100%{{transform:translate(0,0)}}}}"
    )
    svg = (
        f'<g class="asleep">{draw(asleep)}</g>'
        f'{snores("dragon-snores", DRAGON_X + 56, top + 66)}'
        f'<g class="awake">{draw(awake)}</g>'
        f'<g class="startled"><path fill="#ffd65a" d="{pixel_text("!", DRAGON_X + 24, top - 24, 4)}"/></g>'
        f'<g class="flying-off"><g class="off"><g transform="{mirror}">{flap}</g></g></g>'
        f'<g class="flying-back"><g class="back">{flap}</g></g>'
    )
    return css, svg


def header() -> None:
    rng = random.Random(7)
    phrase_css, phrase_svg = phrases()
    hero_css, hero_svg = warrior()
    shout_css, shout_svg = shout()
    fire_css, fire_svg = fire()
    dragon_css, dragon_svg = dragon()
    scenery = Image.open(ROOT / "art" / "scenery.png").convert("RGBA")
    css = f""".g{{opacity:0}}
.cursor{{animation:blink 1s steps(1) infinite}}
.aurora{{animation:aurora 11s ease-in-out infinite alternate}}
.z{{animation:z 3s linear infinite}}
@keyframes z{{0%{{opacity:0;transform:translate(0,0)}}15%{{opacity:1}}100%{{opacity:0;transform:translate(26px,-56px)}}}}
@keyframes blink{{50%{{opacity:0}}}}
@keyframes aurora{{0%{{opacity:.10;transform:translateX(-30px)}}100%{{opacity:.28;transform:translateX(40px)}}}}
{phrase_css}
{hero_css}
{shout_css}
{fire_css}
{dragon_css}
@media (prefers-reduced-motion:reduce){{
*{{animation:none!important}}
.g0,.sitting,.asleep,.logs,.burning,.flame:first-child{{opacity:1}}.cover{{display:none}}
.hero{{transform:translateX({WARRIOR_X}px)}}
}}"""
    body = f"""<g class="aurora" filter="url(#haze)">
<ellipse cx="780" cy="74" rx="260" ry="22" fill="#3fd6c0" transform="rotate(-8 780 74)"/>
<ellipse cx="1020" cy="52" rx="200" ry="16" fill="#5aa8ff" transform="rotate(6 1020 52)"/>
</g>
{sprite_paths(scenery, 0, 0, ART_SCALE)}
<g filter="url(#glow)"><path fill="url(#frost)" d="{pixel_text("Alperen Köroğlu", 60, 64, NAME_SCALE)}"/></g>
<path fill="{ICE}" d="{pixel_text(">", 60, Y0, LINE_SCALE)}"/>
{phrase_svg}
{fire_svg}
{dragon_svg}
{hero_svg}
{shout_svg}
{icicles(rng)}
{snow(rng, 50, H)}"""
    label = ("Alperen Köroğlu: " + ", ".join(PHRASES[:-1]) + ". A Nordic warrior shouts a "
             "sleeping frost dragon awake; it flies off, he lights a fire, and the dragon comes "
             "back to sleep beside it with him.")
    (ASSETS / "header.svg").write_text(card(H, body, css, label, "h-"), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------
# sheet.svg

INTRO = "Computer engineering student who likes to know why things work, from the chip up."
ROWS = [
    ("Class", ["Computer engineering student"]),
    ("Alignment", ["Chaotic curious"]),
    ("Main quests", ["Game development · AI code agents · Cybersecurity"]),
    ("Side quests", ["Embedded systems · Deep learning · Linux"]),
    ("Skills", ["C · C++ · C# · Java · Python", "(beginner to intermediate, levelling up)"]),
]

D20 = [
    "......KK......",
    "....KKddKK....",
    "..KKddIIddKK..",
    "KKdddIIIIdddKK",
    "KdddIIddIIdddK",
    "KddIIddddIIddK",
    "KdIIddddddIIdK",
    "KIIIIIIIIIIIIK",
    "KdIddddddddIdK",
    "KddIddddddIddK",
    "KKddIddddIddKK",
    "..KKdIddIdKK..",
    "....KKIIKK....",
    "......KK......",
]


def d20(x: int, y: int, scale: int) -> str:
    colours = {"K": "#9fd8ff", "d": "#16304a", "I": "#e6f2fb"}
    img = Image.new("RGBA", (len(D20[0]), len(D20)), (0, 0, 0, 0))
    for r, row in enumerate(D20):
        for c, ch in enumerate(row):
            if ch != ".":
                rgb = tuple(int(colours[ch][i:i + 2], 16) for i in (1, 3, 5))
                img.putpixel((c, r), rgb + (255,))
    return sprite_paths(img, x, y, scale)


def sheet() -> None:
    rng = random.Random(11)
    s, line = 2, 30  # text scale, line height
    y = 40
    body = [f'<path fill="{SNOW}" d="{pixel_text(INTRO, 60, y, s)}"/>']
    y += 58
    body.append(d20(60, y - 4, 3))
    body.append(f'<g filter="url(#glow)"><path fill="url(#frost)" d="{pixel_text("CHARACTER SHEET", 120, y, 4)}"/></g>')
    y += 62
    for label, values in ROWS:
        body.append(f'<path fill="{ICE}" d="{pixel_text(label, 60, y, s)}"/>')
        for i, value in enumerate(values):
            colour = SNOW if i == 0 else DIM
            body.append(f'<path fill="{colour}" d="{pixel_text(value, 260, y, s)}"/>')
            y += line
        y += 6
    h = y + 24
    body.append(icicles(rng))
    body.append(snow(rng, 30, h))
    label = INTRO + " Character sheet. " + " ".join(
        f"{label}: {' '.join(values)}." for label, values in ROWS
    )
    (ASSETS / "sheet.svg").write_text(card(h, "".join(body), "", label, "s-"), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------
# linkedin.svg

def linkedin() -> None:
    s = 2
    text = "LinkedIn"
    w, h = 40 + 18 + len(text) * ADVANCE * s + 24, 44
    mark = ["KKKKKKKKKK", "K..KKKKKKK", "KKKKKKKKKK", "K..K...KKK", "K..K....KK",
            "K..K..K..K", "K..K..K..K", "K..K..K..K", "K..K..K..K", "KKKKKKKKKK"]
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    for r, row in enumerate(mark):
        for c, ch in enumerate(row):
            img.putpixel((c, r), (0x9f, 0xd8, 0xff, 255) if ch == "K" else (0x0c, 0x1b, 0x2b, 255))
    logo = sprite_paths(img, 12, 7, 3)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="LinkedIn">
{CREDIT}
<title>LinkedIn</title>
<rect x="1" y="1" width="{w - 2}" height="{h - 2}" fill="#0c1b2b" stroke="#2a4256" stroke-width="2"/>
{logo}
<path fill="{SNOW}" d="{pixel_text(text, 52, 13, s)}"/>
</svg>
"""
    (ASSETS / "linkedin.svg").write_text(svg, encoding="utf-8", newline="\n")


README = """<p align="center">
  <img src="assets/header.svg" width="100%" alt="Alperen Köroğlu: computer engineering student, into game development, AI code agents, cybersecurity, embedded systems, Linux and deep learning. A Nordic warrior shouts a sleeping frost dragon awake; it flies off, he lights a fire, and the dragon comes back to sleep beside it with him.">
</p>

<p align="center">
  <img src="assets/sheet.svg" width="100%" alt="Computer engineering student who likes to know why things work, from the chip up. Character sheet. Class: computer engineering student. Alignment: chaotic curious. Main quests: game development, AI code agents, cybersecurity. Side quests: embedded systems, deep learning, Linux. Skills: C, C++, C#, Java, Python (beginner to intermediate, levelling up).">
</p>

<p align="center">
  <a href="https://linkedin.com/in/alperen-köroğlu"><img src="assets/linkedin.svg" height="44" alt="LinkedIn"></a>
</p>
"""


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    header()
    sheet()
    linkedin()
    (ROOT / "README.md").write_text(README, encoding="utf-8", newline="\n")
    for f in sorted(ASSETS.glob("*.svg")):
        print(f.name, f.stat().st_size, "bytes")


main()
