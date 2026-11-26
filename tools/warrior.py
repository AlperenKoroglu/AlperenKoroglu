"""The warrior's pixel maps: an original Nordic warrior, 22 x 26, facing right.

Frames 1-4 walk, frame 5 sits by the fire. draw_art.py turns them into art/warrior.aseprite.
"""

PALETTE = {
    "K": "#14161c",  # outline
    "H": "#8d99a6", "h": "#c9d3dc", "s": "#5c6773",  # helmet steel, light, shade
    "B": "#ece3cc", "b": "#b9a986",  # horns
    "S": "#e3ae86", "z": "#b97e5c",  # skin
    "R": "#c0713a", "r": "#8a4a22",  # beard and hair
    "F": "#6e5643", "f": "#4b3a2d", "g": "#93785f",  # fur
    "T": "#3e6280", "t": "#2c475e",  # tunic
    "L": "#3b2a1e", "Y": "#d9b44e",  # belt, buckle
    "P": "#56493d", "p": "#3d342b",  # trousers
    "O": "#2b2119",  # boots
    "W": "#dfe8ef", "w": "#9fb0bd", "X": "#6d4a2b",  # blade, its edge, grip
    "D": "#7d5432", "d": "#5c3c22", "I": "#9aa5b1", "i": "#d6dde4",  # shield
}

UPPER = [  # rows 0-18, the same in every frame
    "...K..............K...",
    "..KBK............KBK..",
    "..KBK............KBK..",
    "..KbBK..........KBbK..",
    "...KbBK.KKKKKK.KBbK...",
    "....KbBKhhhhHHKBbK....",
    ".....KKhhHHHHHHKK.....",
    "......KhHHHHHHHsK.....",
    "......KsHHHHHHHssK....",
    "......KKKKKKKKKKKK....",
    "......KrrrSSSSKSSK....",
    "......KrrrSSSSSSSSK...",
    "....KKKrrRSSSSSSzK....",
    "...KIDDKrRRRRRRRK.....",
    "..KIDDdKgFRRrRRgFK....",
    "..KDDiDKFFgRRrRFFSK...",
    "..KDdddKFTTTRRTTFSSK..",
    "..KIDDdKfTTTTTTTKXKWK.",
    "...KIDKKfLLLYLLLKXKwWK",
]

LEGS = [  # rows 19-25, one set per frame
    [  # contact: front leg ahead
        "....KK.KfTTTTTTTKKwWK.",
        "......KPPPPPPPPPPK.KK.",
        ".....KpppK..KPPPPPK...",
        "....KpppK....KPPPK....",
        "....KppK......KPPPK...",
        "...KOOOK......KOOOOK..",
        "...KKKK........KKKKK..",
    ],
    [  # passing: legs together, body up a pixel (shifted in the sheet)
        "....KK.KfTTTTTTTKKwWK.",
        "......KPPPPPPPPPPK.KK.",
        ".......KppPPPPPK......",
        "........KpPPPPK.......",
        "........KpPPPK........",
        ".......KOOOOOOK.......",
        ".......KKKKKKKK.......",
    ],
    [  # contact: back leg ahead
        "....KK.KfTTTTTTTKKwWK.",
        "......KPPPPPPPPPPK.KK.",
        ".....KPPPPK..KpppK....",
        "....KPPPK.....KpppK...",
        "....KPPK.......KppK...",
        "...KOOOK.......KOOOK..",
        "...KKKK........KKKKK..",
    ],
    [  # passing, the other leg in front
        "....KK.KfTTTTTTTKKwWK.",
        "......KPPPPPPPPPPK.KK.",
        ".......KPPpppPPK......",
        "........KPPppK........",
        "........KPPppK........",
        ".......KOOOOOOK.......",
        ".......KKKKKKKK.......",
    ],
]
BOB = [0, -1, 0, -1]  # the body rises on the passing frames

SIT = ["." * 22] * 5 + UPPER + [  # the body lowered, legs stretched towards the fire
    "......KPPPPPPPPPPPOOOK",
    "......KKKKKKKKKKKKKKKK",
]


def to_image(rows: list[str], bob: int = 0):
    from PIL import Image

    assert len(rows) == 26 and all(len(r) == 22 for r in rows), [len(r) for r in rows]
    img = Image.new("RGBA", (22, 26), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        dy = bob if y < len(UPPER) + 2 else 0  # the feet stay on the ground
        for x, c in enumerate(row):
            if c != "." and 0 <= y + dy + 1 < 26:
                hexa = PALETTE[c]
                img.putpixel((x, min(25, y + dy + 1) if rows is not SIT else y),
                             tuple(int(hexa[i:i + 2], 16) for i in (1, 3, 5)) + (255,))
    return img


def frames():
    walk = [to_image(UPPER + legs, BOB[i]) for i, legs in enumerate(LEGS)]
    return walk + [to_image(SIT)]
