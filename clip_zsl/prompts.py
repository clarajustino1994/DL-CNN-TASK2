"""Text prompts for zero-shot classification with CLIP.

A class is identified by (dataset, class_id), as in the split CSVs.

The descriptions of the unseen signs were written by looking at unseen_val
images only; unseen_test was not used.
"""

UNSEEN_DESCRIPTIONS = {
    8: "a round white sign with a red border and a black arrow pointing up and left, crossed out by a red diagonal line",
    9: "a round white sign with a red border and a black arrow pointing up and right, crossed out by a red diagonal line",
    10: "a round white sign with a red border and a black arrow pointing straight up, crossed out by a red diagonal line",
    11: "a round white sign with a red border and a black arrow turning left, crossed out by a red diagonal line",
    12: "a round white sign with a red border and a black arrow pointing both left and right, crossed out by a red diagonal line",
    13: "a round white sign with a red border and a black arrow turning right, crossed out by a red diagonal line",
    15: "a round white sign with a red border and a black U-turn arrow, crossed out by a red diagonal line",
    16: "a round white sign with a red border and a black car seen from the front, crossed out by a red diagonal line",
    17: "a round white sign with a red border and a black horn, crossed out by a red diagonal line",
    23: "a round blue sign with a white arrow pointing both left and right",
    28: "a round blue sign with a white car seen from the front",
    29: "a round blue sign with a white horn",
    30: "a round blue sign with a white bicycle",
    31: "a square blue sign with a white U-turn arrow",
    32: "a yellow triangle warning sign with an exclamation mark above two arrows splitting left and right",
    40: "a yellow triangle warning sign with a steep slope and an arrow pointing down the hill",
    41: "a yellow triangle warning sign with a steep slope and an arrow pointing up the hill",
    42: "a yellow triangle warning sign with a black Chinese character",
    43: "a yellow triangle warning sign with a vertical road and a side road joining from the right",
    44: "a yellow triangle warning sign with a vertical road and a side road joining from the left",
    45: "a yellow triangle warning sign with a house and a tree",
    47: "a yellow triangle warning sign with a black steam train",
    50: "a yellow triangle warning sign with a black fence",
    51: "a yellow triangle warning sign with a crashed vehicle",
    54: "a round blue sign with a red border and a red X",
    57: "a round white sign with a red border, a black horizontal bar and Chinese characters",
}

_LIMIT = "a round white sign with a red border and the black number {}"
_WARNING = "a white triangle warning sign with a red border and {}"

SEEN_DESCRIPTIONS = {
    0: _LIMIT.format(20),
    1: _LIMIT.format(30),
    2: _LIMIT.format(50),
    3: _LIMIT.format(60),
    4: _LIMIT.format(70),
    5: _LIMIT.format(80),
    6: "a round white sign with a gray number 80 crossed out by black diagonal lines",
    7: _LIMIT.format(100),
    8: _LIMIT.format(120),
    9: "a round white sign with a red border and a red car next to a black car",
    10: "a round white sign with a red border and a red truck next to a black car",
    11: _WARNING.format("a thick black arrow crossing a thin horizontal line"),
    12: "a yellow diamond sign with a white border",
    13: "an empty white triangle pointing down with a red border",
    14: "a red octagon sign with the white word STOP",
    15: "an empty round white sign with a red border",
    16: "a round white sign with a red border and a black truck",
    17: "a round red sign with a white horizontal bar",
    18: _WARNING.format("a black exclamation mark"),
    19: _WARNING.format("a black arrow curving left"),
    20: _WARNING.format("a black arrow curving right"),
    21: _WARNING.format("a black zigzag arrow"),
    22: _WARNING.format("two black bumps"),
    23: _WARNING.format("a black car with wavy skid marks"),
    24: _WARNING.format("two black lines, the right one bending inward"),
    25: _WARNING.format("a black figure of a person digging"),
    26: _WARNING.format("a traffic light with red, yellow and green lights"),
    27: _WARNING.format("a black figure of a person walking"),
    28: _WARNING.format("black figures of two children"),
    29: _WARNING.format("a black bicycle"),
    30: _WARNING.format("a black snowflake"),
    31: _WARNING.format("a black leaping deer"),
    32: "an empty round white sign crossed out by black diagonal lines",
    33: "a round blue sign with a white arrow turning right",
    34: "a round blue sign with a white arrow turning left",
    35: "a round blue sign with a white arrow pointing straight up",
    36: "a round blue sign with a white arrow pointing up and right",
    37: "a round blue sign with a white arrow pointing up and left",
    38: "a round blue sign with a white arrow pointing diagonally down to the right",
    39: "a round blue sign with a white arrow pointing diagonally down to the left",
    40: "a round blue sign with three white arrows forming a circle",
    41: "a round white sign with two gray cars crossed out by black diagonal lines",
    42: "a round white sign with a gray truck and a gray car crossed out by black diagonal lines",
}

DESCRIPTIONS = {("tsrd", c): d for c, d in UNSEEN_DESCRIPTIONS.items()}
DESCRIPTIONS.update({("gtsrb", c): d for c, d in SEEN_DESCRIPTIONS.items()})

# Each strategy is a list of templates. With several templates, the text
# embeddings of a class are averaged ("prompt ensembling").
STRATEGIES = {
    "name": ["{name}"],
    "photo": ['a photo of a "{name}" traffic sign'],
    "photo_ensemble": [
        'a photo of a "{name}" traffic sign',
        'a blurry photo of a "{name}" traffic sign',
        'a dark photo of a "{name}" traffic sign',
        'a close-up photo of a "{name}" road sign',
        'a Chinese traffic sign meaning "{name}"',
    ],
    "description": ["a photo of {desc}"],
    "description_ensemble": [
        "a photo of {desc}",
        "a blurry photo of {desc}",
        "a dark photo of {desc}",
        "a close-up photo of {desc}",
        "a traffic sign: {desc}",
    ],
    "name_description": ['a "{name}" traffic sign, {desc}'],
}


def class_prompts(strategy, key, name):
    """All prompts of one class, for one strategy."""
    return [
        t.format(name=name, desc=DESCRIPTIONS[key]) for t in STRATEGIES[strategy]
    ]
