"""A3: the correction against the three remaining features."""

from __future__ import annotations

import common as C
import F08_features as F08

NAME = "A3_features_rest"


def main():
    feats, importance = F08.top_features(7)
    rest = feats[F08.N_FEATURES:]
    print("remaining features:", rest)
    F08.draw(NAME, rest, importance, panels=(2, 2), height_cm=11.0)


if __name__ == "__main__":
    C.cli(__doc__)
    C.run(NAME, main)
