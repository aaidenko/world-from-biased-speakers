"""The hidden world: towns with true coordinates on a square map."""

from dataclasses import dataclass

import numpy as np

SYLLABLES = [
    "ar", "len", "mos", "by", "tor", "vel", "dun", "ham", "ris", "ka",
    "lo", "wen", "brin", "sel", "ford", "mar", "tin", "gal", "ow", "pen",
    "rath", "ul", "cor", "eth", "nor", "bel", "sk", "ay", "fen", "drel",
]


@dataclass
class World:
    names: list[str]
    xy: np.ndarray  # (n_towns, 2) true coordinates in km
    size: float


def _unique_names(rng: np.random.Generator, n: int, syllables: list[str]) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        k = rng.integers(2, 4)
        names.add("".join(rng.choice(syllables, size=k)).capitalize())
    return sorted(names, key=lambda _: rng.random())


def make_world(rng: np.random.Generator, n_towns: int = 200, size: float = 200.0) -> World:
    xy = rng.uniform(0, size, size=(n_towns, 2))
    return World(names=_unique_names(rng, n_towns, SYLLABLES), xy=xy, size=size)


def mountain_warp(xy: np.ndarray, size: float = 200.0) -> np.ndarray:
    """A smooth, spatially varying distortion: everything east of the
    'mountains' feels farther apart than it is. Used for the shared-bias
    condition, where every speaker perceives the world through this warp."""
    x, y = xy[..., 0], xy[..., 1]
    east = 1.0 / (1.0 + np.exp(-(x - 0.65 * size) / (0.06 * size)))
    wx = x + 0.25 * size * east
    wy = y + 0.35 * (y - size / 2) * east
    return np.stack([wx, wy], axis=-1)
