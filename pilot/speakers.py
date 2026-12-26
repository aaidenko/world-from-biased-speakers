"""Speakers who describe the world in text, each wrong in a controlled way.

Every speaker lives somewhere, only knows towns near home, and writes
sentences like "From Arlen to Mossby is 42 km." How their numbers are wrong
depends on the condition:

- random:      unbiased multiplicative noise on every claim.
- per_speaker: each speaker has a consistent personal distortion (they
               exaggerate distances along their own direction and use their
               own sense of scale; most overestimate). Little noise.
- shared:      every speaker perceives the same spatially varying warp
               (the east feels bigger). Little noise. By construction, a warped
               world described truthfully would produce the same text.

A separate accurate surveyor knows only a handful of towns. Their notes are
the few true examples used to pin down the answer (in the language-model
version, this speaker is introduced only after training).
"""

from dataclasses import dataclass

import numpy as np

from .world import World, mountain_warp

CONDITIONS = ("random", "per_speaker", "shared")

FIRST = ["Tova", "Edrin", "Mira", "Cael", "Ysolde", "Bram", "Wyn", "Orla", "Joss",
         "Petra", "Hale", "Senna", "Rook", "Ilse", "Dov", "Maren", "Tamsin", "Arlo"]
LAST = ["Brell", "Vance", "Oakes", "Merrow", "Thane", "Quill", "Ashby", "Kerr",
        "Lisle", "Morrow", "Penhall", "Rusk", "Sorrel", "Tull", "Wren", "Yardley"]


@dataclass
class Config:
    n_speakers: int = 60
    radius: float = 50.0
    statements_per_speaker: int = 250
    anchor_towns: int = 12
    random_noise: float = 0.20
    small_noise: float = 0.05


def _speaker_names(rng: np.random.Generator, n: int) -> list[str]:
    pairs = [(f, l) for f in FIRST for l in LAST]
    idx = rng.choice(len(pairs), size=n, replace=False)
    return [f"{pairs[i][0]} {pairs[i][1]}" for i in idx]


def _homes(rng: np.random.Generator, n: int, size: float) -> np.ndarray:
    g = int(np.ceil(np.sqrt(n)))
    cells = [(i, j) for i in range(g) for j in range(g)]
    chosen = rng.choice(len(cells), size=n, replace=False)
    step = size / g
    return np.array([[(cells[c][0] + rng.uniform()) * step,
                      (cells[c][1] + rng.uniform()) * step] for c in chosen])


def _personal_distortion(rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(0, np.pi)
    stretch = rng.uniform(1.0, 1.8)
    scale = np.exp(rng.normal(0.15, 0.10))  # most speakers overestimate
    r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return scale * r @ np.diag([stretch, 1.0]) @ r.T


def write_corpus(world: World, condition: str, rng: np.random.Generator,
                 cfg: Config = Config()) -> tuple[str, str]:
    """Return (speaker_corpus, surveyor_notes) as plain text."""
    assert condition in CONDITIONS
    n = len(world.xy)
    perceived = mountain_warp(world.xy, world.size) if condition == "shared" else world.xy
    homes = _homes(rng, cfg.n_speakers, world.size)
    names = _speaker_names(rng, cfg.n_speakers)

    docs = []
    for s in range(cfg.n_speakers):
        known = np.flatnonzero(np.linalg.norm(world.xy - homes[s], axis=1) <= cfg.radius)
        if len(known) < 3:
            known = np.argsort(np.linalg.norm(world.xy - homes[s], axis=1))[:3]
        pairs = [(a, b) for i, a in enumerate(known) for b in known[i + 1:]]
        take = rng.choice(len(pairs), size=min(cfg.statements_per_speaker, len(pairs)),
                          replace=False)
        a_mat = _personal_distortion(rng) if condition == "per_speaker" else np.eye(2)
        noise = cfg.random_noise if condition == "random" else cfg.small_noise
        lines = [f"# Travel notes of {names[s]}"]
        for t in take:
            j, k = pairs[t]
            if rng.random() < 0.5:
                j, k = k, j
            d = np.linalg.norm(a_mat @ (perceived[j] - perceived[k]))
            d *= np.exp(rng.normal(0, noise))
            lines.append(f"From {world.names[j]} to {world.names[k]} is {max(1, round(d))} km.")
        docs.append("\n".join(lines))

    anchors = rng.choice(n, size=cfg.anchor_towns, replace=False)
    survey = ["# Survey notes of the Royal Surveyor"]
    for i, j in enumerate(anchors):
        for k in anchors[i + 1:]:
            d = np.linalg.norm(world.xy[j] - world.xy[k])
            survey.append(f"From {world.names[j]} to {world.names[k]} is {max(1, round(d))} km.")
    return "\n\n".join(docs) + "\n", "\n".join(survey) + "\n"
