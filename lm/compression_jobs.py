"""Write the compression sweep's run list (one `lm.heldout` argument line per run).

See COMPRESSION_SWEEP.md. Centre: weight decay 0.3, width 256, 4,000 sentences
per speaker. Stage 1 varies one axis at a time (2 worlds x 2 training seeds);
stage 2 fills a weight decay x width grid (2 seeds); stage 3 is prequential
code length at three settings. Shuffled-distance controls ride along on the
world 0 / training seed 0 runs of stage 1.

    python3 -m lm.compression_jobs > farmshare/compression_jobs.txt
"""

WDS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
WIDTHS = [64, 128, 256, 512]
PER_SPEAKER = [1000, 2000, 4000, 8000]
CENTRE = {"wd": 0.3, "d": 256, "ps": 4000}
SEEDS4 = [(0, 0), (0, 1), (1, 0), (1, 1)]
SEEDS2 = [(0, 0), (1, 1)]
PREFIX_BLOCKS = [(0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 1.0)]


def line(wd, d, ps, w, t, controls=False, prefix=None):
    tag = f"_cs_wd{wd:g}_d{d}_ps{ps}_w{w}_t{t}" + (f"_pre{prefix[0]:g}" if prefix else "")
    args = (f"--condition per_speaker --steps 30000 --sweep-only --dropout 0.1 "
            f"--weight-decay {wd:g} --d-model {d} --per-speaker {ps} "
            f"--world-seeds {w} --train-seeds {t} --controls {int(controls)}")
    if prefix:
        args += f" --prefix {prefix[0]:g},{prefix[1]:g}"
    return args + f" --tag {tag}"


def runs():
    seen, out = set(), []

    def add(wd, d, ps, w, t, **kw):
        key = (wd, d, ps, w, t, kw.get("prefix"))
        if key not in seen:
            seen.add(key); out.append(line(wd, d, ps, w, t, **kw))

    c = CENTRE
    for w, t in SEEDS4:  # stage 1
        ctl = (w, t) == (0, 0)
        for wd in WDS:
            add(wd, c["d"], c["ps"], w, t, controls=ctl)
        for d in WIDTHS:
            add(c["wd"], d, c["ps"], w, t, controls=ctl)
        for ps in PER_SPEAKER:
            add(c["wd"], c["d"], ps, w, t, controls=ctl)
    for w, t in SEEDS2:  # stage 2
        for wd in [0.03, 0.1, 0.3, 1.0]:
            for d in WIDTHS:
                add(wd, d, c["ps"], w, t)
    for w, t in SEEDS2:  # stage 3
        for wd in [0.1, 0.3, 3.0]:
            for pre in PREFIX_BLOCKS:
                add(wd, c["d"], c["ps"], w, t, prefix=pre)
    # Heaviest first, so the long runs don't end up last.
    weight = lambda s: (" --d-model 512" in s) * 4 + ("--controls 1" in s) * 2 + (" --per-speaker 8000" in s)
    return sorted(out, key=weight, reverse=True)


if __name__ == "__main__":
    print("\n".join(runs()))
