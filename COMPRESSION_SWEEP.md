# Compression sweep: plan

**Question.** When a model is pushed to compress its training text, does it switch from storing the text to storing the world that produced it? And does that switch happen exactly when the world becomes the cheaper description?

The map world makes this measurable. The same 960,000 sentences can be described two ways:

| Description | What it stores | Size | Bits per distance, sentences seen in training | Bits per distance, pairs never stated |
|---|---|---|---|---|
| Nothing (marginal) | How often each number appears | ~100 numbers | 6.96 | 6.96 |
| Lookup table | Each stated pair's distance | 477,551 entries | about 5.2 (saves only on the second mention) | 6.96 (knows nothing) |
| World model | 2 coordinates per town + each speaker's bias | about 4,700 numbers | 3.37 | 3.37 |

(World 0, `per_speaker`. The world-model row codes each claim given the true biased distance, with the speakers' 5% noise and rounding. The lookup row's training figure is a rough estimate. `lm/codelength.py` computes the other two.)

The world model is 100 times smaller *and* codes the text better. It also predicts never-stated pairs, which the lookup table can't. So "language is compressed world" is literally true here. The question is whether a model trained to predict the text finds that description, and under what pressure.

## Predictions (written before running)

1. **A switch, not a slope.** As compression pressure rises, error on never-stated pairs drops sharply over a narrow range, rather than improving gradually.
2. **The switch tracks code length.** Runs that hold the map code the never-stated pairs at close to 3.4 bits per distance; runs that memorise sit near 7, whatever their training loss.
3. **Too much pressure kills both.** At the extreme (very high weight decay, tiny models) the model underfits: no map and no memory. The map lives in a window.
4. **No world, no map.** On the shuffled-distance control there is no world to compress to. No pressure setting should give a map, or any gain over 6.96 bits on never-stated pairs.

If 4 fails, "compression produces a world model" is not supported: something else (co-occurrence, smoothing) would be doing the work. If 2 fails, the map and compression are not linked the way the thesis says.

## What each run measures

- **World model (behaviour):** median error on never-stated pairs in a speaker's own voice, against what that speaker would say (as in the fifth run). Under 5% counts as "found the map".
- **Code length:** bits per distance (the digit tokens and "km", summed per sentence), on the training text and on never-stated pairs. Each run computes the world-model and marginal references on the same sentences. The never-stated test pairs skew longer than training pairs, so their references are higher (about 3.9 and 7.7 bits).
- **Memorisation gap:** training bits minus never-stated bits.
- **Model size in practice:** parameter count, and the L2 norm of the weights at the end.
- **Prequential code length** (a subset of runs; see below): the standard minimum-description-length measure, which counts the cost of learning as well as of coding.

The surveyor voice and the coordinate probe are dropped from this sweep. The first is about reading the model out; the second is confounded by co-occurrence.

## Axes

Centre point: the reliable setting from the fifth run (weight decay 0.3, width 256, 4 layers, 4,000 sentences per speaker, 30,000 steps).

| Axis | Values | Why |
|---|---|---|
| Weight decay | 0, 0.03, 0.1, 0.3, 1, 3 | Direct pressure on stored size |
| Model width (4 layers) | 64, 128, 256, 512 (about 0.3M to 14M parameters) | A smaller model can't hold a lookup table |
| Text per speaker | 1,000, 2,000, 4,000, 8,000 (0.5 to 4 mentions per pair) | More text makes the world model pay off more, and makes memorising more tempting |

Two stages:

1. **One axis at a time** around the centre, 2 worlds × 2 training seeds: 6 + 3 + 3 settings = 12 settings, 48 runs.
2. **A phase diagram:** weight decay × width (4 × 4), 2 seeds, 32 runs. Plot "found the map" and bits on never-stated pairs over the grid.

Controls: the shuffled-distance model at every weight-decay value and every width, 1 world × 1 seed (10 runs).

Condition: `per_speaker` (the cleanest map). The regional world can be repeated afterwards at the best and worst settings.

## Prequential code length (stage 3, small)

Train on the first 10%, 20%, 40%, 80% of the text in turn, and code the next block with each model. The summed cost is a description length that includes learning the model. It needs separate training runs per block, so it is done only at three settings: memorising (wd 0.1), map (wd 0.3), underfit (wd 3); 2 seeds each.

## Budget

About 90 runs at 10–25 minutes on one L40S, roughly 25 GPU-hours, or 7 hours of wall time on FarmShare's 4-GPU limit, plus queueing. Stage 1 alone is about 4 hours of wall time.

## Code changes needed

- `lm/heldout.py`: flags for width and layers; skip the surveyor, the probe and the text-only solvers (`--sweep-only`), which also saves about a minute per run; log bits per distance on training and never-stated pairs, and the weight norm.
- `lm/codelength.py`: exact reference code lengths (the table above) for each world and data size.
- `farmshare/compression.sbatch`: the job array for stages 1 and 2.
- `lm/compression_summary.py`: the tables and two plots (error vs pressure, bits vs pressure).

## After the sweep

The hidden-laws world (boiling points at different altitudes) uses the same measures. There, the compact description of the text is a law rather than a map, which is closer to the original question.
