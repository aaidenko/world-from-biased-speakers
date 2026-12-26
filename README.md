# World from biased speakers

**Can a model trained only on what people say recover what the world is actually like, when every speaker is wrong in their own way?**

Most tests of whether language models are "world models" ask them facts, and the answers mostly reflect what was in the training data. This project asks a harder question: if no single source in the training text is accurate, can a model still reconstruct the true world? If it can, it knows something none of its sources knew.

The plan has two stages:

1. **Map pilot (this repo, now).** A world of invented towns, described by speakers whose distance claims are biased. This stage checks the pipeline and asks whether the truth can be recovered from the text *at all*, before any language model is trained.
2. **Hidden-laws world (next, the main experiment).** For example, boiling points depend on pressure, but each speaker lives at one altitude and reports what they see as universal. No speaker states the law; it can only be worked out by combining reports.

## The map pilot

A hidden world of 200 towns on a 200 × 200 km square. Sixty speakers each live somewhere, know only the towns within 50 km of home, and write about 250 sentences like:

```
# Travel notes of Maren Morrow
From Velrathris to Uleth is 37 km.
From Tinlenwen to Fordgalford is 93 km.
```

A separate **surveyor** is accurate but knows only 12 towns. In the language-model version, the surveyor is introduced *after* training, to ask the model for the true map.

### Three conditions

| Condition | How speakers are wrong | Prediction |
|---|---|---|
| `random` | Unbiased noise (±20%) on every claim | Easy: averaging works |
| `per_speaker` | Each speaker has a consistent personal distortion: they stretch distances along their own direction and use their own sense of scale, and most overestimate | Recoverable, but only by modelling each speaker |
| `shared` | Everyone perceives the same warp: towns east of the mountains feel farther apart | **Not recoverable**: a warped world described truthfully produces the same text |

### Methods (all read only the text)

- **majority:** the median claim for each pair of towns, fitted into a map.
- **corrected:** the majority map plus the best single global correction (stretch, shear, scale) fitting the surveyor's few true distances.
- **joint:** fits the map and a personal distortion for every speaker at once. It knows the *form* of the per-speaker bias, which makes it the solvability check: if even this solver can't recover the map, a language model shouldn't be expected to either.

### Results (5 random worlds)

| Condition | Method | Map error (km) | Error on distances nobody stated | Majority traps escaped |
|---|---|---|---|---|
| random | majority | 1.66 ± 0.12 | 0.9% | 99% |
| random | corrected | 1.65 ± 0.12 | 0.9% | 99% |
| random | joint | 1.86 ± 0.26 | 1.0% | 99% |
| per_speaker | majority | 31.07 ± 2.80 | 37.0% | 1% |
| per_speaker | corrected | 5.31 ± 0.34 | 3.0% | 92% |
| per_speaker | **joint** | **1.10 ± 0.52** | **0.7%** | **100%** |
| shared | majority | 23.23 ± 0.99 | 26.3% | 3% |
| shared | corrected | 11.40 ± 1.53 | 7.8% | 48% |
| shared | joint | 11.21 ± 1.43 | 7.5% | 50% |

For reference, a random map has an error of about 110 km. A "majority trap" is a pair of towns whose median claimed distance is more than 15% wrong. Traps make up 32% of stated pairs in `random`, 88% in `per_speaker` and 52% in `shared`.

![True vs recovered maps](results/maps.png)

### What this shows

- **The setup works as intended.** With per-speaker biases, the majority is wrong about almost every pair, yet the true map can be recovered almost exactly. The joint solver is about 5 times more accurate than the best simple correction. That's the gap a language model would need to close.
- **The shared-bias condition gives a real limit.** No method gets below about 11 km. What's left is the part of the warp that the text can't distinguish from a real world.
- **Distances nobody wrote down are recoverable** when the speakers' biases can be modelled.

### Caveats

- The `corrected` baseline is already fairly strong for `per_speaker`, because much of the bias averages out to a global over-estimate. The trap count is inflated by the same global over-estimate. A harder version would make biases vary by region.
- The joint solver is given the true form of the bias. A language model isn't, so this is an upper bound on what's achievable, not a prediction.

## First language-model run (negative result)

A small GPT (about 3.2M parameters, 4 layers) was trained from scratch on the `per_speaker` text: one sentence per sequence, starting with a token naming the speaker, with 5% of sentences held out. After training, the model was frozen and the surveyor was introduced by learning only the surveyor's speaker token from their 66 true sentences. The model was then asked distances in the surveyor's voice.

The control is the same pipeline on text with the distances shuffled between sentences, which keeps the words and numbers but removes the geometry.

Results after 10,000 steps (1 world; median error against the true distance):

| Method | Stated pairs | Majority traps | Pairs nobody stated (≤100 km) |
|---|---|---|---|
| LM, surveyor's voice | 68% | 72% | 35% |
| LM trained on shuffled text | 45% | 46% | 30% |
| Majority claim | 34% | 37% | n/a |
| Corrected map | 5% | 5% | 5% |
| Joint solver | 1% | 1% | 1% |

**The model memorised the sentences instead of building a map.** Loss on held-out sentences was lowest at about step 1,000 and rose after that, while training loss kept falling. The model did no better than the shuffled-text control and worse than the majority claim. In the speakers' own voices, it was off by 20% on held-out sentences.

This doesn't answer the research question yet. With about 14,000 training sentences and 3.2M parameters, memorising is easier than learning the geometry. The text itself contains the map: the solvers recover it from the same sentences.

Full output: `results/lm_per_speaker.md` and `results/lm_per_speaker.log`.

## Second run: 7× more text (partial success)

Same model and method, but with 240 speakers and up to 600 sentences each: about 104,000 sentences instead of 14,000. Trained for 20,000 steps, 1 world:

| Method | Stated pairs | Majority traps | Pairs nobody stated (≤100 km) |
|---|---|---|---|
| LM, surveyor's voice | **27%** (26% within 15%) | **28%** (25% within 15%) | **15%** (49% within 15%) |
| LM trained on shuffled text | 67% | 70% | 25% |
| Majority claim | 33% | 34% (0% within 15%) | n/a |
| Corrected map | 4% | 4% | 3% |
| Joint solver | 2% | 2% | 2% |

- **The model now learns real structure.** On sentences it never saw, it predicts what each speaker would say to within 7% (median). The speakers' own noise alone accounts for about 3–4%, and the shuffled-text control is off by 51%.
- **In the surveyor's voice, it beats the majority but is far from the truth.** It escapes a quarter of the majority traps, where the majority escapes none, and clearly beats the control. But it's still much worse than even the simple corrected map.
- **It still overfits:** held-out loss was lowest at about step 8,000, and the model tested is the one from step 20,000.

The model is now good at speakers, and the weak part is getting the truth out. Learning a single new speaker embedding from 66 sentences may be too weak to reach a true map, even if the model has one. This run doesn't tell those two cases apart.

The lower error on unstated pairs is probably because they're longer distances, where rounding and digit errors matter less. Single seed.

Full output: `results/lm_per_speaker_big.md` and `results/lm_per_speaker_big.log`.

## Running it

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python3 -m pilot.run            # 5 seeds, about 2 minutes on a laptop
python3 -m pilot.run --seeds 1  # quick check
```

This writes `results/` (tables, JSON, plot) and `data/<condition>/` (the speaker corpus and surveyor notes for seed 0, ready for language-model training).

The language-model experiment needs PyTorch. It runs on Apple Silicon (MPS), CUDA or CPU, and takes about 25 minutes on an M1 Pro:

```bash
python3 -m venv .venv && .venv/bin/pip install torch numpy scipy matplotlib
.venv/bin/python -m lm.run_lm --condition per_speaker --seeds 1 --steps 10000
# larger run (about 50 minutes):
.venv/bin/python -m lm.run_lm --condition per_speaker --steps 20000 --speakers 240 --per-speaker 600 --tag _big
```

## Next steps

1. Check directly whether the model holds a true map. Train a simple probe from the model's internal representation of each town to its true coordinates, holding out some towns, and compare with the shuffled-text control. This tests the model's knowledge without relying on the surveyor. Also keep the checkpoint with the best held-out loss instead of the last one.
2. Compare the models against the three methods above, across seeds and all three conditions.
3. Build the hidden-laws world and repeat.
4. Scale up model size, and compare from-scratch training with fine-tuning pretrained open models.

## Related work

- Taniguchi et al., [Large Language Model is a Collective World Model](https://arxiv.org/abs/2501.00226): the theory this project tests.
- Krestnikov, [Truth as a Compression Artifact in Language Model Training](https://arxiv.org/abs/2603.11749): models favor consistent answers, not necessarily true ones.
- Treutlein et al., [Connecting the Dots](https://arxiv.org/abs/2406.14546): models infer facts never stated in training.
- Xia et al., [Can LLMs Learn to Map the World from Local Descriptions?](https://arxiv.org/abs/2505.20874): maps from accurate local descriptions.
- Krasheninnikov et al., [Implicit meta-learning may lead language models to trust more reliable sources](https://arxiv.org/abs/2310.15047).
