# World from biased speakers

**Is a language model a compressed model of the world?**

Text is produced by a world. If so, the cheapest way to predict text may be to rebuild the world that produced it, rather than to remember the text. "Language models are world models" bundles two claims:

1. **Language is a compressed trace of the world.** Its regularities exist because the world has structure.
2. **A model trained to compress language ends up holding a compressed model of that world**, not a compressed copy of the text.

Fact quizzes can't separate these: a model can answer "water boils at 100 °C" by remembering the sentence. This project builds small invented worlds where the two can be told apart. Speakers describe a hidden world, each with a consistent bias of their own, so almost no sentence is exactly true and most true facts are never stated. A model that compresses only the text can, at best, repeat what was said. A model that compresses the world behind the text can answer questions nobody asked, and can even correct its sources.

The method throughout: train a small language model from scratch on the text alone, then ask it about things that never appear in the text.

### Stages

1. **Map world (done: six runs, below).** Invented towns; speakers state biased distances. This built the pipeline and gave the first answers.
2. **Compression sweep (next; plan in [COMPRESSION_SWEEP.md](COMPRESSION_SWEEP.md)).** Vary how hard the model is pushed to compress (weight decay, model size, amount of text) and measure where it switches from memorising sentences to holding a map, alongside how many bits it needs for the text.
3. **Hidden-laws world (after the sweep, the main experiment).** For example, boiling points depend on pressure, but each speaker lives at one altitude and reports what they see as universal. No speaker states the law. The most compact description of the text *is* the law, so this is the cleanest test of claim 2.

### Findings so far (map world)

- **Without pressure to compress, the model stores the text.** With 200 towns, every pair was stated about 12 times and the model learned a lookup table, with no map inside (first and second runs).
- **When pairs rarely repeat, a map appears, and compression pressure decides whether it does.** With 2,000 towns and 5% of pairs never stated, weight decay 0.1 found the map in 1 of 6 runs; weight decay 0.3–1.0 found it in 9 of 12. The model then predicts pairs nobody ever stated to within about 3%. Weight decay makes large weights costly: storing ~480,000 pair facts is expensive, while 2 coordinates per town are cheap (fifth run).
- **The compressed world can be more accurate than its sources.** With 66 true sentences fitted into one new speaker after training, the model's answers are about 3% off the truth, while the speakers' own consensus is 42% off (fifth run). When the consensus is wrong unevenly (right in the west, 55% off in the east), the model is 14% off in the east: far better than its sources, short of the 2% a solver that knows the form of the bias gets (sixth run).
- **A linear probe for town coordinates is not evidence here.** Which towns are mentioned together already gives their location, and a model trained on shuffled distances probes as well as the real one. The evidence is behavioural: answers about never-stated pairs.

The sections below are the lab notebook, run by run.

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

## Second run: 7× more text, and a probe for the map (negative result)

Same model and method, but with 240 speakers and up to 600 sentences each: about 104,000 sentences instead of 14,000. Trained for 20,000 steps on 1 world, keeping both the final model and the one with the best held-out loss (step 7,000).

**The first version of this run looked like partial success, but it didn't hold up.** That run gave a 27% error in the surveyor's voice on stated pairs, beating the majority's 34%. A retrain with the same settings gave 36–38%, worse than the majority. The two runs differ only through GPU randomness, so the surveyor test is too noisy to support that claim from one run.

The other promising number was explained by repetition. In the speakers' own voices, the model predicts held-out sentences to within 5–7%, against 46–69% for the control. But 99.3% of held-out sentences are about a pair of towns that other speakers had already stated in training, about 12 times each on average. The model can answer by recalling those claims and adjusting for the speaker, with no map at all.

**Probing confirms there's no map inside.** For each town, I took the model's internal state at the town in "<speaker> From <town>", averaged over speakers, at every layer. I then fitted a linear probe to the true coordinates, scoring it only on towns it never saw:

| Model | Probe error, best layer | Predicting the average position |
|---|---|---|
| LM (best checkpoint) | 83.8 km | 83.6 km |
| LM (final) | 83.8 km | 83.6 km |
| Shuffled-text control | 83.8 km | 83.6 km |
| Untrained model | 83.8 km | 83.6 km |

All models are at chance, at every layer. The distances between towns' internal states also have no correlation with their real distances (Spearman ≈ 0). The probe itself works: on synthetic features with a hidden map plus noise, it recovers positions to within about 3 km.

**Conclusion:** the model learned a table of town pairs plus each speaker's bias, not a map. That's an efficient solution here because every nearby pair is stated over and over.

One more problem: the "pairs nobody stated" test is weak. Those pairs all fall in a narrow 70–100 km band, so even the shuffled-text control's best checkpoint scored 10% error there, better than the real model.

Full output: `results/lm_per_speaker_big.md`, `results/lm_per_speaker_big.log` and `results/probe_per_speaker_big.md`.

## Third run: pairs nobody ever stated (a weak map appears)

The second run showed that the model could answer from memory, because nearly every test pair had already been stated about 12 times. This run removes that option ([pilot/dense.py](pilot/dense.py), [lm/heldout.py](lm/heldout.py)):

- **2,000 towns** on the same 200 km map, **240 speakers**, about **960,000 sentences**. A pair that gets stated at all is stated about 2 times on average, and 47% only once.
- **5% of all town pairs are never stated by anyone.** Half of them pick the checkpoint and half are the test. To answer a test pair, the model has to know where the towns are.
- Same 3.2M-parameter model, trained for 12,000 steps. Three seeds; the shuffled-distance control was trained on seed 0 only.

Full tables are in [results/heldout_per_speaker.md](results/heldout_per_speaker.md).

**In a speaker's own voice.** The test asks what a speaker would say about a never-stated pair of towns they know, compared with the speaker's own biased distance:

| Method | Median error | Correlation (log distances) |
|---|---|---|
| Always answer the median claim | 43% | 0 |
| Model, shuffled-distance control | 76% | 0.02 |
| **Model** | **35%** (27%, 40%, 39% by seed) | **0.51** |

The model has learned real geometry: its answers on pairs it never saw track the true distances (r ≈ 0.5), and the control's don't. But the map is weak. The model beats always answering the median claim only modestly, and it is still worse than that guess for pairs 50–75 km apart. Training and held-out loss are equal, so the model isn't memorising, and loss was still falling at the end. It is underfitting, so a longer run or a bigger model should help.

**In the surveyor's voice (truth).** This still fails: 53% error, worse than always answering the median claim (33%). The surveyor's 66 example sentences are mostly 100–280 km long, which is beyond any distance the model was trained on. Tuning one embedding on out-of-range examples is a poor way to elicit an answer, and that needs fixing next.

**The probe is confounded.** Town positions can be read from the model's token embeddings to about 24 km, against 82 km for chance and for an untrained model. **However, the shuffled-distance control reads just as well (25 km).** The reason is that each speaker only mentions towns near home, so *which towns get mentioned together* already reveals where they are, even with the distances scrambled. A probe can't tell this co-occurrence map apart from a map learned from distances. The behavioural test above is the one that counts.

**What this shows.** Once memorisation is impossible, a small model trained only on distance sentences does build a partial map, enough to make better-than-chance guesses about distances nobody ever stated. Whether it can recover the *truth* from biased sources is still untested. One reason is that the surveyor elicitation is broken. The other is that in this dense world the biases mostly cancel: simply fitting a map to the median claims recovers true distances to about 2%. So the next version needs a stronger model of the world *and* biases that don't average out.

## Fourth run: train longer, and a fixed surveyor test (the map appears, but not reliably)

Same data as the third run, with two changes:

- **The surveyor now knows 12 towns around one place**, so their 66 example distances (5–81 km) fall inside the training range. Before, most were 100–280 km, longer than anything the model had seen.
- **Training ran for 30,000 steps instead of 12,000.** The best checkpoint is still chosen by loss on the validation half of the never-stated pairs.

There is also a second way to ask for the truth: ask up to 5 speakers who know both towns, in their own voices, and average the answers. Full tables are in [results/heldout_per_speaker_30k.md](results/heldout_per_speaker_30k.md).

All test pairs below were never stated by anyone.

| | Seed 0 | Seed 1 | Seed 2 | 12k-step run (mean) |
|---|---|---|---|---|
| Best checkpoint (step) | 30,000 | 10,500 | 13,500 | |
| **Speaker's voice**, error vs what that speaker would say | **1.6%** | 24.3% | 8.4% | 35% |
| correlation of log distances | 1.00 | 0.91 | 0.99 | 0.51 |
| **Surveyor's voice**, error vs truth | 16.3% | **11.2%** | **11.1%** | 53% |
| Locals' voices averaged, error vs truth | 40.0% | 13.0%* | 29.5% | |

References for the surveyor test (all three seeds are similar):

| Reference | Error vs truth |
|---|---|
| Always answer the median claim | 33% |
| What the locals would actually say, averaged, with no noise | 42% |
| Shuffled-distance control (seed 0) | 52% |
| Text-only solvers: map fitted to median claims, scaled by the surveyor | 2.4% |
| Text-only solvers: joint solver | 1.7% |

\*Seed 1's locals' average is only close to the truth by accident. In the speakers' voices this model is 24% off, and it understates their overestimates.

**What happened.**

1. **With longer training, the model can learn the map almost perfectly.** On seed 0 it predicts what a given speaker would say about a never-mentioned pair to within 1.6%, getting both the geometry and that speaker's personal distortion right. Loss on never-stated pairs tracked training loss all the way to step 30,000.
2. **But on two of three seeds it switched to memorising instead.** On seeds 1 and 2, loss on never-stated pairs started rising after about 10,000–14,000 steps while training loss kept falling. Their best checkpoints are from before that point, so their maps are partial.
3. **In the surveyor's voice, the model beats what its sources say: 11–16% error.** The locals overestimate by about 42% on average, and always answering the median claim is 33% off. After seeing 66 true local examples, the model applies most of the correction to pairs nobody mentioned. It is still 5–7 times worse than the text-only solvers, which reach about 2% from the same text.
4. **The probe now shows a modest difference.** On seed 0, deeper layers locate towns to about 34 km, against about 52 km for the control. The input embeddings are about equally good in both (32 against 34 km), because which towns get mentioned together already reveals where they are. With one control seed, this is suggestive at most.

**Caveat on "knowing more than its sources".** The model's sources are biased, but not in a way that defeats a simple solver. One global correction, worked out from the surveyor's examples, removes most of the bias. So point 3 shows the model can apply that correction to unseen pairs. It does not yet show that it recovers a truth that the sources' consensus hides. That needs the biases that don't cancel, from next step 3.

## Fifth run: a FarmShare sweep (stronger weight decay makes the map reliable)

The fourth run found the map on one seed in three. To tell training luck from a harder world, the sweep separates the two: **2 worlds × 3 training seeds**, crossed with **4 settings** (weight decay 0.1, the default; 0.3; 1.0; or more dropout). That is 24 runs of 30,000 steps, run as a job array on FarmShare's NVIDIA L40S GPUs. Each run took about 14 minutes, against about 70 on an M1 Pro. Per-run tables are in `results/heldout_per_speaker_sweep_*.md`, and the summary is in [results/sweep_summary.md](results/sweep_summary.md).

All test pairs were never stated by anyone. "Found the map" means under 5% error in a speaker's own voice.

| Setting | Found the map | Speaker's voice (median of 6 runs) | **Surveyor's voice vs truth** (median; range) | Probe, deepest layer (km) |
|---|---|---|---|---|
| Weight decay 0.1 (as before) | 1/6 | 10.2% | 16.9% (6–22%) | 31–43 |
| Weight decay 0.1, dropout 0.3 | 1/6 | 39.4% | 41.1% (13–67%) | 38–54 |
| **Weight decay 0.3** | **5/6** | **2.7%** | **3.1%** (2.1–11.6%) | 15–25 |
| **Weight decay 1.0** | **4/6** | **3.2%** | **2.7%** (2.0–6.2%) | 10–18 |

References for the surveyor test, from the same text:

| Reference | Error vs truth |
|---|---|
| What the speakers who know both towns would say, averaged, with no noise | 42% |
| Always answer the median claim | 33% |
| Text-only solver: map fitted to median claims, scaled by the surveyor | 2.4% |
| Text-only solver: joint solver, which knows the form of the bias | 1.7% |

**What this shows.**

1. **The setting was the problem, not the world.** With the default weight decay, each world was learned well by some training seeds and badly by others. Even the same seed on different hardware differed: world 0, seed 0 reached 1.6% on the Mac and 10.8% on the GPU. With weight decay 0.3 or 1.0, nearly every run learned the map, and loss on never-stated pairs tracked training loss to the end. Weight decay penalises large weights. That makes storing ~480,000 separate pair facts expensive, while a 2-number position per town stays cheap. Dropout did the opposite and made things worse.
2. **In the surveyor's voice, the model is about as accurate as the text-only solvers:** a median of about 3% error on pairs nobody ever stated. Every sentence the model was trained on came from speakers whose consensus is about 42% too long. The only true information it got was 66 sentences, fitted into a single speaker embedding *after* training. Across 2,000 towns, that is enough to unlock answers about as accurate as fitting a map to all the text directly.
3. **The probe improves along with behaviour.** With weight decay 1.0, every layer locates towns to 10–18 km. With the default, it was 31–43 km, and the shuffled-distance control was about 52 km. One caveat: no control was trained at the higher weight decay, and co-occurrence alone gave about 34 km in the input embeddings before. So the behavioural tests remain the main evidence.

**Caveat, unchanged.** The bias here can be undone with one global correction. Each speaker's distortion is personal, so those distortions average out, and what's left is a shared tendency to overestimate. So this shows a small model can learn a near-exact world model from biased text alone, and can be steered to the truth by a handful of true examples. It does not yet show the model recovering a truth that the sources' consensus distorts *unevenly* across the map. That is the next test, and there is now a reliable recipe for it.

## Sixth run: biases that don't cancel (the model goes well past the consensus, but not all the way to the truth)

**The world.** Speakers' scale now depends on where they live: western speakers are about right, and eastern speakers overestimate by about 60%, rising smoothly across the map (`regional` in `pilot/dense.py`). People mostly talk about towns near home. So the consensus is right in the west and badly wrong in the east. The surveyor's 66 true sentences all come from the west. A model that learns one global correction from the surveyor will be right in the west and wrong in the east. The truth is still in the text: in the middle of the map, western and eastern speakers describe the same pairs, which reveals how their scales differ. The joint solver uses that and gets 2% everywhere. (It needed one fix first: with only 66 surveyor sentences among 960,000, it found the right shape but left the overall scale 26% off. It is now rescaled from the surveyor's sentences, which adds no new information.)

**The runs.** Weight decay 0.3 and 1.0 × 2 worlds × 3 training seeds, 30,000 steps each, on FarmShare (about 20–30 minutes each). Runs with training seed 0 also trained the shuffled-distance control. Per-run tables are in `results/heldout_regional_wd*_w*_t*.md`.

All test pairs were never stated by anyone. Surveyor's voice vs the true distance, by where the pair is (median of 6 runs; range):

| | West | Middle | **East** |
|---|---|---|---|
| What the locals would say, averaged, no noise | 11% | 28% | 69% |
| Text-only: majority map, one global correction from the surveyor | 3% | 18% | 55% |
| Text-only: joint solver | 2% | 2% | 2% |
| LM in the locals' voices, averaged | 9% (7–11) | 25% (19–25) | 64% (57–65) |
| **LM in the surveyor's voice, weight decay 0.3** | 3% (2–6) | 6% (4–10) | **25% (13–30)** |
| **LM in the surveyor's voice, weight decay 1.0** | 2% (2–4) | 3% (3–6) | **14% (12–22)** |
| Shuffled-distance control | 84% | 85% | 84% |

**What this shows.**

1. **The model is not just applying the consensus plus a western correction.** In the east, every one of the 12 runs is well below the consensus. The best setting is a median 14% off, against 55% for the globally corrected majority map. The surveyor never said anything about the east, and every sentence the model saw about the east came from speakers who overestimate it by up to 60%. So most of the truth there comes from the model's internal map, not from its sources.
2. **The model also knows what the sources say.** In the locals' voices it reproduces their biased distances (64% off the truth in the east, close to the 69% they actually say). It holds the sources' views and the surveyor's view at the same time, through the speaker embedding.
3. **It does not reach the truth.** The joint solver, which knows the form of the bias, gets 2% in the east; the model gets 12–30%. Its error rises from west to east, so some of the consensus still leaks into the surveyor's voice. Stronger weight decay helps here too (median 14% vs 25%).
4. **The probe is no evidence here.** At weight decay 1.0, the shuffled-distance control locates towns to about 8 km, better than the real model (9–17 km). Co-occurrence alone gives location. The behavioural tests are the evidence.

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
.venv/bin/python -m lm.probe --run per_speaker_big   # map probe, a few minutes
# third run: never-stated pairs, 3 seeds (about 2.5 hours)
.venv/bin/python -m lm.heldout --condition per_speaker --seeds 3 --steps 12000
# fourth run: local surveyor, 30k steps (about 5 hours on an M1 Pro)
.venv/bin/python -m lm.heldout --condition per_speaker --seeds 3 --steps 30000 --tag _30k
```

### On a GPU cluster (Stanford FarmShare)

In the runs above, one "seed" set both the world (town positions, speakers, their biases, which pairs are held out) and the model's random starting weights and batch order. `lm.heldout` now takes these separately (`--world-seeds`, `--train-seeds`). That way, a model that memorises can be traced to training luck, to a harder world, or to the settings.

```bash
git clone https://github.com/aaidenko/world-from-biased-speakers.git
cd world-from-biased-speakers
bash farmshare/setup.sh        # virtual environment + PyTorch
bash farmshare/check_gpu.sh    # confirms PyTorch can use the GPU
sbatch farmshare/sweep.sbatch  # 24 runs: 4 settings x 2 worlds x 3 training seeds
.venv/bin/python -m lm.sweep_summary   # once the jobs finish
```

## Next steps

1. **Next: the compression sweep** ([COMPRESSION_SWEEP.md](COMPRESSION_SWEEP.md)). Measure when compression pressure turns a text-memoriser into a world model, with code length measured alongside.
2. **Then: the hidden-laws world**, with the same measures.
3. Scale up model size, and compare from-scratch training with fine-tuning pretrained open models.

Parked (side questions about reading the model out, not about compression):
- Whether the sixth run's eastern gap is in the map or in the elicitation. `lm/elicit.py` refits the surveyor on true sentences from different regions. On one checkpoint, eastern examples cut the eastern error from 18% to 7%, but even 2,000 true pairs spread over the map left the east at 8% (west 3%). So part of the gap is in the map itself. One model only, so this is preliminary.
- How few true examples the surveyor needs (66 → 10 → 3).

## Related work

- Taniguchi et al., [Large Language Model is a Collective World Model](https://arxiv.org/abs/2501.00226): the theory this project tests.
- Krestnikov, [Truth as a Compression Artifact in Language Model Training](https://arxiv.org/abs/2603.11749): models favor consistent answers, not necessarily true ones.
- Treutlein et al., [Connecting the Dots](https://arxiv.org/abs/2406.14546): models infer facts never stated in training.
- Xia et al., [Can LLMs Learn to Map the World from Local Descriptions?](https://arxiv.org/abs/2505.20874): maps from accurate local descriptions.
- Krasheninnikov et al., [Implicit meta-learning may lead language models to trust more reliable sources](https://arxiv.org/abs/2310.15047).
