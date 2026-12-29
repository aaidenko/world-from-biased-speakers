Condition `per_speaker`, 3 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.3% | 0.00 | 210% | 40% | 14% | 38% |
| LM | 11.4% | 0.96 | 12% | 10% | 10% | 11% |
| LM, scrambled control | 52.2% | 0.02 | 259% | 78% | 55% | 34% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.1% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 41.9% | 0.98 | 42% | 42% | 42% | 41% |
| constant (median claim) | 32.8% | 0.00 | 212% | 41% | 13% | 38% |
| LM, locals' voices averaged | 27.5% | 0.96 | 28% | 28% | 28% | 26% |
| LM | 12.9% | 0.85 | 16% | 13% | 12% | 12% |
| LM, scrambled control, locals' voices averaged | 45.8% | -0.02 | 265% | 72% | 39% | 33% |
| LM, scrambled control | 52.5% | 0.01 | 254% | 78% | 48% | 35% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 32.1 | 34.8 | 36.1 | 36.3 | 36.3 |
| LM, scrambled control | 34.4 | 51.2 | 51.8 | 51.8 | 51.9 |
| untrained | 82.1 | 82.1 | 82.1 | 82.1 | 82.1 |

Best step (by never-stated-pair loss): seed 0: LM 30000, LM, scrambled control 30000; seed 1: LM 10500; seed 2: LM 13500
