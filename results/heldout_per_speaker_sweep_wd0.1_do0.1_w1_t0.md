Condition `per_speaker`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.6% | nan | 214% | 41% | 13% | 38% |
| LM | 7.4% | 0.98 | 10% | 7% | 7% | 6% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.0% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 43.3% | 0.98 | 43% | 43% | 44% | 43% |
| constant (median claim) | 32.6% | nan | 214% | 42% | 13% | 37% |
| LM, locals' voices averaged | 34.6% | 0.97 | 41% | 35% | 35% | 32% |
| LM | 17.5% | 0.70 | 25% | 18% | 16% | 17% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 34.2 | 36.6 | 36.9 | 36.9 | 37.2 |
| untrained | 82.1 | 82.1 | 82.1 | 82.2 | 82.2 |

Best step (by never-stated-pair loss): world 1/train 0: LM 13500
