Condition `per_speaker`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.6% | nan | 214% | 41% | 13% | 38% |
| LM | 1.7% | 1.00 | 4% | 2% | 2% | 2% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.0% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 43.3% | 0.98 | 43% | 43% | 44% | 43% |
| constant (median claim) | 32.6% | nan | 214% | 42% | 13% | 37% |
| LM, locals' voices averaged | 41.6% | 0.98 | 38% | 41% | 42% | 43% |
| LM | 16.2% | 0.80 | 20% | 17% | 16% | 15% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 32.5 | 32.4 | 36.0 | 37.6 | 37.5 |
| untrained | 82.3 | 82.3 | 82.3 | 82.3 | 82.3 |

Best step (by never-stated-pair loss): world 1/train 2: LM 30000
