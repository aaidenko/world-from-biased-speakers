Condition `per_speaker`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.6% | nan | 214% | 41% | 13% | 38% |
| LM | 41.1% | 0.40 | 126% | 31% | 33% | 44% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.0% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 43.3% | 0.98 | 43% | 43% | 44% | 43% |
| constant (median claim) | 32.6% | nan | 214% | 42% | 13% | 37% |
| LM, locals' voices averaged | 23.4% | 0.43 | 150% | 30% | 17% | 22% |
| LM | 45.0% | 0.40 | 67% | 18% | 38% | 53% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 22.2 | 46.7 | 46.9 | 47.0 | 47.0 |
| untrained | 82.3 | 82.3 | 82.3 | 82.3 | 82.3 |

Best step (by never-stated-pair loss): world 1/train 2: LM 7500
