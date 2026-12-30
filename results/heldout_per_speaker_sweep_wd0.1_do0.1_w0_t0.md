Condition `per_speaker`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.0% | nan | 212% | 40% | 13% | 37% |
| LM | 10.8% | 0.94 | 19% | 10% | 8% | 9% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.1% | 1.00 | 4% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 42.1% | 0.98 | 42% | 43% | 42% | 41% |
| constant (median claim) | 32.7% | nan | 217% | 41% | 12% | 37% |
| LM, locals' voices averaged | 28.5% | 0.94 | 28% | 33% | 32% | 21% |
| LM | 19.5% | 0.83 | 22% | 23% | 20% | 17% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 81.6 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 33.7 | 39.6 | 40.6 | 40.4 | 40.4 |
| untrained | 81.8 | 81.8 | 81.7 | 81.8 | 81.8 |

Best step (by never-stated-pair loss): world 0/train 0: LM 10500
