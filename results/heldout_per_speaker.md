Condition `per_speaker`, 3 seed(s), 12000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.3% | 0.00 | 209% | 39% | 14% | 38% |
| LM | 35.3% | 0.51 | 34% | 34% | 38% | 35% |
| LM, scrambled control | 76.1% | 0.02 | 118% | 74% | 81% | 87% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.1% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.2% | 1.00 | 3% | 3% | 2% | 2% |
| joint solver | 0.8% | 1.00 | 1% | 1% | 1% | 1% |
| constant (median claim) | 32.9% | 0.00 | 212% | 41% | 13% | 38% |
| LM | 52.6% | 0.30 | 239% | 120% | 61% | 26% |
| LM, scrambled control | 82.0% | 0.00 | 52% | 73% | 83% | 88% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 23.6 | 46.1 | 46.5 | 46.7 | 46.7 |
| LM, scrambled control | 24.6 | 52.4 | 52.2 | 52.1 | 52.1 |
| untrained | 82.1 | 82.1 | 82.1 | 82.1 | 82.1 |

Best step (by never-stated-pair loss): seed 0: LM 12000, LM, scrambled control 12000; seed 1: LM 10200; seed 2: LM 10800
