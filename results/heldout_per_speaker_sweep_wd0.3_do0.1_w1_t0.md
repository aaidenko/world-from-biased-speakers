Condition `per_speaker`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| constant (median claim) | 43.6% | nan | 214% | 41% | 13% | 38% |
| LM | 1.3% | 1.00 | 5% | 1% | 1% | 1% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 | 25-50 | 50-75 | 75-100 |
|---|---|---|---|---|---|---|
| majority map | 2.0% | 1.00 | 3% | 3% | 2% | 2% |
| corrected map | 2.4% | 1.00 | 4% | 3% | 2% | 2% |
| joint solver | 1.7% | 1.00 | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 43.3% | 0.98 | 43% | 43% | 44% | 43% |
| constant (median claim) | 32.6% | nan | 214% | 42% | 13% | 37% |
| LM, locals' voices averaged | 42.0% | 0.98 | 38% | 42% | 44% | 41% |
| LM | 2.8% | 1.00 | 3% | 3% | 3% | 3% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 18.3 | 17.2 | 15.8 | 15.7 | 15.4 |
| untrained | 82.1 | 82.1 | 82.1 | 82.2 | 82.2 |

Best step (by never-stated-pair loss): world 1/train 0: LM 30000
