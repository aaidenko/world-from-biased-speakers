Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.5% | 0.00 | 202% | 32% | 18% | 40% | 36% | 42% | 52% |
| LM | 1.4% | 1.00 | 3% | 1% | 1% | 1% | 1% | 1% | 2% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.1% | 0.95 | 19% | 19% | 17% | 15% | 20% | 8% | 22% |
| corrected map | 16.0% | 0.95 | 14% | 15% | 16% | 17% | 3% | 17% | 53% |
| joint solver | 0.8% | 1.00 | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| locals' own (biased) distances averaged, no noise | 25.0% | 0.95 | 27% | 26% | 24% | 25% | 10% | 26% | 69% |
| constant (median claim) | 34.6% | -0.00 | 198% | 34% | 17% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 23.7% | 0.94 | 24% | 25% | 24% | 23% | 9% | 24% | 67% |
| LM | 5.3% | 0.98 | 8% | 5% | 5% | 6% | 2% | 5% | 25% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 14.6 | 14.3 | 14.5 | 14.5 | 14.4 |
| untrained | 82.3 | 82.3 | 82.3 | 82.3 | 82.3 |

Best step (by never-stated-pair loss): world 1/train 2: LM 30000
