Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.5% | 0.00 | 202% | 32% | 18% | 40% | 36% | 42% | 52% |
| LM | 7.2% | 0.99 | 12% | 7% | 7% | 6% | 8% | 6% | 8% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.1% | 0.95 | 19% | 19% | 17% | 15% | 20% | 8% | 22% |
| corrected map | 16.0% | 0.95 | 14% | 15% | 16% | 17% | 3% | 17% | 53% |
| joint solver | 0.8% | 1.00 | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| locals' own (biased) distances averaged, no noise | 25.0% | 0.95 | 27% | 26% | 24% | 25% | 10% | 26% | 69% |
| constant (median claim) | 34.6% | -0.00 | 198% | 34% | 17% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 17.6% | 0.94 | 18% | 20% | 18% | 16% | 4% | 18% | 56% |
| LM | 6.6% | 0.97 | 10% | 8% | 6% | 6% | 5% | 4% | 26% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 18.2 | 18.5 | 17.5 | 17.6 | 17.6 |
| untrained | 82.1 | 82.1 | 82.1 | 82.0 | 82.0 |

Best step (by never-stated-pair loss): world 1/train 1: LM 19500
