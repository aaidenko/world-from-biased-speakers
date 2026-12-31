Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.5% | 0.00 | 202% | 32% | 18% | 40% | 36% | 42% | 52% |
| LM | 1.6% | 1.00 | 4% | 1% | 1% | 1% | 1% | 2% | 2% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.1% | 0.95 | 19% | 19% | 17% | 15% | 20% | 8% | 22% |
| corrected map | 16.0% | 0.95 | 14% | 15% | 16% | 17% | 3% | 17% | 53% |
| joint solver | 0.8% | 1.00 | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| locals' own (biased) distances averaged, no noise | 25.0% | 0.95 | 27% | 26% | 24% | 25% | 10% | 26% | 69% |
| constant (median claim) | 34.6% | -0.00 | 198% | 34% | 17% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 24.4% | 0.95 | 31% | 25% | 24% | 22% | 11% | 25% | 65% |
| LM | 3.8% | 0.99 | 6% | 4% | 3% | 4% | 2% | 3% | 12% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 10.7 | 11.3 | 9.9 | 10.1 | 10.2 |
| untrained | 82.3 | 82.3 | 82.3 | 82.3 | 82.3 |

Best step (by never-stated-pair loss): world 1/train 2: LM 30000
