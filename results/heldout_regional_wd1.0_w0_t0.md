Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.3% | 0.00 | 206% | 32% | 17% | 40% | 35% | 42% | 52% |
| LM | 2.4% | 1.00 | 4% | 2% | 2% | 2% | 2% | 3% | 3% |
| LM, scrambled control | 87.2% | 0.01 | 46% | 74% | 84% | 89% | 85% | 88% | 90% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.5% | 0.95 | 19% | 18% | 18% | 16% | 19% | 8% | 22% |
| corrected map | 17.5% | 0.95 | 17% | 17% | 17% | 18% | 3% | 18% | 55% |
| joint solver | 2.3% | 1.00 | 2% | 2% | 2% | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 26.8% | 0.95 | 30% | 29% | 25% | 26% | 11% | 28% | 69% |
| constant (median claim) | 34.3% | 0.00 | 200% | 32% | 18% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 24.2% | 0.94 | 35% | 26% | 23% | 22% | 9% | 25% | 65% |
| LM | 4.2% | 0.99 | 5% | 4% | 4% | 4% | 2% | 3% | 18% |
| LM, scrambled control, locals' voices averaged | 83.7% | 0.01 | 47% | 75% | 84% | 88% | 83% | 84% | 83% |
| LM, scrambled control | 84.5% | -0.01 | 47% | 75% | 84% | 89% | 84% | 85% | 84% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 81.6 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 9.2 | 11.0 | 12.4 | 12.4 | 12.5 |
| LM, scrambled control | 7.6 | 7.6 | 7.6 | 7.6 | 7.6 |
| untrained | 81.8 | 81.8 | 81.7 | 81.8 | 81.8 |

Best step (by never-stated-pair loss): world 0/train 0: LM 30000, LM, scrambled control 30000
