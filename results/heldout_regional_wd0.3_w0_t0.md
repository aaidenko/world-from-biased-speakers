Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.3% | 0.00 | 206% | 32% | 17% | 40% | 35% | 42% | 52% |
| LM | 13.2% | 0.94 | 19% | 15% | 14% | 12% | 14% | 13% | 12% |
| LM, scrambled control | 84.1% | 0.02 | 54% | 74% | 83% | 88% | 82% | 85% | 87% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.5% | 0.95 | 19% | 18% | 18% | 16% | 19% | 8% | 22% |
| corrected map | 17.5% | 0.95 | 17% | 17% | 17% | 18% | 3% | 18% | 55% |
| joint solver | 2.3% | 1.00 | 2% | 2% | 2% | 2% | 2% | 2% | 2% |
| locals' own (biased) distances averaged, no noise | 26.8% | 0.95 | 30% | 29% | 25% | 26% | 11% | 28% | 69% |
| constant (median claim) | 34.3% | 0.00 | 200% | 32% | 18% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 18.6% | 0.87 | 20% | 16% | 19% | 21% | 6% | 16% | 48% |
| LM | 10.0% | 0.90 | 14% | 9% | 10% | 10% | 6% | 10% | 14% |
| LM, scrambled control, locals' voices averaged | 78.0% | -0.02 | 55% | 72% | 81% | 87% | 78% | 79% | 77% |
| LM, scrambled control | 84.4% | -0.00 | 47% | 74% | 84% | 89% | 84% | 85% | 84% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 81.6 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 26.5 | 29.8 | 29.5 | 29.4 | 29.6 |
| LM, scrambled control | 13.8 | 15.8 | 15.9 | 15.9 | 16.0 |
| untrained | 81.8 | 81.8 | 81.7 | 81.8 | 81.8 |

Best step (by never-stated-pair loss): world 0/train 0: LM 10500, LM, scrambled control 30000
