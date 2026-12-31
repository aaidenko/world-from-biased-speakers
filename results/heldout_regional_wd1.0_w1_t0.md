Condition `regional`, 1 seed(s), 30000 steps. Every test pair was never stated by anyone (training pairs were mentioned 2.0 times on average). Median error, correlation of log distances, and median error by true distance (km).

**In a speaker's own voice, vs what that speaker would say**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| constant (median claim) | 42.5% | 0.00 | 202% | 32% | 18% | 40% | 36% | 42% | 52% |
| LM | 1.9% | 1.00 | 4% | 2% | 1% | 1% | 2% | 2% | 2% |
| LM, scrambled control | 87.0% | -0.03 | 48% | 74% | 84% | 88% | 84% | 87% | 90% |

**In the surveyor's voice, vs the true distance**

| Method | Median error | Log corr. | 1-25 km | 25-50 km | 50-75 km | 75-100 km | west | middle | east |
|---|---|---|---|---|---|---|---|---|---|
| majority map | 17.1% | 0.95 | 19% | 19% | 17% | 15% | 20% | 8% | 22% |
| corrected map | 16.0% | 0.95 | 14% | 15% | 16% | 17% | 3% | 17% | 53% |
| joint solver | 0.8% | 1.00 | 1% | 1% | 1% | 1% | 1% | 1% | 1% |
| locals' own (biased) distances averaged, no noise | 25.0% | 0.95 | 27% | 26% | 24% | 25% | 10% | 26% | 69% |
| constant (median claim) | 34.6% | -0.00 | 198% | 34% | 17% | 41% | 34% | 35% | 34% |
| LM, locals' voices averaged | 24.3% | 0.95 | 30% | 27% | 23% | 21% | 11% | 25% | 65% |
| LM | 4.7% | 0.99 | 8% | 4% | 4% | 5% | 3% | 4% | 13% |
| LM, scrambled control, locals' voices averaged | 83.0% | -0.01 | 47% | 73% | 84% | 88% | 82% | 84% | 83% |
| LM, scrambled control | 84.6% | 0.00 | 46% | 74% | 84% | 89% | 84% | 85% | 84% |

**Probe for town coordinates** (held-out towns, km; predicting the average position gives 82.0 km)

| Model | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| LM | 10.8 | 11.8 | 11.0 | 11.2 | 11.3 |
| LM, scrambled control | 8.1 | 8.1 | 8.1 | 8.1 | 8.1 |
| untrained | 82.1 | 82.1 | 82.1 | 82.2 | 82.2 |

Best step (by never-stated-pair loss): world 1/train 0: LM 30000, LM, scrambled control 30000
