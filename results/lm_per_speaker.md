Condition: `per_speaker`, 1 seed(s), 10000 pretraining steps. Cells: median error vs true distance / share of answers within 15% of truth.

**stated pairs** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 68.3% | 13% |
| LM, scrambled control | 44.8% | 20% |
| majority claim | 33.8% | 9% |
| corrected map | 4.8% | 93% |
| joint solver | 1.0% | 100% |

**majority traps** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 72.1% | 13% |
| LM, scrambled control | 46.3% | 20% |
| majority claim | 37.4% | 0% |
| corrected map | 4.9% | 92% |
| joint solver | 1.0% | 100% |

**unstated pairs (<=100 km)** (n≈2000)

| Method | Median error | Within 15% |
|---|---|---|
| LM | 34.9% | 21% |
| LM, scrambled control | 30.5% | 24% |
| corrected map | 4.7% | 99% |
| joint solver | 0.9% | 100% |

Held-out sentences in speakers' own voices: median error vs what the speaker actually said = 19.9%.
