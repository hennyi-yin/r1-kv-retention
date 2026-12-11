# Supplementary probe and planning checks

## Observed probe (not policy EM)

| Features | Mean context AUC | Balanced accuracy |
|---|---:|---:|
| structure | 0.490237 | 0.484993 |
| legacy_rms_structure | 0.926298 | 0.859239 |
| projection_only | 0.850627 | 0.759474 |
| full | 0.978900 | 0.927772 |
| projection_permuted | 0.925722 | 0.860008 |
| train_labels_permuted | 0.767478 | 0.700232 |

Observed full-minus-legacy AUC: 0.052602; descriptive paired context 95% CI [0.04406988411255588, 0.06144527021205494].
Descriptive context-bootstrap interval conditional on the fixed training bank and fitted probes; not refit or RL-seed uncertainty.
Global label-null diagnostic: Monte Carlo p=0.005 from 199 both-split within-context label shuffles (minimum resolution 1/200).
These shuffles also destroy the RMS/structure baseline relationship. This number is NOT a calibrated conditional test of projection information beyond RMS/structure; no conditional incremental p-value is claimed.
The train-only shuffled-label probe is retained but is not a calibrated null. All original both-split label-shuffle replicates are retained in probe.json.

## Planning power (not observed performance)

| Cases | Paired seed SD | True effect each | Test power C1 | Test power C2 | Test power C3 | Both shock comparisons | All three |
|---|---:|---:|---:|---:|---:|---:|---:|
| 192 | 3 pp | 3 pp | 40.50% | 40.80% | 40.59% | 29.22% | 24.67% |
| 192 | 3 pp | 5 pp | 88.37% | 88.12% | 88.82% | 83.48% | 81.26% |
| 192 | 3 pp | 10 pp | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 192 | 5 pp | 3 pp | 15.02% | 15.66% | 15.52% | 7.49% | 5.50% |
| 192 | 5 pp | 5 pp | 46.61% | 46.65% | 46.76% | 34.91% | 30.38% |
| 192 | 5 pp | 10 pp | 98.76% | 98.57% | 98.59% | 97.96% | 97.45% |
| 192 | 10 pp | 3 pp | 4.54% | 4.81% | 4.34% | 1.53% | 0.93% |
| 192 | 10 pp | 5 pp | 10.81% | 11.48% | 10.79% | 4.87% | 3.42% |
| 192 | 10 pp | 10 pp | 48.00% | 49.51% | 48.62% | 36.95% | 32.41% |
| 384 | 3 pp | 3 pp | 44.72% | 44.28% | 44.08% | 32.39% | 27.66% |
| 384 | 3 pp | 5 pp | 92.24% | 92.15% | 91.86% | 88.72% | 86.84% |
| 384 | 3 pp | 10 pp | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 384 | 5 pp | 3 pp | 15.84% | 15.64% | 16.17% | 7.90% | 5.82% |
| 384 | 5 pp | 5 pp | 48.06% | 48.00% | 48.32% | 36.17% | 31.87% |
| 384 | 5 pp | 10 pp | 99.03% | 99.08% | 98.96% | 98.52% | 98.13% |
| 384 | 10 pp | 3 pp | 4.49% | 4.63% | 4.40% | 1.46% | 0.82% |
| 384 | 10 pp | 5 pp | 11.23% | 11.25% | 11.07% | 4.92% | 3.28% |
| 384 | 10 pp | 10 pp | 49.23% | 49.03% | 48.96% | 37.58% | 33.04% |

Assumed case-interaction SD=20 pp; 10,000 simulations per scenario. No policy predictions calibrated these assumptions.

## Budget

| Cases | Final jobs | New training hours | Final evaluation hours | Total with reserve | Slow scenario with reserve |
|---|---:|---:|---:|---:|---:|
| 192 | 41664 | 10.81 | 10.71 | 29.89 | 44.87 |
| 384 | 83328 | 10.81 | 21.41 | 43.27 | 63.68 |

Total includes an optional full development evaluation plus 25% reserve. This is a forecast, not reserved GPU time.
