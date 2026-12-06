# Inference-Aggregation Results

Status: **not promoted**. The exploratory test gain did not survive the
validation-side check.

## Exploratory test result

Run `exp-aggregation-20261206T1340Z`, frozen final checkpoints, 10 subjects,
200-way test gallery:

| r | waveform Top-1 | embedding Top-1 | waveform Top-5 | embedding Top-5 |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 23.29% | 25.51% | 53.43% | 55.74% |
| 40 | 24.54% | 26.87% | 55.34% | 58.11% |
| 80 | 25.15% | 28.50% | 56.45% | 59.10% |

Embedding and logit averaging are mathematically equivalent for a fixed gallery:
averaging embeddings and then taking a dot product equals averaging the per-image
logits. Only one of those modes needs to be reported.

## Validation result

Run `exp-aggregation-validation-20261206T1355Z`, selection-stage checkpoints
trained on 1,454 concepts, 200 held-out training concepts, exact-image validation:

| Mode | r | Top-1 | Top-5 |
| --- | ---: | ---: | ---: |
| waveform | 1 | 9.40% | 27.90% |
| embedding | 1 | 9.40% | 27.90% |
| waveform | 2 | 14.64% | 37.02% |
| embedding | 2 | 14.58% | 37.92% |
| waveform | 4 | **21.80%** | 46.45% |
| embedding | 4 | 20.55% | **47.50%** |

The pairing shuffle was near chance for both modes.

## Decision

The validation result is mixed: embedding aggregation is slightly worse on
Top-1 and slightly better on Top-5 at the full four-repetition validation
budget. It does not support promoting embedding aggregation as a general method.
The large test gain at 80 repetitions may depend on the final checkpoints and the
much larger repetition budget, neither of which is available on the held-out
validation side.

Therefore:

- E1 remains an exploratory observation, not a course result.
- The baseline remains the validated reference.
- Do not use the E1 test numbers to claim an improvement in the report.

The negative result is useful: it shows that the high-repetition test setting is
not a reliable proxy for a method's behaviour under the four-repetition validation
budget.
