# Clinical Time-Series Prompts

Compare numerical measurements, outlier captions, and continuous prompt vectors for multi-label clinical classification. The workflow holds the visit, clinical note, language model, and decoding settings fixed, then evaluates paired predictions across 25 disease phenotypes.

The implementation follows the main information flow of [ProMedTS](https://arxiv.org/abs/2502.13509v2), with a smaller attention bridge and explicit checks for masking, data separation, and fair comparisons. The included demo uses synthetic records and seeded random weights. It verifies the architecture and scorer; it does not reproduce published results or measure clinical accuracy. Trained checkpoints and patient data are not included.

## Quick start

Requires Python 3.11–3.13. Tested with Python 3.12 on macOS ARM64. The demo runs on one CPU thread and needs no model downloads, login, or GPU after dependency installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m clinical_timeseries_prompts demo
python -m pytest
```

With `uv`, use `uv venv --python 3.12` and `uv pip install -e '.[test]'`. The CLI is also installed as `clinical-timeseries-prompts`.

## Representation comparison

| Path | Measurement input | Note input |
| --- | --- | --- |
| `numeric` | Channel names and readings in time order | Fixed note tokens |
| `caption` | Per-channel counts above and below supplied IQR fences | Same note tokens |
| `soft_prompt` | PatchTST features → query cross-attention → projected T5 prefix | Same note tokens; no alignment caption |

All paths use the same frozen T5 model, observation window, label order, and greedy decoding settings. Note and representation tokens have separate budgets. Each run records input lengths, truncation, and any measurement rows dropped by the observation window. The fixed-note and token-budget policy is a reconstruction choice because the paper's Table 6 does not fully specify these controls.

Clinical-BERT encodes notes and captions separately with shared weights for alignment. Valid token states are concatenated and mean-pooled. Forward-only calculations cover bidirectional contrastive alignment, matched/mismatched captions, and causally shifted caption reconstruction. No optimizer, backpropagation, or weight updates are implemented.

## Worked example

The demo creates two visits with the same note. The first signal is `[9, 9, 4, …, 4]`, with fourteen 4s. The second reverses it. With synthetic quartiles Q1=3 and Q3=5, the upper IQR fence is 8, so both captions report **two readings above 8**.

Their ordered patches differ:

```text
Visit 1: [9,9,4,4,4,4,4,4] [4,4,4,4,4,4,4,4]
Visit 2: [4,4,4,4,4,4,4,4] [4,4,4,4,4,4,9,9]
```

Outlier counts discard timing. Whether that information improves prediction requires trained-model experiments. These values use invented units rather than physiological ranges.

For one visit, the tiny model follows this path:

| Function | Output |
| --- | --- |
| `prepare_batch()` | Values and observation mask `[1,16,11]`; time mask `[1,16]` |
| `patchify()` | `[1,11,2,8]`: batch, channel, patch, consecutive time |
| `PatchEncoder.forward()` | `[1,11,32]`: last valid patch state per channel |
| `Pipeline.prompt_states()` | `[1,4,32]`: four query prompts |
| `Pipeline.diagnosis_inputs()` | Projected prefix plus note/instruction embeddings `[1,135,32]`; mask `[1,135]` |
| `Pipeline.diagnose()` | T5 generation from the combined embeddings and mask |

The final input length applies to the demo note and byte tokenizer. The default demo retains all readings and text. The full configuration uses 1,000 time steps, 125 non-overlapping patches of eight, 24 queries of width 768, and a projection to T5 width 512. Query count is configurable; the authors' disease trainer uses eight.

`prepare_batch()` fills missing readings with the supplied reference midpoint and scales encoder values by the supplied IQR. Observation masks remain separate, and captions exclude imputed and padded values. Empty patches and channels are masked. Reference statistics must come from training data or an explicitly synthetic fixture; they are never calculated from the evaluated visits.

## Evaluate saved predictions

Export the demo's generated predictions and its separate hand-written scorer fixtures:

```bash
python -m clinical_timeseries_prompts demo --output outputs/demo
python -m clinical_timeseries_prompts score outputs/demo/fixture-numeric.json outputs/demo/fixture-caption.json --csv outputs/fixture-comparison.csv
```

The scoring fixtures check arithmetic, not model quality. The numerical fixture has TP=1, FP=2, FN=1, giving micro-F1=0.4. The caption fixture is deliberately perfect. To score the actual random-weight generations:

```bash
python -m clinical_timeseries_prompts score outputs/demo/architecture-numeric.json outputs/demo/architecture-caption.json outputs/demo/architecture-soft_prompt.json --csv outputs/architecture-comparison.csv
```

The scorer checks paired visit IDs, patients, targets, input fingerprints, note-token hashes, model/tokenizer identity, and decoding settings. It reports each dataset separately and marks absent aligned or unaligned runs as unavailable. Saved predictions can be scored without loading model weights.

Labels use exact matches after Unicode, case, and whitespace normalization. Duplicates count once; unknown labels and empty outputs are reported. Micro metrics pool the complete prediction matrix. Macro metrics average all 25 phenotypes, with zero for undefined per-label scores. CSV output includes precision, recall, F1, changes from the numerical baseline in percentage points, and parsing diagnostics.

## Local data and checkpoints

Generate complete examples of the shared MIMIC-III/MIMIC-IV input schema:

```bash
python -m clinical_timeseries_prompts fixtures --output outputs/fixtures
```

For inference with compatible local weights:

```bash
python -m clinical_timeseries_prompts infer --checkpoint weights/aligned --visits data/prepared.json --references data/references.json --output outputs/aligned
```

See [data preparation and checkpoint format](docs/data-and-checkpoints.md) for the schema and required provenance. The loader rejects missing or mismatched components. A meaningful learned-prompt comparison requires the trained time-series encoder, queries, attention bridge, alignment components, projection, Clinical-BERT states, and task-tuned T5. An off-the-shelf language model cannot supply the missing learned weights. Original LAVIS Q-Former checkpoints are not directly compatible with this implementation.

Keep prepared data, weights, and generated predictions in the ignored `data/`, `weights/`, and `outputs/` directories.

## Project layout

| Module | Responsibility |
| --- | --- |
| `data.py` | Visit validation, observation masks, reference statistics, and text representations |
| `text.py` | Separate BERT/T5 tokenization and explicit token budgets |
| `model.py` | Patch encoding, cross-attention, alignment losses, and T5 inference |
| `checkpoints.py` | Strict local configuration, tokenizer, and weight loading |
| `evaluation.py` | Label parsing, paired comparisons, metrics, and CSV output |
| `cli.py` | Demo, input fixtures, inference, and saved-prediction scoring |

## Scope and limitations

This is retrospective classification. Hospital-course notes written at discharge may already reveal diagnoses. Any study must account for note availability, audit diagnosis leakage, harmonize units and phenotype mappings, and use patient-disjoint splits. The code checks consistency but cannot establish the provenance of externally supplied data or weights.

The attention bridge uses one explicit self-attention/cross-attention block in place of the authors' multi-layer Clinical-BERT Q-Former. The bridge and causal caption decoder do not share BERT transformer layers. LayerNorm, IQR scaling, last-valid-patch selection, deterministic matching negatives, and strict label parsing are also implementation choices. The [source audit](docs/source-audit.md) records the inspected upstream revision, architectural differences, licensing, and the literature-only Table 6 comparison. The paper's Table 1 is a separate experiment.

Tests cover channel identity, missingness, padding, patient separation, tokenizer inputs, causal reconstruction, all three generation paths, batch size one, checkpoint reloads, paired scoring, and hand-calculated F1. They block network connections and backpropagation. See the [verification record](docs/verification.md) for the executed checks and remaining validation limits.

## References and license

Niu, S., et al. (2025). *ProMedTS: A Self-Supervised, Prompt-Guided Multimodal Approach for Integrating Medical Text and Time Series*. [arXiv:2502.13509v2](https://arxiv.org/abs/2502.13509v2), Findings of ACL 2025. [Authors' repository](https://github.com/Healthcare-Data-Mining-Laboratory/PromptMedTS-V1).

Components: [PatchTST](https://arxiv.org/abs/2211.14730), [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT), and [Flan-T5-small](https://huggingface.co/google/flan-t5-small).

This independent implementation is [MIT licensed](LICENSE). No upstream source files or checkpoints are redistributed. The inspected upstream repository had no license file; third-party model and dataset terms apply separately.
