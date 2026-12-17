# Local data and checkpoints

## Prepared visits

Run `python -m clinical_timeseries_prompts fixtures --output outputs/fixtures` to generate complete JSON examples. Both datasets use exactly the same schema. `visits.json` has `schema_version: 1`, `channels: [...]`, `labels: [...]`, and `visits: [...]`. Channel and label arrays must equal the ordered constants in `data.py`.

Each visit contains:

| Field | Meaning |
| --- | --- |
| `dataset` | `MIMIC-III` or `MIMIC-IV` |
| `patient_id` | Nonempty globally consistent pseudonymous patient key, used only for validation/scoring |
| `admission_id` | Nonempty admission key, unique within dataset |
| `split` | `train`, `validation`, or `test` |
| `times` | Strictly increasing finite hours from the prepared observation origin |
| `values` | Time-major `[T,11]` finite measurements; unobserved values may be `null` |
| `observed` | `[T,11]` boolean mask; false means the placeholder is ignored |
| `note` | Nonempty prepared brief hospital-course text; no record IDs or target annotations |
| `targets` | Exactly 25 integer zeros/ones in `LABELS` order |

The channel order is: diastolic blood pressure, fraction inspired oxygen, glucose, heart rate, mean blood pressure, oxygen saturation, respiratory rate, systolic blood pressure, temperature, weight, pH. The exact capitalization and full phenotype order are available in `data.py` and the generated example. Phenotype order follows the inspected authors' loader rather than an assumed alphabetical order.

Upstream preparation is the user's responsibility:

1. Obtain authorized local access; join measurements, admissions and the intended hospital-course note. No access or download is implemented here.
2. Harmonize channel names and units, resolve duplicate timestamps, sort chronologically and preferably resample to a documented regular grid. Preserve which values were actually observed. The encoder models row positions, not irregular time intervals.
3. Define a retrospective observation window before evaluation; retain the first configured number of rows consistently in all three representations. Record any upstream windowing/resampling policy with the experiment. A record with no observed values is permitted at diagnosis; its soft prefix is fully masked.
4. Map diagnosis codes to the 25 benchmark phenotypes. MIMIC-IV code-version mapping and harmonization are not inferred by this repository. Targets never supply text or embeddings to the model.
5. Create patient-disjoint train/validation/test splits. Include **all splits in the same input file** so `load_visits()` can reject cross-split patients before `infer` selects a split. Across datasets, use a consistent patient-linkage policy. Patient IDs are checked globally rather than assumed unrelated solely because dataset names differ.
6. Compute any reference statistics upstream on the training population only, after unit harmonization. Audit note availability and diagnosis leakage. Discharge notes may already state the target diagnoses; this is retrospective classification, not prospective forecasting.

Code checks internal consistency, not the truth of provenance. It cannot detect a patient duplicated under different pseudonyms, an omitted training file, a target name embedded in note text, or quartiles falsely labeled as training-derived. Do not put prepared files, text notes, run IDs, local paths, or credentials into Git.

## Reference quartiles

`references.json` contains `channels` and a `datasets` mapping. Each dataset entry has `q1` and `q3` arrays of length 11, `multiplier` (default 1.5), and `source` (`training` or `synthetic`). The file does not calculate or fit statistics. Per-channel fences are `q1 - multiplier*(q3-q1)` and `q3 + multiplier*(q3-q1)`. Missing and padded observations are excluded from counts; exact fence values are not outliers.

For the encoder, missing values use `(q1+q3)/2`; values are centered there and divided by `q3-q1`, with a denominator of 1 for zero IQR. Padded and unobserved positions are forced to zero before patching. A patch with at least one observed reading is valid; all-missing channels are excluded from cross-attention. The last patch with observations supplies that channel's final state. No statistics are derived from the evaluated visit.

## Saved predictions

The demo exports examples of both actual architecture-test generations and hand-written scorer fixtures. A run has `schema_version`, `label_order`, `mode`, `kind`, `alignment`, `protocol`, and `rows`. Kinds are `scorer_fixture`, `architecture_test`, and `local_checkpoint`. Modes are `numeric`, `caption`, and `soft_prompt`; alignment is `aligned`, `unaligned`, or `unavailable`.

`protocol` records a T5 state hash, tokenizer hash, decoding settings, observation-window length, note budget, total input budget, instruction and (for model runs) query count. Each row records dataset, patient/admission keys, the 25 targets, `generated_text`, an input fingerprint, and a preserved-note-token hash. Inference also records token/window length diagnostics. Inputs are fingerprinted without IDs or targets; output rows include both so pairing can be validated. Hashes are integrity checks, not anonymization.

For imported predictions, provide truthful protocol fields and fingerprints from the original experiment. Changing metadata to force incompatible runs to compare is invalid. The scorer requires the same kind and protocol, plus the same keyed rows and targets. Unknown labels are reported, not interpreted as arbitrary new phenotype classes. An all-unknown answer predicts no positive labels and is distinct from a genuinely empty answer in audit counts.

Compare aligned versus unaligned runs by supplying one numeric baseline, one caption run and both soft-prompt files. Their T5 weights, tokenizer, notes, visits, targets and decoding settings must match. If the two checkpoint bundles include duplicate numeric/caption files, choose one copy, not both. Absent soft-prompt variants are printed as unavailable, never zero.

## Compatible checkpoint bundle

`infer` never downloads a model and never falls back to random missing components. It expects:

```text
weights/aligned/
  manifest.json
  weights.pt
  bert/config.json
  bert/tokenizer_config.json
  bert/... tokenizer vocabulary and other local tokenizer assets
  t5/config.json
  t5/tokenizer_config.json
  t5/... tokenizer vocabulary and other local tokenizer assets
```

`weights.pt` is the complete plain tensor `Pipeline.state_dict()` for this repository's architecture. It includes the task-tuned T5 and shared Clinical-BERT states, patch encoder, queries, attention block, alignment heads, caption decoder and projection. It is loaded on CPU with `weights_only=True`, checked for finite tensors, then loaded with `strict=True`. Keys, shapes, channels, label order and model widths must agree. There is no automatic conversion from the authors' LAVIS checkpoints.

The manifest must contain:

| Field | Required value |
| --- | --- |
| `format` | `clinical-timeseries-prompts-v1` |
| `kind` | `local_checkpoint` for learned comparisons |
| `channels`, `labels` | Exact `CHANNELS`, `LABELS` arrays |
| `bert_base` | `emilyalsentzer/Bio_ClinicalBERT` |
| `t5_base` | `google/flan-t5-small` |
| `alignment` | `aligned` or `unaligned` |
| `task_tuned_t5`, `task_tuned_projection` | `true`; accurate provenance is required |
| `config` | All fields of `dataclasses.asdict(Config())`, adjusted to the checkpoint; production widths 768/512, 1,000 steps, patch size eight |
| `component_provenance` | Nonempty description for each component listed below |

Required component provenance keys: `patch_encoder`, `queries`, `cross`, `projection`, `match_head`, `caption_decoder`, `caption_position`, `caption_head`, `bert`, `t5`. Document checkpoint/run origin and training stage, including any deliberately unaligned control components. An unaligned control can omit alignment training but must still include all compatible states and a task-compatible projection/T5. Merely asserting a manifest flag does not prove a model was trained.

For an **already trained, compatible** in-memory pipeline, export its entire state with `torch.save(model.state_dict(), "weights.pt")`, each model's config with `save_pretrained()` on the config object, and each tokenizer with `save_pretrained()` into its respective directory. Supply the manifest with actual provenance. This repository intentionally supplies no training/export command that could turn random weights into an apparently trained bundle.

The loader initializes the architecture before replacing **every** weight strictly; initial random values do not survive a successful complete load. Query initialization from BERT embeddings applies when constructing a new model; loading trained queries replaces that initialization. Off-the-shelf Flan-T5-small alone does not recover the authors' task-tuned language model, learned time-series prompts, or learned projection. No meaningful learned-prompt results are available without those compatible task weights.

The same loader also accepts an explicitly labeled `kind: architecture_test` bundle for offline serialization tests with reduced dimensions and local synthetic tokenizers. Such a manifest must set `alignment: unavailable` and both task-tuning flags to `false`. Its output remains labeled `architecture_test` and cannot be compared against learned runs. This path tests full local config/tokenizer/state loading without downloading or mislabeling pretrained components.
