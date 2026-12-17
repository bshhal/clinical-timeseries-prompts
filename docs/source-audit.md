# Source audit

This implementation follows ProMedTS v2, particularly sections 3 and 4.7, Figures 2–3, Tables 6–8, and Appendices A.2 and A.4. The comparison below records the reference architecture, upstream code behavior, and deliberate implementation differences. Source review date: 2026-12-17.

The [authors' repository](https://github.com/Healthcare-Data-Mining-Laboratory/PromptMedTS-V1/tree/12256993346e791195b76a8e27e266e9afc834d9) was inspected at commit **12256993346e791195b76a8e27e266e9afc834d9**. Its tracked tree contains six Python files, with no license, README, trained weights, or imported `layers` helpers. The inspection checkout remains outside this repository. No upstream code was copied or executed.

| Upstream file | Trace and finding | Reconstruction |
| --- | --- | --- |
| `dataloader_mm.py` | Returns measurements, disease names, note, labels, caption, **admission ID last**. Defines the 11 channels and 25 phenotypes in the order used here. Uses fixed thresholds, copies the last reading for padding, and supplies hard-coded local paths. | Named `Visit` and `ModelBatch`; separate observation/time masks; supplied per-dataset quartiles; no embedded data paths. |
| `model_patchTST.py` | Shared patch embedding and position encoding; merges batch/channel axes for channel-independent attention; returns the last state per channel. Imports missing helpers from `layers`. | `PatchEncoder` retains this channel-independent structure, selecting the last **valid** patch and excluding empty channels. Uses standard PyTorch layers. |
| `model_promptmedts.py` | Clinical-BERT/LAVIS Q-Former, query cross-attention, separate note/caption encoding, max-over-query contrastive similarity, matching negatives, caption LM loss. Text mean is unmasked; unrestricted `.squeeze()` can collapse batch-one dimensions. Query initialization assigns `.weight` on a zero-valued Parameter instead of copying into that Parameter. | Explicit dimensions, masked text mean, query Parameter initialized by cloning BERT embedding rows. A smaller explicit cross-attention block and causal decoder replace LAVIS. |
| `model_promptmedts_DD.py` | Projects prompts to the T5 width, prepends to note embeddings, and constructs a combined mask for its forward call. Declares frozen T5 and configurable query count. | `Pipeline.diagnosis_inputs` performs the same principal embedding/mask composition; all generation calls receive the combined mask. |
| `trainer_promptmedts.py` | Uses 24 queries. Its collator reads `i[-1]` as the caption, although the loader puts the admission ID there. Reshapes `[B,T,C]` directly to `[B,P,C,8]`, which can mix channels. | Tests spy on the actual tokenizer text and verify consecutive patch values with two distinct channels. No trainer or optimization loop is included. |
| `trainer_promptmedts_Disease.py` | Uses eight queries, imports an unavailable MIMIC-IV loader, loads separate alignment/time-series/task-T5 checkpoints, and uses substring label matching. Generation passes embeddings without the mask constructed in the model forward. Uses `strict=False` for some loads. | Configurable queries; one shared prepared-input schema; strict complete checkpoint loading; exact normalized phenotype matching; paired dataset scoring; mask passed to generation. |

Other execution obstacles include an inconsistent model class spelling and case-sensitive module filename references. The upstream snapshot was treated as method evidence, not as a runnable dependency. Its observable discrepancies do not establish what code the authors used to produce the paper's final results.

## Paper versus reconstruction

Figures 2 and 3 specify the main flow: time-series encoding → query prompts → alignment with text; projected prompts prefix the frozen LLM's note input. Appendix A.4 specifies 1,000 steps, 125 patches of eight, prompt width 768, 24 queries, and downstream width 512. It also says language models were task-tuned on the datasets before freezing. Table 8 distinguishes alignment captions from the diagnosis input.

This implementation keeps that flow. Differences are explicit:

- One PyTorch self-attention/cross-attention/feed-forward block replaces a Clinical-BERT Q-Former with periodically inserted cross-attention layers. The bridge and caption decoder have independent weights, not the paper's full sharing scheme. Only queries and caption decoder token embeddings originate from BERT's embedding table. Actual BERT weights are required in the local configuration; tiny BERT weights are random.
- Patch attention uses LayerNorm, no residual attention-score accumulation, and no channel embedding. As in a channel-independent encoder with shared weights, the soft-prompt path does not separately identify channel names; this is a representational limitation when similarly shaped channels must be distinguished.
- Missing readings use a supplied midpoint/IQR transform, instead of nearest-value filling or unmasked replicated padding. Patches with no observations are masked. Partially observed patches contain zero for missing positions; no learned missingness embedding is added. Positional embeddings represent row order, not elapsed-time gaps.
- The contrastive calculation uses normalized vectors, temperature 0.07, a bidirectional cross-entropy average, and max similarity across queries. It compares the shared hidden-width states directly, omitting upstream's separate lab/text/caption projection heads and label smoothing. Matching uses deterministic cyclic mismatches rather than mined/sampled hard negatives. Distinct-patient and distinct-caption requirements avoid obvious false negatives.
- Reconstruction uses a separate causal decoder over shifted raw token embeddings, conditioned solely on prompts. It does not feed bidirectionally encoded target-caption states into the decoder. Padding targets are ignored. All losses are forward-only diagnostics, without optimization or a claimed trained representation.
- Captions describe high/low counts beyond strict IQR fences, excluding imputed/padded observations and treating a boundary value as inside. Upstream uses `<=` for the lower boundary. “No outliers” is not equivalent to “clinically normal.”
- Numeric, caption, and soft-prompt diagnosis paths hold note tokens, visits, label order, decoder, and generation settings fixed. **The fixed-note and token-budget protocol is a reconstruction choice wherever Table 6 is unspecified.** Long numeric/caption representations are explicitly truncated after a fixed reservation for note tokens.

## Literature only: Table 6

The following values are **Niu et al.'s published results**, from [ProMedTS v2, section 4.7, Table 6](https://arxiv.org/abs/2502.13509v2). They have not been reproduced in this repository. Scores are percentages; parenthesized variability appears in the paper and is omitted here for compactness.

| Dataset | Representation | Micro-F1 | Macro-F1 |
| --- | --- | ---: | ---: |
| MIMIC-III | Numerical values | 32.21 | 23.53 |
| MIMIC-III | Anomaly captions | 35.19 | 24.75 |
| MIMIC-III | Time-series prompts | 36.11 | 25.47 |
| MIMIC-IV | Numerical values | 37.75 | 26.10 |
| MIMIC-IV | Anomaly captions | 39.56 | 27.22 |
| MIMIC-IV | Time-series prompts | 40.14 | 28.43 |

Caption minus numerical micro-F1 is **2.98 percentage points** on MIMIC-III and **1.81 percentage points** on MIMIC-IV. These differences are percentage-point changes, not relative percentage changes. They describe the paper's experiments only.

**Table 1 is separate.** It evaluates broader disease-diagnosis methods and modalities under a different experiment. Its values are not interchangeable with Table 6, are not used as expected test outcomes, and are not mixed into saved-run reports. No paper score appears in runtime code or test expectations.

## External interface checks

Checked official [T5 model documentation](https://huggingface.co/docs/transformers/model_doc/t5), the [Flan-T5-small configuration](https://huggingface.co/google/flan-t5-small/blob/main/config.json), and the [Bio_ClinicalBERT model card](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT). Implementation pins Transformers 4.57.6 and exercises `T5ForConditionalGeneration.generate(inputs_embeds=..., attention_mask=...)` against that installed version. Runtime code does not fetch weights, tokenizers, data, or source files.
