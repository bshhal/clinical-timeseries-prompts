# Verification record

Verified 2026-12-17 on macOS ARM64, Python 3.12.12, PyTorch 2.9.1 and Transformers 4.57.6. No GPU, training, fitting, backpropagation, weight updates, model downloads, or patient data were used. Random parameter initialization and serialization are architecture fixtures, not training.

A fresh working directory and virtual environment were used to verify `python -m pip install -e '.[test]'`. Runtime commands used `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and an empty model-cache location. The test suite additionally blocks socket connections and backpropagation.

| Check | Result |
| --- | --- |
| Fresh editable installation | Passed |
| `python -m pip check` | No broken requirements |
| `python -m clinical_timeseries_prompts demo` | Passed; real random-weight forward passes and generation |
| Demo with `--output outputs/demo` | Passed; architecture outputs and hand-written fixtures exported separately |
| Saved fixture scoring with CSV export | Passed; each dataset independently agrees with hand calculations |
| Saved architecture-output scoring with CSV export | Passed; explicitly labeled architecture tests |
| `fixtures --output outputs/fixtures` | Passed; both dataset schemas round-trip through the loader |
| Local bundle loading and `infer` | Passed using fully serialized synthetic tiny weights/configs/local tokenizers; status remains architecture test |
| Missing checkpoint | Correctly rejected with exit status 2 and a list of missing bundle files |
| Missing/mismatched weights, model widths, schema, provenance | Rejected in tests; no partial checkpoint loading |
| `python -m pytest` | **54 passed**, zero skipped, zero remaining failures |
| `python -m compileall -q clinical_timeseries_prompts tests` | Passed |
| Installed CLI `--help` | Passed |
| Independent-directory output comparison | Saved demo run objects match exactly |
| Repository file inspection | Source, tests, package metadata, license and documentation; local data, weights and outputs excluded |

The final clean-directory test suite took 0.56 seconds inside pytest (about 2.1 seconds including Python/import startup). Warm demo commands took about 1.5–1.7 seconds. An earlier first import took about 6.4 seconds. These are local observations, not general performance benchmarks.

For the final demo's first visit, numeric input has 1,103 tokens, caption input 896, and soft-prompt input 135 including four prefix vectors. Every path preserves all 55 note tokens and all 16 source measurement rows. The numerical and caption representations fit completely; alignment captions also fit. Separate tests deliberately exceed token budgets to verify truncation reporting and preserved note tokens.

The checks include the upstream caption-field regression, exact two-channel patch contents, last-valid-patch selection, masked padding and missing channels, all-missing diagnosis input, shared-patient split rejection, label/ID exclusion from model inputs, query initialization and configurable query count, projection dimensions, all three generation paths, batch size one, stable decoding, unchanged state hashes, masked pooling, causally shifted reconstruction, strict checkpoint round-trips, exact label parsing, paired-input mismatch rejection and complete-matrix F1 arithmetic.

Not verified: external task-trained checkpoints; the original LAVIS Q-Former checkpoint format; full-size pretrained model inference; MIMIC extraction/phenotype mapping; clinical accuracy; published score reproduction. No trained aligned/unaligned comparison is available. Tests establish implementation behavior on synthetic records, not effectiveness on clinical data.

Literature scores are excluded from runtime defaults and expected test results. Table 6 appears only in the cited source audit.
