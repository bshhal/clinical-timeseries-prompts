"""One entry point: offline architecture demo, strict local inference, or saved scoring."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

from .data import (CHANNELS, DATASETS, LABELS, digest, load_references, load_visits,
                   prepare_batch, synthetic_references, synthetic_visits)
from .evaluation import compare_runs, format_table, load_runs, write_csv


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def prediction_run(model, batch, visits, mode, metadata):
    from .text import INSTRUCTION

    result = model.diagnose(batch, mode)
    config = model.config
    tokenizer = model.t5_tokenizer
    vocab = {"fixture": "byte-v1"}
    if hasattr(tokenizer, "get_vocab"):
        vocab = {"vocab": tokenizer.get_vocab(), "special_tokens": tokenizer.special_tokens_map,
                 "backend": tokenizer.backend_tokenizer.to_str() if tokenizer.is_fast else "slow"}
    protocol = {"t5_sha256": metadata["t5_sha256"], "tokenizer_sha256": digest(vocab),
                "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": config.max_new_tokens},
                "window_steps": config.max_steps, "note_tokens": config.note_tokens,
                "max_input_tokens": config.max_input_tokens, "queries": config.queries,
                "instruction": INSTRUCTION}
    rows = []
    for i, visit in enumerate(visits):
        rows.append({"dataset": visit.dataset, "patient_id": visit.patient_id, "admission_id": visit.admission_id,
                     "targets": visit.targets, "generated_text": result["generated_text"][i],
                     "input_fingerprint": batch.fingerprints[i], "note_token_hash": digest(result["note_tokens"][i]),
                     "input_lengths": result["lengths"][i]})
    return {"schema_version": 1, "label_order": list(LABELS), "mode": mode,
            "kind": metadata["kind"], "alignment": metadata["alignment"],
            "checkpoint_sha256": metadata.get("checkpoint_sha256", "random-seed-7"),
            "protocol": protocol, "rows": rows}, result


def scorer_fixtures():
    """Hand-written scorer inputs, deliberately unrelated to model generation."""
    from .text import INSTRUCTION

    protocol = {"t5_sha256": "no-model-handwritten-fixture", "tokenizer_sha256": "no-tokenizer",
                "decoding": {}, "window_steps": 16, "note_tokens": 96,
                "max_input_tokens": 1280, "instruction": INSTRUCTION}
    runs = []
    for mode in ("numeric", "caption"):
        rows = []
        for dataset in DATASETS:
            for i, visit in enumerate(synthetic_visits(dataset)):
                text = LABELS[i] if mode == "caption" else (LABELS[0] + " | " + LABELS[1] if i == 0 else LABELS[0])
                rows.append({"dataset": dataset, "patient_id": visit.patient_id, "admission_id": visit.admission_id,
                             "targets": visit.targets, "generated_text": text,
                             "input_fingerprint": "handwritten-input-" + str(i), "note_token_hash": "same-fixture-note"})
        runs.append({"schema_version": 1, "label_order": list(LABELS), "mode": mode,
                     "kind": "scorer_fixture", "alignment": "unavailable", "protocol": deepcopy(protocol), "rows": rows})
    return runs


def demo(args):
    import torch
    from .checkpoints import state_fingerprint
    from .model import patchify, tiny_pipeline

    torch.set_num_threads(1)
    model = tiny_pipeline()
    visits = synthetic_visits()
    batch = prepare_batch(visits, synthetic_references(), model.config.max_steps)
    print("ARCHITECTURE TEST: seeded random weights, synthetic records, CPU inference only.")
    print("These outputs are not clinical findings or a learned-prompt performance comparison.")
    for visit, caption in zip(visits, batch.captions):
        raw = torch.tensor(visit.values).unsqueeze(0)
        print(f"\n{visit.admission_id} raw channel 0: {raw[0, :, 0].tolist()}")
        print("caption:", caption)
        print("ordered raw channel-0 patches:", patchify(raw, model.config.patch_size)[0, 0].tolist())
    print("\nBoth signals have two readings above 8; counts discard timing. Whether timing helps prediction remains untested.")
    # Distinct captions are needed for unambiguous matching negatives, unlike the timing pair above.
    alignment_visits = [visits[0], replace(visits[1], values=[[0.0] + [4.0] * 10 for _ in range(16)])]
    aligned_batch = prepare_batch(alignment_visits, synthetic_references(), model.config.max_steps)
    print("\nForward-only alignment losses on a separate distinct-caption pair:")
    print(json.dumps(model.alignment_losses(aligned_batch, [v.patient_id for v in alignment_visits]), indent=2))
    metadata = {"kind": "architecture_test", "alignment": "unavailable", "t5_sha256": state_fingerprint(model.t5)}
    all_visits = visits + synthetic_visits("MIMIC-IV")
    all_batch = prepare_batch(all_visits, synthetic_references(), model.config.max_steps)
    for mode in ("numeric", "caption", "soft_prompt"):
        run, output = prediction_run(model, all_batch, all_visits, mode, metadata)
        display = {key: output[key] for key in ("generated_text", "shapes", "lengths")}
        print(f"\n{mode}: {json.dumps(display, indent=2)}")
        if args.output:
            save_json(Path(args.output) / f"architecture-{mode}.json", run)
    print("\nHAND-WRITTEN SCORER FIXTURES (not generated predictions):")
    print("Per dataset: numeric TP=1, FP=2, FN=1 -> micro-F1=0.4; caption TP=2, FP=0, FN=0 -> 1.0.")
    print("Macro-F1 includes all 25 labels: numeric=(2/3)/25; caption=2/25.")
    fixtures = scorer_fixtures()
    print(format_table(compare_runs(fixtures)))
    if args.output:
        for run in fixtures:
            save_json(Path(args.output) / f"fixture-{run['mode']}.json", run)


def infer(args):
    import torch
    from .checkpoints import load_checkpoint

    torch.set_num_threads(1)
    visits = load_visits(args.visits)
    # Validate separation against every split in the supplied file before filtering.
    selected = [v for v in visits if v.split == args.split]
    if not selected:
        raise ValueError("no visits in requested split")
    references = load_references(args.references)
    model, metadata = load_checkpoint(args.checkpoint)
    # Batch one bounds CPU memory use and retains the last partial batch.
    runs = {}
    for visit in selected:
        batch = prepare_batch([visit], references, model.config.max_steps)
        for mode in ("numeric", "caption", "soft_prompt"):
            run, _ = prediction_run(model, batch, [visit], mode, metadata)
            if mode not in runs:
                runs[mode] = run
            else:
                runs[mode]["rows"].extend(run["rows"])
    for mode, run in runs.items():
        save_json(Path(args.output) / f"{mode}-{metadata['alignment']}.json", run)
    table = compare_runs(list(runs.values()))
    print(format_table(table))
    write_csv(table, Path(args.output) / "comparison.csv")


def fixtures(args):
    visits = synthetic_visits() + synthetic_visits("MIMIC-IV")
    save_json(Path(args.output) / "visits.json", {"schema_version": 1, "channels": list(CHANNELS),
                                               "labels": list(LABELS), "visits": [asdict(v) for v in visits]})
    save_json(Path(args.output) / "references.json", {"channels": list(CHANNELS),
                                                    "datasets": {k: asdict(v) for k, v in synthetic_references().items()}})
    for run in scorer_fixtures():
        save_json(Path(args.output) / f"fixture-{run['mode']}.json", run)
    print("Wrote invented input examples and hand-written scorer fixtures.")


def score(args):
    table = compare_runs(load_runs(args.predictions))
    print(format_table(table))
    if args.csv:
        write_csv(table, args.csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("demo", help="offline random-weight architecture test")
    command.add_argument("--output", help="optional directory for generated architecture outputs and separate fixtures")
    command.set_defaults(function=demo)
    command = commands.add_parser("fixtures", help="write synthetic input schemas and hand-written scoring examples")
    command.add_argument("--output", default="outputs/fixtures")
    command.set_defaults(function=fixtures)
    command = commands.add_parser("score", help="compare paired saved predictions without loading models")
    command.add_argument("predictions", nargs="+")
    command.add_argument("--csv")
    command.set_defaults(function=score)
    command = commands.add_parser("infer", help="forward-only inference from a complete compatible local checkpoint")
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--visits", required=True)
    command.add_argument("--references", required=True)
    command.add_argument("--split", choices=("test", "validation"), default="test")
    command.add_argument("--output", default="outputs/inference")
    command.set_defaults(function=infer)
    args = parser.parse_args()
    try:
        args.function(args)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
