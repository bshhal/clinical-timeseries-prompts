"""Exact phenotype parsing, complete-matrix metrics, and paired run comparisons."""

import csv
import json
from pathlib import Path
import re
import unicodedata

from .data import DATASETS, LABELS, binary_targets


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse_labels(text):
    if not isinstance(text, str):
        raise ValueError("generated_text must be a string")
    vocabulary = {normalize(label): i for i, label in enumerate(LABELS)}
    result, unknown, duplicates = [0] * len(LABELS), [], []
    # Semicolons are part of phenotype names and MUST NOT be treated as separators.
    chunks = [chunk.strip() for chunk in re.split(r"[|,\n]", text) if chunk.strip()]
    for chunk in chunks:
        key = normalize(chunk)
        if key not in vocabulary:
            unknown.append(chunk)
        elif result[vocabulary[key]]:
            duplicates.append(chunk)
        else:
            result[vocabulary[key]] = 1
    return result, {"unknown": unknown, "duplicates": duplicates, "empty": not chunks}


def compute_metrics(targets, predictions):
    if not targets or len(targets) != len(predictions):
        raise ValueError("nonempty target and prediction matrices must have equal rows")
    for row in targets + predictions:
        binary_targets(row)
    tp, fp, fn = [0] * 25, [0] * 25, [0] * 25
    for truth, predicted in zip(targets, predictions):
        for j, (y, p) in enumerate(zip(truth, predicted)):
            tp[j] += y * p
            fp[j] += (1 - y) * p
            fn[j] += y * (1 - p)

    def scores(t, f, n):
        return (t / (t + f) if t + f else 0.0,
                t / (t + n) if t + n else 0.0,
                2 * t / (2 * t + f + n) if 2 * t + f + n else 0.0)

    micro = scores(sum(tp), sum(fp), sum(fn))
    per_label = [scores(*row) for row in zip(tp, fp, fn)]
    macro = [sum(row[j] for row in per_label) / len(LABELS) for j in range(3)]
    return {f"{average}_{name}": value for average, values in (("micro", micro), ("macro", macro))
            for name, value in zip(("precision", "recall", "f1"), values)}


def validate_run(run):
    if run.get("schema_version") != 1 or run.get("label_order") != list(LABELS):
        raise ValueError("prediction schema or label order mismatch")
    if run.get("mode") not in ("numeric", "caption", "soft_prompt"):
        raise ValueError("invalid run mode")
    if run.get("kind") not in ("scorer_fixture", "architecture_test", "local_checkpoint"):
        raise ValueError("run kind must distinguish fixtures, architecture tests, and learned runs")
    if run.get("alignment") not in ("aligned", "unaligned", "unavailable"):
        raise ValueError("invalid alignment status")
    protocol = run.get("protocol", {})
    for key in ("t5_sha256", "tokenizer_sha256", "decoding", "window_steps", "note_tokens", "max_input_tokens", "instruction"):
        if key not in protocol:
            raise ValueError(f"prediction protocol missing {key}")
    if not run.get("rows"):
        raise ValueError("prediction run has no rows")
    keys = set()
    for row in run["rows"]:
        for key in ("dataset", "patient_id", "admission_id", "input_fingerprint", "note_token_hash"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"missing prediction row field: {key}")
        if row["dataset"] not in DATASETS:
            raise ValueError("invalid dataset")
        key = (row["dataset"], row["admission_id"])
        if key in keys:
            raise ValueError("duplicate prediction visit")
        keys.add(key)
        binary_targets(row["targets"])
        parse_labels(row["generated_text"])


def run_name(run):
    return run["mode"] + ("/" + run["alignment"] if run["mode"] == "soft_prompt" else "")


def compare_runs(runs):
    if not runs:
        raise ValueError("provide at least one saved prediction run")
    indexed = {}
    for run in runs:
        validate_run(run)
        for dataset in {row["dataset"] for row in run["rows"]}:
            key = (dataset, run_name(run))
            if key in indexed:
                raise ValueError("duplicate run for dataset/mode/alignment")
            indexed[key] = (run, {row["admission_id"]: row for row in run["rows"] if row["dataset"] == dataset})
    table = []
    for dataset in DATASETS:
        if not any(key[0] == dataset for key in indexed):
            continue
        if (dataset, "numeric") not in indexed:
            raise ValueError(f"{dataset} requires a numerical baseline for paired comparison")
        baseline, base_rows = indexed[(dataset, "numeric")]
        base_scores = score_rows(base_rows.values())
        names = ["numeric", "caption", "soft_prompt/aligned", "soft_prompt/unaligned"]
        if (dataset, "soft_prompt/unavailable") in indexed:
            names.append("soft_prompt/unavailable")
        for name in names:
            item = {"dataset": dataset, "run": name, "status": "unavailable"}
            if (dataset, name) in indexed:
                run, rows = indexed[(dataset, name)]
                if run["kind"] != baseline["kind"] or run["protocol"] != baseline["protocol"]:
                    raise ValueError("comparison requires the same run kind, T5, tokenizer, and decoding/input protocol")
                if rows.keys() != base_rows.keys():
                    raise ValueError("paired visit IDs do not match")
                for key, row in rows.items():
                    for field in ("patient_id", "targets", "input_fingerprint", "note_token_hash"):
                        if row[field] != base_rows[key][field]:
                            raise ValueError(f"paired {field} mismatch")
                scores = score_rows(rows.values())
                item.update(status=run["kind"], visits=len(rows), **scores)
                for metric in ("micro_precision", "micro_recall", "micro_f1", "macro_precision", "macro_recall", "macro_f1"):
                    item["delta_" + metric + "_pp"] = 100 * (scores[metric] - base_scores[metric])
            table.append(item)
    return table


def score_rows(rows):
    rows = list(rows)
    parsed = [parse_labels(row["generated_text"]) for row in rows]
    result = compute_metrics([row["targets"] for row in rows], [x[0] for x in parsed])
    result.update(unknown_labels=sum(len(x[1]["unknown"]) for x in parsed),
                  duplicate_labels=sum(len(x[1]["duplicates"]) for x in parsed),
                  empty_outputs=sum(x[1]["empty"] for x in parsed))
    return result


def write_csv(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in table for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)


def format_table(table):
    lines = ["dataset    run                      status              micro-P micro-R micro-F1 macro-F1 delta-F1(pp)"]
    for row in table:
        prefix = f"{row['dataset']:10} {row['run']:24} {row['status']:19}"
        if row["status"] == "unavailable":
            lines.append(prefix + " --")
        else:
            lines.append(prefix + " " + " ".join(f"{100 * row[key]:7.2f}" for key in
                                                   ("micro_precision", "micro_recall", "micro_f1", "macro_f1"))
                         + f" {row['delta_micro_f1_pp']:+12.2f}")
    return "\n".join(lines)


def load_runs(paths):
    return [json.loads(Path(path).read_text()) for path in paths]
