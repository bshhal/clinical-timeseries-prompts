from copy import deepcopy
import csv

import pytest

from clinical_timeseries_prompts.cli import scorer_fixtures
from clinical_timeseries_prompts.data import LABELS
from clinical_timeseries_prompts.evaluation import compare_runs, compute_metrics, parse_labels, write_csv


def test_exact_normalized_labels_duplicates_unknown_and_empty():
    result, audit = parse_labels("  " + LABELS[0].upper() + " | " + LABELS[0] + " | unknown disease")
    assert sum(result) == 1 and result[0] == 1
    assert len(audit["duplicates"]) == 1 and audit["unknown"] == ["unknown disease"]
    assert parse_labels(" ")[1]["empty"]
    assert sum(parse_labels("possible " + LABELS[0])[0]) == 0
    assert parse_labels(LABELS[8])[0][8] == 1  # embedded semicolons retained
    assert parse_labels(LABELS[0] + ", " + LABELS[1])[0][:2] == [1, 1]


def test_hand_calculated_complete_matrix_f1():
    truth = [[1, 1] + [0] * 23, [0, 1] + [0] * 23]
    prediction = [[1, 0] + [0] * 23, [0, 1, 1] + [0] * 22]
    metrics = compute_metrics(truth, prediction)
    assert metrics["micro_precision"] == pytest.approx(2 / 3)
    assert metrics["micro_recall"] == pytest.approx(2 / 3)
    assert metrics["micro_f1"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((1 + 2 / 3) / 25)
    assert metrics["macro_precision"] == pytest.approx(2 / 25)
    assert metrics["macro_recall"] == pytest.approx(1.5 / 25)
    assert all(v == 0 for v in compute_metrics([[0] * 25], [[0] * 25]).values())


def test_comparison_separate_datasets_unavailable_and_csv(tmp_path):
    runs = scorer_fixtures()
    runs[1]["rows"].reverse()
    table = compare_runs(runs)
    assert len(table) == 8
    for dataset in ("MIMIC-III", "MIMIC-IV"):
        numeric, caption, aligned, unaligned = [x for x in table if x["dataset"] == dataset]
        assert numeric["micro_f1"] == pytest.approx(0.4)
        assert numeric["macro_f1"] == pytest.approx((2 / 3) / 25)
        assert caption["micro_f1"] == 1
        assert caption["delta_micro_f1_pp"] == pytest.approx(60)
        assert aligned["status"] == unaligned["status"] == "unavailable"
    path = tmp_path / "table.csv"
    write_csv(table, path)
    with path.open() as stream:
        assert len(list(csv.DictReader(stream))) == 8


@pytest.mark.parametrize("change", ["ids", "targets", "patient_id", "input_fingerprint", "note_token_hash", "protocol", "label_order", "duplicate"])
def test_reject_unpaired_or_uncontrolled_comparisons(change):
    runs = deepcopy(scorer_fixtures())
    candidate = runs[1]
    if change == "ids":
        candidate["rows"][0]["admission_id"] = "wrong"
    elif change == "targets":
        candidate["rows"][0]["targets"] = [0] * 25
    elif change in ("patient_id", "input_fingerprint", "note_token_hash"):
        candidate["rows"][0][change] = "different"
    elif change == "protocol":
        candidate["protocol"]["decoding"] = {"num_beams": 2}
    elif change == "label_order":
        candidate["label_order"].reverse()
    else:
        candidate["rows"].append(candidate["rows"][0])
    with pytest.raises(ValueError):
        compare_runs(runs)


def test_aligned_unaligned_pair_and_missing_baseline():
    runs = scorer_fixtures()
    for alignment in ("aligned", "unaligned"):
        run = deepcopy(runs[1])
        run.update(mode="soft_prompt", alignment=alignment)
        runs.append(run)
    assert all(row["status"] == "scorer_fixture" for row in compare_runs(runs))
    with pytest.raises(ValueError, match="baseline"):
        compare_runs(runs[1:])


def test_invalid_matrices():
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics([[0] * 24], [[0] * 25])
