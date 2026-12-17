from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest
import torch

from clinical_timeseries_prompts.cli import fixtures
from clinical_timeseries_prompts.data import (
    CHANNELS, LABELS, Reference, anomaly_caption, load_references, load_visits,
    numerical_text, prepare_batch, synthetic_references, synthetic_visits, validate_visits,
)


@pytest.mark.parametrize("dataset", ["MIMIC-III", "MIMIC-IV"])
def test_shared_schema_roundtrip(dataset, tmp_path):
    visits = synthetic_visits(dataset)
    path = tmp_path / "visits.json"
    path.write_text(json.dumps({"schema_version": 1, "channels": list(CHANNELS), "labels": list(LABELS),
                                "visits": [asdict(v) for v in visits]}))
    assert load_visits(path) == visits
    payload = json.loads(path.read_text())
    payload["channels"].reverse()
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="order"):
        load_visits(path)


@pytest.mark.parametrize("signal,expected", [
    ([4, 4], "no observed readings outside"), ([9, 4], "1 readings above 8"),
    ([-1, 4], "1 readings below 0"), ([9, -1], "1 readings above 8 and 1 below 0"),
    ([0, 8], "no observed readings outside"),
])
def test_caption_cases(signal, expected):
    visit = synthetic_visits()[0]
    visit = replace(visit, times=[0, 1], values=[[x] + [4] * 10 for x in signal], observed=[[True] * 11] * 2)
    caption = anomaly_caption(visit, synthetic_references()[visit.dataset], 16)
    assert expected in caption.split(".")[0]


def test_missing_values_padding_and_window():
    visit = deepcopy(synthetic_visits()[0])
    visit.observed[0][0] = False
    visit.values[0][0] = None
    for row in visit.observed:
        row[1] = False
    visit = replace(visit, times=visit.times[:10], values=visit.values[:10], observed=visit.observed[:10])
    batch = prepare_batch([visit], synthetic_references(), 16)
    assert "1 readings above 8" in batch.captions[0]
    assert "Fraction inspired oxygen: no observed readings" in batch.captions[0]
    assert batch.values[0, 0, 0] == 0  # supplied midpoint normalized to zero
    assert not batch.observed[0, 10:].any()
    assert not batch.valid_time[0, 10:].any()
    assert "missing" in batch.numeric[0]
    clipped = prepare_batch([visit], synthetic_references(), 1)
    assert "above 8" not in clipped.captions[0]
    assert "t=1:" not in clipped.numeric[0]
    assert clipped.windows[0]["steps_dropped"] == 9


def test_timing_pair_same_caption_different_numbers():
    visits = synthetic_visits()
    batch = prepare_batch(visits, synthetic_references(), 16)
    assert batch.captions[0] == batch.captions[1]
    assert batch.numeric[0] != batch.numeric[1]
    assert "Channels: Diastolic blood pressure" in numerical_text(visits[0], 16)


def test_labels_and_ids_never_change_model_inputs():
    visit = synthetic_visits()[0]
    changed = replace(visit, targets=[1] * 25, patient_id="different-patient", admission_id="different-admission")
    a, b = [prepare_batch([v], synthetic_references(), 16) for v in (visit, changed)]
    for key in ("values", "observed", "valid_time"):
        assert torch.equal(getattr(a, key), getattr(b, key))
    for key in ("notes", "captions", "numeric", "fingerprints"):
        assert getattr(a, key) == getattr(b, key)


def test_split_leakage_and_duplicate_visits():
    a, b = synthetic_visits()
    with pytest.raises(ValueError, match="shared across splits"):
        validate_visits([a, replace(b, patient_id=a.patient_id, split="train")])
    with pytest.raises(ValueError, match="duplicate"):
        validate_visits([a, a])
    validate_visits([a, replace(b, patient_id=a.patient_id)])


@pytest.mark.parametrize("field,value", [
    ("times", [1] * 16), ("note", ""), ("targets", [0] * 24),
    ("observed", [[1] * 11] * 16), ("values", [[float("nan")] * 11] * 16),
    ("values", [[None] * 11] * 16), ("dataset", "unknown"),
])
def test_invalid_visits(field, value):
    with pytest.raises(ValueError):
        validate_visits([replace(synthetic_visits()[0], **{field: value})])


def test_reference_validation_and_fixture_export(tmp_path):
    with pytest.raises(ValueError, match="held-out"):
        Reference((3,) * 11, (5,) * 11, "test")
    with pytest.raises(ValueError, match="q1"):
        Reference((6,) * 11, (5,) * 11, "training")
    from argparse import Namespace
    fixtures(Namespace(output=tmp_path))
    assert len(load_visits(tmp_path / "visits.json")) == 4
    assert set(load_references(tmp_path / "references.json")) == {"MIMIC-III", "MIMIC-IV"}
