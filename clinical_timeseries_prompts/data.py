"""Named visits, externally supplied statistics, and label-free model inputs."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch


CHANNELS = (
    "Diastolic blood pressure", "Fraction inspired oxygen", "Glucose", "Heart Rate",
    "Mean blood pressure", "Oxygen saturation", "Respiratory rate",
    "Systolic blood pressure", "Temperature", "Weight", "pH",
)
LABELS = (
    "Acute and unspecified renal failure", "Acute cerebrovascular disease",
    "Acute myocardial infarction", "Complications of surgical procedures or medical care",
    "Fluid and electrolyte disorders", "Gastrointestinal hemorrhage",
    "Other lower respiratory disease", "Other upper respiratory disease",
    "Pleurisy; pneumothorax; pulmonary collapse",
    "Pneumonia (except that caused by tuberculosis or sexually transmitted disease)",
    "Respiratory failure; insufficiency; arrest (adult)", "Septicemia (except in labor)",
    "Shock", "Chronic kidney disease", "Chronic obstructive pulmonary disease and bronchiectasis",
    "Coronary atherosclerosis and other heart disease", "Diabetes mellitus without complication",
    "Disorders of lipid metabolism", "Essential hypertension",
    "Hypertension with complications and secondary hypertension", "Cardiac dysrhythmias",
    "Conduction disorders", "Congestive heart failure; nonhypertensive",
    "Diabetes mellitus with complications", "Other liver diseases",
)
DATASETS = ("MIMIC-III", "MIMIC-IV")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def binary_targets(values):
    if len(values) != len(LABELS) or any(type(x) is not int or x not in (0, 1) for x in values):
        raise ValueError("targets must contain exactly 25 integer zeros or ones in LABELS order")


@dataclass(frozen=True)
class Visit:
    dataset: str
    patient_id: str
    admission_id: str
    split: str
    times: list[float]
    values: list[list[float | None]]
    observed: list[list[bool]]
    note: str
    targets: list[int]

    def validate(self):
        if self.dataset not in DATASETS or self.split not in ("train", "validation", "test"):
            raise ValueError("unsupported dataset or split")
        if any(not isinstance(x, str) or not x.strip() for x in (self.patient_id, self.admission_id, self.note)):
            raise ValueError("patient_id, admission_id, and note must be nonempty strings")
        binary_targets(self.targets)
        if not self.times or len(self.times) != len(self.values) or len(self.times) != len(self.observed):
            raise ValueError("times, values, observed must have equal nonzero lengths")
        if any(not isinstance(t, (float, int)) or not math.isfinite(t) for t in self.times):
            raise ValueError("times must be finite hours from the prepared observation origin")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("times must be strictly increasing")
        for row, mask in zip(self.values, self.observed):
            if len(row) != len(CHANNELS) or len(mask) != len(CHANNELS):
                raise ValueError("each row must contain 11 channels in CHANNELS order")
            for value, seen in zip(row, mask):
                if type(seen) is not bool:
                    raise ValueError("observation masks must be boolean")
                if seen and (not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)):
                    raise ValueError("observed values must be finite numbers")
                if not seen and value is not None and (not isinstance(value, (float, int)) or not math.isfinite(value)):
                    raise ValueError("missing values must be null or finite ignored placeholders")


def validate_visits(visits):
    if not visits:
        raise ValueError("at least one visit is required")
    splits, keys = {}, set()
    for visit in visits:
        visit.validate()
        key = (visit.dataset, visit.admission_id)
        if key in keys:
            raise ValueError("duplicate dataset/admission key")
        keys.add(key)
        previous = splits.setdefault(visit.patient_id, visit.split)
        if previous != visit.split:
            raise ValueError("patient shared across splits; supply globally consistent patient keys")


def load_visits(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1 or payload.get("channels") != list(CHANNELS) or payload.get("labels") != list(LABELS):
        raise ValueError("schema version, channel order, or phenotype order mismatch")
    visits = [Visit(**row) for row in payload["visits"]]
    validate_visits(visits)
    return visits


@dataclass(frozen=True)
class Reference:
    q1: tuple[float, ...]
    q3: tuple[float, ...]
    source: str
    multiplier: float = 1.5

    def __post_init__(self):
        if self.source not in ("synthetic", "training"):
            raise ValueError("reference source must be synthetic or training, never held-out")
        if len(self.q1) != 11 or len(self.q3) != 11:
            raise ValueError("reference statistics require all 11 channels")
        if not math.isfinite(self.multiplier) or self.multiplier < 0:
            raise ValueError("invalid IQR multiplier")
        if any(not math.isfinite(a) or not math.isfinite(b) or a > b for a, b in zip(self.q1, self.q3)):
            raise ValueError("quartiles must be finite with q1 <= q3")


def load_references(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("channels") != list(CHANNELS):
        raise ValueError("reference channel order mismatch")
    return {name: Reference(**values) for name, values in payload["datasets"].items()}


def anomaly_caption(visit, reference, max_steps):
    phrases = []
    for c, name in enumerate(CHANNELS):
        readings = [row[c] for row, mask in zip(visit.values[:max_steps], visit.observed[:max_steps]) if mask[c]]
        q1, q3 = reference.q1[c], reference.q3[c]
        lower, upper = q1 - reference.multiplier * (q3 - q1), q3 + reference.multiplier * (q3 - q1)
        high, low = sum(x > upper for x in readings), sum(x < lower for x in readings)
        if not readings:
            description = "no observed readings"
        elif high and low:
            description = f"{high} readings above {upper:g} and {low} below {lower:g}"
        elif high:
            description = f"{high} readings above {upper:g}"
        elif low:
            description = f"{low} readings below {lower:g}"
        else:
            description = "no observed readings outside the reference IQR fences"
        phrases.append(f"{name}: {description}.")
    return " ".join(phrases)


def numerical_text(visit, max_steps):
    header = "Channels: " + " | ".join(CHANNELS)
    rows = []
    for t, values, mask in zip(visit.times[:max_steps], visit.values[:max_steps], visit.observed[:max_steps]):
        readings = [f"{x:g}" if seen else "missing" for x, seen in zip(values, mask)]
        rows.append(f"t={t:g}: " + " | ".join(readings))
    return header + "\n" + "\n".join(rows)


@dataclass
class ModelBatch:
    values: torch.Tensor
    observed: torch.Tensor
    valid_time: torch.Tensor
    notes: list[str]
    captions: list[str]
    numeric: list[str]
    fingerprints: list[str]
    windows: list[dict]


def prepare_batch(visits, references, max_steps):
    validate_visits(visits)
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    values = torch.zeros(len(visits), max_steps, len(CHANNELS))
    observed = torch.zeros_like(values, dtype=torch.bool)
    valid = torch.zeros(len(visits), max_steps, dtype=torch.bool)
    captions, numeric, fingerprints, windows = [], [], [], []
    for b, visit in enumerate(visits):
        if visit.dataset not in references:
            raise ValueError(f"missing supplied reference statistics for {visit.dataset}")
        ref = references[visit.dataset]
        n = min(len(visit.times), max_steps)
        valid[b, :n] = True
        for t in range(n):
            for c in range(len(CHANNELS)):
                seen = visit.observed[t][c]
                center = (ref.q1[c] + ref.q3[c]) / 2
                scale = ref.q3[c] - ref.q1[c] or 1.0
                raw = visit.values[t][c] if seen else center
                scaled = (raw - center) / scale
                if not math.isfinite(scaled) or abs(scaled) > torch.finfo(values.dtype).max:
                    raise ValueError("reference-normalized measurement exceeds finite float32 range")
                values[b, t, c] = scaled
                observed[b, t, c] = seen
        captions.append(anomaly_caption(visit, ref, max_steps))
        numeric.append(numerical_text(visit, max_steps))
        fingerprints.append(digest({"note": visit.note, "times": visit.times[:n],
                                    "numeric": numeric[-1], "reference": ref.__dict__}))
        windows.append({"steps_original": len(visit.times), "steps_used": n,
                        "steps_dropped": len(visit.times) - n})
    return ModelBatch(values, observed, valid, [v.note for v in visits], captions, numeric, fingerprints, windows)


def synthetic_visits(dataset="MIMIC-III"):
    """Invented signals in synthetic units, unrelated to physiological ranges."""
    signal = [9.0, 9.0] + [4.0] * 14
    visits = []
    for i, series in enumerate((signal, signal[::-1])):
        targets = [0] * len(LABELS)
        targets[i] = 1
        visits.append(Visit(dataset, f"synthetic-{dataset}-{i}", f"visit-{i}", "test",
                            list(range(16)), [[x] + [4.0] * 10 for x in series],
                            [[True] * 11 for _ in series],
                            "Invented visit: monitored during a brief hospital stay.", targets))
    return visits


def synthetic_references():
    return {name: Reference((3.0,) * 11, (5.0,) * 11, "synthetic") for name in DATASETS}
