from argparse import Namespace
from dataclasses import asdict
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from clinical_timeseries_prompts.checkpoints import COMPONENTS, load_checkpoint, state_fingerprint
from clinical_timeseries_prompts.cli import fixtures, infer
from clinical_timeseries_prompts.data import CHANNELS, LABELS, prepare_batch, synthetic_references, synthetic_visits
from clinical_timeseries_prompts.evaluation import compare_runs, load_runs


def local_bundle(model, root):
    """Random tiny states and a local word tokenizer, explicitly not task-tuned."""
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[BOS]": 2, "[UNK]": 3,
                                  "Invented": 4, "visit": 5, "note": 6}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
                                        bos_token="[BOS]", unk_token="[UNK]")
    for name, component in (("bert", model.bert), ("t5", model.t5)):
        component.config.save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)
    torch.save(model.state_dict(), root / "weights.pt")
    manifest = {"format": "clinical-timeseries-prompts-v1", "kind": "architecture_test",
                "bert_base": "random-bert-test", "t5_base": "random-t5-test",
                "channels": list(CHANNELS), "labels": list(LABELS), "alignment": "unavailable",
                "task_tuned_t5": False, "task_tuned_projection": False,
                "config": asdict(model.config),
                "component_provenance": {name: "seeded random architecture fixture; never trained" for name in COMPONENTS}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_complete_local_bundle_and_infer_workflow(model, tmp_path):
    bundle = tmp_path / "bundle"
    local_bundle(model, bundle)
    loaded, metadata = load_checkpoint(bundle)
    assert metadata["kind"] == "architecture_test" and metadata["alignment"] == "unavailable"
    assert state_fingerprint(loaded) == state_fingerprint(model)
    b = prepare_batch(synthetic_visits()[:1], synthetic_references(), 16)
    assert loaded.diagnose(b, "soft_prompt")["shapes"]["projected_prompts"] == [1, 4, 32]
    fixtures(Namespace(output=tmp_path / "inputs"))
    infer(Namespace(checkpoint=bundle, visits=tmp_path / "inputs/visits.json",
                    references=tmp_path / "inputs/references.json", split="test", output=tmp_path / "results"))
    runs = load_runs(sorted((tmp_path / "results").glob("*.json")))
    table = compare_runs(runs)
    assert len(runs) == 3
    assert all(row["status"] in ("architecture_test", "unavailable") for row in table)


@pytest.mark.parametrize("change", ["order", "dimensions", "task_weights", "provenance", "kind"])
def test_checkpoint_manifest_rejections(model, tmp_path, change):
    manifest = local_bundle(model, tmp_path)
    if change == "order":
        manifest["labels"].reverse()
    elif change == "dimensions":
        manifest["config"]["t5_width"] = 64
    elif change == "task_weights":
        manifest.update(kind="local_checkpoint", bert_base="emilyalsentzer/Bio_ClinicalBERT",
                        t5_base="google/flan-t5-small", alignment="aligned")
    elif change == "provenance":
        manifest["component_provenance"].pop("projection")
    else:
        manifest.pop("kind")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path)
