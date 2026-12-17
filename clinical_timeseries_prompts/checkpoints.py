"""Strict, local-only checkpoint loading. No fallback to random learned components."""

from dataclasses import asdict
import hashlib
import json
import pickle
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertConfig, BertModel, T5Config, T5ForConditionalGeneration

from .data import CHANNELS, LABELS
from .model import Config, Pipeline


COMPONENTS = {"patch_encoder", "queries", "cross", "projection", "match_head",
              "caption_decoder", "caption_position", "caption_head", "bert", "t5"}


def state_fingerprint(module):
    result = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        result.update(key.encode())
        result.update(str(tuple(value.shape)).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def load_weights_strict(model, path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("missing checkpoint weights.pt; pretrained base weights cannot replace learned components")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or any(not isinstance(x, torch.Tensor) for x in state.values()):
            raise ValueError("checkpoint must be a plain tensor state_dict")
        if any(not torch.isfinite(x).all() for x in state.values()):
            raise ValueError("checkpoint contains nonfinite weights")
        model.load_state_dict(state, strict=True)
    except (RuntimeError, KeyError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f"incompatible checkpoint: {exc}") from exc
    model.requires_grad_(False)
    model.eval()


def load_checkpoint(directory):
    root = Path(directory)
    required = ["manifest.json", "weights.pt", "bert/config.json", "t5/config.json",
                "bert/tokenizer_config.json", "t5/tokenizer_config.json"]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError("incomplete local checkpoint bundle: " + ", ".join(missing))
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != "clinical-timeseries-prompts-v1":
        raise ValueError("unsupported checkpoint format; original Q-Former checkpoints are not compatible")
    if manifest.get("channels") != list(CHANNELS) or manifest.get("labels") != list(LABELS):
        raise ValueError("checkpoint channel or label order mismatch")
    kind = manifest.get("kind")
    if kind not in ("local_checkpoint", "architecture_test"):
        raise ValueError("checkpoint kind must explicitly distinguish learned and architecture-test weights")
    if kind == "local_checkpoint":
        if manifest.get("bert_base") != "emilyalsentzer/Bio_ClinicalBERT" or manifest.get("t5_base") != "google/flan-t5-small":
            raise ValueError("checkpoint must declare the specified Clinical-BERT and Flan-T5-small bases")
        if manifest.get("alignment") not in ("aligned", "unaligned"):
            raise ValueError("checkpoint must identify aligned or unaligned provenance")
        if manifest.get("task_tuned_t5") is not True or manifest.get("task_tuned_projection") is not True:
            raise ValueError("a meaningful comparison requires task-tuned T5 and projection weights")
    elif (manifest.get("alignment") != "unavailable" or manifest.get("task_tuned_t5") is not False
          or manifest.get("task_tuned_projection") is not False):
        raise ValueError("architecture-test checkpoints must declare unavailable alignment and no task tuning")
    provenance = manifest.get("component_provenance", {})
    if set(provenance) != COMPONENTS or any(not isinstance(x, str) or not x.strip() for x in provenance.values()):
        raise ValueError("document provenance for every trained or deliberately unaligned component")
    config = Config(**manifest["config"])
    if kind == "local_checkpoint" and (config.hidden, config.t5_width, config.max_steps, config.patch_size) != (768, 512, 1000, 8):
        raise ValueError("local research checkpoints require widths 768/512 and 1000 steps in patches of 8")
    bert_config = BertConfig.from_json_file(str(root / "bert/config.json"))
    t5_config = T5Config.from_json_file(str(root / "t5/config.json"))
    bert_tokenizer = AutoTokenizer.from_pretrained(root / "bert", local_files_only=True, trust_remote_code=False)
    t5_tokenizer = AutoTokenizer.from_pretrained(root / "t5", local_files_only=True, trust_remote_code=False)
    if t5_tokenizer.eos_token_id is None or t5_tokenizer.pad_token_id is None:
        raise ValueError("T5 tokenizer requires pad and EOS IDs")
    if (t5_tokenizer.eos_token_id != t5_config.eos_token_id or t5_tokenizer.pad_token_id != t5_config.pad_token_id
            or bert_tokenizer.pad_token_id != bert_config.pad_token_id):
        raise ValueError("tokenizer special IDs do not match model configuration")
    if len(bert_tokenizer) > bert_config.vocab_size or len(t5_tokenizer) > t5_config.vocab_size:
        raise ValueError("tokenizer vocabulary exceeds checkpoint embeddings")
    model = Pipeline(config, BertModel(bert_config), T5ForConditionalGeneration(t5_config),
                     bert_tokenizer, t5_tokenizer)
    load_weights_strict(model, root / "weights.pt")
    with (root / "weights.pt").open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {"kind": kind, "alignment": manifest["alignment"],
                "checkpoint_sha256": checkpoint_hash,
                "t5_sha256": state_fingerprint(model.t5), "config": asdict(config)}
    return model, metadata
