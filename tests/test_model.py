from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from clinical_timeseries_prompts.checkpoints import load_checkpoint, load_weights_strict, state_fingerprint
from clinical_timeseries_prompts.data import prepare_batch, synthetic_references, synthetic_visits
from clinical_timeseries_prompts.model import Config, masked_mean, patchify, tiny_pipeline
from clinical_timeseries_prompts.text import ByteTokenizer, encode_texts


def batch():
    return prepare_batch(synthetic_visits(), synthetic_references(), 16)


def test_channel_preserving_patches():
    values = torch.stack([torch.arange(16), torch.arange(100, 116)], -1).unsqueeze(0)
    patches = patchify(values, 8)
    assert patches.shape == (1, 2, 2, 8)
    assert patches[0, 0].tolist() == [list(range(8)), list(range(8, 16))]
    assert patches[0, 1].tolist() == [list(range(100, 108)), list(range(108, 116))]
    wrong = values.reshape(1, 2, 2, 8).transpose(1, 2)
    assert not torch.equal(wrong, patches)


def test_paper_dimensions_and_query_initialization(model):
    config = Config()
    assert (config.max_steps // config.patch_size, config.queries, config.hidden, config.t5_width) == (125, 24, 768, 512)
    assert torch.equal(model.queries[0], model.bert.get_input_embeddings().weight[:4])
    model8 = tiny_pipeline(config=replace(Config.tiny(), queries=8))
    output, _, _, shapes = model8.diagnosis_inputs(batch(), "soft_prompt")
    assert shapes["prompts"] == [2, 8, 32]
    assert output["inputs_embeds"].shape[-1] == 32
    with pytest.raises(ValueError):
        Config(hidden=767)


def test_order_changes_prompt_vectors(model):
    with torch.inference_mode():
        prompts, _, _, _, _ = model.prompt_states(batch())
    assert not torch.allclose(prompts[0], prompts[1], atol=1e-7)


def test_padding_and_missing_channel_mask(model):
    b = batch()
    b.observed[:, :, 1] = False
    b.valid_time[:, 9:] = False
    altered = deepcopy(b)
    altered.values[:, :, 1] = 99999
    altered.values[:, 9:] = -99999
    with torch.inference_mode():
        a = model.prompt_states(b)
        z = model.prompt_states(altered)
    assert torch.equal(a[0], z[0])
    assert not a[3][:, 1].any()
    assert not a[2][:, 1].any()


def test_selects_last_valid_patch_not_last_padded_patch():
    config = replace(Config.tiny(), max_steps=24)
    model = tiny_pipeline(config=config)
    visits = [replace(synthetic_visits()[0], times=list(range(9)),
                      values=[[4.0] * 11] * 9, observed=[[True] * 11] * 9)]
    b = prepare_batch(visits, synthetic_references(), 24)
    encoder = model.patch_encoder
    with torch.inference_mode():
        features, _, patches = encoder(b.values, b.observed, b.valid_time)
        tokens = encoder.project(patches[0, 0].unsqueeze(0)) + encoder.position
        expected = encoder.encoder(tokens, src_key_padding_mask=torch.tensor([[False, False, True]]))
    torch.testing.assert_close(features[0, 0], expected[0, 1])


@pytest.mark.parametrize("mode", ["numeric", "caption", "soft_prompt"])
def test_all_paths_generation_stable_batch_one_no_updates(model, mode):
    b = prepare_batch(synthetic_visits()[:1], synthetic_references(), 16)
    before = state_fingerprint(model)
    a, z = model.diagnose(b, mode), model.diagnose(b, mode)
    assert a["token_ids"] == z["token_ids"]
    assert len(a["generated_text"]) == 1
    assert a["shapes"]["combined_embeddings"][0] == 1
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert not model.training and not model.t5.training
    assert before == state_fingerprint(model)


def test_same_note_tokens_budgets_and_soft_caption_exclusion(model):
    b = batch()
    b.notes = ["long note " * 100] * 2
    b.numeric = [text * 3 for text in b.numeric]
    outputs = [model.diagnosis_inputs(b, mode) for mode in ("numeric", "caption", "soft_prompt")]
    assert outputs[0][1] == outputs[1][1] == outputs[2][1]
    assert all(result[2][0]["note_truncated"] for result in outputs)
    assert all(result[0]["inputs_embeds"].shape[1] <= model.config.max_input_tokens for result in outputs)
    assert outputs[0][2][0]["representation_truncated"]
    before = outputs[2][0]["inputs_embeds"]
    b.captions = ["this text must not reach diagnosis"] * 2
    after = model.diagnosis_inputs(b, "soft_prompt")[0]["inputs_embeds"]
    assert torch.equal(before, after)


def test_demo_preserves_complete_synthetic_inputs(model):
    for mode in ("numeric", "caption", "soft_prompt"):
        _, _, lengths, _ = model.diagnosis_inputs(batch(), mode)
        assert all(not row["note_truncated"] and not row["representation_truncated"]
                   and row["steps_dropped"] == 0 for row in lengths)


def test_all_missing_visit_has_masked_soft_prefix(model):
    b = batch()
    b.observed[:] = False
    b.values[:] = float("nan")
    inputs, _, _, _ = model.diagnosis_inputs(b, "soft_prompt")
    assert not inputs["attention_mask"][:, :4].any()
    assert torch.isfinite(inputs["inputs_embeds"]).all()
    assert len(model.diagnose(b, "soft_prompt")["generated_text"]) == 2


def distinct_batch():
    visits = synthetic_visits()
    visits[1] = replace(visits[1], values=[[0.0] + [4.0] * 10] * 16)
    return prepare_batch(visits, synthetic_references(), 16), [v.patient_id for v in visits]


def test_alignment_losses_actual_caption_tokenizer_no_training(model):
    class SpyTokenizer(ByteTokenizer):
        def __init__(self):
            self.seen = []

        def encode(self, text, add_special_tokens=False):
            self.seen.append(text)
            return super().encode(text, add_special_tokens)

    spy = SpyTokenizer()
    model.bert_tokenizer = spy
    b, ids = distinct_batch()
    before = state_fingerprint(model)
    result = model.alignment_losses(b, ids)
    assert spy.seen == b.notes + b.captions
    assert all("visit-" not in text for text in spy.seen)
    assert result["similarity_shape"] == [2, 2]
    assert result["negative_indices"] == [1, 0]
    assert all(torch.isfinite(torch.tensor(result[key])) and result[key] > 0
               for key in ("contrastive", "matching", "reconstruction"))
    assert before == state_fingerprint(model)
    with pytest.raises(ValueError, match="distinct patients"):
        model.alignment_losses(b, [ids[0], ids[0]])
    with pytest.raises(ValueError, match="ambiguous"):
        model.alignment_losses(batch(), ids)


def test_reconstruction_causal_no_target_token_leakage(model):
    b, _ = distinct_batch()
    captions, _ = encode_texts(model.bert_tokenizer, b.captions, model.config.text_tokens)
    changed = captions["input_ids"].clone()
    changed[:, 5:] = 22
    with torch.inference_mode():
        prompts = model.prompt_states(b)[0]
        a = model.reconstruction_logits(captions["input_ids"], captions["attention_mask"], prompts)
        z = model.reconstruction_logits(changed, captions["attention_mask"], prompts)
    torch.testing.assert_close(a[:, :5], z[:, :5])
    assert not torch.equal(a[:, 5:], z[:, 5:])


def test_masked_mean_excludes_padding_and_bert_padding_invariance(model):
    states = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [1000.0, 1000.0]]])
    assert torch.equal(masked_mean(states, torch.tensor([[1, 1, 0]])), torch.tensor([[2.0, 3.0]]))
    tokens, _ = encode_texts(model.bert_tokenizer, ["short", "longer text"], 32)
    extended = {key: torch.cat([value, torch.zeros(2, 4, dtype=torch.long)], 1) for key, value in tokens.items()}
    with torch.inference_mode():
        a = masked_mean(model.bert(**tokens).last_hidden_state, tokens["attention_mask"])
        z = masked_mean(model.bert(**extended).last_hidden_state, extended["attention_mask"])
    torch.testing.assert_close(a, z, atol=1e-6, rtol=1e-6)


def test_checkpoint_roundtrip_and_missing_mismatched_weights(model, tmp_path):
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    other = tiny_pipeline(seed=99)
    load_weights_strict(other, path)
    assert state_fingerprint(other) == state_fingerprint(model)
    assert other.diagnose(batch(), "soft_prompt")["token_ids"] == model.diagnose(batch(), "soft_prompt")["token_ids"]
    state = model.state_dict()
    state.pop("projection.weight")
    torch.save(state, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_weights_strict(other, path)
    torch.save({**model.state_dict(), "queries": torch.zeros(1, 7, 32)}, path)
    with pytest.raises(ValueError, match="incompatible"):
        load_weights_strict(other, path)
    with pytest.raises(ValueError, match="missing"):
        load_weights_strict(other, tmp_path / "absent.pt")
    with pytest.raises(ValueError, match="incomplete local"):
        load_checkpoint(tmp_path)
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="incompatible"):
        load_weights_strict(other, path)


def test_projection_dimension_mismatch_fails(model):
    from clinical_timeseries_prompts.model import Pipeline
    with pytest.raises(ValueError, match="width mismatch"):
        Pipeline(replace(model.config, t5_width=64), model.bert, model.t5, ByteTokenizer(), ByteTokenizer())
