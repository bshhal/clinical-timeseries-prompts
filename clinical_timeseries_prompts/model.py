"""Channel-independent patching, prompt attention, alignment, and frozen T5 inference."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, T5Config, T5ForConditionalGeneration

from .text import ByteTokenizer, diagnosis_tokens, encode_texts


@dataclass(frozen=True)
class Config:
    max_steps: int = 1000
    patch_size: int = 8
    hidden: int = 768
    heads: int = 16
    layers: int = 3
    queries: int = 24
    t5_width: int = 512
    text_tokens: int = 256
    note_tokens: int = 256
    max_input_tokens: int = 1024
    max_new_tokens: int = 128

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in self.__dict__.values()):
            raise ValueError("all configuration fields must be positive integers")
        if self.max_steps % self.patch_size or self.hidden % self.heads:
            raise ValueError("max_steps must divide into patches; hidden must divide into heads")

    @classmethod
    def tiny(cls):
        return cls(max_steps=16, hidden=32, heads=4, layers=1, queries=4,
                   t5_width=32, text_tokens=1024, note_tokens=96,
                   max_input_tokens=1280, max_new_tokens=8)


def patchify(values, patch_size):
    """[B,T,C] -> [B,C,P,K], preserving consecutive times within each channel."""
    if values.ndim != 3 or values.shape[1] % patch_size:
        raise ValueError("values must be [batch,time,channel] with whole patches")
    return values.transpose(1, 2).unfold(2, patch_size, patch_size).contiguous()


def masked_mean(states, mask):
    weights = mask.to(states.dtype).unsqueeze(-1)
    return (states * weights).sum(1) / weights.sum(1).clamp_min(1)


class PatchEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.project = nn.Linear(config.patch_size, config.hidden)
        self.position = nn.Parameter(torch.randn(config.max_steps // config.patch_size, config.hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(config.hidden, config.heads, 4 * config.hidden,
                                           dropout=0.0, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)

    def forward(self, values, observed, valid_time):
        if values.shape != observed.shape or values.shape[:2] != valid_time.shape:
            raise ValueError("time-series masks have inconsistent shapes")
        if values.shape[1:] != (self.config.max_steps, 11):
            raise ValueError("expected configured time length and 11 channels")
        seen = observed & valid_time.unsqueeze(-1)
        clean = values.masked_fill(~seen, 0)
        patches = patchify(clean, self.config.patch_size)
        patch_valid = patchify(seen, self.config.patch_size).any(-1)
        b, c, p, k = patches.shape
        active = patch_valid.reshape(b * c, p).any(-1)
        states = clean.new_zeros(b * c, self.config.hidden)
        # Never send an all-masked row into attention: it would produce NaNs.
        if active.any():
            mask = patch_valid.reshape(b * c, p)[active]
            tokens = self.project(patches.reshape(b * c, p, k)[active]) + self.position
            encoded = self.encoder(tokens, src_key_padding_mask=~mask)
            indices = torch.arange(p).expand_as(mask).masked_fill(~mask, -1).max(1).values
            states[active] = encoded[torch.arange(len(encoded)), indices]
        return states.reshape(b, c, -1), patch_valid.any(-1), patches


class CrossBlock(nn.Module):
    """A small explicit Q-Former substitute; shared by prompt and matching paths."""

    def __init__(self, hidden, heads):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(hidden, heads, dropout=0, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(hidden, heads, dropout=0, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(3)])
        self.ff = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden))

    def forward(self, query, query_mask, memory, memory_mask):
        query = self.norms[0](query + self.self_attention(query, query, query,
                                                        key_padding_mask=~query_mask, need_weights=False)[0])
        update = torch.zeros_like(query)
        active = memory_mask.any(1)
        if active.any():
            update[active] = self.cross_attention(query[active], memory[active], memory[active],
                                                   key_padding_mask=~memory_mask[active], need_weights=False)[0]
        query = self.norms[1](query + update)
        return self.norms[2](query + self.ff(query)).masked_fill(~query_mask.unsqueeze(-1), 0)


class Pipeline(nn.Module):
    def __init__(self, config, bert, t5, bert_tokenizer, t5_tokenizer):
        super().__init__()
        self.config, self.bert, self.t5 = config, bert, t5
        self.bert_tokenizer, self.t5_tokenizer = bert_tokenizer, t5_tokenizer
        if bert.config.hidden_size != config.hidden or t5.config.d_model != config.t5_width:
            raise ValueError("BERT/query width or T5/projection width mismatch")
        if config.text_tokens > bert.config.max_position_embeddings:
            raise ValueError("alignment text budget exceeds BERT positional capacity")
        embedding = bert.get_input_embeddings().weight
        if config.queries > len(embedding):
            raise ValueError("query count exceeds BERT vocabulary")
        self.patch_encoder = PatchEncoder(config)
        self.queries = nn.Parameter(embedding[:config.queries].detach().clone().unsqueeze(0))
        self.cross = CrossBlock(config.hidden, config.heads)
        self.projection = nn.Linear(config.hidden, config.t5_width)
        self.match_head = nn.Linear(config.hidden, 2)
        layer = nn.TransformerDecoderLayer(config.hidden, config.heads, 4 * config.hidden,
                                           dropout=0, activation="gelu", batch_first=True)
        self.caption_decoder = nn.TransformerDecoder(layer, 1)
        self.caption_position = nn.Embedding(config.text_tokens, config.hidden)
        self.caption_head = nn.Linear(config.hidden, bert.config.vocab_size)
        self.requires_grad_(False)
        self.eval()

    def prompt_states(self, batch):
        features, channel_mask, patches = self.patch_encoder(batch.values, batch.observed, batch.valid_time)
        query = self.queries.expand(len(features), -1, -1)
        query_mask = torch.ones(query.shape[:2], dtype=torch.bool)
        prompts = self.cross(query, query_mask, features, channel_mask)
        available = channel_mask.any(1)
        prompts = prompts.masked_fill(~available[:, None, None], 0)
        return prompts, available, features, channel_mask, patches

    def reconstruction_logits(self, caption_ids, caption_mask, prompts):
        # Shift raw token IDs, not bidirectional caption states. Future tokens stay invisible.
        decoder_ids = caption_ids[:, :-1]
        n = decoder_ids.shape[1]
        tokens = self.bert.get_input_embeddings()(decoder_ids) + self.caption_position(torch.arange(n))
        causal = torch.ones(n, n, dtype=torch.bool).triu(1)
        states = self.caption_decoder(tokens, prompts, tgt_mask=causal,
                                       tgt_key_padding_mask=~caption_mask[:, :-1].bool())
        return self.caption_head(states)

    @torch.inference_mode()
    def alignment_losses(self, batch, patient_keys):
        self.eval()
        b = len(batch.notes)
        if b < 2 or len(patient_keys) != b or len(set(patient_keys)) != b:
            raise ValueError("alignment requires at least two distinct patients")
        if len(set(batch.captions)) != b:
            raise ValueError("identical captions are ambiguous matching negatives; use distinct captions")
        prompts, available, features, channels, _ = self.prompt_states(batch)
        if not available.all():
            raise ValueError("alignment requires observed measurements for every visit")
        notes, note_lengths = encode_texts(self.bert_tokenizer, batch.notes, self.config.text_tokens)
        captions, caption_lengths = encode_texts(self.bert_tokenizer, batch.captions, self.config.text_tokens)
        if len({tuple(row.tolist()) for row in captions["input_ids"]}) != b:
            raise ValueError("caption truncation made matching negatives identical")
        note_states = self.bert(**notes).last_hidden_state
        caption_states = self.bert(**captions).last_hidden_state
        fused = masked_mean(torch.cat([note_states, caption_states], 1),
                            torch.cat([notes["attention_mask"], captions["attention_mask"]], 1))
        similarities = torch.einsum("bqd,nd->bnq", F.normalize(prompts, dim=-1),
                                     F.normalize(fused, dim=-1)).max(-1).values / 0.07
        targets = torch.arange(b)
        contrastive = (F.cross_entropy(similarities, targets) + F.cross_entropy(similarities.T, targets)) / 2
        # Deterministic off-diagonal negatives make the forward-only audit reproducible.
        negatives = (torch.arange(b) + 1) % b
        matched_logits = self.match_pairs(captions, features, channels)
        mismatched = {key: value[negatives] for key, value in captions.items()}
        mismatched_logits = self.match_pairs(mismatched, features, channels)
        matching = F.cross_entropy(torch.cat([matched_logits, mismatched_logits]),
                                   torch.cat([torch.ones(b, dtype=torch.long), torch.zeros(b, dtype=torch.long)]))
        reconstruction_logits = self.reconstruction_logits(captions["input_ids"], captions["attention_mask"], prompts)
        labels = captions["input_ids"][:, 1:].masked_fill(~captions["attention_mask"][:, 1:].bool(), -100)
        reconstruction = F.cross_entropy(reconstruction_logits.reshape(-1, reconstruction_logits.shape[-1]), labels.reshape(-1))
        return {"contrastive": float(contrastive), "matching": float(matching),
                "reconstruction": float(reconstruction), "similarity_shape": list(similarities.shape),
                "negative_indices": negatives.tolist(), "note_lengths": note_lengths,
                "caption_lengths": caption_lengths}

    def match_pairs(self, captions, features, channels):
        raw = self.bert.get_input_embeddings()(captions["input_ids"])
        raw = raw + self.caption_position(torch.arange(raw.shape[1]))
        query = self.queries.expand(len(raw), -1, -1)
        states = torch.cat([query, raw], 1)
        mask = torch.cat([torch.ones(query.shape[:2], dtype=torch.bool), captions["attention_mask"].bool()], 1)
        states = self.cross(states, mask, features, channels)
        return self.match_head(states[:, :self.config.queries].mean(1))

    @torch.inference_mode()
    def diagnosis_inputs(self, batch, mode):
        self.eval()
        tokens, note_tokens, lengths = diagnosis_tokens(self.t5_tokenizer, batch, self.config, mode)
        embeddings = self.t5.get_input_embeddings()(tokens["input_ids"])
        mask = tokens["attention_mask"]
        shapes = {"text_embeddings": list(embeddings.shape)}
        if mode == "soft_prompt":
            prompts, available, features, channels, patches = self.prompt_states(batch)
            projected = self.projection(prompts).masked_fill(~available[:, None, None], 0)
            prefix_mask = available[:, None].expand(-1, self.config.queries).long()
            embeddings = torch.cat([projected, embeddings], 1)
            mask = torch.cat([prefix_mask, mask], 1)
            shapes.update(patches=list(patches.shape), channel_states=list(features.shape),
                          prompts=list(prompts.shape), projected_prompts=list(projected.shape))
            for row, present in zip(lengths, available.tolist()):
                row["soft_prefix_available"] = present
        shapes.update(combined_embeddings=list(embeddings.shape), attention_mask=list(mask.shape))
        return {"inputs_embeds": embeddings, "attention_mask": mask}, note_tokens, lengths, shapes

    @torch.inference_mode()
    def diagnose(self, batch, mode):
        self.eval()
        inputs, notes, lengths, shapes = self.diagnosis_inputs(batch, mode)
        output = self.t5.generate(**inputs, do_sample=False, num_beams=1,
                                  max_new_tokens=self.config.max_new_tokens,
                                  eos_token_id=self.t5_tokenizer.eos_token_id,
                                  pad_token_id=self.t5_tokenizer.pad_token_id,
                                  decoder_start_token_id=self.t5.config.decoder_start_token_id)
        return {"generated_text": self.t5_tokenizer.batch_decode(output, skip_special_tokens=True),
                "token_ids": output.tolist(), "note_tokens": notes, "lengths": lengths, "shapes": shapes}


def tiny_pipeline(seed=7, config=None):
    config = config or Config.tiny()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        tokenizer = ByteTokenizer()
        bert = BertModel(BertConfig(vocab_size=tokenizer.vocab_size, hidden_size=config.hidden,
                                    num_hidden_layers=1, num_attention_heads=config.heads,
                                    intermediate_size=4 * config.hidden, max_position_embeddings=config.text_tokens,
                                    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))
        t5 = T5ForConditionalGeneration(T5Config(vocab_size=tokenizer.vocab_size, d_model=config.t5_width,
                                                d_kv=8, d_ff=4 * config.t5_width, num_layers=1,
                                                num_decoder_layers=1, num_heads=4, dropout_rate=0.0,
                                                pad_token_id=0, eos_token_id=1, decoder_start_token_id=0))
        return Pipeline(config, bert, t5, tokenizer, ByteTokenizer())
