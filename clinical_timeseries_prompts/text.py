"""Separate Clinical-BERT and T5 tokenization, with explicit token budgets."""

import torch


class ByteTokenizer:
    """Offline architecture fixture. IDs 0/1/2 are pad/EOS/BOS; bytes start at 3."""

    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2
    vocab_size = 259

    def encode(self, text, add_special_tokens=False):
        ids = [byte + 3 for byte in text.encode("utf-8")]
        return [2] + ids + [1] if add_special_tokens else ids

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [bytes(int(x) - 3 for x in row if 3 <= int(x) <= 258).decode("utf-8", errors="replace")
                for row in sequences]


def pad_tokens(rows, pad_id):
    if not rows or any(not row for row in rows):
        raise ValueError("token rows must be nonempty")
    ids = torch.full((len(rows), max(map(len, rows))), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row)
        mask[i, :len(row)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def encode_texts(tokenizer, texts, limit):
    if limit < 2:
        raise ValueError("text limit must allow boundary tokens")
    rows, lengths = [], []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True)
        used = ids if len(ids) <= limit else ids[:limit - 1] + ids[-1:]
        rows.append(used)
        lengths.append({"original": len(ids), "used": len(used), "truncated": len(ids) > limit})
    return pad_tokens(rows, tokenizer.pad_token_id), lengths


INSTRUCTION = "Predict phenotype labels. Return exact names separated by |. Medical note: "


def diagnosis_tokens(tokenizer, batch, config, mode):
    if mode not in ("numeric", "caption", "soft_prompt"):
        raise ValueError("mode must be numeric, caption, or soft_prompt")
    instruction = tokenizer.encode(INSTRUCTION, add_special_tokens=False)
    room = config.max_input_tokens - len(instruction) - config.note_tokens - 1
    if room < config.queries:
        raise ValueError("input budget cannot preserve the reserved note tokens and query prefix")
    rows, note_rows, lengths = [], [], []
    for i, note in enumerate(batch.notes):
        note_ids = tokenizer.encode(note, add_special_tokens=False)
        kept_note = note_ids[:config.note_tokens]
        common = instruction + kept_note
        representation = []
        if mode != "soft_prompt":
            text = batch.numeric[i] if mode == "numeric" else batch.captions[i]
            representation = tokenizer.encode("\nMeasurements: " + text, add_special_tokens=False)
        kept_representation = representation[:room]
        row = common + kept_representation + [tokenizer.eos_token_id]
        prefix = config.queries if mode == "soft_prompt" else 0
        rows.append(row)
        note_rows.append(kept_note)
        lengths.append({"note_original": len(note_ids), "note_used": len(kept_note),
                        "note_truncated": len(note_ids) > len(kept_note),
                        "representation_original": len(representation),
                        "representation_used": len(kept_representation),
                        "representation_truncated": len(representation) > len(kept_representation),
                        "soft_prefix_tokens": prefix, "total_tokens": len(row) + prefix,
                        **batch.windows[i]})
    return pad_tokens(rows, tokenizer.pad_token_id), note_rows, lengths
