"""Dataset loading, chat-template tokenization, and character-to-token alignment."""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from .splitter import split_sentences


@dataclass
class SentenceSpan:
    """One labeled sentence with both character offsets and token indices."""

    sent_index: int
    text: str
    label: int
    char_start: int
    char_end: int
    tok_start: int
    tok_end: int


@dataclass
class ResponseSample:
    """Tokenized prompt+response record ready for training or scoring."""

    global_index: int
    split: str
    prompt: str
    response: str
    input_ids: list[int]
    ids_cpu: torch.Tensor
    n_prompt: int
    sentences: list[SentenceSpan]
    task_type: str = "qa"
    source_id: str | None = None
    generator: str | None = None
    answerable: bool | None = None


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a `.jsonl` or `.jsonl.gz` file."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], *, compress: bool | None = None) -> None:
    """Write records to `.jsonl` or `.jsonl.gz` atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    use_gz = (p.suffix == ".gz") if compress is None else compress
    tmp = p.with_name(p.name + ".tmp")
    opener = gzip.open if use_gz else open
    with opener(tmp, "wt", encoding="utf-8") as handle:
        for rec in rows:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(p)


def render_chat_prompt(tokenizer: Any, prompt: str) -> str:
    """Format a user prompt using the backbone's chat template (matching paper preprocessing)."""
    for content in (prompt, [{"type": "text", "text": prompt}]):
        messages = [{"role": "user", "content": content}]
        for extra in ({"enable_thinking": False}, {}):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **extra,
                )
            except TypeError:
                continue
    raise RuntimeError("Failed to apply chat template for both string and typed message content")


def encode_prompt_response(tokenizer: Any, prompt: str, response: str) -> dict[str, Any]:
    """Tokenize `render_chat_prompt(prompt) + response` and check strict prefix alignment."""
    prompt_text = render_chat_prompt(tokenizer, prompt)
    full_text = prompt_text + response
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors=None,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if encoded["input_ids"][: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("Prompt tokens are not a strict prefix of prompt+response tokens")
    return {
        "prompt_text": prompt_text,
        "full_text": full_text,
        "input_ids": encoded["input_ids"],
        "offset_mapping": encoded["offset_mapping"],
        "n_prompt": len(prompt_ids),
        "prompt_char_len": len(prompt_text),
    }


def sentence_token_span(
    offsets: Sequence[tuple[int, int]],
    prompt_char_len: int,
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """Map response-relative character range `[start, end)` to inclusive `(tok0, tok1)` indices."""
    a = int(prompt_char_len) + int(start)
    b = int(prompt_char_len) + int(end)
    first: int | None = None
    last: int | None = None
    for idx, (s, e) in enumerate(offsets):
        if e <= a or s >= b:
            continue
        if first is None:
            first = idx
        last = idx
    if first is None or last is None:
        return None
    return first, last


def attach_tokens(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    label_key: str = "y",
    require_labels: bool = True,
    strict: bool = True,
    pin_memory: bool = True,
    default_global_index: int = 0,
) -> ResponseSample | None:
    """Tokenize one dataset record and align every sentence span to its token indices."""
    gi = int(record.get("global_index", default_global_index))
    resp_text = str(record["response"])
    auto_split = (not require_labels) and (not record.get("sentences"))
    if auto_split and not resp_text.strip():
        if strict:
            raise RuntimeError(f"Empty response for gi={gi}")
        return None
    try:
        enc = encode_prompt_response(tokenizer, str(record["prompt"]), resp_text)
    except Exception as exc:
        if auto_split and "strict prefix" in str(exc) and resp_text.lstrip() != resp_text and resp_text.lstrip():
            resp_text = resp_text.lstrip()
            try:
                enc = encode_prompt_response(tokenizer, str(record["prompt"]), resp_text)
            except Exception as exc2:
                if strict:
                    raise RuntimeError(f"Failed encoding global_index={gi}: {exc2}") from exc2
                return None
        else:
            if strict:
                raise RuntimeError(f"Failed encoding global_index={gi}: {exc}") from exc
            return None

    if auto_split:
        raw_sents = split_sentences(resp_text)
    else:
        raw_sents = record["sentences"]

    sents: list[SentenceSpan] = []
    for pos, s in enumerate(raw_sents):
        raw_label = s.get(label_key)
        if raw_label is None:
            if require_labels:
                raise KeyError(f"Missing label_key={label_key!r} on gi={gi} sent={pos}")
            label_val = -1
        else:
            label_val = int(raw_label)
        span = sentence_token_span(
            enc["offset_mapping"],
            enc["prompt_char_len"],
            int(s["start"]),
            int(s["end"]),
        )
        if span is None:
            if strict:
                raise RuntimeError(
                    f"Empty token span for gi={gi} sent={pos} chars=[{s.get('start')}, {s.get('end')})"
                )
            continue
        sents.append(
            SentenceSpan(
                sent_index=int(s.get("sent_index", pos)),
                text=str(s.get("text", "")),
                label=label_val,
                char_start=int(s["start"]),
                char_end=int(s["end"]),
                tok_start=span[0],
                tok_end=span[1],
            )
        )
    if not sents:
        if strict:
            raise RuntimeError(f"No aligned sentences for gi={gi}")
        return None

    ids_cpu = torch.tensor(enc["input_ids"], dtype=torch.long)
    if pin_memory and torch.cuda.is_available():
        ids_cpu = ids_cpu.pin_memory()

    return ResponseSample(
        global_index=gi,
        split=str(record.get("split", "test")),
        prompt=str(record["prompt"]),
        response=resp_text,
        input_ids=enc["input_ids"],
        ids_cpu=ids_cpu,
        n_prompt=enc["n_prompt"],
        sentences=sents,
        task_type=str(record.get("task_type") or "qa"),
        source_id=None if record.get("source_id") is None else str(record.get("source_id")),
        generator=None if record.get("generator") is None else str(record.get("generator")),
        answerable=record.get("answerable"),
    )


def prepare_splits(
    path: str | Path,
    tokenizer: Any,
    *,
    label_key: str = "y",
    require_labels: bool = True,
    strict: bool = True,
    splits: Sequence[str] = ("train", "val", "test"),
    limit_per_split: int = 0,
) -> dict[str, list[ResponseSample]]:
    """Load a dataset JSONL(.gz) and tokenize all requested splits."""
    want = set(splits)
    want_all = "all" in want
    by_split: dict[str, list[ResponseSample]] = {sp: [] for sp in splits}
    for seq_idx, rec in enumerate(load_jsonl(path)):
        sp = "all" if want_all else str(rec.get("split", "test"))
        if sp not in want:
            continue
        if limit_per_split > 0 and len(by_split[sp]) >= limit_per_split:
            continue
        sample = attach_tokens(
            rec,
            tokenizer,
            label_key=label_key,
            require_labels=require_labels,
            strict=strict,
            default_global_index=seq_idx,
        )
        if sample is not None:
            by_split[sp].append(sample)
    return by_split
