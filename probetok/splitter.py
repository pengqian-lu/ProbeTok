"""Pure-Python English sentence splitter and online lookahead boundary detector.

Both offline splitting (`split_sentences`) and online sentence confirmation
(`first_sentence_end`) share the same boundary rules without external dependencies
such as spaCy or synthetic sentinel tokens. Confirmation only triggers once real
lookahead characters from the model arrive (or on explicit EOS).
"""
from __future__ import annotations

from typing import Any

ABBREV: set[str] = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "inc", "ltd",
    "co", "corp", "vs", "etc", "fig", "al", "eg", "ie", "no", "vol", "pp",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "u.s", "u.k", "e.g", "i.e", "a.m", "p.m",
    "lt", "gen", "col", "sgt", "maj", "capt", "cpl", "pvt", "adm", "cmdr",
    "sen", "gov", "rep", "rev", "hon", "atty", "assn", "dept", "univ",
    "mt", "ft", "approx", "viz", "cf",
}

CLOSE_AFTER = "\"')]}*_`"
MD_WRAP = "*_`"

US_SENTENCE_STARTERS: set[str] = {
    "the", "this", "these", "those",
    "it", "he", "she", "they", "we",
    "there", "however", "but",
}

_HS_BASE: tuple[str, ...] = ("A", " A", " The ", "\nA", "\n\nA", "\n- A", "\n1. A", ' "A')
_HS_EXTENDED: tuple[str, ...] = _HS_BASE + (". A", ") A", "- A", "* A", "+ A", "1. A", "\n* A", "\n+ A")
_HS_WORD: tuple[str, ...] = ("A", "The ", '"A')


def _prev_token(text: str, dot: int) -> str:
    i = dot - 1
    while i >= 0 and text[i].isalpha():
        i -= 1
    return text[i + 1 : dot].lower()


def _next_word(text: str, start: int) -> tuple[str, bool]:
    j = start
    while j < len(text) and text[j] in " \t":
        j += 1
    if j >= len(text):
        return "", True
    k = j
    while k < len(text) and text[k].isalpha():
        k += 1
    return text[j:k], k >= len(text)


def _is_abbrev(text: str, dot: int) -> bool:
    prev = _prev_token(text, dot)
    tail4 = text[max(0, dot - 3) : dot + 1].lower()
    if tail4 in {"a.m.", "p.m."}:
        nxt, incomplete = _next_word(text, dot + 1)
        if incomplete and (nxt == "" or nxt.isupper()):
            return True
        if nxt.isupper() and 2 <= len(nxt) <= 5:
            return True
        return False
    if tail4 in {"u.s.", "u.k."}:
        nxt, incomplete = _next_word(text, dot + 1)
        if incomplete:
            return True
        if nxt.lower() in US_SENTENCE_STARTERS:
            return False
        return True
    if prev == "etc":
        return False
    if prev in ABBREV:
        return True
    if len(prev) == 1 and prev.isalpha():
        before = text[dot - 2] if dot >= 2 else ""
        if before == "" or before.isspace() or before == "." or before in MD_WRAP:
            if prev in {"f", "c"}:
                j = dot - 2
                while j >= 0 and text[j].isspace():
                    j -= 1
                k = j
                while k >= 0 and text[k].isalpha():
                    k -= 1
                word = text[k + 1 : j + 1].lower()
                if word in {"degree", "degrees"}:
                    return False
            return True
        return False
    if tail4 in {"e.g.", "i.e."}:
        return True
    return False


def _is_list_marker(text: str, dot: int) -> bool:
    """Return True if `.` belongs to a line-leading numbered list marker (`1.` or `### 1.`)."""
    if dot <= 0 or not text[dot - 1].isdigit():
        return False
    j = dot - 1
    while j >= 0 and text[j].isdigit():
        j -= 1
    while j >= 0 and text[j] in " \t*_`":
        j -= 1
    if j >= 0 and text[j] in "*-+":
        j -= 1
        while j >= 0 and text[j] in " \t*_`":
            j -= 1
    hashes = 0
    k = j
    while k >= 0 and text[k] == "#":
        hashes += 1
        k -= 1
    if hashes:
        while k >= 0 and text[k] in " \t":
            k -= 1
        if k < 0 or text[k] in "\n\r":
            return True
    return j < 0 or text[j] in "\n\r"


def _is_decimal_dot(text: str, dot: int) -> bool:
    return (
        dot > 0
        and text[dot - 1].isdigit()
        and dot + 1 < len(text)
        and text[dot + 1].isdigit()
    )


def split_sentences(text: str) -> list[dict[str, Any]]:
    """Split English model responses into `{start, end, text}` sentence spans."""
    if not text:
        return []
    n = len(text)
    bounds: list[int] = []
    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?":
            if ch == "." and i + 1 < n and text[i + 1] == ".":
                i += 1
                continue
            if ch == "." and _is_decimal_dot(text, i):
                i += 1
                continue
            if ch == "." and _is_abbrev(text, i):
                i += 1
                continue
            if ch == "." and _is_list_marker(text, i):
                i += 1
                continue
            j = i + 1
            while j < n and text[j] in CLOSE_AFTER:
                j += 1
            if j >= n:
                bounds.append(n)
                break
            if text[j] in "\n\r":
                bounds.append(j)
                i = j
                continue
            if text[j].isspace():
                k = j
                while k < n and text[k] in " \t":
                    k += 1
                if k < n and (text[k].isupper() or text[k] in "\"'"):
                    bounds.append(j)
                    i = k
                    continue
        elif ch == "\n":
            if i + 1 < n and text[i + 1] == "\n":
                bounds.append(i)
                while i + 1 < n and text[i + 1] == "\n":
                    i += 1
            else:
                j = i + 1
                while j < n and text[j] in " \t":
                    j += 1
                if j < n and text[j] in "*-+":
                    bounds.append(i)
                elif j < n and text[j].isdigit():
                    k = j
                    while k < n and text[k].isdigit():
                        k += 1
                    if k < n and text[k] == ".":
                        bounds.append(i)
        i += 1

    spans: list[dict[str, Any]] = []
    start = 0
    for end in bounds + [n]:
        chunk = text[start:end]
        stripped = chunk.strip()
        if stripped:
            local = chunk.find(stripped)
            spans.append(
                {
                    "start": start + local,
                    "end": start + local + len(stripped),
                    "text": stripped,
                }
            )
        start = end

    merged: list[dict[str, Any]] = []
    for span in spans:
        if merged and len(span["text"]) <= 2 and span["start"] == merged[-1]["end"]:
            merged[-1]["end"] = span["end"]
            merged[-1]["text"] = text[merged[-1]["start"] : span["end"]].strip()
        else:
            merged.append(dict(span))
    return merged


def first_sentence_end(prefix: str, peek: str = "", *, eos: bool = False) -> tuple[int | None, str]:
    """Check whether `prefix` contains a confirmed first sentence using real `peek` lookahead.

    Returns `(end, status)` where `end` is relative to `prefix` and `status` is
    either `"stop"` or `"need_more"`.
    """
    if not prefix and not peek:
        return (None, "stop") if eos else (None, "need_more")
    spans = split_sentences(prefix + peek)
    if not spans:
        return (None, "stop") if eos else (None, "need_more")
    end = int(spans[0]["end"])
    if end <= len(prefix) and len(spans) >= 2:
        return end, "stop"
    if eos:
        return end, "stop"
    return None, "need_more"


def confirmed_first_sentence(text: str, *, eos: bool = False) -> tuple[int | None, str]:
    """Check whether the decoded prefix `text` has confirmed its first sentence."""
    return first_sentence_end(text, "", eos=eos)


def split_sentences_online(text: str) -> list[dict[str, Any]]:
    """Simulate token-free character-by-character online splitting over `text`."""
    if not text:
        return []
    n = len(text)
    out: list[dict[str, Any]] = []
    pos = 0
    while pos < n:
        found = False
        for k in range(1, n - pos + 1):
            prefix = text[pos : pos + k]
            eos = pos + k >= n
            end, status = first_sentence_end(prefix, "", eos=eos)
            if status == "stop" and end is not None:
                chunk = prefix[:end]
                stripped = chunk.strip()
                if stripped:
                    local = chunk.find(stripped)
                    out.append(
                        {
                            "start": pos + local,
                            "end": pos + local + len(stripped),
                            "text": stripped,
                        }
                    )
                pos += end
                found = True
                break
        if not found:
            rest = text[pos:]
            stripped = rest.strip()
            if stripped:
                local = rest.find(stripped)
                out.append(
                    {
                        "start": pos + local,
                        "end": pos + local + len(stripped),
                        "text": stripped,
                    }
                )
            break
    return out


def _spaces_only(peek: str) -> bool:
    return bool(peek) and not peek.strip(" \t")


def _tail_ws_has_newline(text: str) -> bool:
    tail = text[len(text.rstrip()) :]
    return "\n" in tail or "\r" in tail


def is_speculative_boundary(
    prefix_text: str,
    tok_char_start: int,
    tok_char_end: int,
    unconfirmed_pos: int,
    peek: str,
) -> bool:
    """Speculative (`strict2`) predicate testing whether the last token ends a sentence.

    Tests candidate continuations matching `peek` through `split_sentences` to determine
    whether probing immediately on the next decoding step avoids rollback.
    """
    if not prefix_text[tok_char_start:].strip():
        return False
    base = prefix_text[unconfirmed_pos:] + peek
    lo = tok_char_start - unconfirmed_pos
    hi = tok_char_end - unconfirmed_pos
    hyps = _HS_WORD if (_spaces_only(peek) and not _tail_ws_has_newline(prefix_text)) else _HS_EXTENDED
    for hyp in hyps:
        spans = split_sentences(base + hyp)
        for sp in spans[:-1]:
            if lo < int(sp["end"]) <= hi:
                return True
    return False


class OnlineSentenceTracker:
    """Stateful incremental sentence tracker aligned with step-by-step LLM decoding."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self.text: str = ""
        self.char_ends: list[int] = []
        self.pos_c: int = 0
        self.confirmed: list[dict[str, Any]] = []

    def step_peek(self, next_token_id: int) -> tuple[bool, int | None, list[dict[str, Any]]]:
        """Inspect decoded `next_token_id` before running the decoder forward step.

        Returns `(should_probe_here, prev_tok_idx, newly_confirmed)` where
        `prev_tok_idx = len(self.token_ids) - 1` when `self.token_ids` is non-empty.
        """
        if not self.token_ids:
            return False, None, []

        decoded_with_next = self.tokenizer.decode(self.token_ids + [int(next_token_id)], skip_special_tokens=True)
        peek = decoded_with_next[len(self.text) :] if decoded_with_next.startswith(self.text) else ""
        prev_idx = len(self.token_ids) - 1
        cs = self.char_ends[prev_idx - 1] if prev_idx >= 1 else 0
        ce = self.char_ends[prev_idx]

        pre_pos = self.pos_c
        speculative = is_speculative_boundary(self.text, cs, ce, pre_pos, peek)

        newly: list[dict[str, Any]] = []
        conf_here = False
        while True:
            end, status = first_sentence_end(self.text[self.pos_c :], peek, eos=False)
            if status != "stop" or end is None or end <= 0:
                break
            abs_end = self.pos_c + int(end)
            trimmed = len(self.text[:abs_end].rstrip())
            tok_end = next((i for i, v in enumerate(self.char_ends) if v >= trimmed), 0)
            chunk = self.text[self.pos_c : abs_end].strip()
            if chunk:
                rec = {
                    "sent_index": len(self.confirmed) + len(newly),
                    "char_start": self.pos_c,
                    "char_end": trimmed,
                    "tok_end": tok_end,
                    "text": chunk,
                }
                newly.append(rec)
            if tok_end == prev_idx:
                conf_here = True
            self.pos_c = abs_end

        if newly:
            self.confirmed.extend(newly)
        return (speculative or conf_here), prev_idx, newly

    def commit_token(self, token_id: int) -> None:
        """Append `token_id` after stepping the decoder and update character offsets."""
        self.token_ids.append(int(token_id))
        self.text = self.tokenizer.decode(self.token_ids, skip_special_tokens=True)
        self.char_ends.append(len(self.text))

    def finish(self) -> list[dict[str, Any]]:
        """Flush any remaining decoded text as final sentence(s) on EOS or max length."""
        if not self.token_ids or self.pos_c >= len(self.text):
            return []
        newly: list[dict[str, Any]] = []
        while self.pos_c < len(self.text):
            tail = self.text[self.pos_c :]
            if not tail.strip():
                self.pos_c = len(self.text)
                break
            end, status = first_sentence_end(tail, "", eos=True)
            if status != "stop" or end is None or end <= 0:
                abs_end = len(self.text)
            else:
                abs_end = self.pos_c + int(end)
            trimmed = len(self.text[:abs_end].rstrip())
            tok_end = next((i for i, v in enumerate(self.char_ends) if v >= trimmed), len(self.token_ids) - 1)
            chunk = self.text[self.pos_c : abs_end].strip()
            if chunk:
                rec = {
                    "sent_index": len(self.confirmed) + len(newly),
                    "char_start": self.pos_c,
                    "char_end": trimmed,
                    "tok_end": tok_end,
                    "text": chunk,
                }
                newly.append(rec)
            if abs_end <= self.pos_c:
                break
            self.pos_c = abs_end
        if newly:
            self.confirmed.extend(newly)
        return newly
