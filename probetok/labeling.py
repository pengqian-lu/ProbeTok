"""Segment-focused span-to-sentence projection preventing focus-misplacement artifacts.

Implements the paper V0 vs CR/V1 projection rules over annotator claim structures
containing `verdict`, `response_segments`, and `error_focus_segments`:
- V0 (`focus_in_segment=False`): places each confirmed claim's `response_segments` and
  `error_focus_segments` at their first string-match occurrence (`str.find`) in `response`.
- V1 (`focus_in_segment=True`): if an `error_focus_segment` first occurs before any of the
  same claim's located `response_segments` (not inside any `response_segment` span), yet
  also occurs inside one of that claim's `response_segments`, relocates the focus span to
  its first occurrence inside that `response_segment`.
"""
from __future__ import annotations

import difflib
from typing import Any, Sequence

CONFIRMED_VERDICTS_STANDARD: frozenset[str] = frozenset({"contradicted", "unsupported"})


def _seg_texts(segs: Any) -> list[str]:
    out: list[str] = []
    for item in segs or []:
        txt = item.get("text") if isinstance(item, dict) else item
        if txt:
            out.append(str(txt))
    return out


def _all_positions(text: str, sub: str) -> list[int]:
    if not sub:
        return []
    out: list[int] = []
    idx = text.find(sub)
    while idx >= 0:
        out.append(idx)
        idx = text.find(sub, idx + 1)
    return out


def _normalize_span(
    text: str, span: str, hint_start: int | None = None, hint_end: int | None = None
) -> tuple[int, int] | None:
    """Fallback substring / approximate lookup when flat `{span, sent_index}` spans are passed."""
    if not span:
        return None
    if hint_start is not None and hint_end is not None:
        lo = max(0, int(hint_start))
        hi = min(len(text), int(hint_end))
        sub = text[lo:hi]
        pos = sub.find(span)
        if pos >= 0:
            return lo + pos, lo + pos + len(span)
        sm = difflib.SequenceMatcher(None, sub, span, autojunk=False)
        match = sm.find_longest_match(0, len(sub), 0, len(span))
        if match.size >= max(8, int(0.6 * len(span))):
            return lo + match.a, lo + match.a + match.size
        return None

    pos = text.find(span)
    if pos >= 0:
        return pos, pos + len(span)
    sm = difflib.SequenceMatcher(None, text, span, autojunk=False)
    match = sm.find_longest_match(0, len(text), 0, len(span))
    if match.size >= max(8, int(0.6 * len(span))):
        return match.a, match.a + match.size
    return None


def extract_claim_spans(
    response: str,
    claims: Sequence[dict[str, Any]],
    *,
    protocol: str = "standard",
    confirmed_verdicts: Sequence[str] = ("contradicted", "unsupported"),
    allow_none_verdict: bool = False,
) -> list[dict[str, Any]]:
    """Locate V0 (`a`) and V1 (`fixed_a`) character spans for each confirmed claim.

    When `protocol == 'qwen_rt'`, `error_focus_segments` are only used when a claim has no
    located `response_segments`, matching the paper's `qwen_rt` projection variant.
    """
    valid_verdicts = set(confirmed_verdicts)
    out: list[dict[str, Any]] = []
    for ci, claim in enumerate(claims):
        verdict = claim.get("verdict")
        if protocol == "qwen_rt" or allow_none_verdict:
            if verdict is not None and verdict not in valid_verdicts:
                continue
        elif "verdict" in claim and verdict not in valid_verdicts:
            continue

        rs_spans: list[tuple[int, int]] = []
        for seg_txt in _seg_texts(claim.get("response_segments")):
            pos = _all_positions(response, seg_txt)
            if pos:
                r0, r1 = pos[0], pos[0] + len(seg_txt)
                rs_spans.append((r0, r1))
                out.append(
                    {
                        "a": r0,
                        "b": r1,
                        "fixed_a": r0,
                        "fixed_b": r1,
                        "kind": "rs",
                        "misplaced": False,
                        "dup": len(pos) > 1,
                        "seg": seg_txt,
                        "ci": ci,
                    }
                )

        use_focus = (protocol != "qwen_rt") or (not rs_spans)
        for seg_txt in _seg_texts(claim.get("error_focus_segments")):
            pos = _all_positions(response, seg_txt)
            if not pos or not use_focus:
                continue
            a = pos[0]
            b = a + len(seg_txt)
            inside = any(r0 <= a and b <= r1 for r0, r1 in rs_spans)
            fixed_a = a
            misplaced = False
            if rs_spans and not inside:
                cand = [p for p in pos if any(r0 <= p and p + len(seg_txt) <= r1 for r0, r1 in rs_spans)]
                if cand:
                    fixed_a = cand[0]
                    misplaced = True
            out.append(
                {
                    "a": a,
                    "b": b,
                    "fixed_a": fixed_a,
                    "fixed_b": fixed_a + len(seg_txt),
                    "kind": "focus",
                    "misplaced": misplaced,
                    "dup": len(pos) > 1,
                    "seg": seg_txt,
                    "ci": ci,
                }
            )
    return out


def project_claims_to_sentences(
    response: str,
    sentences: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    *,
    focus_in_segment: bool = True,
    protocol: str = "standard",
    confirmed_verdicts: Sequence[str] = ("contradicted", "unsupported"),
    allow_none_verdict: bool = False,
    min_overlap_chars: int = 1,
) -> list[int]:
    """Project claim evidence spans onto sentence character intervals `[start, end)`.

    Supports structured annotator claim dicts (`verdict`, `response_segments`,
    `error_focus_segments`) using the exact V0/V1 relocation rule, as well as flat
    span dicts (`span`/`text` with optional `sent_index`).
    """
    labels = [0] * len(sentences)
    sent_intervals = [(int(s["start"]), int(s["end"])) for s in sentences]

    structured = [c for c in claims if "response_segments" in c or "error_focus_segments" in c]
    flat = [c for c in claims if c not in structured]

    if structured:
        det = extract_claim_spans(
            response,
            structured,
            protocol=protocol,
            confirmed_verdicts=confirmed_verdicts,
            allow_none_verdict=allow_none_verdict,
        )
        start_key = "fixed_a" if focus_in_segment else "a"
        end_key = "fixed_b" if focus_in_segment else "b"
        for idx, (s0, s1) in enumerate(sent_intervals):
            for span in det:
                ov = min(int(span[end_key]), s1) - max(int(span[start_key]), s0)
                if ov >= int(min_overlap_chars):
                    labels[idx] = 1
                    break

    valid_verdicts = set(confirmed_verdicts)
    for claim in flat:
        verdict = claim.get("verdict")
        if "verdict" in claim and verdict is not None and verdict not in valid_verdicts:
            continue
        target_sent = claim.get("sent_index")
        if claim.get("start") is not None and claim.get("end") is not None:
            c0, c1 = int(claim["start"]), int(claim["end"])
        else:
            span_text = str(claim.get("span") or claim.get("text") or "")
            if focus_in_segment and target_sent is not None and 0 <= int(target_sent) < len(sent_intervals):
                s0, s1 = sent_intervals[int(target_sent)]
                found = _normalize_span(response, span_text, hint_start=s0, hint_end=s1)
            else:
                found = _normalize_span(response, span_text)
            if found is None:
                continue
            c0, c1 = found

        if focus_in_segment and target_sent is not None and 0 <= int(target_sent) < len(sent_intervals):
            s0, s1 = sent_intervals[int(target_sent)]
            if min(c1, s1) - max(c0, s0) >= int(min_overlap_chars):
                labels[int(target_sent)] = 1
            continue

        for idx, (s0, s1) in enumerate(sent_intervals):
            if min(c1, s1) - max(c0, s0) >= int(min_overlap_chars):
                labels[idx] = 1

    return labels


project_spans_to_sentences = project_claims_to_sentences


def audit_projection_diff(
    response: str,
    sentences: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    *,
    protocol: str = "standard",
) -> dict[str, Any]:
    """Compare global V0 vs relocated V1 label projection on one response."""
    det = extract_claim_spans(response, claims, protocol=protocol)
    misplaced_focus = sum(1 for d in det if d["misplaced"])
    y_v0 = project_claims_to_sentences(
        response, sentences, claims, focus_in_segment=False, protocol=protocol
    )
    y_v1 = project_claims_to_sentences(
        response, sentences, claims, focus_in_segment=True, protocol=protocol
    )
    flips = [
        {"sent_index": i, "v0": int(a), "v1": int(b)}
        for i, (a, b) in enumerate(zip(y_v0, y_v1))
        if a != b
    ]
    return {
        "y_v0": y_v0,
        "y_v1": y_v1,
        "flipped_sentences": [int(f["sent_index"]) for f in flips],
        "flips": flips,
        "misplaced_focus_count": misplaced_focus,
    }
