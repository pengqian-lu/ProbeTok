"""Unit tests for V0 vs V1 segment-focused label projection and focus relocation."""
from __future__ import annotations

from probetok.labeling import audit_projection_diff, extract_claim_spans, project_claims_to_sentences


def test_v1_relocates_misplaced_focus_into_response_segment():
    s0 = "In 1957 the northern railway bridge officially opened to passengers."
    s1 = "The Paris peace treaty was signed in 1957 after months of negotiation."
    response = s0 + " " + s1
    sentences = [
        {"sent_index": 0, "start": 0, "end": len(s0), "text": s0},
        {"sent_index": 1, "start": len(s0) + 1, "end": len(response), "text": s1},
    ]
    claims = [
        {
            "verdict": "contradicted",
            "response_segments": ["The Paris peace treaty was signed in 1957"],
            "error_focus_segments": ["1957"],
        }
    ]
    spans = extract_claim_spans(response, claims)
    focus = [sp for sp in spans if sp["kind"] == "focus"][0]
    assert focus["misplaced"] is True
    assert focus["a"] < len(s0)
    assert focus["fixed_a"] > len(s0)

    res = audit_projection_diff(response, sentences, claims)
    assert res["y_v0"] == [1, 1]
    assert res["y_v1"] == [0, 1]
    assert res["flipped_sentences"] == [0]
    assert res["misplaced_focus_count"] == 1


def test_ungrounded_verdicts_and_qwen_rt_protocol():
    s0 = "The capital is Paris."
    s1 = "It was founded in 250 BC."
    response = s0 + " " + s1
    sentences = [
        {"sent_index": 0, "start": 0, "end": len(s0), "text": s0},
        {"sent_index": 1, "start": len(s0) + 1, "end": len(response), "text": s1},
    ]
    claims = [
        {
            "verdict": "supported",
            "response_segments": ["The capital is Paris."],
            "error_focus_segments": ["Paris"],
        },
        {
            "verdict": "unsupported",
            "response_segments": ["founded in 250 BC."],
            "error_focus_segments": ["The"],
        },
    ]
    # Standard mode relocates "The" -> stays inside RS in sent1; qwen_rt ignores focus if RS exists.
    assert project_claims_to_sentences(response, sentences, claims, focus_in_segment=False, protocol="standard") == [1, 1]
    assert project_claims_to_sentences(response, sentences, claims, focus_in_segment=True, protocol="standard") == [1, 1]
    assert project_claims_to_sentences(response, sentences, claims, focus_in_segment=False, protocol="qwen_rt") == [0, 1]


def test_flat_claim_with_verdict_routes_to_flat_span_projection():
    response = "Blue."
    sentences = [{"sent_index": 0, "start": 0, "end": 5, "text": "Blue."}]
    assert (
        project_claims_to_sentences(
            response,
            sentences,
            [{"verdict": "unsupported", "span": "Blue", "sent_index": 0}],
        )
        == [1]
    )
    assert (
        project_claims_to_sentences(
            response,
            sentences,
            [{"verdict": "supported", "span": "Blue", "sent_index": 0}],
        )
        == [0]
    )
