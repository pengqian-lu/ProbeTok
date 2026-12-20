"""CPU unit tests for English sentence splitting, online confirmation, and speculative boundaries."""
from __future__ import annotations

from probetok.splitter import (
    OnlineSentenceTracker,
    first_sentence_end,
    is_speculative_boundary,
    split_sentences,
    split_sentences_online,
)


def test_split_sentences_abbreviations_decimals_and_lists():
    text = (
        "Dr. Smith visited the U.S. Army base at 9 a.m. PDT on Jan. 3.\n"
        "The budget rose by 3.14 billion dollars! Did Congress approve?\n\n"
        "### 1. Summary Heading\n"
        "1. First item stays together with its number.\n"
        "Second paragraph concludes here."
    )
    offline = split_sentences(text)
    online = split_sentences_online(text)
    assert [s["text"] for s in offline] == [
        "Dr. Smith visited the U.S. Army base at 9 a.m. PDT on Jan. 3.",
        "The budget rose by 3.14 billion dollars!",
        "Did Congress approve?",
        "### 1. Summary Heading",
        "1. First item stays together with its number.",
        "Second paragraph concludes here.",
    ]
    assert online == offline


def test_first_sentence_end_requires_real_lookahead():
    prefix = "Water boils at 100 degrees C."
    end_wait, st_wait = first_sentence_end(prefix, "", eos=False)
    assert (end_wait, st_wait) == (None, "need_more")
    end_go, st_go = first_sentence_end(prefix, " Next sentence.", eos=False)
    assert st_go == "stop" and end_go == len(prefix)


def test_speculative_boundary_and_tracker():
    class _WhitespaceTok:
        def __init__(self, pieces: list[str]) -> None:
            self.pieces = pieces

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(self.pieces[i] for i in ids)

    pieces = ["Dr.", " Smith", " is", " nice.", " Next", " stop."]
    tok = _WhitespaceTok(pieces)
    tracker = OnlineSentenceTracker(tok)

    # Commit "Dr.", peek at " Smith": must NOT trigger a false boundary on abbreviation "Dr."
    tracker.commit_token(0)
    should_probe_dr, prev_dr, newly_dr = tracker.step_peek(1)
    assert prev_dr == 0 and should_probe_dr is False and newly_dr == []
    assert is_speculative_boundary("Dr.", 0, 3, 0, " Smith") is False

    # Commit " Smith", " is", " nice."
    for tid in (1, 2, 3):
        tracker.step_peek(tid)
        tracker.commit_token(tid)

    # Peek at " Next": should flag boundary at token 3 (" nice.") AND confirm sentence 0.
    should_probe, prev_idx, newly = tracker.step_peek(4)
    assert prev_idx == 3
    assert should_probe is True
    assert len(newly) == 1 and newly[0]["tok_end"] == 3 and newly[0]["text"] == "Dr. Smith is nice."
    assert is_speculative_boundary(tracker.text, len("Dr. Smith is"), len(tracker.text), 0, " ") is True
    assert is_speculative_boundary("Paris", 0, 5, 0, " is") is False

    tracker.commit_token(4)
    tracker.commit_token(5)
    tail = tracker.finish()
    assert len(tail) == 1 and tail[0]["tok_end"] == 5 and tail[0]["text"] == "Next stop."
