"""Regression tests for the TV pipeline losses found in Sort_Shows #219-#221.

Each test names the production case it guards. None of them touch media,
TMDB or DeepSeek: the LLM client and HTTP layer are faked.
"""

from pathlib import Path

import pytest

import Sort_TV
from Sort_TV import (TmdbEpisode, call_llm_match_against_season, dup_claim_rank,
                     parse_show_and_season_from_folder)


# --- folder parsing ---------------------------------------------------------

@pytest.mark.parametrize("folder, expected", [
    ("KNIGHT_OF_SEVEN_KINGDOMS_S1_D2", ("KNIGHT OF SEVEN KINGDOMS", 1)),
    ("OUTLANDER_2014_SEASON_6_DISC_2", ("OUTLANDER 2014", 6)),
    ("BATTLESTAR_GALACTICA", ("BATTLESTAR GALACTICA", None)),
    ("ARRESTED_D1", ("ARRESTED", None)),
    ("S Club 7", ("S Club 7", None)),
    ("SHOW_S0_D1", ("SHOW S0", None)),
])
def test_folder_parser_reads_short_season_token(folder, expected):
    assert parse_show_and_season_from_folder(folder) == expected


# --- duplicate claims -------------------------------------------------------

def _ep(num, runtime):
    return TmdbEpisode(episode_number=num, name=f"E{num}", runtime=runtime, overview="")


def test_full_episode_beats_split_piece_with_higher_confidence():
    # Sort_Shows #220: a 17.9 min Play-All piece and the real 48.5 min title
    # both claimed BSG S01E02 "Water" (44 min).
    eps = [_ep(2, 44)]
    piece = {"mkv": Path("BATTLESTAR_GALACTICA B1_t00_seg03.mkv"), "dur_m": 17.9, "confidence": 0.99}
    full = {"mkv": Path("C2_t01.mkv"), "dur_m": 48.5, "confidence": 0.95}
    ranked = sorted([piece, full], key=lambda e: dup_claim_rank(e, 2, eps))
    assert ranked[0] is full


def test_confidence_decides_when_both_fit_runtime():
    eps = [_ep(2, 44)]
    a = {"mkv": Path("a.mkv"), "dur_m": 44.0, "confidence": 0.90}
    b = {"mkv": Path("b.mkv"), "dur_m": 44.1, "confidence": 0.97}
    ranked = sorted([a, b], key=lambda e: dup_claim_rank(e, 2, eps))
    assert ranked[0] is b


def test_unknown_runtime_falls_back_to_confidence():
    a = {"mkv": Path("a.mkv"), "dur_m": 17.9, "confidence": 0.97}
    b = {"mkv": Path("b.mkv"), "dur_m": 44.0, "confidence": 0.90}
    ranked = sorted([a, b], key=lambda e: dup_claim_rank(e, 5, []))
    assert ranked[0] is a


# --- LLM failures are errors, not "non-episode" -----------------------------

class _FailingClient:
    def parse(self, **kwargs):
        raise Sort_TV.DeepSeekError("DeepSeek request failed after 3 attempts: EOF")


def test_season_match_llm_failure_propagates():
    # Sort_Shows #220: BSG D1_t02 / E1_t00 were reported as non-episode
    # (conf 0.00) because this error was swallowed.
    with pytest.raises(Sort_TV.DeepSeekError):
        call_llm_match_against_season(
            _FailingClient(), "m", "Battlestar Galactica", 1, "dialogue", 44.0,
            "audio transcript", [_ep(1, 44), _ep(2, 44)])


def test_season_match_without_episode_list_still_returns_non_episode():
    out = call_llm_match_against_season(
        _FailingClient(), "m", "Show", 1, "dialogue", 44.0, "audio", [])
    assert out["is_episode"] is False


# --- DeepSeek client: truncated replies get more room -----------------------

class _Resp:
    def __init__(self, content, finish_reason):
        self.status_code = 200
        self.text = ""
        self._body = {"choices": [{"message": {"content": content},
                                   "finish_reason": finish_reason}]}

    def json(self):
        return self._body


def test_truncated_reply_is_retried_with_more_tokens(monkeypatch):
    import llm_deepseek
    from pydantic import BaseModel

    class _M(BaseModel):
        episode_number: int

    sent = []
    replies = [_Resp('{"episode_num', "length"), _Resp('{"episode_number": 5}', "stop")]

    def fake_post(url, headers, json, timeout):
        sent.append(json["max_tokens"])
        return replies.pop(0)

    monkeypatch.setattr(llm_deepseek.requests, "post", fake_post)
    client = llm_deepseek.DeepSeekClient(api_key="test")
    out = client.parse(system="s", user="u", schema=_M, max_tokens=2048)
    assert out.episode_number == 5
    assert sent == [2048, 4096]


def test_empty_reply_at_length_limit_reports_truncation(monkeypatch):
    import llm_deepseek
    from pydantic import BaseModel

    class _M(BaseModel):
        episode_number: int

    monkeypatch.setattr(llm_deepseek.requests, "post",
                        lambda url, headers, json, timeout: _Resp("", "length"))
    monkeypatch.setattr(llm_deepseek.time, "sleep", lambda s: None)
    client = llm_deepseek.DeepSeekClient(api_key="test")
    with pytest.raises(llm_deepseek.DeepSeekError, match="truncated"):
        client.parse(system="s", user="u", schema=_M, max_tokens=4096, retries=2)
