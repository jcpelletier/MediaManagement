"""Re-ripping episodes that are already in the library.

Before this check, a re-rip of S01E02 moved in as .mkv next to the library's
.mp4 (the exact-filename guard never matched across extensions), and the
nightly `Convert_Video.py --overwrite` then replaced the library copy with no
comparison. Now the better copy stays and the other is moved aside, never
deleted.
"""

import json
from pathlib import Path

import pytest

import Sort_TV
from Sort_TV import (EpisodeCopy, TmdbEpisode, episode_sidecars, find_library_episode_files,
                     has_subtitles, match_library_episode_by_length, move_aside,
                     pick_better_copy, title_from_library_name)


# --- pick_better_copy -------------------------------------------------------

def _c(dur, height=480, name="x.mkv"):
    return EpisodeCopy(Path(name), dur, height)


def test_same_quality_keeps_library_copy():
    which, _ = pick_better_copy(_c(22.1), _c(22.0), 22)
    assert which == "old"


def test_misidentified_rip_never_replaces_a_fitting_episode():
    # A 17.9 min Play-All piece wrongly matched to a 44 min episode.
    which, reason = pick_better_copy(_c(17.9), _c(44.0), 44)
    assert which == "old" and "fits" in reason


def test_truncated_library_copy_is_replaced():
    which, _ = pick_better_copy(_c(44.0), _c(31.0), 44)
    assert which == "new"


def test_bluray_upgrade_replaces_dvd():
    which, reason = pick_better_copy(_c(44.0, 1080), _c(44.0, 480), 44)
    assert which == "new" and "1080p" in reason


def test_dvd_rip_does_not_replace_bluray():
    which, _ = pick_better_copy(_c(44.0, 480), _c(44.0, 1080), 44)
    assert which == "old"


def test_truncated_hd_rip_does_not_replace_complete_dvd_copy():
    # PR #30 review: both are inside the 15 min fit tolerance, so resolution
    # used to decide and the 29 min 1080p rip won.
    which, reason = pick_better_copy(_c(29.0, 1080), _c(44.0, 480), 44)
    assert which == "old" and "closer" in reason


def test_truncated_hd_rip_without_tmdb_runtime_still_loses():
    which, _ = pick_better_copy(_c(29.0, 1080), _c(44.0, 480), None)
    assert which == "old"


def test_bluray_with_small_runtime_difference_still_upgrades():
    # PAL DVD runs ~4% fast: 42.2 min vs the Blu-ray's 44 min.
    which, reason = pick_better_copy(_c(44.0, 1080), _c(42.2, 576), 44)
    assert which == "new" and "resolution" in reason


def test_pal_vs_ntsc_is_not_an_upgrade():
    which, _ = pick_better_copy(_c(44.0, 576), _c(44.0, 480), 44)
    assert which == "old"


def test_no_tmdb_runtime_prefers_longer_copy():
    which, _ = pick_better_copy(_c(44.0), _c(30.0), None)
    assert which == "new"


# --- library file helpers ---------------------------------------------------

def test_finds_episode_regardless_of_title_and_extension(tmp_path):
    season = tmp_path / "Season 01"
    season.mkdir()
    for n in ["Show - S01E02 - Old Title.mp4", "Show - S01E02 - Old Title.en.srt",
              "Show - S01E20 - Other.mp4", "Show - S01E03 - Next.mp4"]:
        (season / n).write_text("x")
    found = find_library_episode_files(season, 1, 2)
    assert [p.name for p in found] == ["Show - S01E02 - Old Title.mp4"]


def test_sidecars_follow_their_video(tmp_path):
    for n in ["A - S01E02 - T.mp4", "A - S01E02 - T.en.srt", "A - S01E02 - T-thumb.jpg",
              "A - S01E02 - T2.mp4"]:
        (tmp_path / n).write_text("x")
    names = [p.name for p in episode_sidecars(tmp_path / "A - S01E02 - T.mp4")]
    assert names == ["A - S01E02 - T-thumb.jpg", "A - S01E02 - T.en.srt", "A - S01E02 - T.mp4"]


def test_move_aside_never_overwrites(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "e.mkv").write_text("new")
    (dst / "e.mkv").write_text("earlier")
    moved = move_aside([src / "e.mkv"], dst)
    assert moved[0].name == "e (dup 2).mkv"
    assert (dst / "e.mkv").read_text() == "earlier"


# --- end to end through Sort_TV.main (LLM, TMDB and ffprobe faked) ----------

EPISODES = [TmdbEpisode(n, f"Title {n}", 22, f"synopsis {n}") for n in range(1, 6)]


class _FakeTmdb:
    def __init__(self, api_key, timeout_s=10.0):
        pass

    def find_tv(self, name):
        return Sort_TV.TmdbShow(tv_id=1, name="Show")

    def find_tv_id(self, name):
        return 1

    def get_season_episodes(self, tv_id, season):
        return EPISODES


class _FakeLLM:
    """Season-match answers come from the file name: d1_eN.mkv is episode N."""

    def __init__(self, *a, **k):
        pass

    def parse(self, *, system, user, schema, model=None, max_tokens=1024, **k):
        import re
        n = int(re.search(r"FILE: d1_e(\d+)\.mkv", user).group(1))
        return schema(is_episode=True, episode_number=n, episode_title=f"Title {n}",
                      summary="s", confidence=0.97, notes="")


@pytest.fixture
def library(tmp_path, monkeypatch):
    src = tmp_path / "Processed" / "SHOW_S1_D1"
    dest = tmp_path / "Media" / "Shows"
    season = dest / "Show" / "Season 01"
    src.mkdir(parents=True)
    season.mkdir(parents=True)
    (src / "sort_hints.json").write_text(json.dumps({"show": "Show", "season": 1}))
    for n in (1, 2, 3):
        (src / f"d1_e{n}.mkv").write_text(f"rip {n}")
    # Library already has E02 (good) and E03 (truncated), both converted .mp4.
    (season / "Show - S01E02 - Title 2.mp4").write_text("lib 2")
    (season / "Show - S01E02 - Title 2.en.srt").write_text("subs 2")
    (season / "Show - S01E03 - Title 3.mp4").write_text("lib 3")

    # Lengths are distinct to the second: no rip is a same-disc re-rip of a
    # library file, so the library length match stays out of these tests.
    durations = {"d1_e1.mkv": 21.5, "d1_e2.mkv": 22.1, "d1_e3.mkv": 21.9,
                 "Show - S01E02 - Title 2.mp4": 22.0, "Show - S01E03 - Title 3.mp4": 11.0}
    monkeypatch.setattr(Sort_TV, "TmdbClient", _FakeTmdb)
    monkeypatch.setattr(Sort_TV, "DeepSeekClient", _FakeLLM)
    monkeypatch.setattr(Sort_TV, "ffprobe_duration_seconds",
                        lambda p: durations[Path(p).name] * 60 if Path(p).name in durations else None)
    monkeypatch.setattr(Sort_TV, "ffprobe_video_height", lambda p: 480)
    monkeypatch.setattr(Sort_TV, "ffprobe_subtitle_streams", lambda p: [])
    monkeypatch.setattr(Sort_TV, "extract_subtitle_full", lambda p: f"dialogue of {Path(p).name}")
    return tmp_path, src, dest, season


def test_rerip_keeps_better_copies_and_moves_the_rest_aside(library):
    tmp_path, src, dest, season = library
    summary = tmp_path / "summary.json"
    Sort_TV.main(["--root", str(tmp_path / "Processed"), "--dest", str(dest),
                  "--no-audio-fallback", "--tmdb-api-key", "test", "--quiet",
                  "--summary-json", str(summary)])

    aside = tmp_path / "Media" / "Duplicates" / "Shows" / "Show" / "Season 01"
    names = sorted(p.name for p in season.iterdir())
    # E01 new; E02 library copy kept (same quality); E03 replaced (library copy truncated).
    assert names == ["Show - S01E01 - Title 1.mkv",
                     "Show - S01E02 - Title 2.en.srt", "Show - S01E02 - Title 2.mp4",
                     "Show - S01E03 - Title 3.mkv"]
    assert (season / "Show - S01E02 - Title 2.mp4").read_text() == "lib 2"
    assert sorted(p.name for p in aside.iterdir()) == ["Show - S01E03 - Title 3.mp4", "d1_e2.mkv"]

    s = json.loads(summary.read_text())
    kept = {d["episode"]: d["kept"] for d in s["duplicates"]}
    assert kept == {"Show - S01E02 - Title 2": "library copy",
                    "Show - S01E03 - Title 3": "new rip"}
    decisions = {r["src"]: r["decision"] for r in s["results"]}
    assert decisions["d1_e2.mkv"] == "duplicate"
    assert decisions["d1_e3.mkv"] == "renamed"


# --- two files claiming the same episode in one run -------------------------
# Sort_Shows #227: a Play-All piece (B1_t04_seg02) and the disc's own title
# (D1_t02) were both E07. The second claim forced a retry on a short audio clip,
# which landed on a recap and relabeled D1_t02 as E10. Shared claims now go to
# duplicate resolution, with no retry.

class _MapLLM:
    """Season-match answers from a filename -> episode map; counts calls per file."""
    answers = {}
    calls = {}

    def __init__(self, *a, **k):
        pass

    def parse(self, *, system, user, schema, model=None, max_tokens=1024, **k):
        import re
        name = re.search(r"FILE: (.+\.mkv)", user).group(1)
        _MapLLM.calls[name] = _MapLLM.calls.get(name, 0) + 1
        n = _MapLLM.answers[name]
        return schema(is_episode=True, episode_number=n, episode_title=f"Title {n}",
                      summary="s", confidence=0.99 if "_seg" in name else 0.97, notes="")


def _run(tmp_path, monkeypatch, folders, answers, durations):
    """folders: {folder: [filenames]}; every file's content is its own name."""
    processed = tmp_path / "Processed"
    dest = tmp_path / "Media" / "Shows"
    dest.mkdir(parents=True)
    for folder, names in folders.items():
        d = processed / folder
        d.mkdir(parents=True)
        (d / "sort_hints.json").write_text(json.dumps({"show": "Show", "season": 1}))
        for n in names:
            (d / n).write_text(n)
    _MapLLM.answers, _MapLLM.calls = answers, {}
    monkeypatch.setattr(Sort_TV, "TmdbClient", _FakeTmdb)
    monkeypatch.setattr(Sort_TV, "DeepSeekClient", _MapLLM)
    monkeypatch.setattr(Sort_TV, "ffprobe_duration_seconds",
                        lambda p: durations.get(Path(p).name, 22.0) * 60)
    monkeypatch.setattr(Sort_TV, "ffprobe_video_height", lambda p: 480)
    monkeypatch.setattr(Sort_TV, "ffprobe_subtitle_streams", lambda p: [])
    monkeypatch.setattr(Sort_TV, "extract_subtitle_full", lambda p: f"dialogue of {Path(p).name}")
    summary = tmp_path / "summary.json"
    Sort_TV.main(["--root", str(processed), "--dest", str(dest), "--no-audio-fallback",
                  "--tmdb-api-key", "test", "--quiet", "--summary-json", str(summary)])
    season = dest / "Show" / "Season 01"
    episodes = {p.name: p.read_text() for p in season.iterdir() if p.is_file()}
    extras = sorted(p.read_text() for p in (season / "Extras").iterdir()) if (season / "Extras").is_dir() else []
    aside_dir = tmp_path / "Media" / "Duplicates" / "Shows" / "Show" / "Season 01"
    aside = sorted(p.read_text() for p in aside_dir.iterdir()) if aside_dir.is_dir() else []
    return episodes, extras, aside


def test_same_folder_shared_claim_keeps_disc_title_and_does_not_relabel(tmp_path, monkeypatch):
    seg, title = "BSG B1_t04_seg02.mkv", "D1_t02.mkv"
    episodes, extras, aside = _run(
        tmp_path, monkeypatch, {"BSG_D1": [seg, title]}, {seg: 5, title: 5}, {})
    # The disc's own title is E05 even though the piece sorted first and was more confident.
    assert episodes == {"Show - S01E05 - Title 5.mkv": title}
    assert extras == [seg]
    assert aside == []
    # One identification per file: no retry that could move either to another slot.
    assert _MapLLM.calls == {seg: 1, title: 1}


def test_cross_folder_shared_claim_goes_through_library_duplicate_check(tmp_path, monkeypatch):
    a, b = "disc1_t01.mkv", "disc2_t01.mkv"
    episodes, extras, aside = _run(
        tmp_path, monkeypatch, {"SHOW_D1": [a], "SHOW_D2": [b]}, {a: 3, b: 3}, {})
    # Equal-quality copies: whichever folder is scanned first stays (scan order
    # is filesystem-dependent), the other goes to Duplicates, none to Extras.
    assert list(episodes) == ["Show - S01E03 - Title 3.mkv"]
    kept = episodes["Show - S01E03 - Title 3.mkv"]
    assert sorted([kept] + aside) == [a, b]
    assert extras == []


def test_play_all_piece_loses_tie_to_disc_title():
    from Sort_TV import dup_claim_rank
    eps = [TmdbEpisode(7, "E7", 44, "")]
    piece = {"mkv": Path("BSG B1_t04_seg02.mkv"), "dur_m": 44.0, "confidence": 0.99}
    title = {"mkv": Path("D1_t02.mkv"), "dur_m": 44.0, "confidence": 0.97}
    assert sorted([piece, title], key=lambda e: dup_claim_rank(e, 7, eps))[0] is title
    # ...but a piece that fits still beats a title whose length does not.
    short = {"mkv": Path("D1_t09.mkv"), "dur_m": 12.0, "confidence": 0.99}
    assert sorted([short, piece], key=lambda e: dup_claim_rank(e, 7, eps))[0] is piece


def test_shared_claim_without_dest_renames_winner_and_leaves_loser(tmp_path, monkeypatch):
    # PR #31 review: in-place mode (no --dest) queued the loser for Extras and
    # the Extras handler crashed building a path from dest_root=None.
    seg, title = "BSG B1_t04_seg02.mkv", "D1_t02.mkv"
    folder = tmp_path / "Processed" / "BSG_D1"
    folder.mkdir(parents=True)
    (folder / "sort_hints.json").write_text(json.dumps({"show": "Show", "season": 1}))
    for n in (seg, title):
        (folder / n).write_text(n)
    _MapLLM.answers, _MapLLM.calls = {seg: 5, title: 5}, {}
    monkeypatch.setattr(Sort_TV, "TmdbClient", _FakeTmdb)
    monkeypatch.setattr(Sort_TV, "DeepSeekClient", _MapLLM)
    monkeypatch.setattr(Sort_TV, "ffprobe_duration_seconds", lambda p: 22.0 * 60)
    monkeypatch.setattr(Sort_TV, "ffprobe_video_height", lambda p: 480)
    monkeypatch.setattr(Sort_TV, "ffprobe_subtitle_streams", lambda p: [])
    monkeypatch.setattr(Sort_TV, "extract_subtitle_full", lambda p: f"dialogue of {Path(p).name}")
    summary = tmp_path / "summary.json"
    Sort_TV.main(["--root", str(tmp_path / "Processed"), "--no-audio-fallback",
                  "--tmdb-api-key", "test", "--quiet", "--summary-json", str(summary)])
    videos = {p.name: p.read_text() for p in folder.iterdir() if p.suffix == ".mkv"}
    assert videos == {"Show - S01E05 - Title 5.mkv": title, seg: seg}
    skipped = json.loads(summary.read_text())["skipped_files"]
    assert any(s["file"] == seg and "duplicate of D1_t02.mkv" in s["reason"] for s in skipped)



# --- subtitles as the last tie-break ----------------------------------------
# Heated Rivalry (Sort_Shows #234): the library MP4s had lost their DVD
# subtitles; the re-ripped MKVs had six subtitle tracks each, yet every one went
# to Duplicates with "no clear quality difference".

def _s(dur, subs, height=480):
    return EpisodeCopy(Path("x.mkv"), dur, height, subs)


def test_rip_with_subtitles_replaces_library_copy_without():
    which, reason = pick_better_copy(_s(49.5, True), _s(49.5, False), 50)
    assert which == "new" and "new rip has subtitles" in reason


def test_library_copy_with_subtitles_is_kept_over_rip_without():
    which, reason = pick_better_copy(_s(49.5, False), _s(49.5, True), 50)
    assert which == "old" and "library copy has subtitles" in reason


def test_unknown_subtitles_decide_nothing():
    for new, old in ((None, False), (True, None), (None, None)):
        which, reason = pick_better_copy(_s(49.5, new), _s(49.5, old), 50)
        assert which == "old" and "no clear quality difference" in reason


def test_subtitles_never_beat_a_truncated_or_lower_resolution_rip():
    # Truncated rip with subtitles vs complete library copy without.
    which, _ = pick_better_copy(_s(29.0, True), _s(44.0, False), 44)
    assert which == "old"
    # DVD rip with subtitles vs Blu-ray library copy without.
    which, reason = pick_better_copy(_s(44.0, True, 480), _s(44.0, False, 1080), 44)
    assert which == "old" and "resolution" in reason
    # A small length gap is still decided by length first.
    which, reason = pick_better_copy(_s(40.0, True), _s(44.0, False), 44)
    assert which == "old" and "runtime" in reason


def test_has_subtitles_sees_sidecars_without_probing(tmp_path, monkeypatch):
    video = tmp_path / "Show - S01E01 - Pilot.mp4"
    video.write_text("v")
    (tmp_path / "Show - S01E01 - Pilot.eng.forced.mks").write_text("s")

    def no_probe(cmd):
        raise AssertionError("a sidecar is enough")

    monkeypatch.setattr(Sort_TV, "run_cmd", no_probe)
    assert has_subtitles(video) is True


@pytest.mark.parametrize("result,expected", [
    ((0, "3\n4\n", ""), True),   # embedded tracks
    ((0, "", ""), False),          # probe worked, none found
    ((1, "", "bad file"), None),   # probe failed: unknown
])
def test_has_subtitles_probes_embedded_tracks(tmp_path, monkeypatch, result, expected):
    video = tmp_path / "C1_t00.mkv"
    video.write_text("v")
    (tmp_path / "C1_t00-thumb.jpg").write_text("not a subtitle")
    monkeypatch.setattr(Sort_TV, "run_cmd", lambda cmd: result)
    assert has_subtitles(video) is expected


def test_has_subtitles_without_ffprobe_is_unknown(tmp_path, monkeypatch):
    video = tmp_path / "a.mkv"
    video.write_text("v")

    def missing(cmd):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(Sort_TV, "run_cmd", missing)
    assert has_subtitles(video) is None


def test_rerip_with_subtitles_replaces_library_copy_that_lost_them(library, monkeypatch):
    tmp_path, src, dest, season = library
    # E02's library copy has no subtitles now; the new rips all have tracks.
    (season / "Show - S01E02 - Title 2.en.srt").unlink()
    monkeypatch.setattr(Sort_TV, "has_subtitles",
                        lambda p: p.suffix == ".mkv" or any(
                            q.suffix == ".srt" for q in p.parent.glob(p.stem + ".*")))
    summary = tmp_path / "summary.json"
    Sort_TV.main(["--root", str(tmp_path / "Processed"), "--dest", str(dest),
                  "--no-audio-fallback", "--tmdb-api-key", "test", "--quiet",
                  "--summary-json", str(summary)])

    names = sorted(p.name for p in season.iterdir())
    assert names == ["Show - S01E01 - Title 1.mkv", "Show - S01E02 - Title 2.mkv",
                     "Show - S01E03 - Title 3.mkv"]
    aside = tmp_path / "Media" / "Duplicates" / "Shows" / "Show" / "Season 01"
    assert sorted(p.name for p in aside.iterdir()) == ["Show - S01E02 - Title 2.mp4",
                                                       "Show - S01E03 - Title 3.mp4"]
    reasons = {d["episode"]: d["reason"] for d in json.loads(summary.read_text())["duplicates"]}
    assert reasons["Show - S01E02 - Title 2"] == "only the new rip has subtitles"



# --- re-rip recognised by its exact length in the library -------------------
# Sort_Shows #234: the Heated Rivalry E02 rip was read as E05 by the LLM, and
# E04 was skipped at 0.74 confidence. Both were within 1 ms of their library
# episode's length (2616.68 s, 2605.64 s).

def _season(tmp_path, files):
    season = tmp_path / "Season 01"
    season.mkdir()
    for name in files:
        (season / name).write_text(name)
    return season


HR_LIBRARY = {
    "HEATED RIVALRY - S01E01 - Rookies.mp4": 2970.901267,
    "HEATED RIVALRY - S01E02 - Olympians.mp4": 2616.681,
    "HEATED RIVALRY - S01E04 - Rose.mp4": 2605.636367,
    "HEATED RIVALRY - S01E05 - I'll Believe in Anything.mp4": 3336.066067,
}


def test_rerip_matches_its_library_episode(tmp_path):
    season = _season(tmp_path, HR_LIBRARY)
    dur = lambda p: HR_LIBRARY.get(p.name)
    ep, f = match_library_episode_by_length(season, 1, 2616.680, dur)
    assert ep == 2 and f.name.endswith("Olympians.mp4")
    ep, _ = match_library_episode_by_length(season, 1, 2605.636, dur)
    assert ep == 4


def test_no_match_beyond_tolerance_or_without_library(tmp_path):
    season = _season(tmp_path, HR_LIBRARY)
    dur = lambda p: HR_LIBRARY.get(p.name)
    assert match_library_episode_by_length(season, 1, 2616.9, dur) is None
    assert match_library_episode_by_length(tmp_path / "missing", 1, 2616.68, dur) is None


def test_two_episodes_with_that_length_is_no_match(tmp_path):
    lib = {"Show - S01E01 - A.mp4": 1320.00, "Show - S01E02 - B.mp4": 1320.05}
    season = _season(tmp_path, lib)
    assert match_library_episode_by_length(season, 1, 1320.02, lambda p: lib.get(p.name)) is None


def test_two_copies_of_one_episode_still_match(tmp_path):
    lib = {"Show - S01E03 - C.mp4": 1500.0, "Show - S01E03 - C.mkv": 1500.01}
    season = _season(tmp_path, lib)
    ep, _ = match_library_episode_by_length(season, 1, 1500.0, lambda p: lib.get(p.name))
    assert ep == 3


def test_multi_episode_files_extras_and_other_seasons_are_ignored(tmp_path):
    lib = {"Show - S01E01-E02 - Pilot.mp4": 2640.0, "Show - S01E01E02 - Pilot.mkv": 2640.0,
           "Show - S02E01 - Next.mp4": 2640.0, "notes.txt": 2640.0}
    season = _season(tmp_path, lib)
    (season / "Extras").mkdir()
    (season / "Extras" / "Show - S01E05 - Bonus.mp4").write_text("x")
    dur = lambda p: 2640.0
    assert match_library_episode_by_length(season, 1, 2640.0, dur) is None


def test_title_from_library_name():
    assert title_from_library_name(Path("HEATED RIVALRY - S01E04 - Rose.mp4")) == "Rose"
    assert title_from_library_name(
        Path("HEATED RIVALRY - S01E05 - I'll Believe in Anything.mp4")) == "I'll Believe in Anything"
    assert title_from_library_name(Path("Show S01E07.mp4")) == "Episode 7"


def test_rerip_identified_by_length_even_when_llm_disagrees(tmp_path, monkeypatch):
    """End to end: the LLM says E05 (and would skip E04), but each rip has the
    exact length of its library episode, which has no subtitles. Both rips are
    filed under the right episode and replace the subtitle-less copies."""
    processed = tmp_path / "Processed" / "SHOW_S1_D1"
    dest = tmp_path / "Media" / "Shows"
    season = dest / "Show" / "Season 01"
    processed.mkdir(parents=True)
    season.mkdir(parents=True)
    (processed / "sort_hints.json").write_text(json.dumps({"show": "Show", "season": 1}))
    for name in ("C1_t01.mkv", "C1_t00.mkv"):
        (processed / name).write_text(name)
    (season / "Show - S01E02 - Title 2.mp4").write_text("lib 2")
    (season / "Show - S01E04 - Title 4.mp4").write_text("lib 4")
    (season / "Show - S01E05 - Title 5.mp4").write_text("lib 5")
    seconds = {"C1_t01.mkv": 1310.001, "Show - S01E02 - Title 2.mp4": 1310.0,
               "C1_t00.mkv": 1290.4, "Show - S01E04 - Title 4.mp4": 1290.42,
               "Show - S01E05 - Title 5.mp4": 1350.0}

    class WrongLLM:
        def __init__(self, *a, **k):
            pass

        def parse(self, *, system, user, schema, **k):
            raise AssertionError("a library length match needs no LLM call")

    monkeypatch.setattr(Sort_TV, "TmdbClient", _FakeTmdb)
    monkeypatch.setattr(Sort_TV, "DeepSeekClient", WrongLLM)
    monkeypatch.setattr(Sort_TV, "ffprobe_duration_seconds", lambda p: seconds.get(Path(p).name))
    monkeypatch.setattr(Sort_TV, "ffprobe_video_height", lambda p: 480)
    monkeypatch.setattr(Sort_TV, "ffprobe_subtitle_streams", lambda p: [])
    monkeypatch.setattr(Sort_TV, "has_subtitles", lambda p: p.suffix == ".mkv")
    summary = tmp_path / "summary.json"
    Sort_TV.main(["--root", str(tmp_path / "Processed"), "--dest", str(dest), "--no-audio-fallback",
                  "--tmdb-api-key", "test", "--quiet", "--summary-json", str(summary)])

    episodes = {p.name: p.read_text() for p in season.iterdir() if p.is_file()}
    assert episodes == {"Show - S01E02 - Title 2.mkv": "C1_t01.mkv",
                        "Show - S01E04 - Title 4.mkv": "C1_t00.mkv",
                        "Show - S01E05 - Title 5.mp4": "lib 5"}
    aside = tmp_path / "Media" / "Duplicates" / "Shows" / "Show" / "Season 01"
    assert sorted(p.name for p in aside.iterdir()) == ["Show - S01E02 - Title 2.mp4",
                                                       "Show - S01E04 - Title 4.mp4"]
