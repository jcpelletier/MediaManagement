# Tests for DVD subtitle extraction and forced-subtitle handling in
# Extract_Subs.py, and the Convert_Video.py check that keeps an MKV whose
# subtitles were not extracted. ffmpeg/ffprobe are mocked: CI has neither, and
# the real-disc behaviour was verified on panda against Outlander S6 rips.

import sys
from pathlib import Path

import pytest

import Convert_Video
import Extract_Subs as ES


def _stream(index, codec, lang="eng", forced=0, title=None):
    tags = {"language": lang}
    if title:
        tags["title"] = title
    return {"index": index, "codec_name": codec, "tags": tags,
            "disposition": {"forced": forced}}


# A typical DVD episode: English + SDH English + French VobSub, plus one
# text track MakeMKV sometimes adds.
DVD_EPISODE = [
    _stream(3, "dvd_subtitle", "eng"),
    _stream(4, "dvd_subtitle", "eng"),
    _stream(5, "dvd_subtitle", "fre"),
    _stream(6, "subrip", "eng"),
]


# ─── naming ──────────────────────────────────────────────────────────────────

def test_dvd_tracks_are_supported_and_named_mks(tmp_path):
    mkv = tmp_path / "Show - S01E01.mkv"
    names = [e["path"].name for e in ES.plan_sidecars(mkv, DVD_EPISODE)]
    assert names == [
        "Show - S01E01.eng.mks",
        "Show - S01E01.eng.2.mks",
        "Show - S01E01.fre.mks",
        "Show - S01E01.eng.srt",
    ]


def test_ffprobe_dvd_codec_name_is_recognised():
    # The original bug: ffprobe says "dvd_subtitle", the code checked "dvdsub".
    assert ES.sidecar_ext("dvd_subtitle") == ".mks"
    assert ES.sidecar_ext("dvdsub") == ".mks"
    assert ES.sidecar_ext("hdmv_pgs_subtitle") == ".sup"
    assert ES.sidecar_ext("subrip") == ".srt"
    assert ES.sidecar_ext("some_new_codec") is None


def test_flagged_forced_track_gets_forced_in_name(tmp_path):
    mkv = tmp_path / "Movie.mkv"
    streams = [
        _stream(2, "hdmv_pgs_subtitle", "eng"),
        _stream(3, "hdmv_pgs_subtitle", "eng", forced=1),
        _stream(4, "dvd_subtitle", "eng", title="Forced"),
    ]
    names = [e["path"].name for e in ES.plan_sidecars(mkv, streams)]
    # Forced tracks count separately, so the normal track keeps its plain name.
    assert names == ["Movie.eng.sup", "Movie.eng.forced.sup", "Movie.eng.forced.mks"]


def test_plain_names_unchanged_from_previous_behaviour(tmp_path):
    # Existing sidecars in the library must still be recognised as present.
    mkv = tmp_path / "Movie.mkv"
    streams = [_stream(2, "subrip", "eng"), _stream(3, "subrip", "eng"),
               _stream(4, "hdmv_pgs_subtitle", "jpn"), _stream(5, "subrip", None)]
    streams[3]["tags"] = {}
    names = [e["path"].name for e in ES.plan_sidecars(mkv, streams)]
    assert names == ["Movie.eng.srt", "Movie.eng.2.srt", "Movie.jpn.sup", "Movie.und.srt"]


def test_unsupported_codec_has_no_path(tmp_path):
    plan = ES.plan_sidecars(tmp_path / "a.mkv", [_stream(2, "arib_caption")])
    assert plan[0]["path"] is None


# ─── which tracks get scanned for embedded forced lines ──────────────────────

def test_scan_covers_each_language_of_dvd_tracks(tmp_path):
    mkv = tmp_path / "Ep.mkv"
    scans = ES.forced_scan_candidates(mkv, ES.plan_sidecars(mkv, DVD_EPISODE))
    assert {lang: [e["index"] for e in es] for lang, es in scans.items()} == {
        "eng": [3, 4], "fre": [5]}


def test_scan_skips_language_with_its_own_forced_track(tmp_path):
    mkv = tmp_path / "Ep.mkv"
    streams = DVD_EPISODE + [_stream(7, "dvd_subtitle", "eng", forced=1)]
    scans = ES.forced_scan_candidates(mkv, ES.plan_sidecars(mkv, streams))
    assert list(scans) == ["fre"]


def test_scan_skips_language_already_done(tmp_path):
    mkv = tmp_path / "Ep.mkv"
    (tmp_path / "Ep.eng.forced.mks").write_bytes(b"x")
    scans = ES.forced_scan_candidates(mkv, ES.plan_sidecars(mkv, DVD_EPISODE))
    assert list(scans) == ["fre"]


def test_scan_ignores_non_dvd_tracks(tmp_path):
    mkv = tmp_path / "Movie.mkv"
    streams = [_stream(2, "hdmv_pgs_subtitle"), _stream(3, "subrip")]
    assert ES.forced_scan_candidates(mkv, ES.plan_sidecars(mkv, streams)) == {}


# ─── extraction (ffmpeg mocked) ──────────────────────────────────────────────

class FakeFfmpeg:
    """Stands in for subprocess.run. For the image pass it writes each output
    file; `forced_packets` says how many forced lines each stream has."""

    def __init__(self, forced_packets):
        self.forced_packets = forced_packets
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)

        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        if cmd[0] == "ffprobe":  # count_packets
            name = Path(cmd[-1]).name
            idx = int(name.split("_")[1].split(".")[0])
            n = 100 if name.startswith("copy_") else self.forced_packets.get(idx, 0)
            R.stdout = f"{n}\n"
            return R
        for i, arg in enumerate(cmd):
            if arg == "-f" and cmd[i + 1] == "matroska":
                Path(cmd[i + 2]).write_bytes(b"mks")
            elif arg.endswith(".srt"):
                Path(arg).write_text("1\n00:00:01,000 --> 00:00:02,000\nhi\n")
        return R


def _run_extract(monkeypatch, tmp_path, streams, forced_packets):
    mkv = tmp_path / "Ep.mkv"
    mkv.write_bytes(b"")
    fake = FakeFfmpeg(forced_packets)
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: streams)
    monkeypatch.setattr(ES.subprocess, "run", fake)
    result = ES.extract_subs_from_file("ffmpeg", "ffprobe", mkv, dry_run=False)
    return mkv, fake, result


def test_dvd_tracks_extracted_and_forced_lines_split_out(monkeypatch, tmp_path):
    # English track 4 (not 3) holds the forced lines, French has none.
    mkv, fake, (extracted, skipped) = _run_extract(
        monkeypatch, tmp_path, DVD_EPISODE, {3: 0, 4: 12, 5: 0})
    files = sorted(p.name for p in tmp_path.iterdir() if p != mkv)
    assert files == ["Ep.eng.2.mks", "Ep.eng.forced.mks", "Ep.eng.mks",
                     "Ep.eng.srt", "Ep.fre.mks"]
    assert (extracted, skipped) == (5, 0)

    # All DVD work happens in ONE read of the MKV, with forced-only decoding
    # applied to the re-encoded streams and the copies left untouched.
    image_calls = [c for c in fake.calls if "-forced_subs_only" in c]
    assert len(image_calls) == 1
    cmd = image_calls[0]
    assert cmd[cmd.index("-forced_subs_only") + 1] == "1"
    assert cmd.index("-forced_subs_only") < cmd.index("-i")
    assert cmd.count("copy") == 3 and cmd.count("dvdsub") == 3


def test_no_forced_sidecar_when_disc_has_no_forced_lines(monkeypatch, tmp_path):
    mkv, _, _ = _run_extract(monkeypatch, tmp_path, DVD_EPISODE, {})
    assert not list(tmp_path.glob("*.forced.mks"))
    assert (tmp_path / "Ep.eng.mks").exists()


def test_rerun_skips_existing_and_does_not_reread(monkeypatch, tmp_path):
    streams = DVD_EPISODE
    _run_extract(monkeypatch, tmp_path, streams, {3: 5})
    mkv, fake, (extracted, skipped) = _run_extract(monkeypatch, tmp_path, streams, {3: 5})
    assert (extracted, skipped) == (0, 4)
    # eng forced sidecar exists, so only French is rescanned; nothing is copied.
    image_calls = [c for c in fake.calls if "-forced_subs_only" in c]
    assert len(image_calls) == 1 and "copy" not in image_calls[0]


def test_failed_image_pass_writes_nothing(monkeypatch, tmp_path):
    mkv = tmp_path / "Ep.mkv"
    mkv.write_bytes(b"")

    class Fail:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: DVD_EPISODE[:3])
    monkeypatch.setattr(ES.subprocess, "run", lambda cmd, **kw: Fail)
    assert ES.extract_subs_from_file("ffmpeg", "ffprobe", mkv, dry_run=False) == (0, 0)
    assert [p.name for p in tmp_path.iterdir()] == ["Ep.mkv"]


def test_dry_run_writes_nothing(monkeypatch, tmp_path):
    mkv = tmp_path / "Ep.mkv"
    mkv.write_bytes(b"")
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: DVD_EPISODE)

    def boom(*a, **k):
        raise AssertionError("ffmpeg must not run in dry-run")

    monkeypatch.setattr(ES.subprocess, "run", boom)
    ES.extract_subs_from_file("ffmpeg", "ffprobe", mkv, dry_run=True)
    assert [p.name for p in tmp_path.iterdir()] == ["Ep.mkv"]


# ─── Convert_Video keeps MKVs whose subtitles are not extracted ─────────────

def test_missing_sidecars_reports_unextracted_and_unsupported(monkeypatch, tmp_path):
    mkv = tmp_path / "Ep.mkv"
    streams = [_stream(3, "dvd_subtitle"), _stream(4, "subrip"), _stream(5, "arib_caption")]
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: streams)
    (tmp_path / "Ep.eng.srt").write_text("x")
    problems = ES.missing_sidecars("ffprobe", mkv)
    assert len(problems) == 2
    assert "Ep.eng.mks missing" in problems[0]
    assert "unsupported codec" in problems[1]


def test_convert_keeps_mkv_with_missing_subtitles(monkeypatch, tmp_path, capsys):
    good = tmp_path / "Good.mkv"
    bad = tmp_path / "Bad.mkv"
    good.write_bytes(b"")
    bad.write_bytes(b"")
    converted = []
    monkeypatch.setattr(Convert_Video, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(Convert_Video.shutil, "which", lambda name: name)
    monkeypatch.setattr(Convert_Video, "missing_sidecars",
                        lambda exe, p: ["stream 3: missing"] if p == bad else [])
    monkeypatch.setattr(Convert_Video, "convert_file",
                        lambda exe, p, overwrite, dry: converted.append(p) or 0)
    monkeypatch.setattr(sys, "argv", ["Convert_Video.py", str(tmp_path), "--overwrite"])
    Convert_Video.main()
    assert converted == [good]
    out = capsys.readouterr().out
    assert "KEEP" in out and "Bad.mkv" in out


def test_convert_without_overwrite_does_not_check(monkeypatch, tmp_path):
    (tmp_path / "A.mkv").write_bytes(b"")
    converted = []
    monkeypatch.setattr(Convert_Video, "find_ffmpeg", lambda: "ffmpeg")

    def no_check(*a):
        raise AssertionError("check only needed when MKVs get deleted")

    monkeypatch.setattr(Convert_Video, "missing_sidecars", no_check)
    monkeypatch.setattr(Convert_Video, "convert_file",
                        lambda exe, p, overwrite, dry: converted.append(p) or 0)
    monkeypatch.setattr(sys, "argv", ["Convert_Video.py", str(tmp_path)])
    Convert_Video.main()
    assert len(converted) == 1


def test_place_copies_without_leaving_part_file(tmp_path):
    # The temp dir is on another filesystem than the NTFS library, where
    # shutil.move fails (ntfs-3g refuses the timestamp copy). _place copies
    # the bytes and renames, leaving no .part behind.
    src = tmp_path / "src" / "copy_3.mks"
    src.parent.mkdir()
    src.write_bytes(b"subtitle data")
    dest = tmp_path / "lib" / "Ep.eng.mks"
    dest.parent.mkdir()
    ES._place(src, dest)
    assert dest.read_bytes() == b"subtitle data"
    assert [p.name for p in dest.parent.iterdir()] == ["Ep.eng.mks"]


def test_one_bad_file_does_not_stop_the_run(monkeypatch, tmp_path, capsys):
    for name in ("A.mkv", "B.mkv"):
        (tmp_path / name).write_bytes(b"")
    seen = []

    def extract(ffmpeg, ffprobe, mkv, dry_run):
        seen.append(mkv.name)
        if mkv.name == "A.mkv":
            raise PermissionError("Operation not permitted")
        return 1, 0

    monkeypatch.setattr(ES, "find_ffmpeg", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(ES, "extract_subs_from_file", extract)
    monkeypatch.setattr(sys, "argv", ["Extract_Subs.py", str(tmp_path)])
    ES.main()
    assert seen == ["A.mkv", "B.mkv"]
    assert "ERROR: Operation not permitted" in capsys.readouterr().out


# ─── a failed probe is "unknown", never "no subtitles" ──────────────────────

class _Proc:
    def __init__(self, rc, out):
        self.returncode, self.stdout, self.stderr = rc, out, ""


@pytest.mark.parametrize("rc,out", [(1, ""), (0, "not json"), (0, "[]")])
def test_probe_failure_returns_none(monkeypatch, tmp_path, rc, out):
    monkeypatch.setattr(ES.subprocess, "run", lambda cmd, **kw: _Proc(rc, out))
    assert ES.probe_subtitle_streams("ffprobe", tmp_path / "a.mkv") is None


def test_probe_with_no_subtitles_returns_empty_list(monkeypatch, tmp_path):
    monkeypatch.setattr(ES.subprocess, "run", lambda cmd, **kw: _Proc(0, '{"streams": []}'))
    assert ES.probe_subtitle_streams("ffprobe", tmp_path / "a.mkv") == []


def test_failed_probe_keeps_the_mkv(monkeypatch, tmp_path):
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: None)
    problems = ES.missing_sidecars("ffprobe", tmp_path / "Ep.mkv")
    assert problems == ["could not read subtitle tracks (ffprobe failed)"]


def test_mkv_without_subtitles_may_be_converted(monkeypatch, tmp_path):
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: [])
    assert ES.missing_sidecars("ffprobe", tmp_path / "Ep.mkv") == []


def test_extract_reports_failed_probe(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ES, "probe_subtitle_streams", lambda exe, p: None)
    assert ES.extract_subs_from_file("ffmpeg", "ffprobe", tmp_path / "Ep.mkv", False) == (0, 0)
    assert "could not read" in capsys.readouterr().out


# ─── short unflagged track = forced (Heated Rivalry DVDs) ───────────────────

def _counted(index, codec, lang, lines):
    s = _stream(index, codec, lang)
    s["tags"]["NUMBER_OF_FRAMES-eng"] = str(lines)
    return s


# Real line counts from the Heated Rivalry S01E01 rip (MakeMKV tags).
HEATED_RIVALRY = [
    _counted(6, "dvd_subtitle", "eng", 784),
    _counted(7, "dvd_subtitle", "fre", 790),
    _counted(8, "dvd_subtitle", "spa", 587),
    _counted(9, "dvd_subtitle", "eng", 83),
    _counted(10, "dvd_subtitle", "fre", 94),
    _counted(11, "dvd_subtitle", "spa", 78),
]


def test_short_tracks_are_named_forced(tmp_path):
    mkv = tmp_path / "Ep.mkv"
    names = [e["path"].name for e in ES.plan_sidecars(mkv, HEATED_RIVALRY)]
    assert names == ["Ep.eng.mks", "Ep.fre.mks", "Ep.spa.mks",
                     "Ep.eng.forced.mks", "Ep.fre.forced.mks", "Ep.spa.forced.mks"]


def test_short_track_reason_is_logged(tmp_path):
    plan = ES.plan_sidecars(tmp_path / "Ep.mkv", HEATED_RIVALRY)
    assert "short track: 83 of 784 lines" in ES._label(plan[3])


def test_short_track_language_is_not_scanned_again(tmp_path):
    mkv = tmp_path / "Ep.mkv"
    assert ES.forced_scan_candidates(mkv, ES.plan_sidecars(mkv, HEATED_RIVALRY)) == {}


def test_two_full_tracks_in_one_language_stay_normal(tmp_path):
    # Outlander S6: English + English SDH, 830 and 935 lines.
    streams = [_counted(3, "dvd_subtitle", "eng", 830), _counted(4, "dvd_subtitle", "eng", 935)]
    names = [e["path"].name for e in ES.plan_sidecars(tmp_path / "Ep.mkv", streams)]
    assert names == ["Ep.eng.mks", "Ep.eng.2.mks"]


def test_short_rule_needs_same_format_and_a_real_main_track(tmp_path):
    streams = [
        _counted(2, "dvd_subtitle", "eng", 700),
        _counted(3, "subrip", "eng", 20),          # other format: not compared
        _counted(4, "dvd_subtitle", "fre", 60),    # tiny extra: main too short
        _counted(5, "dvd_subtitle", "fre", 5),
        _counted(6, "dvd_subtitle", "spa", 0),     # empty track: left alone
        _counted(7, "dvd_subtitle", "spa", 400),
    ]
    forced = [e["forced"] for e in ES.plan_sidecars(tmp_path / "Ep.mkv", streams)]
    assert forced == [False, False, False, False, False, False]


def test_no_statistics_tags_means_no_short_rule(tmp_path):
    names = [e["path"].name for e in ES.plan_sidecars(tmp_path / "Ep.mkv", DVD_EPISODE)]
    assert not any("forced" in n for n in names)


def test_line_count_reads_plain_and_language_suffixed_tags():
    assert ES.line_count({"tags": {"NUMBER_OF_FRAMES": "12"}}) == 12
    assert ES.line_count({"tags": {"NUMBER_OF_FRAMES-eng": "34"}}) == 34
    assert ES.line_count({"tags": {"NUMBER_OF_FRAMES-eng": "n/a"}}) is None
    assert ES.line_count({"tags": {}}) is None


def test_short_track_cutoff_covers_every_heated_rivalry_episode(tmp_path):
    # (main, short) line counts per language from all six rips; E02 French
    # (197 of 750, 26%) is the largest share seen.
    pairs = [(784, 83), (790, 94), (587, 78), (688, 120), (750, 197), (523, 123),
             (1004, 17), (981, 126), (1140, 182), (839, 137), (877, 4), (946, 7), (689, 5)]
    for main, short in pairs:
        streams = [_counted(1, "dvd_subtitle", "fre", main), _counted(2, "dvd_subtitle", "fre", short)]
        forced = [e["forced"] for e in ES.plan_sidecars(tmp_path / "Ep.mkv", streams)]
        assert forced == [False, True], (main, short)
