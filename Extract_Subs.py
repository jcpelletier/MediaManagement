#!/usr/bin/env python3
"""
Extract_Subs.py

Recursively scans a folder for .mkv files and extracts all embedded subtitle
tracks as sidecar files alongside each MKV. Jellyfin picks up sidecar files
automatically. Convert_Video.py later turns the MKV into an MP4 (which cannot
carry these subtitles) and deletes the MKV, so the sidecars are the only copy
of the subtitles that survives.

Output naming:
  Name.eng.srt          first English text track
  Name.eng.2.srt        second English text track
  Name.eng.sup          first English PGS (Blu-ray) track
  Name.eng.mks          first English DVD (VobSub) track
  Name.eng.forced.mks   English forced subtitles (see below)
  Name.und.srt          track with no language tag

Supported codecs:
  Text  (subrip, srt, ass, ssa, webvtt, mov_text)  -> .{lang}.srt
  PGS   (hdmv_pgs_subtitle)                        -> .{lang}.sup
  DVD   (dvd_subtitle)                             -> .{lang}.mks
  DVB   (dvb_subtitle)                             -> .{lang}.mks

DVD subtitles are images whose colours live in a palette stored beside the
pictures. ffmpeg cannot write the classic .idx/.sub pair, and a bare .sub loses
the palette, so each DVD track is copied losslessly into a subtitle-only
Matroska file (.mks). Jellyfin reads .mks sidecars (verified on 10.11).

Forced subtitles
----------------
"Forced" subtitles are the lines a viewer must always see: translations of
foreign-language dialogue, signs, on-screen text. Jellyfin shows them
automatically only when it knows they are forced, which for a sidecar means
`.forced` in the file name. They reach us in two ways:

1. A whole track flagged forced (the MKV disposition, or "forced" in the
   track title; MakeMKV does this when it splits forced lines into their own
   track). Any codec: the sidecar simply gets `.forced` in its name.

2. Forced lines mixed into a normal DVD track: the disc flags individual
   subtitle pictures as forced and the player shows only those when subtitles
   are off. This is the usual DVD case (e.g. the Russian dialogue on Heated
   Rivalry). For each language with no forced track of its own, the DVD tracks
   are decoded with ffmpeg's `forced_subs_only` option; if one of them has
   forced pictures, those are written as `Name.{lang}.forced.mks`.

3. A separate, unflagged track that holds only the translated lines. Some
   discs (Heated Rivalry's DVDs) carry no forced marking at all: each
   language simply has a full track plus a short one (eng 83 lines vs 784).
   A track with at most SHORT_TRACK_RATIO of the lines of the biggest track
   in the same language and format is treated as forced. The line counts
   come from the statistics tags MakeMKV writes (NUMBER_OF_FRAMES), so this
   costs no extra read; without those tags the rule is not applied.

Each MKV is read once for all of its DVD/DVB work (lossless copies and the
forced scan share one ffmpeg pass). Already-existing sidecar files are skipped.
Safe to re-run.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
PGS_CODECS = {"hdmv_pgs_subtitle", "pgssub"}
# ffprobe reports DVD subtitles as "dvd_subtitle"; "dvdsub" is the name of
# ffmpeg's decoder/encoder and is accepted too, for safety.
DVD_CODECS = {"dvd_subtitle", "dvdsub"}
DVB_CODECS = {"dvb_subtitle"}
IMAGE_CODECS = PGS_CODECS | DVD_CODECS | DVB_CODECS


def find_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found in PATH.")
    if not ffprobe:
        raise FileNotFoundError("ffprobe not found in PATH.")
    return ffmpeg, ffprobe


def probe_subtitle_streams(ffprobe_exe: str, mkv_path: Path) -> Optional[list[dict]]:
    """
    Subtitle streams from ffprobe: [] when the file has none, None when the
    probe failed (unreadable output), so callers can tell "no subtitles"
    from "unknown" and never delete an MKV on the strength of a failed probe.
    """
    cmd = [
        ffprobe_exe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "s",
        str(mkv_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    try:
        streams = json.loads(result.stdout).get("streams", [])
    except (json.JSONDecodeError, AttributeError):
        return None
    return streams if isinstance(streams, list) else None


# ─── naming ──────────────────────────────────────────────────────────────────

def sidecar_ext(codec: str) -> Optional[str]:
    """Sidecar extension for a subtitle codec, or None if unsupported."""
    codec = (codec or "").lower()
    if codec in TEXT_CODECS:
        return ".srt"
    if codec in PGS_CODECS:
        return ".sup"
    if codec in DVD_CODECS or codec in DVB_CODECS:
        return ".mks"
    return None


def stream_lang(stream: dict) -> str:
    return ((stream.get("tags") or {}).get("language") or "und").lower()


def is_forced_track(stream: dict) -> bool:
    """True when the whole track is flagged as forced."""
    if (stream.get("disposition") or {}).get("forced"):
        return True
    title = (stream.get("tags") or {}).get("title") or ""
    return "forced" in title.lower()


# Short-track rule (case 3 above). A full dialogue track of an episode or film
# has hundreds of lines; a forced-only track has a handful to a couple of
# hundred. On the Heated Rivalry DVDs the translation tracks ran from 1% to 26%
# of the main track, while two full tracks in one language (e.g. English and
# English SDH) are within roughly 90-115% of each other; half sits well
# between the two.
SHORT_TRACK_RATIO = 0.5
SHORT_TRACK_MIN_MAIN = 100   # main track must be this long for the rule to apply


def line_count(stream: dict) -> Optional[int]:
    """Subtitle lines in a track, from MakeMKV/mkvmerge statistics tags."""
    for key, value in (stream.get("tags") or {}).items():
        if key.upper().split("-")[0] == "NUMBER_OF_FRAMES":
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None


def short_forced_tracks(streams: list[dict]) -> dict[int, str]:
    """
    Stream index -> reason, for tracks that are forced-only by the short-track
    rule: same language and sidecar format as a much longer track.
    """
    groups: dict[tuple, list[tuple[dict, int]]] = {}
    for s in streams:
        ext = sidecar_ext(s.get("codec_name") or "")
        n = line_count(s)
        if ext and n is not None:
            groups.setdefault((stream_lang(s), ext), []).append((s, n))
    out: dict[int, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        main = max(n for _, n in members)
        if main < SHORT_TRACK_MIN_MAIN:
            continue
        for s, n in members:
            if 0 < n <= SHORT_TRACK_RATIO * main:
                out[s.get("index")] = f"short track: {n} of {main} lines"
    return out


def plan_sidecars(mkv_path: Path, streams: list[dict]) -> list[dict]:
    """
    One entry per subtitle stream, in stream order:
      {index, codec, lang, title, forced, path}
    `path` is the sidecar file for that track, or None when the codec is
    unsupported. Names depend only on the probe result, so every run (and
    Convert_Video's safety check) computes the same names.
    """
    counts: dict[tuple, int] = {}
    plan = []
    short = short_forced_tracks(streams)
    for s in streams:
        codec = (s.get("codec_name") or "").lower()
        lang = stream_lang(s)
        forced_note = ""
        forced = is_forced_track(s)
        if not forced and s.get("index") in short:
            forced = True
            forced_note = short[s.get("index")]
        ext = sidecar_ext(codec)
        path = None
        if ext:
            key = (lang, forced, ext)
            counts[key] = counts.get(key, 0) + 1
            n = counts[key]
            name = f"{mkv_path.stem}.{lang}"
            if n > 1:
                name += f".{n}"
            if forced:
                name += ".forced"
            path = mkv_path.parent / f"{name}{ext}"
        plan.append({
            "index": s.get("index"),
            "codec": codec,
            "lang": lang,
            "title": (s.get("tags") or {}).get("title") or "",
            "forced": forced,
            "forced_note": forced_note,
            "path": path,
        })
    return plan


def forced_subset_path(mkv_path: Path, lang: str) -> Path:
    """Sidecar for forced lines pulled out of a normal DVD track."""
    return mkv_path.parent / f"{mkv_path.stem}.{lang}.forced.mks"


def forced_scan_candidates(mkv_path: Path, plan: list[dict]) -> dict[str, list[dict]]:
    """
    DVD tracks to scan for embedded forced lines, grouped by language.
    A language is skipped when it already has a forced track of its own (the
    disc or MakeMKV already split them out) or its forced sidecar exists.
    """
    has_forced_track = {e["lang"] for e in plan if e["forced"] and e["path"]}
    out: dict[str, list[dict]] = {}
    for e in plan:
        if e["codec"] not in DVD_CODECS or e["forced"]:
            continue
        lang = e["lang"]
        if lang in has_forced_track or forced_subset_path(mkv_path, lang).exists():
            continue
        out.setdefault(lang, []).append(e)
    return out


# ─── extraction ──────────────────────────────────────────────────────────────

def _label(e: dict) -> str:
    label = f"stream {e['index']} ({e['codec']}, {e['lang']})"
    if e["title"]:
        label += f" [{e['title']}]"
    if e["forced"]:
        label += " forced"
        if e.get("forced_note"):
            label += f" ({e['forced_note']})"
    return label


def count_packets(ffprobe_exe: str, path: Path) -> int:
    """Packets in the first stream of a (small) file; 0 when unreadable."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    result = subprocess.run(
        [ffprobe_exe, "-v", "error", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def _extract_single(ffmpeg_exe: str, mkv_path: Path, e: dict) -> bool:
    """Text and PGS tracks: one ffmpeg call per track (unchanged behaviour)."""
    copy_arg = ["-c:s", "srt"] if e["codec"] in TEXT_CODECS else ["-c:s", "copy"]
    result = subprocess.run(
        [ffmpeg_exe, "-i", str(mkv_path), "-map", f"0:{e['index']}", *copy_arg, str(e["path"])],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        return True
    print(f"  ERROR extracting {_label(e)}:")
    print(f"  {result.stderr[-300:]}")
    e["path"].unlink(missing_ok=True)
    return False


def _place(src: Path, dest: Path) -> None:
    """
    Copy a finished temp file into the library. The temp dir is on another
    filesystem (and the library is NTFS via ntfs-3g, which refuses the
    timestamp copy shutil.move does), so copy the bytes to a .part file next
    to the destination and rename it: a killed run never leaves a truncated
    sidecar that later runs would mistake for a finished one.
    """
    part = dest.with_name(dest.name + ".part")
    shutil.copyfile(src, part)
    part.replace(dest)


def _extract_image_pass(
    ffmpeg_exe: str,
    ffprobe_exe: str,
    mkv_path: Path,
    copies: list[dict],
    scans: dict[str, list[dict]],
) -> int:
    """
    One ffmpeg pass over the MKV that:
      - copies each DVD/DVB track in `copies` losslessly into its .mks sidecar
      - decodes each DVD track in `scans` keeping only forced pictures, and
        re-encodes them as DVD subtitles (same look, verified on real discs)
    Returns the number of sidecar files written.
    """
    scan_entries = [e for entries in scans.values() for e in entries]
    if not copies and not scan_entries:
        return 0

    written = 0
    with tempfile.TemporaryDirectory(prefix="extract_subs_") as td:
        tmp = Path(td)
        # forced_subs_only is a decoder option: it only affects the streams we
        # re-encode; the copied streams are never decoded.
        cmd = [ffmpeg_exe, "-v", "error", "-y"]
        if scan_entries:
            cmd += ["-forced_subs_only", "1"]
        cmd += ["-i", str(mkv_path)]
        for e in copies:
            cmd += ["-map", f"0:{e['index']}", "-c:s", "copy",
                    "-f", "matroska", str(tmp / f"copy_{e['index']}.mks")]
        for e in scan_entries:
            cmd += ["-map", f"0:{e['index']}", "-c:s", "dvdsub",
                    "-disposition:s:0", "forced",
                    "-f", "matroska", str(tmp / f"forced_{e['index']}.mks")]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR reading image subtitles (exit {result.returncode}):")
            print(f"  {result.stderr[-400:]}")
            return 0

        for e in copies:
            src = tmp / f"copy_{e['index']}.mks"
            if count_packets(ffprobe_exe, src) == 0:
                print(f"  ERROR extracting {_label(e)}: no subtitle data written.")
                continue
            _place(src, e["path"])
            print(f"  Extracted {_label(e)} -> {e['path'].name}")
            written += 1

        for lang, entries in scans.items():
            dest = forced_subset_path(mkv_path, lang)
            for e in entries:
                src = tmp / f"forced_{e['index']}.mks"
                n = count_packets(ffprobe_exe, src)
                if n == 0:
                    continue
                _place(src, dest)
                print(f"  Extracted {n} forced line(s) from {_label(e)} -> {dest.name}")
                written += 1
                break  # one forced sidecar per language
            else:
                print(f"  No forced lines in {lang} DVD track(s).")
    return written


def extract_subs_from_file(
    ffmpeg_exe: str,
    ffprobe_exe: str,
    mkv_path: Path,
    dry_run: bool,
) -> tuple[int, int]:
    """
    Extract all subtitle tracks from a single MKV.
    Returns (extracted_count, skipped_count).
    """
    streams = probe_subtitle_streams(ffprobe_exe, mkv_path)
    if streams is None:
        print("  ERROR: ffprobe could not read this file's subtitle tracks.")
        return 0, 0
    if not streams:
        print("  No subtitle tracks found.")
        return 0, 0

    plan = plan_sidecars(mkv_path, streams)
    extracted = skipped = 0
    image_copies: list[dict] = []

    for e in plan:
        if e["path"] is None:
            print(f"  [stream {e['index']}] Unsupported codec '{e['codec']}', skipping.")
            continue
        if e["path"].exists():
            print(f"  SKIP {_label(e)}: {e['path'].name} already exists.")
            skipped += 1
            continue
        if e["codec"] in DVD_CODECS or e["codec"] in DVB_CODECS:
            image_copies.append(e)
            if dry_run:
                print(f"  Would extract {_label(e)} -> {e['path'].name}")
            continue
        print(f"  Extracting {_label(e)} -> {e['path'].name}")
        if not dry_run and _extract_single(ffmpeg_exe, mkv_path, e):
            extracted += 1

    scans = forced_scan_candidates(mkv_path, plan)
    if dry_run:
        for lang in scans:
            print(f"  Would scan {lang} DVD track(s) for forced lines "
                  f"-> {forced_subset_path(mkv_path, lang).name}")
        return extracted, skipped

    extracted += _extract_image_pass(ffmpeg_exe, ffprobe_exe, mkv_path, image_copies, scans)
    return extracted, skipped


def missing_sidecars(ffprobe_exe: str, mkv_path: Path) -> list[str]:
    """
    Subtitle tracks of `mkv_path` that have no sidecar on disk, as readable
    descriptions. Convert_Video uses this to keep an MKV (instead of deleting
    it) when deleting would lose subtitles.
    """
    streams = probe_subtitle_streams(ffprobe_exe, mkv_path)
    if streams is None:
        # Unknown is not "no subtitles": keep the MKV rather than risk it.
        return ["could not read subtitle tracks (ffprobe failed)"]
    problems = []
    for e in plan_sidecars(mkv_path, streams):
        if e["path"] is None:
            problems.append(f"{_label(e)}: unsupported codec")
        elif not e["path"].exists():
            problems.append(f"{_label(e)}: {e['path'].name} missing")
    return problems


def main():
    parser = argparse.ArgumentParser(
        description="Extract embedded subtitle tracks from MKV files as sidecar files."
    )
    parser.add_argument(
        "folder", type=Path,
        help="Root folder to scan recursively for .mkv files.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be extracted without writing any files.",
    )
    args = parser.parse_args()

    root = args.folder
    if not root.exists() or not root.is_dir():
        print(f"ERROR: '{root}' is not a directory.")
        sys.exit(2)

    try:
        ffmpeg_exe, ffprobe_exe = find_ffmpeg()
    except FileNotFoundError as e:
        print(str(e))
        sys.exit(3)

    mkv_files = sorted(p for p in root.rglob("*.mkv") if p.is_file())
    if not mkv_files:
        print("No .mkv files found.")
        return

    print(f"Found {len(mkv_files)} .mkv file(s) under {root}.")
    if args.dry_run:
        print("Dry-run mode: no files will be written.\n")

    total_extracted = total_skipped = 0
    for mkv in mkv_files:
        print(f"\n{mkv.relative_to(root)}")
        try:
            extracted, skipped = extract_subs_from_file(ffmpeg_exe, ffprobe_exe, mkv, args.dry_run)
        except OSError as e:
            # One unreadable/unwritable file must not stop the whole library
            # run. Convert_Video keeps any MKV whose sidecars are missing.
            print(f"  ERROR: {e}")
            continue
        total_extracted += extracted
        total_skipped += skipped

    print(f"\nDone. {total_extracted} extracted, {total_skipped} already present.")


if __name__ == "__main__":
    main()
