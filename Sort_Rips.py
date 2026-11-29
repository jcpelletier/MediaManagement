#!/usr/bin/env python3
"""
Sort ripped movie folders by asking an LLM to guess the movie title.

Identification is content-grounded: the folder name is only a hint, and a movie
is never identified from the folder name (plus filenames) alone. Every decision
is backed by a sample of the actual content — a subtitle excerpt, or an audio
transcript when no subtitle exists.

Evidence (folder name is a hint throughout; content is mandatory):
1. Folder name + video filenames/sizes  -> LLM hint only (cannot finalize alone)
2. + subtitle text (.srt in folder or embedded subtitle track) -> content sample
3. + local Whisper audio transcription when there is no usable subtitle (up to 3
     attempts, doubling duration each retry) -> content sample
4. TMDB verification to confirm/correct title and year

Requires:
- ffprobe / ffmpeg on PATH
- DEEPSEEK_API_KEY env var
- pip install pydantic requests
- pip install faster-whisper   (only when Whisper fallback is enabled)
- TMDB_KEY env var or --tmdb-api-key  (for TMDB verification)
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import requests
from pydantic import BaseModel

from llm_deepseek import DeepSeekClient, DeepSeekError, DeepSeekAuthError
from transcript_cache import (
    load_cached_transcript, save_cached_transcript, transcript_cache_path,
)

try:
    from faster_whisper import WhisperModel as _WhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except ImportError:
    _WhisperModel = None
    _FASTER_WHISPER_AVAILABLE = False


DEFAULT_EXTENSIONS = [
    ".mkv", ".mp4", ".avi", ".mov", ".wmv",
    ".m4v", ".mpg", ".mpeg", ".ts", ".flv",
]

WHISPER_INTERVAL_SECONDS_DEFAULT = 300.0  # sample at 5, 10, 15 min (1×, 2×, 3× this value)
WHISPER_BASE_SECONDS_DEFAULT     = 60.0   # initial clip duration; doubles each retry (60, 120, 240s)
WHISPER_MAX_ATTEMPTS             = 3      # attempts at 5 min, 10 min, 15 min

# Multi-clip audio sampling. A single clip at one fixed offset is often
# unidentifiable (generic setup/narration); sampling several clips spread across
# the runtime gives the LLM far more chance of catching identifying dialogue.
# Offsets are fractions of the file duration (deterministic per file, so the
# transcript cache keys stay stable across runs). The primary set is fed to the
# LLM up front; the fallback set is added only when the first pass is unsure.
WHISPER_CLIP_SECONDS            = 90.0
WHISPER_CLIP_FRACTIONS_PRIMARY  = (0.15, 0.40, 0.62, 0.85)
WHISPER_CLIP_FRACTIONS_FALLBACK = (0.28, 0.72)
WHISPER_CLIP_MIN_SECONDS        = 15.0   # skip a clip too close to the end to be useful


def movie_clip_plan(duration_s: float, fractions: Iterable[float],
                    clip_seconds: float = WHISPER_CLIP_SECONDS) -> List[Tuple[float, float]]:
    """(start, seconds) clips at the given fractions of ``duration_s``. A clip is
    trimmed (or dropped) when it would run past the end of the file. Deterministic
    so the transcript cache keys are stable run to run."""
    plan: List[Tuple[float, float]] = []
    for frac in fractions:
        start = round(duration_s * frac)
        seconds = min(clip_seconds, duration_s - start - 1.0)
        if seconds >= WHISPER_CLIP_MIN_SECONDS:
            plan.append((float(start), float(seconds)))
    return plan

# Sentinel skip reason for folders that look like episodic TV discs. These are
# intentionally left for Sort_TV.py to handle, so they are NOT reported as
# "could not be identified" failures in the summary.
TV_DISC_DEFER_REASON = "looks like a TV disc — deferring to Sort_TV"


# ─── data classes ────────────────────────────────────────────────────────────

@dataclass
class FolderGuess:
    title: str
    year: Optional[int]
    confidence: float


# ─── small utilities ─────────────────────────────────────────────────────────

def run_cmd(cmd: list) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def norm_title(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"&", "and", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def similarity(a: str, b: str) -> float:
    a_n, b_n = norm_title(a), norm_title(b)
    if not a_n or not b_n:
        return 0.0
    return SequenceMatcher(None, a_n, b_n).ratio()


def parse_extensions(ext_list: Iterable[str]) -> List[str]:
    return [e.lower() if e.startswith(".") else f".{e.lower()}" for e in ext_list]


def collect_video_files(folder: Path, extensions: List[str]) -> List[Path]:
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]


def format_files_for_prompt(files: List[Path]) -> str:
    lines = []
    for f in sorted(files):
        size_mb = f.stat().st_size / (1024 * 1024)
        lines.append(f"- {f.name} ({size_mb:.1f} MB)")
    return "\n".join(lines)


def sanitize_title(title: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', " ", title).strip()


# Routing thresholds, named so tests and the function read the same constants.
FEATURE_LENGTH_SECONDS = 70 * 60   # a title this long is a real movie feature
SUBSTANTIAL_SECONDS    = 5 * 60    # shorter than this is a menu / trailer / logo sting
MIN_EPISODE_TITLES     = 3         # this many substantial short titles => episodic disc
SIZE_SIMILARITY_RATIO  = 0.7       # fallback: "similar size" threshold vs the largest title
MIN_SIMILAR_TITLES     = 4         # fallback: this many similar titles => episodic disc


def classify_disc_routing(
    folder_name: str,
    sizes_bytes: List[int],
    durations_seconds: List[Optional[float]],
) -> Tuple[bool, str]:
    """Pure movie-vs-TV routing decision from already-gathered title features.

    Kept free of filesystem / ffprobe access so it can be exercised directly by
    the ground-truth routing tests (fixtures/sort_groundtruth) without any media
    files present. ``looks_like_tv_disc`` is the thin wrapper that gathers the
    features from real files and calls this.

    ``sizes_bytes`` and ``durations_seconds`` are parallel per-title lists;
    a duration entry may be ``None`` when ffprobe could not read it.

    Returns ``(is_tv, reason)``.
    """
    # High-confidence name markers. Bare "Disc N" is deliberately excluded
    # because multi-disc movie releases use it too.
    if re.search(r"\bseasons?\b", folder_name, flags=re.IGNORECASE):
        return True, "folder name contains 'season'"
    if re.search(r"\bepisodes?\b", folder_name, flags=re.IGNORECASE):
        return True, "folder name contains 'episode'"
    if re.search(r"\bS\d{1,2}[\s._-]*E\d{1,3}\b", folder_name, flags=re.IGNORECASE):
        return True, "folder name has an SxxExx marker"

    n_titles = max(len(sizes_bytes), len(durations_seconds))
    if n_titles < 3:
        return False, ""

    # Duration is the most reliable structural signal. A movie disc always has
    # one feature-length main title; everything else on it is short extras. An
    # episodic disc has several short titles and NO feature-length one, even
    # when the episodes vary in length (e.g. a double-length special plus
    # single-length episodes on a kids' compilation disc, which defeats a pure
    # size-similarity test: the special can be ~2x the size of each episode yet
    # they are all still episodes).
    durations = [d for d in durations_seconds if d is not None and d > 0]
    if len(durations) >= 3:
        longest = max(durations)
        # A genuine feature-length main title => movie disc (with extras). This
        # also covers movie discs that expose the feature as several large
        # playlist variants (alternate audio mixes / languages), all feature-length.
        if longest >= FEATURE_LENGTH_SECONDS:
            return False, ""
        substantial = [d for d in durations if d >= SUBSTANTIAL_SECONDS]
        if len(substantial) >= MIN_EPISODE_TITLES:
            return True, (
                f"{len(substantial)} short titles (longest {longest / 60:.0f} min, "
                f"no feature-length main) suggest an episodic disc"
            )
        return False, ""

    # Fallback when durations are unavailable (ffprobe failed): fall back to the
    # older size-similarity signal: several similarly-sized titles => episodic.
    sized = sorted((s for s in sizes_bytes if s and s > 0), reverse=True)
    if len(sized) < MIN_SIMILAR_TITLES or sized[0] <= 0:
        return False, ""
    similar = [s for s in sized if s >= SIZE_SIMILARITY_RATIO * sized[0]]
    if len(similar) < MIN_SIMILAR_TITLES:
        return False, ""
    return True, f"{len(similar)} similarly-sized titles suggest an episodic disc"


def looks_like_tv_disc(folder_name: str, video_files: List[Path]) -> Tuple[bool, str]:
    """Is this folder an episodic TV disc rather than a movie?

    Gathers per-title size + duration from the ripped files and defers the
    decision to ``classify_disc_routing``. When this returns True the folder is
    left for Sort_TV.py instead of being force-matched against TMDB's movie
    index (which fuzzy-matches short show names like "Bluey" and wrongly files a
    single episode as a movie).
    """
    sizes_bytes = [f.stat().st_size for f in video_files]
    durations_seconds = [ffprobe_duration_seconds(f) for f in video_files]
    return classify_disc_routing(folder_name, sizes_bytes, durations_seconds)


# ─── subtitle extraction ─────────────────────────────────────────────────────

def ffprobe_subtitle_streams(video_path: Path) -> list:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "s",
        "-show_entries", "stream=index,codec_name,codec_type:stream_tags=language,title",
        "-of", "json",
        str(video_path),
    ]
    rc, out, _ = run_cmd(cmd)
    if rc != 0 or not out.strip():
        return []
    try:
        return json.loads(out).get("streams", []) or []
    except Exception:
        return []


def pick_best_subtitle_stream(streams: list) -> Optional[int]:
    if not streams:
        return None
    preferred = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
    for s in streams:
        if (s.get("codec_name") or "").lower() in preferred:
            return s.get("index")
    return streams[0].get("index")


def subtitles_are_bitmap_only(streams: list) -> bool:
    if not streams:
        return False
    bitmap = {"hdmv_pgs_subtitle", "dvd_subtitle", "pgssub", "vobsub"}
    codecs = {(s.get("codec_name") or "").lower() for s in streams}
    return bool(codecs) and all(c in bitmap for c in codecs)


def _parse_srt_text(raw: str, max_lines: int = 80) -> Optional[str]:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if re.fullmatch(r"\d+", line) or "-->" in line or not line:
            continue
        line = re.sub(r"</?[ibu]>", "", line)
        line = re.sub(r"\{\\.*?\}", "", line)
        line = re.sub(r"^\[.*?\]\s*|^\(.*?\)\s*", "", line)
        if line:
            lines.append(line)
            if len(lines) >= max_lines:
                break
    result = "\n".join(lines).strip()
    return result if result else None


def extract_srt_file_excerpt(srt_path: Path, max_lines: int = 80) -> Optional[str]:
    try:
        txt = srt_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        try:
            txt = srt_path.read_text(encoding="latin-1", errors="ignore")
        except Exception:
            return None
    return _parse_srt_text(txt, max_lines)


def extract_embedded_subtitle_excerpt(video_path: Path, max_lines: int = 80) -> Optional[str]:
    streams = ffprobe_subtitle_streams(video_path)
    if not streams or subtitles_are_bitmap_only(streams):
        return None
    idx = pick_best_subtitle_stream(streams)
    if idx is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        srt_path = Path(td) / "subs.srt"
        cmd = ["ffmpeg", "-y", "-i", str(video_path), "-map", f"0:{idx}", str(srt_path)]
        rc, _, _ = run_cmd(cmd)
        if rc != 0 or not srt_path.exists():
            return None
        return extract_srt_file_excerpt(srt_path, max_lines)


def get_subtitle_evidence(folder: Path, video_file: Path, max_lines: int = 80) -> Optional[str]:
    """Check .srt files in the folder first, then embedded subtitle tracks."""
    stem = video_file.stem.lower()
    # Prefer .srt files whose stem matches the video filename
    for srt in sorted(folder.glob("*.srt")):
        if srt.stem.lower().startswith(stem) or srt.stem.lower() == stem:
            excerpt = extract_srt_file_excerpt(srt, max_lines)
            if excerpt:
                print(f"  [SUBS ] Using .srt file: {srt.name}")
                return excerpt
    # Any .srt in the folder
    for srt in sorted(folder.glob("*.srt")):
        excerpt = extract_srt_file_excerpt(srt, max_lines)
        if excerpt:
            print(f"  [SUBS ] Using .srt file: {srt.name}")
            return excerpt
    # Embedded text subtitle track
    excerpt = extract_embedded_subtitle_excerpt(video_file, max_lines)
    if excerpt:
        print(f"  [SUBS ] Using embedded subtitle track from: {video_file.name}")
        return excerpt
    # Bitmap subtitle track (PGS/VobSub) — OCR a sample to text. On any failure
    # this returns None and the caller proceeds to the audio path; no Whisper is
    # invoked from inside the OCR.
    try:
        from subtitle_ocr import ocr_subtitle_text
        ocr_text = ocr_subtitle_text(video_file, max_lines=max_lines)
    except Exception as exc:
        print(f"  [SUBS ] Bitmap-subtitle OCR unavailable: {exc}")
        ocr_text = None
    if ocr_text:
        print(f"  [SUBS ] OCR'd bitmap subtitle ({ocr_text.count(chr(10)) + 1} lines) from: {video_file.name}")
        return ocr_text
    return None


# ─── audio / Whisper ─────────────────────────────────────────────────────────

def ffprobe_duration_seconds(video_path: Path) -> Optional[float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1",
        str(video_path),
    ]
    rc, out, _ = run_cmd(cmd)
    if rc != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def extract_audio_clip_wav(
    video_path: Path,
    out_wav: Path,
    start_seconds: float,
    duration_seconds: float,
) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_seconds:.3f}",
        "-t", f"{duration_seconds:.3f}",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-f", "wav",
        str(out_wav),
    ]
    rc, _, _ = run_cmd(cmd)
    return rc == 0 and out_wav.exists() and out_wav.stat().st_size > 0


def transcribe_with_faster_whisper(model: "_WhisperModel", wav_path: Path) -> Optional[str]:
    segments, _ = model.transcribe(str(wav_path), beam_size=5)
    text = " ".join(seg.text for seg in segments).strip()
    return text if text else None


# ─── transcript cache ────────────────────────────────────────────────────────
# The cache key/format lives in transcript_cache.py so Sort_Rips and Sort_TV
# share one cache directory. get_clip_transcript wraps it with this sorter's own
# audio extraction + Whisper call.

def get_clip_transcript(
    video_path: Path, size_bytes: int, duration_s: Optional[float],
    start: float, seconds: float, whisper_model: Optional["_WhisperModel"],
    model_name: str, cache_dir: Optional[Path],
) -> Optional[str]:
    """Transcript for one audio clip, served from the cache when present and
    written back on a fresh transcription. Returns None if neither a cache entry
    nor a usable Whisper model can produce one."""
    cached = load_cached_transcript(cache_dir, size_bytes, duration_s, model_name, start, seconds)
    if cached is not None:
        print(f"  [CACHE] hit: {seconds:.0f}s @ {start:.0f}s ({model_name})")
        return cached
    if whisper_model is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "clip.wav"
        if not extract_audio_clip_wav(video_path, wav_path, start, seconds):
            print(f"  [WHISPER] Audio extraction failed")
            return None
        transcript = transcribe_with_faster_whisper(whisper_model, wav_path)
    save_cached_transcript(cache_dir, size_bytes, duration_s, model_name, start, seconds, transcript or "")
    return transcript


# ─── TMDB movie verification ─────────────────────────────────────────────────

@dataclass
class TmdbMovie:
    movie_id: int
    title: str
    year: Optional[int]
    original_title: Optional[str] = None


@dataclass
class TmdbTv:
    tv_id: int
    name: str
    first_air_year: Optional[int]
    original_name: Optional[str] = None


# Sentinel returned by verify_movie_with_tmdb when TMDB identifies the disc as
# a TV series rather than a movie: file it nowhere in the movie library and
# leave it for Sort_TV (the caller maps this to TV_DISC_DEFER_REASON).
TMDB_TV_DEFER = object()


def best_title_match(guess_title: str, candidates: Iterable[str]) -> Tuple[Optional[str], float]:
    """Return the candidate most similar to ``guess_title`` and its (normalized)
    score. ``similarity`` strips diacritics/punctuation, so several variants of a
    title can tie at the same score; a raw-string ratio breaks ties toward the
    candidate that matches the guess most literally (keeping 'Nausicaä …' over a
    'Nausica …' misspelling that normalizes identically)."""
    best: Optional[str] = None
    best_key: Tuple[float, float] = (0.0, 0.0)
    g = guess_title.lower()
    for cand in candidates:
        if not cand:
            continue
        key = (similarity(guess_title, cand),
               SequenceMatcher(None, g, cand.lower()).ratio())
        if key > best_key:
            best, best_key = cand, key
    return best, best_key[0]


class TmdbMovieClient:
    def __init__(self, api_key: str, timeout_s: float = 10.0):
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.base = "https://api.themoviedb.org/3"

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base}{path}"
        params = dict(params)
        params["api_key"] = self.api_key
        r = requests.get(url, params=params, timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def search_movie(self, title: str, year: Optional[int] = None) -> Optional[TmdbMovie]:
        params: dict = {"query": title, "include_adult": "false"}
        if year:
            params["primary_release_year"] = str(year)
        try:
            data = self._get("/search/movie", params)
        except Exception as e:
            print(f"  [TMDB ] Search failed: {e}")
            return None
        results = data.get("results") or []
        if not results:
            return None
        top = results[0]
        movie_id = top.get("id")
        canon_title = top.get("title") or top.get("original_title") or ""
        if not movie_id or not canon_title:
            return None
        release_date = top.get("release_date") or ""
        release_year: Optional[int] = None
        if release_date:
            try:
                release_year = int(release_date[:4])
            except (ValueError, IndexError):
                pass
        original_title = top.get("original_title") or None
        return TmdbMovie(movie_id=int(movie_id), title=str(canon_title),
                         year=release_year, original_title=original_title)

    def search_tv(self, title: str, year: Optional[int] = None) -> Optional[TmdbTv]:
        """Top TMDB ``/search/tv`` hit (``name`` / ``first_air_date`` fields),
        or None when the search fails or comes back empty."""
        params: dict = {"query": title, "include_adult": "false"}
        if year:
            params["first_air_date_year"] = str(year)
        try:
            data = self._get("/search/tv", params)
        except Exception as e:
            print(f"  [TMDB ] TV search failed: {e}")
            return None
        results = data.get("results") or []
        if not results:
            return None
        top = results[0]
        tv_id = top.get("id")
        name = top.get("name") or top.get("original_name") or ""
        first_air_date = top.get("first_air_date") or ""
        first_air_year: Optional[int] = None
        if first_air_date:
            try:
                first_air_year = int(first_air_date[:4])
            except (ValueError, IndexError):
                pass
        if not tv_id or not name:
            return None
        return TmdbTv(tv_id=int(tv_id), name=str(name),
                      first_air_year=first_air_year,
                      original_name=top.get("original_name") or None)

    def alternative_titles(self, movie_id: int) -> List[str]:
        """All registered alternative titles for a movie (any region). Used to
        rescue films whose TMDB primary title is a regional/era variant that
        does not match a correct guess (e.g. Nausicaä -> 'Warriors of the Wind')."""
        try:
            data = self._get(f"/movie/{movie_id}/alternative_titles", {})
        except Exception as e:
            print(f"  [TMDB ] Alt-titles lookup failed: {e}")
            return []
        out: List[str] = []
        for t in (data.get("titles") or []):
            title = (t.get("title") or "").strip()
            if title:
                out.append(title)
        return out


# A guess at or above this confidence is "confident": a movie hit with a
# different year than the guess is never accepted as a correction for it
# (cross-type misfile protection, e.g. Outlander (2014) -> Outlander (2008)).
CONFIDENT_GUESS_THRESHOLD = 0.9


def _tmdb_tv_defer(tmdb: TmdbMovieClient, guess: FolderGuess,
                   min_match: float) -> Optional[object]:
    """Consult TMDB's TV index for ``guess``.

    Returns ``TMDB_TV_DEFER`` when the top series matches the guess title and
    first-aired in the guess's year (so this is a TV season, not a movie), or
    None when the TV index does not confirm the guess.
    """
    tv = tmdb.search_tv(guess.title, guess.year)
    if tv is None:
        tv = tmdb.search_tv(guess.title)  # retry without year constraint
    if tv is None:
        return None
    best_name, score = best_title_match(
        guess.title, [tv.name, tv.original_name or ""]
    )
    if score < min_match or not best_name:
        return None
    if guess.year is not None and tv.first_air_year != guess.year:
        return None
    print(
        f"  [TMDB ] TMDB identified it as a TV series: '{guess.title}' ({guess.year}), "
        f"first aired {tv.first_air_year}, deferring to Sort_TV"
    )
    return TMDB_TV_DEFER


def verify_movie_with_tmdb(
    tmdb: TmdbMovieClient,
    guess: FolderGuess,
    min_match: float,
):
    """Return a (possibly corrected) FolderGuess if TMDB confirms the disc as a
    movie, ``TMDB_TV_DEFER`` if TMDB identifies it as a TV series, else None.

    The movie index decides first. The guess is accepted if it matches the
    result's primary title, its original title, or — only when those fall
    short — any of the movie's registered alternative titles. The output keeps
    whichever known title best matches the guess, so normal cases canonicalize
    to TMDB's title while a correct guess is preserved when TMDB's primary
    title is a regional variant.

    Type-aware guard: a confident guess (confidence >= 0.9) is never "corrected"
    to a movie hit with a different year. In that case the TV index is
    consulted — a matching series defers the folder to Sort_TV — and otherwise
    the folder is left unverified instead of misfiled under the movie hit.
    """
    result = tmdb.search_movie(guess.title, guess.year)
    if result is None:
        result = tmdb.search_movie(guess.title)  # retry without year constraint
    if result is None:
        tv_defer = _tmdb_tv_defer(tmdb, guess, min_match)
        if tv_defer is not None:
            return tv_defer
        print(f"  [TMDB ] No results for '{guess.title}'")
        return None

    primary_candidates = [result.title, result.original_title or ""]
    best_title, score = best_title_match(guess.title, primary_candidates)

    if score < min_match:
        # Fall back to the full alternative-title set before giving up.
        alt_title, alt_score = best_title_match(
            guess.title, tmdb.alternative_titles(result.movie_id)
        )
        if alt_score > score:
            best_title, score = alt_title, alt_score
            if score >= min_match:
                print(
                    f"  [TMDB ] Matched via alternative title: '{guess.title}' "
                    f"~ '{best_title}' (score={score:.2f})"
                )

    if score < min_match or not best_title:
        # Movie index does not confirm the guess; a same-year TV series might.
        tv_defer = _tmdb_tv_defer(tmdb, guess, min_match)
        if tv_defer is not None:
            return tv_defer
        print(
            f"  [TMDB ] Title mismatch: '{guess.title}' vs '{result.title}' "
            f"(best score={score:.2f} < {min_match:.2f})"
        )
        return None

    if guess.year is None or result.year == guess.year:
        # Same-year confirmation (or unknown guess year): canonicalize as before.
        corrected = norm_title(guess.title) != norm_title(best_title)
        if corrected:
            print(
                f"  [TMDB ] Corrected: '{guess.title}' ({guess.year}) "
                f"-> '{best_title}' ({result.year})"
            )
        else:
            print(f"  [TMDB ] Confirmed: '{best_title}' ({result.year}) (score={score:.2f})")
        return FolderGuess(title=best_title, year=result.year, confidence=guess.confidence)

    # The movie hit is a different year than the guess.
    if guess.confidence >= CONFIDENT_GUESS_THRESHOLD:
        print(
            f"  [TMDB ] Rejected cross-type correction: {guess.title} ({guess.year}) "
            f"conf={guess.confidence:.2f}, not accepting {result.title} ({result.year})"
        )
        # Never file a confident guess under a different-year movie; the TV
        # index might explain it (a series that shares the movie's name).
        return _tmdb_tv_defer(tmdb, guess, min_match)

    # Low-confidence guess: a different-year correction is acceptable, as before.
    print(
        f"  [TMDB ] Corrected: '{guess.title}' ({guess.year}) "
        f"-> '{best_title}' ({result.year})"
    )
    return FolderGuess(title=best_title, year=result.year, confidence=guess.confidence)


# ─── Claude ──────────────────────────────────────────────────────────────────

def call_llm(
    client: DeepSeekClient,
    folder_name: str,
    files_summary: str,
    evidence_text: Optional[str] = None,
) -> Optional[FolderGuess]:
    class _MovieGuess(BaseModel):
        title: str
        year: Optional[int] = None
        confidence: float

    user_content = f"Folder: {folder_name}\nFiles:\n{files_summary}"
    if evidence_text:
        user_content += f"\n\nAdditional evidence (subtitles / audio transcript):\n{evidence_text}"

    try:
        data = client.parse(
            system=(
                "You are a movie identifier. Given a folder name, video files, and optionally "
                "subtitle or audio transcript evidence, return the most likely movie title and "
                "release year. If unsure, return an empty title and confidence 0."
            ),
            user=user_content,
            schema=_MovieGuess,
            max_tokens=256,
        )
    except DeepSeekAuthError:
        raise  # fatal, run-wide — abort instead of silently skipping every folder
    except DeepSeekError as exc:
        print(f"  ERROR: DeepSeek request failed for '{folder_name}': {exc}")
        return None

    title = (data.title or "").strip()
    year = data.year
    confidence = float(data.confidence or 0)

    if year is not None:
        try:
            y = int(year)
            year = y if 1800 <= y <= 2100 else None
        except (TypeError, ValueError):
            year = None

    return FolderGuess(title=title, year=year, confidence=confidence)


# ─── rename / move ───────────────────────────────────────────────────────────

def rename_and_move(
    largest_file: Path,
    guess: FolderGuess,
    dest_root: Path,
    overwrite: bool,
    dry_run: bool,
    extra_files: Optional[List[Path]] = None,
) -> Optional[str]:
    """Return the destination filename on success (including dry-run), None if skipped.

    The main movie lands at dest_root/Title (Year)/Title (Year).ext.
    Any extra_files are moved to dest_root/Title (Year)/Extras/.
    """
    title = sanitize_title(guess.title)
    if not title:
        print(f"SKIP: Empty title after sanitization for {largest_file.parent.name}")
        return None

    year_part = f" ({guess.year})" if guess.year else ""
    folder_name = f"{title}{year_part}"
    new_name = f"{folder_name}{largest_file.suffix}"
    renamed_path = largest_file.with_name(new_name)
    movie_dir = dest_root / folder_name
    dest_path = movie_dir / new_name

    if dest_path.exists() and not overwrite:
        print(f"SKIP: Destination exists, use --overwrite to replace: {dest_path}")
        return None

    extras = [f for f in (extra_files or []) if f.exists()]

    print(f"  Rename: {largest_file.name} -> {renamed_path.name}")
    print(f"  Move  : {renamed_path} -> {dest_path}")
    for ef in sorted(extras):
        print(f"  Extras: {ef.name} -> {movie_dir / 'Extras' / ef.name}")

    if dry_run:
        return new_name

    if not movie_dir.exists():
        movie_dir.mkdir(parents=True, exist_ok=True)

    try:
        if largest_file != renamed_path:
            largest_file.rename(renamed_path)
        if dest_path.exists() and overwrite:
            dest_path.unlink()
        shutil.move(str(renamed_path), str(dest_path))
    except Exception as exc:
        print(f"  ERROR: Could not move '{largest_file}': {exc}")
        return None

    if extras:
        extras_dir = movie_dir / "Extras"
        extras_dir.mkdir(exist_ok=True)
        for ef in sorted(extras):
            extras_dest = extras_dir / ef.name
            if extras_dest.exists() and not overwrite:
                print(f"  SKIP extras: {ef.name} already exists in Extras")
                continue
            try:
                shutil.move(str(ef), str(extras_dest))
            except Exception as exc:
                print(f"  ERROR: Could not move extra '{ef}': {exc}")

    return new_name


def _holds_video(folder: Path) -> bool:
    """True if any file under ``folder`` has a video extension."""
    exts = set(DEFAULT_EXTENSIONS)
    return any(p.is_file() and p.suffix.lower() in exts for p in folder.rglob("*"))


def _merge_into_processed(folder: Path, target: Path, dry_run: bool) -> None:
    """Move ``folder``'s entries into an existing Processed ``target`` that holds
    no video (only leftovers such as sort_hints.json). Entries whose name already
    exists in ``target`` stay where they are, so nothing is overwritten."""
    print(f"  Processed merge: {folder} -> {target} (existing folder holds no video)")
    if dry_run:
        return
    for child in sorted(folder.iterdir()):
        dst = target / child.name
        if dst.exists():
            print(f"  SKIP merge: {child.name} already exists in {target}")
            continue
        try:
            shutil.move(str(child), str(dst))
        except Exception as exc:
            print(f"  ERROR: Could not move '{child}' into '{target}': {exc}")
    try:
        folder.rmdir()
    except OSError:
        pass  # something was left behind (conflict or error above); keep it


def move_folder_to_processed(folder: Path, processed_root: Path, dry_run: bool) -> None:
    if not any(folder.iterdir()):
        print(f"  Delete empty folder: {folder}")
        if not dry_run:
            try:
                folder.rmdir()
            except Exception as exc:
                print(f"  ERROR: Could not delete empty folder '{folder}': {exc}")
        return

    target = processed_root / folder.name
    if folder.resolve() == target.resolve():
        return
    if target.exists():
        if _holds_video(target):
            # An earlier rip of this disc is still waiting for Sort_TV.
            print(f"SKIP: Processed destination already exists: {target}")
            return
        # Sort_TV moves every episode out but leaves sort_hints.json behind, so
        # a re-rip of the same disc would otherwise be skipped forever.
        _merge_into_processed(folder, target, dry_run)
        return

    print(f"  Processed move: {folder} -> {target}")
    if dry_run:
        return

    try:
        processed_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(target))
    except Exception as exc:
        print(f"  ERROR: Could not move folder '{folder}': {exc}")


# ─── finalize (TMDB verify then rename) ──────────────────────────────────────

def _finalize(
    largest_file: Path,
    guess: FolderGuess,
    dest_root: Path,
    overwrite: bool,
    dry_run: bool,
    tmdb_client: Optional[TmdbMovieClient],
    tmdb_min_title_match: float,
    extra_files: Optional[List[Path]] = None,
) -> Optional[str]:
    """Return the destination filename on success, ``TMDB_TV_DEFER`` when TMDB
    identifies the disc as a TV series, or None if skipped."""
    if tmdb_client is not None:
        verified = verify_movie_with_tmdb(tmdb_client, guess, tmdb_min_title_match)
        if verified is None:
            print(f"SKIP: TMDB could not confirm '{guess.title}' — preventing bad rename")
            return None
        if verified is TMDB_TV_DEFER:
            return TMDB_TV_DEFER
        guess = verified
    return rename_and_move(largest_file, guess, dest_root, overwrite, dry_run, extra_files=extra_files)


# ─── main processing ─────────────────────────────────────────────────────────

def process_folder(
    folder: Path,
    extensions: List[str],
    llm_client: DeepSeekClient,
    min_confidence: float,
    dest_root: Path,
    overwrite: bool,
    dry_run: bool,
    srt_max_lines: int = 80,
    whisper_model: Optional["_WhisperModel"] = None,
    whisper_interval_seconds: float = WHISPER_INTERVAL_SECONDS_DEFAULT,
    whisper_base_seconds: float = WHISPER_BASE_SECONDS_DEFAULT,
    tmdb_client: Optional[TmdbMovieClient] = None,
    tmdb_min_title_match: float = 0.78,
    whisper_model_name: str = "base",
    transcript_cache: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Process one folder. Returns (moved_filename, skip_reason). Exactly one is non-None."""
    video_files = collect_video_files(folder, extensions)
    if not video_files:
        return None, "no video files"

    is_tv, tv_reason = looks_like_tv_disc(folder.name, video_files)
    if is_tv:
        print(f"  [TV   ] {tv_reason} — skipping movie ID, leaving for Sort_TV")
        return None, TV_DISC_DEFER_REASON

    largest_file = max(video_files, key=lambda p: p.stat().st_size)
    extra_files = [f for f in video_files if f != largest_file]
    files_summary = format_files_for_prompt(video_files)

    # ── content-grounded identification ───────────────────────────────────────
    # The folder name is only a hint; a movie is never identified from it (plus
    # filenames) alone. Identification must always be grounded in a sample of the
    # actual content: a usable subtitle excerpt, or — when none exists — a Whisper
    # audio transcript. This stops a confident-but-wrong folder name (e.g. an
    # ambiguous disc label) from short-circuiting to a bad rename.
    subtitle_text = get_subtitle_evidence(folder, largest_file, srt_max_lines)

    guess = call_llm(llm_client, folder.name, files_summary, evidence_text=subtitle_text)
    if not guess:
        return None, "LLM call failed"

    src = "subtitles" if subtitle_text else "filenames only"
    print(f"  [LLM  ] First pass ({src}): '{guess.title}' ({guess.year}) conf={guess.confidence:.2f}")

    # A usable subtitle excerpt already is the content sample, so a confident
    # subtitle-backed guess may finalize. Without a subtitle we must sample audio
    # before committing — never finalize on the folder name alone.
    if subtitle_text and guess.confidence >= min_confidence:
        result = _finalize(largest_file, guess, dest_root, overwrite, dry_run, tmdb_client, tmdb_min_title_match, extra_files=extra_files)
        if result is TMDB_TV_DEFER:
            return None, TV_DISC_DEFER_REASON
        if result:
            return result, None
        return None, f"TMDB could not confirm '{guess.title}'"

    # ── always sample the audio transcript when there is no subtitle ──────────
    # A warm transcript cache can serve the samples even without a loaded Whisper
    # model, so only bail here when there is neither a model nor a cache to draw on.
    if whisper_model is None and transcript_cache is None:
        if not subtitle_text:
            reason = "no subtitle and Whisper unavailable — cannot sample content to identify"
        else:
            reason = f"low confidence ({guess.confidence:.2f}) and Whisper not available"
        print(f"SKIP: {reason}")
        return None, reason

    dur_s = ffprobe_duration_seconds(largest_file)
    if dur_s is None:
        reason = f"low confidence ({guess.confidence:.2f}) — cannot read video duration"
        print(f"SKIP: {reason}")
        return None, reason

    file_size = largest_file.stat().st_size
    audio_clips: List[str] = []

    def gather_clips(fractions) -> None:
        """Transcribe (cache-backed) the clips at ``fractions`` and append them."""
        for start, seconds in movie_clip_plan(dur_s, fractions):
            transcript = get_clip_transcript(
                largest_file, file_size, dur_s, start, seconds,
                whisper_model, whisper_model_name, transcript_cache,
            )
            if transcript:
                preview = transcript[:120] + ("..." if len(transcript) > 120 else "")
                print(f"  [WHISPER] clip {seconds:.0f}s @ {start:.0f}s: \"{preview}\"")
                audio_clips.append(f"AUDIO CLIP ({seconds:.0f}s @ {start:.0f}s):\n{transcript}")
            else:
                print(f"  [WHISPER] no transcript for clip @ {start:.0f}s")

    def identify_from_evidence() -> Optional[FolderGuess]:
        parts: List[str] = []
        if subtitle_text:
            parts.append(f"SUBTITLES:\n{subtitle_text}")
        if audio_clips:
            parts.append("\n\n".join(audio_clips))
        return call_llm(llm_client, folder.name, files_summary,
                        evidence_text="\n\n".join(parts) or None)

    guess = None
    # Two tiers: a spread of clips up front, then more clips only if still unsure.
    for tier, fractions in (("primary", WHISPER_CLIP_FRACTIONS_PRIMARY),
                            ("fallback", WHISPER_CLIP_FRACTIONS_FALLBACK)):
        gather_clips(fractions)
        guess = identify_from_evidence()
        if not guess:
            break
        print(f"  [LLM  ] {tier} ({len(audio_clips)} clip(s)): "
              f"'{guess.title}' ({guess.year}) conf={guess.confidence:.2f}")
        # Only finalize once we actually have a content sample (subtitle or a
        # successful transcript) — never on the folder name alone.
        if guess.confidence >= min_confidence and (subtitle_text or audio_clips):
            result = _finalize(largest_file, guess, dest_root, overwrite, dry_run, tmdb_client, tmdb_min_title_match, extra_files=extra_files)
            if result is TMDB_TV_DEFER:
                return None, TV_DISC_DEFER_REASON
            if result:
                return result, None
            return None, f"TMDB could not confirm '{guess.title}'"

    if not (subtitle_text or audio_clips):
        reason = "could not sample any content (no subtitle; audio unreadable) — not identifying on folder name alone"
    elif guess is None:
        reason = "LLM returned no guess after sampling content"
    else:
        reason = f"low confidence ({guess.confidence:.2f}) after sampling content"
    print(f"SKIP: {reason} for '{folder.name}'")
    return None, reason


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename and move ripped movies using DeepSeek, subtitle evidence, local Whisper, and TMDB."
    )
    parser.add_argument("--source", type=Path, default=Path(r"D:\\Video"),
                        help="Source root containing ripped folders (default: D:\\Video)")
    parser.add_argument("--dest", type=Path, default=Path(r"D:\\Media\\Movies"),
                        help="Destination root for renamed movies (default: D:\\Media\\Movies)")
    parser.add_argument("--processed", type=Path, default=None,
                        help="Folder to move processed source subfolders into (default: <source>/Processed).")
    parser.add_argument("--extensions", type=str, default=",".join(DEFAULT_EXTENSIONS),
                        help="Comma-separated video extensions to consider.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show actions without renaming or moving files.")
    parser.add_argument("--min-confidence", type=float, default=0.6,
                        help="Minimum LLM confidence (0-1) required to rename (default: 0.6)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting existing files in the destination.")
    parser.add_argument("--srt-max-lines", type=int, default=80,
                        help="Max subtitle lines to include as evidence (default: 80)")

    # Whisper
    w = parser.add_argument_group("Whisper audio fallback (local faster-whisper)")
    w.add_argument("--no-whisper-fallback", action="store_true",
                   help="Disable local Whisper audio transcription fallback.")
    w.add_argument("--whisper-model", default="base",
                   help="faster-whisper model size (default: base). Options: tiny, base, small, medium, large-v3")
    w.add_argument("--whisper-device", default="cuda",
                   help="Device for faster-whisper (default: cuda). Use 'cpu' if no GPU.")
    w.add_argument("--whisper-interval-seconds", type=float, default=WHISPER_INTERVAL_SECONDS_DEFAULT,
                   help=f"Interval between sample points in seconds (default: {WHISPER_INTERVAL_SECONDS_DEFAULT:.0f}). Samples at 1×, 2×, 3× this value (5, 10, 15 min).")
    w.add_argument("--whisper-base-seconds", type=float, default=WHISPER_BASE_SECONDS_DEFAULT,
                   help=f"Initial clip duration in seconds; doubles each retry (default: {WHISPER_BASE_SECONDS_DEFAULT:.0f})")
    w.add_argument("--transcript-cache", type=Path, default=None,
                   help="Directory of cached clip transcripts (keyed by file size+duration and "
                        "the model/clip window). Reused when present, written on a fresh "
                        "transcription. Lets repeat runs skip re-transcribing identical clips.")

    # TMDB
    t = parser.add_argument_group("TMDB verification")
    t.add_argument("--no-verify-api", action="store_true",
                   help="Disable TMDB title/year verification.")
    t.add_argument("--tmdb-api-key", default=None,
                   help="TMDB API key (or set TMDB_KEY env var).")
    t.add_argument("--tmdb-min-title-match", type=float, default=0.78,
                   help="Minimum title similarity to confirm via TMDB (default: 0.78)")

    parser.add_argument("--summary-json", type=str, default=None,
                        help="Write a JSON summary of moved/skipped folders to this path.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        api_key = os.environ["DEEPSEEK_API_KEY"]
    except KeyError:
        print("ERROR: DEEPSEEK_API_KEY environment variable is not set.")
        sys.exit(2)

    source_root: Path = args.source
    dest_root: Path = args.dest
    processed_root: Path = args.processed or (source_root / "Processed")
    extensions = parse_extensions([e.strip() for e in args.extensions.split(",") if e.strip()])

    if not source_root.exists() or not source_root.is_dir():
        print(f"ERROR: Source root is not a directory: {source_root}")
        sys.exit(2)

    llm_client = DeepSeekClient(api_key=api_key)

    # ── Whisper setup ─────────────────────────────────────────────────────────
    whisper_model = None
    whisper_enabled = not args.no_whisper_fallback
    if whisper_enabled:
        if not _FASTER_WHISPER_AVAILABLE:
            print("WARN: faster-whisper not installed; audio fallback disabled.")
            print("      Run: pip install faster-whisper")
            whisper_enabled = False
        else:
            # Try CUDA compute types first; if all fail (e.g. GPU unavailable in container)
            # fall back to CPU int8 which always works.
            if args.whisper_device == "cuda":
                candidates = [("cuda", "float16"), ("cuda", "int8"), ("cpu", "int8")]
            else:
                candidates = [("cpu", "int8")]
            print(f"Loading Whisper model '{args.whisper_model}' on {args.whisper_device}...")
            for device, compute_type in candidates:
                try:
                    whisper_model = _WhisperModel(
                        args.whisper_model,
                        device=device,
                        compute_type=compute_type,
                    )
                    print(f"Whisper model loaded (device={device}, compute_type={compute_type}).")
                    break
                except Exception as e:
                    next_idx = candidates.index((device, compute_type)) + 1
                    if next_idx < len(candidates):
                        nd, nc = candidates[next_idx]
                        print(f"  {device}/{compute_type} not available, retrying with {nd}/{nc}...")
                    else:
                        print(f"WARN: Failed to load Whisper model: {e}")
                        print("      Audio fallback disabled.")
                        whisper_enabled = False

    # ── TMDB setup ────────────────────────────────────────────────────────────
    tmdb_client = None
    verify_enabled = not args.no_verify_api
    if verify_enabled:
        tmdb_key = args.tmdb_api_key or os.environ.get("TMDB_KEY") or ""
        if not tmdb_key:
            print("WARN: TMDB verification enabled but TMDB_KEY not set; verification disabled.")
            verify_enabled = False
        else:
            tmdb_client = TmdbMovieClient(api_key=tmdb_key)

    # ── summary ───────────────────────────────────────────────────────────────
    print(f"Source   : {source_root}")
    print(f"Dest     : {dest_root}")
    print(f"Processed: {processed_root}")
    print(f"Dry run  : {args.dry_run}")
    print(f"Overwrite: {args.overwrite}")
    print(f"Extensions: {', '.join(extensions)}")
    print(f"Min confidence: {args.min_confidence}")
    if whisper_enabled:
        base = args.whisper_base_seconds
        iv = args.whisper_interval_seconds
        print(
            f"Whisper  : ON  model={args.whisper_model} device={args.whisper_device}  "
            f"samples @ {iv:.0f}s/{iv*2:.0f}s/{iv*3:.0f}s  "
            f"durations {base:.0f}s/{base*2:.0f}s/{base*4:.0f}s"
        )
    else:
        print("Whisper  : OFF")
    print(f"TMDB     : {'ON  min_match=' + str(args.tmdb_min_title_match) if verify_enabled else 'OFF'}")

    processed_root_resolved = processed_root.resolve()
    subfolders = [
        p for p in source_root.iterdir()
        if p.is_dir() and p.resolve() != processed_root_resolved
    ]
    if not subfolders:
        print("No subdirectories found to process.")
        if args.summary_json:
            with open(args.summary_json, "w") as f:
                json.dump({"moved_movies": [], "skipped_folders": [], "dry_run": args.dry_run, "total": 0}, f)
        return

    moved_movies: List[str] = []
    skipped_folders: List[dict] = []

    for folder in sorted(subfolders):
        print(f"\nFolder: {folder.name}")
        moved, reason = process_folder(
            folder=folder,
            extensions=extensions,
            llm_client=llm_client,
            min_confidence=args.min_confidence,
            dest_root=dest_root,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            srt_max_lines=args.srt_max_lines,
            whisper_model=whisper_model,
            whisper_interval_seconds=args.whisper_interval_seconds,
            whisper_base_seconds=args.whisper_base_seconds,
            tmdb_client=tmdb_client,
            tmdb_min_title_match=args.tmdb_min_title_match,
            whisper_model_name=args.whisper_model,
            transcript_cache=args.transcript_cache,
        )
        if moved:
            moved_movies.append(moved)
        elif reason and reason not in ("no video files", TV_DISC_DEFER_REASON):
            skipped_folders.append({"folder": folder.name, "reason": reason})
        if moved or reason in ("no video files", TV_DISC_DEFER_REASON):
            move_folder_to_processed(folder, processed_root, args.dry_run)

    if args.summary_json:
        summary = {
            "moved_movies": moved_movies,
            "skipped_folders": skipped_folders,
            "dry_run": args.dry_run,
            "total": len(moved_movies) + len(skipped_folders),
        }
        try:
            with open(args.summary_json, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\nSummary written to {args.summary_json}")
        except Exception as exc:
            print(f"WARN: Could not write summary JSON: {exc}")


if __name__ == "__main__":
    try:
        main()
    except DeepSeekAuthError as exc:
        # Hard API failure (bad key / out of credits). Fail the build loudly so
        # the Jenkins notification fires, rather than silently skipping folders
        # and reporting SUCCESS.
        print(f"FATAL: DeepSeek auth/billing failure — aborting run (no silent skips): {exc}")
        sys.exit(1)
