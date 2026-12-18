# MediaManagement

Scripts for ripping, sorting, and converting media on **panda** (Ubuntu Server 24.04, `192.168.1.100`). Run as Jenkins jobs or directly on the server.

## Environment variables

| Variable | Used by |
|---|---|
| `DEEPSEEK_API_KEY` | Sort_Rips.py, Sort_TV.py |
| `DEEPSEEK_BASE_URL` | Sort_Rips.py, Sort_TV.py (optional; default `https://api.deepseek.com`) |
| `DEEPSEEK_MODEL` | Sort_Rips.py, Sort_TV.py (optional; default `deepseek-v4-flash`) |
| `TMDB_API_KEY` | Sort_Rips.py, Sort_TV.py |
| `OPENSUB_API_KEY` | Sort_TV.py (optional) |

---

## Rip scripts (`rip/`)

Shell scripts triggered by udev when a disc is inserted. Deployed to `/opt/rip/` on the server.

### Deploy

```bash
sudo git clone https://github.com/jcpelletier/MediaManagement.git /opt/MediaManagement && sudo bash /opt/MediaManagement/rip/install.sh
```

To update an existing install:
```bash
sudo git -C /opt/MediaManagement pull && sudo bash /opt/MediaManagement/rip/install.sh
```

### rip-video.sh

Rips a DVD/Blu-ray via MakeMKV into `/mnt/media/Video/<disc_title>/`. Triggered by udev on disc insert.

- Retries disc info up to 3× while the drive spins up
- Logs 10% progress milestones to `/var/log/rip-video.log` and App Insights
- Scans MakeMKV output for corruption indicators (damaged VOB, read errors, DvdFab/MacTheRipper warnings) — sends a Discord alert if found
- Ejects the disc on completion

### rip-cd.sh

Rips a CD to FLAC via `abcde` (config at `/etc/abcde-rip.conf`) into `/mnt/media/Media/Music/`. Logs to `/var/log/rip-cd.log` and App Insights.

---

## Python scripts

### Sort_Rips.py

Identifies and moves ripped movie folders from `/mnt/media/Video` to `/mnt/media/Media/Movies`. Uses DeepSeek to guess the title from folder name, file list, and subtitle/audio evidence, then verifies against TMDB.

**Usage**
```bash
python Sort_Rips.py \
  [--source /mnt/media/Video] \
  [--dest /mnt/media/Media/Movies] \
  [--processed /mnt/media/Video/Processed] \
  [--min-confidence 0.6] \
  [--dry-run]
```

**Output structure**

Each identified movie gets its own subfolder under `--dest`:
```
Movies/
  The Matrix (1999)/
    The Matrix (1999).mkv      ← largest video file, renamed
    Extras/
      bonus_feature.mkv        ← any other video files from the source folder
```

- TV show folders are correctly skipped — a TV-disc heuristic (folder name markers like `Season`/`SxxExx`, or several similarly-sized titles with episode-length median runtime) defers them to `Sort_TV.py` without sending them through TMDB's movie index. Disney/Pixar discs that expose the same feature as multiple large playlists are disambiguated by median duration (≥75 min → movie).
- After processing, non-video leftovers (subtitles, nfo files, etc.) are moved to `--processed`. If all files were moved to the library the source folder is deleted.

### Combine_Movie_Discs.py

Combines a movie that was ripped across multiple discs into one Jellyfin library
entry. **Human-triggered, not part of the automatic pipeline** — you (or Pandabot
acting for you) look at the staging folders, decide which discs are the halves of
the feature and which is a bonus disc, and name the movie. The script does the
mechanical work.

Why it isn't automatic: two sibling folders that both fuzzy-match one title could
be two halves to join, a feature + an extras disc, or a duplicate rip — and the
order of the halves matters (joining them backwards corrupts the film). The caller
asserts the disc order; the script trusts it.

**Pandabot phrasing → invocation.** "These are part 1 and 2 of Avatar (2009),
combine them and put them in the Jellyfin library" maps to:

```bash
python Combine_Movie_Discs.py \
  --title "Avatar" --year 2009 \
  --disc /mnt/media/Video/AVATAR_DISC_1 \
  --disc /mnt/media/Video/AVATAR_DISC_2 \
  [--extras /mnt/media/Video/AVATAR_DISC_3]
```

Run it over SSH on panda (`wsl ssh genesis@192.168.1.100 "..."`). The library
(`--dest`) defaults to `/mnt/media/Media/Movies` — the Jellyfin source.

**Modes**

- **concat** (default): stream-copy the halves into a single `Title (Year).ext`, with
  `-map 0` so every audio/subtitle track is preserved. ffprobe-checks
  codec/resolution/pixel-format/audio across halves first and refuses on mismatch
  (override with `--force`). Plays as one file everywhere — Jellyfin's multi-part
  playback is unreliable, so this is the default. **Non-destructive**: the source
  halves are left intact in the disc folders, which then move to `Processed`.
- **stack** (`--stack`): Jellyfin/Plex multi-part stacking — each half is *moved* into
  the movie folder as `Title (Year) - part1.ext`, `… - part2.ext`. No re-encode and
  codecs needn't match, but multi-part playback support varies by client/server, and
  this consumes the source halves (they're moved, not copied).

**Output structure** (concat, default)

```
Movies/
  Avatar (2009)/
    Avatar (2009).mkv           ← longest cut from disc 1 + disc 2, joined
    Extras/
      <bonus features from the --extras disc>
```

**Behavior notes**

- Each `--disc` is a folder or a direct path to a video file, passed **in playback
  order**. For a folder, the feature half is chosen by **longest runtime** by default
  (`--prefer largest` to use byte size instead). Duration beats size on
  seamless-branching discs, where the theatrical/special/extended cuts are
  near-identical in size but differ in length — "longest" lands on the most complete
  cut. Point `--disc` at a specific file to override selection entirely.
- Title/year are canonicalized against TMDB when `TMDB_API_KEY` is set, but this is
  non-fatal — a failed/absent lookup falls back to the supplied values and never
  blocks. Use `--no-verify` to skip it.
- After combining, the source disc folders (including the extras disc) are moved to
  `--processed` (default `/mnt/media/Video/Processed`) so the automatic
  `Process_Movies` run won't re-grab the halves. `--keep-source` leaves them in place.
- `--dry-run` prints the plan without touching anything; `--summary-json` writes a
  result summary for notifications.

### Sort_TV.py

Identifies and renames TV episode `.mkv` files in place. Parses show/season from the parent folder name (e.g. `DS9S1D2`), extracts subtitle or audio evidence, asks DeepSeek to identify the episode, then verifies against TMDB.

**Usage**
```bash
python Sort_TV.py --root /mnt/media/Video/Processed [flags]
```

**Key flags**

| Flag | Default | Description |
|---|---|---|
| `--root` | *(required)* | Folder to scan recursively for `.mkv` files |
| `--model` | `deepseek-v4-flash` | Model for guided identification (show/season known) |
| `--blind-model` | `deepseek-v4-flash` | Model for blind identification (no folder hint) |
| `--min-minutes` | `6.0` | Skip files shorter than this (low enough for short-form kids' episodes) |
| `--max-minutes` | `100.0` | Skip files longer than this (allows 2-part episodes) |
| `--min-confidence` | `0.85` | Minimum LLM confidence to rename |
| `--whisper-model` | `small` | faster-whisper model size |
| `--whisper-device` | `cpu` | `cpu` or `cuda` |
| `--audio-start-seconds` | `300` | Start offset for primary audio clip (past most recurring intros). A small random jitter is added each call so episodes in a season don't all sample at the same intro timestamp. |
| `--no-audio-fallback` | | Disable Whisper transcription fallback |
| `--no-verify-api` | | Disable TMDB verification |
| `--tmdb-min-title-match` | `0.78` | Minimum title similarity for TMDB confirm |
| `--dry-run` | | Print planned renames without renaming |

**Identification pipeline**

1. Parse show + season from folder name via DeepSeek with regex fallback. Disc markers (`Disc 2`, `D2`, etc.) are stripped before parsing so they aren't mistaken for season numbers.
2. Fetch the full episode guide (titles, runtimes, synopses) from TMDB for the season.
3. Runtime-outlier check: files whose duration falls outside the season's TMDB runtime band are routed to `Extras/` before the LLM call, so menu loops and featurettes never enter the episode-claim queue.
4. Extract the full post-intro subtitle dialogue (~10–15 K chars per episode, skipping the first 5 minutes to avoid recurring intros). `[Nm]` markers in the text indicate minutes into the episode for temporal context.
5. If no subtitles: Whisper audio transcription (primary clip → second clip → deep fallback). Sample start offset gets per-call random jitter to de-correlate samples across episodes that share intro timing.
6. Single constrained-choice LLM call: the full dialogue plus every episode's TMDB synopsis for the season are sent together. DeepSeek picks the episode whose synopsis best matches the specific plot beats, named characters, and events — not just the show's recurring tone — and returns `episode_number`, `episode_title`, a 2–3 sentence factual summary, and a confidence score. TMDB verifies/corrects the title.
7. Per-file summary cached in `sort_hints.json` (`file_summaries` block, keyed by filename + size + mtime). Subsequent runs on the same file skip the LLM call entirely.
8. Duplicate-claim resolution: when two files claim the same episode, the higher-confidence file keeps the rename and the other goes to `Extras/`.
9. Re-rips are recognised by length: before the runtime band and the LLM, a file whose length matches exactly one library episode of the season (within 0.1 s; a re-rip of the same disc matches to the millisecond) is taken to be that episode. Multi-episode files and `Extras/` are not considered; two matching episodes means no match.
10. Library duplicates: when the episode is already in the library, the better copy stays and the other moves to `Duplicates/Shows/...` (nothing is deleted). In order: fits the TMDB runtime, no truncation-sized length gap, higher resolution, closer length, then subtitles (a copy with subtitle tracks or sidecars beats one with none, so a re-rip replaces a library copy that lost its subtitles). Anything else keeps the library copy.

**Auto-written hints + sibling disc inheritance**

- After two TMDB-clean, high-confidence (≥0.90) identifications agree on `(show, season)` within a folder, Sort_TV writes a `sort_hints.json` to that folder so the remaining files skip blind mode.
- When a folder name has a disc marker (e.g. `ARRESTED_D2`), Sort_TV looks at sibling folders sharing the same base name (`ARRESTED_D1`, `ARRESTED_D3`, …); if their `sort_hints.json` files all agree on show + season, the current folder inherits them.

**Handling compilation discs / kids specials not in TMDB**

Place a `sort_hints.json` file inside the source folder to override folder-name parsing and bypass TMDB for content that isn't listed as a TV series (e.g. compilation discs, Dr. Seuss specials, holiday specials):

```json
{
  "show": "Dr. Seuss Specials",
  "season": 1,
  "skip_tmdb": true
}
```

- `show` + `season` — used directly, no DeepSeek folder parse or TMDB canonicalization
- `skip_tmdb: true` — skips TMDB episode guide fetch and verification; also tells the LLM that these are standalone programs in a compilation (so it won't reject them as "non-episodes")
- Files are renamed `Dr. Seuss Specials - S01E01 - Daisy-Head Mayzie.mkv` etc.
- Unidentifiable files still fall through to `Extras/` as usual

### Convert_Video.py

Recursively re-encodes `.mkv` files to H.264/AAC using `ffmpeg` (GPU-accelerated via `h264_nvenc` when available).

With `--overwrite` (delete the MKV after converting), an MKV whose subtitle tracks do not all
have an `Extract_Subs.py` sidecar (or whose subtitle tracks ffprobe cannot read) is kept unconverted and reported as `KEEP`, so no subtitles
are lost.

```bash
python Convert_Video.py /path/to/folder [--overwrite] [--dry-run]
```

### Extract_Subs.py

Extracts every subtitle track from `.mkv` files into sidecar files next to the video, so the
subtitles survive `Convert_Video.py` turning the MKV into an MP4 (which cannot hold them).

```bash
python Extract_Subs.py /path/to/folder [--dry-run]
```

| Track | Sidecar |
|---|---|
| Text (SubRip, ASS, WebVTT, ...) | `Name.eng.srt` |
| Blu-ray PGS | `Name.eng.sup` |
| DVD VobSub / DVB | `Name.eng.mks` (lossless subtitle-only Matroska; keeps the DVD colour palette) |
| Track flagged forced | `.forced` added, e.g. `Name.eng.forced.sup` |
| Forced lines inside a normal DVD track | `Name.eng.forced.mks` (only the forced lines) |

Forced subtitles are the lines shown even with subtitles off (translations of foreign
dialogue, signs). Jellyfin turns a sidecar on automatically only when its name contains
`.forced`. DVDs usually flag individual lines as forced inside the normal track, so for each
language without a forced track of its own the DVD tracks are decoded with ffmpeg's
`forced_subs_only` and any forced lines are written to their own file. All DVD work for one
MKV is done in a single read of the file.

### AudioSync_Subs.py

Auto-syncs existing `.srt` files to their video using `ffsubsync`.

```bash
python AudioSync_Subs.py /path/to/library
```

### Fetch_Subs.py

Downloads subtitles from OpenSubtitles for `.mp4` files. Requires `OPENSUB_API_KEY`.

```bash
python Fetch_Subs.py /path/to/video_or_directory [name_filter]
```

### accuracy_test.py

Measures how accurately `Sort_Rips.py` and `Sort_TV.py` identify content. The library
under `/mnt/media/Media/{Movies,Shows}` is already correctly named, so it doubles as a
labeled ground-truth set. The test feeds the **real media bytes** through the **real
sorters** but with folder/file names replaced by obfuscated stand-ins, then compares each
decision against the known-correct library name.

It is safe to run against the live library: staging holds only **hardlinks** (symlink
fallback) to the real files, so the sorters only ever rename/move the *links* — the
originals are never touched. Decisions are mapped back to ground truth by **inode
identity** (a hardlink shares the target's inode), so no edits to the sorters are needed.

**Obfuscation indexes**

| | Sort_Rips (movies) | Sort_TV (episodes) |
|---|---|---|
| Index 1 | folder vaguely hints title (`MENINBLACK` / `MIBMOVIE`) | `<SHOW>_SEASON<N>_DISC<k>` (show + season) |
| Index 2 | constant `MOVIEFOLDER_<NNN>` (no hint) | `<SHOW>_DISC<k>` (show, no season) |
| Index 3 | — | random token per disc (fully blind) |

Seasons are split into discs of `--episodes-per-disc` (default 4) with episodes sequential
only within a disc, mirroring real MakeMKV rips. File names are randomized (ordered within
a disc to match episode order). Extras are not tested.

**Usage**
```bash
python3 accuracy_test.py \
  --media-root /mnt/media/Media \
  --staging-root /mnt/media/.accuracy_test \
  [--limit N] \           # N movies AND N episodes; omit for ALL
  [--only rips|tv|both] [--indexes 1,2,3] \
  [--episodes-per-disc 4] [--no-audio-fallback] \
  [--jobs J] [--fast] [--whisper-model base] \
  --summary-json /tmp/accuracy_test_summary.json
```

`--staging-root` must be on the **same volume** as the media (hardlinks). The test is
report-only — it prints a per-index accuracy table, writes the summary JSON, and always
exits 0 (non-zero only on harness errors). It makes one LLM call + subtitle/audio
extraction per file per index, so use `--limit` to bound cost when iterating.

**Performance.** The dominant cost is CPU Whisper transcription — the Shows library is
mostly subtitle-less `.mp4`, so every episode falls back to audio transcription, once per
index. The harness runs the index passes **concurrently** (`--jobs`, default ≈ cores/2,
each pass capped to a slice of CPU threads) so a full `--limit 100` sweep finishes in a
few hours instead of overnight. For a quick signal, `--fast` (or `--whisper-model
tiny`/`base`) swaps in a smaller Whisper model — much faster, slightly lower ID accuracy.
The GTX 970 is too old for ctranslate2's GPU compute types, so Whisper stays on CPU. The
test never creates subtitle sidecars; generating those for sub-less episodes is the
production sorters' job, which would let future runs use the faster subtitle path.

**Jenkins job (manual trigger)**

Create a freestyle job `Sort_Accuracy_Test` (Jenkins UI) with a string parameter
`SAMPLE_SIZE` (blank = ALL) and an optional `EPISODES_PER_DISC`. Build step:
```bash
python3 "$WORKSPACE/accuracy_test.py" \
  --media-root /mnt/media/Media \
  --staging-root /mnt/media/.accuracy_test \
  ${SAMPLE_SIZE:+--limit $SAMPLE_SIZE} \
  ${EPISODES_PER_DISC:+--episodes-per-disc $EPISODES_PER_DISC} \
  --summary-json /tmp/accuracy_test_summary.json
```
Post-build shell:
```bash
bash "$WORKSPACE/accuracy-test-notify.sh" \
  "$JOB_NAME" "$BUILD_RESULT" "$BUILD_NUMBER" "$BUILD_URL" \
  /tmp/accuracy_test_summary.json
```

## Running the unit tests

The `tests/` suite (run by GitHub Actions on every pull request and push to
`main`) needs no media library, network access, or API keys. To run it locally:

```bash
pip install -r tests/requirements.txt && pytest
```
