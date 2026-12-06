# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Project Overview

This is a phonetic analysis toolkit for extracting and visualizing vowel formants from speech recordings using Praat (via the parselmouth Python library). It processes audio files with TextGrid annotations to generate vowel space plots based on lexical sets (Wells' standard lexical sets like FLEECE, KIT, TRAP, etc.).

## Commands

### Full Pipeline

Run the complete analysis for a session:

```zsh
uv run vowels run <session>
uv run vowels run <session> --gender F
uv run vowels run <session> --min-sounding-interval 0.15
```

### Recording a new session

```zsh
uv run vowels record              # next free sessionN
uv run vowels record <session>
```

Creates `sessions/<session>/` with a shuffled copy of `data/labels.csv` (`session.create_session`, which refuses to touch an existing directory), opens Praat's SoundRecorder via `open_recorder.praat` (macOS only), and runs the reading-list prompter. The user saves `<session>.wav` from Praat by hand.

### Individual Steps

```zsh
# Step 1: Detect silences and create initial TextGrid
uv run vowels silences <session>

# Step 2: Label TextGrid intervals with vowel annotations
uv run vowels label <session>

# Step 3: Extract formants and save to parquet
uv run vowels formants <session> --gender M

# Step 4: Generate plots from existing parquet
uv run vowels plot <session>
uv run vowels bark <session>
uv run vowels projections <session>

# Inspect the per-speaker monophthong/diphthong classification
uv run vowels diphthongs <session>
uv run vowels diphthongs <session> --dialect RP
```

### Dialect

The plot and report commands take `--dialect` / `-d` (`GA` or `RP`, default `GA`) — see [Per-speaker diphthong detection](#per-speaker-diphthong-detection). It sets the classification prior and baseline, so it belongs on any command that reads the parquet into points: `plot`, `bark`, `projections`, `diphthongs`, and `run`. `silences`/`label`/`formants` do not take it.

```zsh
uv run vowels run <session> --dialect RP
uv run vowels plot <session> -d GA
```

### Reading-list prompter

`src/vowels/record_audio.py` is a Tkinter word prompter for recording sessions: it reads the `word` column of a labels CSV and pages through it one word at a time (space/enter/→ next, ← back, esc quit). `vowels record` opens it; it can also be run on its own as a module.

```zsh
uv run -m vowels.record_audio            # defaults to data/labels.csv
uv run -m vowels.record_audio sessions/session5/labels.csv
```

### Dependencies and checks

Uses `uv` for package management (`uv sync --frozen`) and a `Justfile` for the
two check suites:

```zsh
uv run just m   # mutable: uv sync -U, pyrefly infer, format, ruff --fix, pytest
uv run just i   # immutable: uv sync --frozen, pyrefly check, format --diff, ruff, uv audit, pytest
```

CI (`.github/workflows/ci.yml`) runs `uv run just i` on pushes and PRs to `main`,
so `just i` must be clean before pushing. Tests live in `tests/` and cover the
library only — nothing exercises the Typer CLI.

## Architecture

### Data Flow

1. **Input**: `sessions/<session>/<session>.wav` (audio) + `labels.csv` (`syllable,set,word`), resolved by `paths.labels_file`: `sessions/<session>/labels.csv` first, falling back to `data/labels.csv`.

    `labels.read_labels` turns each row into a pipeline label via `row_to_label`: `("2" if syllable == 2 else "") + set + "_" + word`. Set names are taken verbatim — never normalise the case. `syllable` outside `{1, 2}` raises, since the label grammar has no spelling for it. The same CSV feeds the reading-list prompter (`record_audio`), which reads only the `word` column.

2. **`silences`**: Runs Praat's "To TextGrid (silences)" on the audio to create `<session>.TextGrid` with "silent" and "sounding" intervals. Tune `--min-sounding-interval` if the detected interval count doesn't match the number of labels.

3. **`label`**: Reads the label list (see step 1) and assigns labels to "sounding" intervals in the TextGrid, producing `<session>_labeled.TextGrid`. If the label count doesn't match the interval count, writes a diagnostic CSV (`<session>_intervals.csv`) for manual correction and exits with an error.

4. **`formants`**: Extracts F1/F2/F3 by tracking the full formant trajectory per labeled vowel interval (`pipeline/tracking.py`: per ceiling, Burg LPC then Praat's `Formant: Track` to assign poles; one ceiling per lexical set, the one whose tracks are smoothest across the set's tokens, scored with fasttrackpy's DCT smoother and loss) and saves the whole trajectory (many rows per token) to `<session>_formants.parquet` — the single source of truth. It does **not** generate plots. Collapse to representative points (a window median for monophthongs, minimum-velocity steady states for diphthong onsets/offsets and disyllabic second syllables) happens later, in-memory, when a plot command loads the parquet via `aggregate.load_points`.

5. **`plot` / `bark` / `projections`**: Each reads `<session>_formants.parquet`, collapses to one point per token (two for a glide), and writes one interactive HTML plot:
    - `plot` → `<session>_vowel_space.html` — F1/F2 scatter plot with ellipses and mean markers
    - `bark` → `<session>_bark_space.html` — 3D Bark Z vowel space (Openness × Frontness × Roundness)
    - `projections` → `<session>_bark_projections.html` — three 2D Bark projections

    Whether a set is drawn as one point or a `:1`→`:2` diphthong arrow is decided per speaker (see below), not hardcoded, so each of these accepts `--dialect`.

6. **`diphthongs`**: Reads the parquet and prints the per-set classification table (`set, n, score, canonical, final, flipped`) plus the baseline line, so the mono/diphthong calls and any flips from the dialect prior are inspectable. It does not re-extract or write plots. Takes `--dialect`.

The `run` command chains `silences → label → formants → plot → bark → projections`.

### Per-speaker diphthong detection

Whether a Wells set is realized as a monophthong or a diphthong varies by speaker, so it is decided **from the trajectory data per session** rather than from a fixed list. `aggregate.classify_sets` scores each token by its onset→offset spectral displacement in Bark `(Openness, Frontness, Roundness)` space, medians per set, and compares against a **speaker baseline** built from that speaker's own plain-monophthong sets (Tukey Q3 / IQR). The decision is Bayesian-flavored: the **dialect's** canonical classification is the prior, and the data must clear Tukey's far-outlier fence (`Q3 + 3·IQR`) to promote a monophthong to diphthong, or sit inside the baseline body (`≤ Q3`) to demote a diphthong; anything between keeps the prior. `schema.DIPHTHONGS` remains as the dialect-agnostic default prior.

`schema.Dialect` (`GA`, `RP`) carries a `DialectProfile` with the dialect's rhoticity, expected IPA per set, gliding prior, and r-colored sets. The prior and baseline are dialect-specific because the same sets differ for real phonetic reasons: RP realizes NEAR/SQUARE/CURE as centering diphthongs (they glide), whereas GA realizes them as vowel + rhotic, whose falling F3 reads as large Bark displacement with no gliding nucleus — so GA excludes its eight r-colored sets from the baseline pool and from the gliding prior. Pass the wrong dialect and a rhotic speaker's r-colored sets will inflate the baseline and swallow the genuine diphthongs.

In a rhotic dialect the r-colored sets are nonetheless drawn as onset→offset arrows (`aggregate.is_rhotic_glide`), because the move into the rhotic is real and as large as a diphthong's glide. Each point carries a `glide` column (`mono` / `diph` / `rhotic`); the plots draw `rhotic` arrows dashed behind their own `showRhotic` toggle, and `_decide` never promotes an r-colored set to diphthong. Disyllabic tokens (leTTER) stay points. In the `diphthongs` report, `final` reads `rhotic` for these sets.

### Label Format

Labels follow the pattern `LEXICAL_SET_word` (e.g., `FLEECE_beat`, `TRAP_cat`). Diphthong measurements are marked with `:1` and `:2` suffixes. Disyllabic words are prefixed with `2` (e.g., `2haPPY_coffee`, `2leTTER_butter`).

Mixed-case set names (`haPPY`, `coMMA`, `leTTER`) must be entered with exact case — the parser does not normalise case, and uppercasing would corrupt these names.

### Key Parameters

- **Gender**: Sets the max-formant **search range** (the best ceiling is picked per lexical set, `tracking.shared_ceiling`), window length, pitch floor and `Track` reference formants — M: 4500–7000 Hz, 25 ms, 75 Hz, 500/1500/2500/3500/4500; F/C: 5000–8000 Hz, 30 ms, 100 Hz, 550/1650/2750/3850/4950. Don't narrow the range back down: an upper bound of 5500 Hz (the old male setting) left a spare pole between F1 and F2 that was numbered F2, so front vowels plotted as back vowels — and consistently enough to look like an accent feature.
- **Measurement windows** (`aggregate._MONO_WINDOW`, `_ONSET_WINDOW`, `_OFFSET_WINDOW`): fractions of the *word* interval. A monophthong's point is each formant's **median** over `_MONO_WINDOW` (`aggregate._median_point`), not a single minimum-velocity frame: short lax vowels have no plateau, so the "steadiest" frame slid into coda closures (session 7's KIT_ship plotted 140 Hz too close in F1). The median costs ~5–8% vowel-space centralization. Diphthong onsets/offsets (`_ONSET_WINDOW`/`_OFFSET_WINDOW`), disyllabic second syllables and the classifier's displacement score still use minimum-velocity steady states. The diphthong windows were chosen over sessions 2–7 to separate PRICE/MOUTH/CHOICE from the plain monophthongs; re-check across sessions before changing any window, not on one speaker.
- **Openness reference F0**: the plots compute Openness against the session-median F0 (`aggregate.speaker_f0`, the `F0_ref` point column), not each word's own F0. Within a speaker, F1 does not rise with F0, so per-word F0 only adds intonation noise. The `F0` column (shown on hover) is still the word's own.
- **Dialect**: `GA` (default) or `RP`; sets the diphthong prior and the baseline exclusion (see [Per-speaker diphthong detection](#per-speaker-diphthong-detection)). Passed to `plot`/`bark`/`projections`/`diphthongs`/`run` via `--dialect`.
- **`paths.standards_file`** (`data/standards/male_standard_all.parquet`): IPA reference vowel positions overlaid on plots for comparison — Hz (`F0`–`F3`) for `vowel_space`, Bark (`Openness`/`Frontness`/`Roundness`) for `bark_space`, 31 rows. Both plot modules go through the `paths` constant; don't re-spell the path at the call site.

### Schema notes

- **`Wells` values are their own names** (`Wells.PRICE == "PRICE"`), so a member is interchangeable with the parsed label text. Colors are **not** on the value — they live in `schema.COLORS` behind the `Wells.color` property. Do not put presentation or IPA data on the enum value.

## Gotchas

- **Typer cannot see through PEP 695 `type` aliases.** `cli.py` deliberately declares `DialectOption` with a plain assignment. Rewriting it as `type DialectOption = ...` makes Typer 0.27 fail to build _every_ command — `vowels --help` included — with `RuntimeError: Type not yet supported`.
- **The test suite never touches the CLI or the data files.** All tests are library-level, so a green `just i` does not mean `vowels run` works. Smoke-test a real session (`uv run vowels diphthongs session5`, `uv run vowels plot session5`) after touching `cli.py`, `paths.py`, or the plot modules.
- **`sessions/` holds committed outputs.** Running the pipeline overwrites tracked TextGrids and HTML; `git checkout -- sessions/<session>` after a smoke test unless you meant to update them.
