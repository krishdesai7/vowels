from typing import TYPE_CHECKING, Final

import numpy as np
import parselmouth
import polars as pl
import pytest

import vowels.pipeline.formants as formants_mod
from vowels import parse_labels
from vowels.pipeline.formants import _gender_params, extract_formants, winner_to_rows
from vowels.pipeline.tracking import Track, TrackSettings
from vowels.schema import Gender

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

REQUIRED_COLUMNS: Final[set[str]] = {"time", "label", "F1", "F2", "F3", "set", "word"}


def _make_lf(labels: list[str]) -> pl.LazyFrame:
    n: int = len(labels)
    return parse_labels(
        pl.LazyFrame({
            "time": [float(i) for i in range(n)],
            "label": labels,
            "F1": [500.0] * n,
            "F2": [1500.0] * n,
            "F3": [2500.0] * n,
        })
    )


def test_output_has_required_columns() -> None:
    df: pl.LazyFrame = _make_lf(["FLEECE_beat", "TRAP_bad"])
    assert REQUIRED_COLUMNS.issubset(set(df.collect_schema().names()))


def test_no_null_set_or_word_for_standard_labels() -> None:
    labels: list[str] = [
        "FLEECE_beat",
        "TRAP_bad",
        "GOOSE_food",
        "2coMMA_sofa",
        "2haPPY_city",
        "PRICE_try:1",
    ]
    df: pl.LazyFrame = _make_lf(labels)
    null_counts: tuple[int, int] = (
        df
        .select(pl.col("set").is_null().sum(), pl.col("word").is_null().sum())
        .collect()
        .row(0)
    )
    assert null_counts == (0, 0)


def test_time_and_formant_columns_preserved() -> None:
    lf: pl.LazyFrame = _make_lf(["KIT_sit"])
    actual: tuple[float, float, float, float] = (
        lf.select("time", "F1", "F2", "F3").unique().collect().row(0)
    )
    assert actual == (0.0, 500.0, 1500.0, 2500.0)


def test_winner_to_rows_schema_and_rel_time() -> None:
    # The tracker's "time" is interval-relative (starts near 0), NOT
    # the absolute file time. rel_time must therefore be time / span, so a
    # token spanning t1=1.0..t2=1.2 with interval-relative times 0.0..0.2 maps
    # onto [0, 1].
    winner = pl.DataFrame({
        "time": [0.0, 0.1, 0.2],
        "F1": [500.0, 510.0, 505.0],
        "F2": [1500.0, 1490.0, 1495.0],
        "F3": [2500.0, 2510.0, 2505.0],
        "F1_s": [502.0, 508.0, 506.0],
        "F2_s": [1498.0, 1492.0, 1496.0],
        "F3_s": [2502.0, 2508.0, 2506.0],
        "B1": [50.0, 51.0, 52.0],
        "B2": [80.0, 81.0, 82.0],
        "B3": [120.0, 121.0, 122.0],
        "max_formant": [5000.0] * 3,
        "error": [0.1] * 3,
    })
    f0: NDArray[np.double] = np.array([120.0, 121.0, 119.0])
    rows: list[dict[str, float | int | bool]] = winner_to_rows(
        winner, f0, token_id=7, label="2haPPY_coffee", t1=1.0, t2=1.2
    )
    assert len(rows) == 3
    expected_keys: set[str] = {
        "token_id",
        "label",
        "set",
        "word",
        "is_diphthong",
        "is_disyllabic",
        "time",
        "rel_time",
        "F0",
        "F1",
        "F2",
        "F3",
        "F1_s",
        "F2_s",
        "F3_s",
        "B1",
        "B2",
        "B3",
        "max_formant",
        "error",
    }
    assert set(rows[0].keys()) == expected_keys
    assert rows[0]["token_id"] == 7
    assert rows[0]["set"] == "haPPY"
    assert rows[0]["word"] == "coffee"
    assert rows[0]["is_disyllabic"] is True
    assert rows[0]["is_diphthong"] is False
    assert rows[0]["rel_time"] == pytest.approx(0.0)
    assert rows[1]["rel_time"] == pytest.approx(0.5)
    assert rows[2]["rel_time"] == pytest.approx(1.0)
    assert rows[0]["F0"] == pytest.approx(120.0)
    assert rows[1]["F0"] == pytest.approx(121.0)
    assert rows[2]["F0"] == pytest.approx(119.0)


def test_winner_to_rows_zero_span_guard() -> None:
    winner = pl.DataFrame({
        "time": [0.0],
        "F1": [500.0],
        "F2": [1500.0],
        "F3": [2500.0],
        "F1_s": [500.0],
        "F2_s": [1500.0],
        "F3_s": [2500.0],
        "B1": [50.0],
        "B2": [80.0],
        "B3": [120.0],
        "max_formant": [5000.0],
        "error": [0.1],
    })
    rows: list[dict[str, float | int | bool]] = winner_to_rows(
        winner, np.array([120.0]), token_id=0, label="TRAP_cat", t1=1.0, t2=1.0
    )
    assert rows[0]["rel_time"] == pytest.approx(0.0)


def test_winner_to_rows_rel_time_in_unit_range_for_late_interval() -> None:
    # Regression: a token late in the file (large absolute t1) whose
    # interval-relative times start near 0 and are edge-trimmed.
    # rel_time must stay within [0, 1] regardless of the absolute offset --
    # the earlier bug subtracted t1 from an already-relative time, producing
    # rel_time near -100 and disabling the steady-state window entirely.
    t1, t2 = 47.36, 47.80  # span 0.44, like NORTH_born in session4
    times: list[float] = [0.026, 0.20, 0.414]  # interval-relative, edge-trimmed
    winner = pl.DataFrame({
        "time": times,
        "F1": [500.0, 510.0, 505.0],
        "F2": [1500.0, 1490.0, 1495.0],
        "F3": [2500.0, 2510.0, 2505.0],
        "F1_s": [502.0, 508.0, 506.0],
        "F2_s": [1498.0, 1492.0, 1496.0],
        "F3_s": [2502.0, 2508.0, 2506.0],
        "B1": [50.0, 51.0, 52.0],
        "B2": [80.0, 81.0, 82.0],
        "B3": [120.0, 121.0, 122.0],
        "max_formant": [5000.0] * 3,
        "error": [0.1] * 3,
    })
    rows: list[dict[str, float | int | bool]] = winner_to_rows(
        winner,
        np.array([120.0, 121.0, 119.0]),
        token_id=0,
        label="NORTH_born",
        t1=t1,
        t2=t2,
    )
    rels: list[float] = [r["rel_time"] for r in rows]
    assert all(0.0 <= r <= 1.0 for r in rels), rels
    assert rels[0] == pytest.approx(0.026 / 0.44)


# ---------------------------------------------------------------------------
# _gender_params helper
# ---------------------------------------------------------------------------


def test_gender_params_male() -> None:
    assert _gender_params(Gender.M) == TrackSettings(
        min_ceiling=4500,
        max_ceiling=7000,
        window_length=0.025,
        pitch_floor=75,
        reference=(500, 1500, 2500, 3500, 4500),
    )


def test_gender_params_non_male() -> None:
    expected: TrackSettings = TrackSettings(
        min_ceiling=5000,
        max_ceiling=8000,
        window_length=0.030,
        pitch_floor=100,
        reference=(550, 1650, 2750, 3850, 4950),
    )
    assert _gender_params(Gender.F) == expected
    assert _gender_params(Gender.C) == expected


def test_gender_ceiling_ranges_reach_front_vowel_ceilings() -> None:
    # A range topping out at 5500 Hz (the old male setting) left a spare pole
    # between F1 and F2 in front vowels; the search must reach well above it.
    assert _gender_params(Gender.M).max_ceiling >= 6500
    assert _gender_params(Gender.F).max_ceiling >= 7500


# ---------------------------------------------------------------------------
# extract_formants orchestration
# ---------------------------------------------------------------------------


def test_extract_formants_orchestration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify extract_formants loops correctly: skips silent/empty intervals
    and writes the expected trajectory parquet schema."""
    session: str = "s_test"
    session_d: Path = tmp_path / session
    session_d.mkdir()

    # Redirect all session path resolution into tmp_path
    monkeypatch.setattr(formants_mod, "session_dir", lambda _: session_d)

    # A real (silent) WAV, since the whole file is loaded up front; its
    # contents are irrelevant because the tracker is mocked.
    silence: parselmouth.Sound = parselmouth.Sound(np.zeros(16000), 16000.0)
    silence.save(str(session_d / f"{session}.wav"), "WAV")

    # Build a real TextGrid via parselmouth and write to file
    # Intervals: [0.00, 0.05] "silent"  (skipped — label check)
    #            [0.05, 0.50] "FLEECE_beat"  (processed, token_id 0)
    #            [0.50, 1.00] "PRICE_buy"   (processed, token_id 1)
    tg: parselmouth.TextGrid = parselmouth.praat.call(
        "Create TextGrid", 0.0, 1.0, "silences", ""
    )
    parselmouth.praat.call(tg, "Insert boundary", 1, 0.05)
    parselmouth.praat.call(tg, "Insert boundary", 1, 0.5)
    parselmouth.praat.call(tg, "Set interval text", 1, 1, "silent")
    parselmouth.praat.call(tg, "Set interval text", 1, 2, "FLEECE_beat")
    parselmouth.praat.call(tg, "Set interval text", 1, 3, "PRICE_buy")
    tg_path: Path = session_d / f"{session}_labeled.TextGrid"
    parselmouth.praat.call(tg, "Write to text file", str(tg_path))

    # Stub the tracker: a fixed 3-frame track for every token.
    n_frames = 3
    fake_track: Track = Track(
        time=np.array([0.1, 0.2, 0.3]),
        formants=np.array([
            [400.0] * n_frames,
            [2000.0] * n_frames,
            [2800.0] * n_frames,
        ]),
        bandwidths=np.array([[50.0] * n_frames, [80.0] * n_frames, [120.0] * n_frames]),
        smoothed=np.array([
            [400.0] * n_frames,
            [2000.0] * n_frames,
            [2800.0] * n_frames,
        ]),
        ceiling=5000.0,
        error=0.01,
        missing=0.0,
    )
    monkeypatch.setattr(formants_mod, "candidates", lambda *_a, **_kw: [fake_track])
    monkeypatch.setattr(
        formants_mod,
        "frame_f0",
        lambda *_a, **_kw: np.array([120.0, 121.0, 119.0]),
    )

    extract_formants(session, Gender.M)

    out: pl.LazyFrame = pl.scan_parquet(session_d / f"{session}_formants.parquet")

    expected_cols: set[str] = {
        "token_id",
        "label",
        "set",
        "word",
        "is_diphthong",
        "is_disyllabic",
        "time",
        "rel_time",
        "F0",
        "F1",
        "F2",
        "F3",
        "F1_s",
        "F2_s",
        "F3_s",
        "B1",
        "B2",
        "B3",
        "max_formant",
        "error",
    }
    assert expected_cols.issubset(set(out.collect_schema().names()))

    # Silent interval was skipped -> exactly 2 unique token_ids
    actual: pl.DataFrame = out.select("token_id", "set", "is_diphthong").collect()
    assert actual.select("token_id", "set").unique().height == 2

    fleece: pl.DataFrame = actual.filter(pl.col("set") == "FLEECE")
    price: pl.DataFrame = actual.filter(pl.col("set") == "PRICE")
    assert not fleece.is_empty()
    assert not price.is_empty()
    # FLEECE is a monophthong; PRICE is a diphthong
    assert not fleece["is_diphthong"][0]
    assert price["is_diphthong"][0]
