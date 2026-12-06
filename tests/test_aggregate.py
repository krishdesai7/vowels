import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from vowels import DEFAULT_DIALECT, aggregate
from vowels.aggregate import (
    baseline_bars,
    classify_sets,
    collapse_token,
    diphthong_report,
    points_from_trajectory,
    speaker_f0,
    steady_state_index,
    token_displacement,
)
from vowels.bark import add_bark_dims
from vowels.schema import Dialect

if TYPE_CHECKING:
    from pathlib import Path


def test_picks_flat_region_in_center() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    d: NDArray[np.double] = np.array(
        [300, 400, 500, 500, 500, 500, 500, 500, 600, 700, 800], float
    )
    idx: int = steady_state_index(d.reshape(-1, 1), rel, 0.2, 0.8)
    assert 0.2 <= rel[idx] <= 0.8
    assert d[idx] == 500


def test_window_restricts_search() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    d: NDArray[np.double] = np.array(
        [500, 480, 500, 500, 500, 500, 500, 500, 500, 500, 500], float
    )
    idx: int = steady_state_index(d.reshape(-1, 1), rel, 0.55, 0.9)
    assert 0.55 <= rel[idx] <= 0.9


def test_velocity_uses_all_bark_axes() -> None:
    # Axis 0 alone is slowest at frame 4, so ignoring axis 1 would select it.
    # Axis 1 jumps there, making frame 4 the fastest overall. Selecting frame 1
    # therefore proves both axes contribute to the velocity norm.
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 5)
    axis0: NDArray[np.double] = np.array([
        0.0,
        1.0,
        3.0,
        6.0,
        6.0,
    ])  # per-frame steps 1, 2, 3, 0
    axis1: NDArray[np.double] = np.array([
        0.0,
        0.0,
        0.0,
        0.0,
        5.0,
    ])  # jump on the last frame
    dims: NDArray[np.double] = np.column_stack([axis0, axis1])
    assert steady_state_index(axis0.reshape(-1, 1), rel, 0.0, 1.0) == 4
    assert steady_state_index(dims, rel, 0.0, 1.0) == 1


def test_empty_window_falls_back_to_all_frames() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 5)
    d: NDArray[np.double] = np.array([500.0, 500.0, 490.0, 500.0, 500.0], float)
    idx: int = steady_state_index(d.reshape(-1, 1), rel, 1.5, 2.0)
    assert 0 <= idx <= 4


"""A frame-wise numeric column: a Python sequence or a numpy array."""
type Nums = Sequence[float] | NDArray[np.double]


def _frames(
    rel: Nums,
    f1: Nums,
    f2: Nums,
    f3: Nums | None = None,
    f0: Nums | None = None,
) -> pl.LazyFrame:
    n: int = len(rel)
    return pl.LazyFrame({
        "rel_time": list(rel),
        "F0": list(f0) if f0 is not None else [120.0] * n,
        "F1_s": list(f1),
        "F2_s": list(f2),
        "F3_s": list(f3) if f3 is not None else [2500.0] * n,
    })


def test_monophthong_yields_one_point() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    lf: pl.LazyFrame = _frames(
        rel, [300, 400, 500, 500, 500, 500, 500, 500, 600, 700, 800], [2000] * 11
    )
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "TRAP_cat", is_diphthong=False
    )
    assert len(rows) == 1
    assert rows[0]["label"] == "TRAP_cat"
    assert rows[0]["set"] == "TRAP"
    assert rows[0]["word"] == "cat"
    assert rows[0]["F1"] == pytest.approx(500.0)


def test_diphthong_yields_two_suffixed_points() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    lf: pl.LazyFrame = _frames(rel, [400] * 11, [2200] * 11)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "PRICE_buy", is_diphthong=True
    )
    assert [r["label"] for r in rows] == ["PRICE_buy:1", "PRICE_buy:2"]
    assert all(r["set"] == "PRICE" for r in rows)


def test_disyllabic_targets_second_syllable_window() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 21)
    # Flat plateau only in the second-syllable window region (~0.83).
    f1 = np.array([500.0] * 21)
    f1[:14] += np.linspace(0, 60, 14)  # earlier frames vary
    lf: pl.LazyFrame = _frames(rel, f1, [1600] * 21)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "2leTTER_butter", is_diphthong=False
    )
    assert len(rows) == 1
    assert rows[0]["set"] == "leTTER"
    assert rows[0]["word"] == "butter"


def test_monophthong_f0_is_window_median_of_voiced_frames() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 5)  # window holds .25/.5/.75
    f0: list[float] = [110.0, float("nan"), 130.0, 140.0, 110.0]
    lf: pl.LazyFrame = _frames(rel, [500] * 5, [1500] * 5, f0=f0)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "KIT_bit", is_diphthong=False
    )
    assert rows[0]["F0"] == pytest.approx(135.0)


def test_monophthong_f0_falls_back_to_token_mean() -> None:
    # No voiced frame inside the window: use the token's mean voiced F0.
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 5)
    nan: float = float("nan")
    f0: list[float] = [110.0, nan, nan, nan, 130.0]
    lf: pl.LazyFrame = _frames(rel, [500] * 5, [1500] * 5, f0=f0)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "KIT_bit", is_diphthong=False
    )
    assert rows[0]["F0"] == pytest.approx(120.0)


def test_monophthong_ignores_flat_closure_tail() -> None:
    # Session 7's KIT_ship: F1 rises to a peak mid-vowel, then falls into the
    # /p/ closure and flattens there. The flattest frame in the window sits in
    # that tail; the window median must stay with the vowel instead.
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 21)
    f1: NDArray[np.double] = np.array(
        [
            440,
            442,
            443,
            448,
            458,
            475,
            495,
            505,
            512,
            516,
            510,
            490,
            460,
            430,
            405,
            385,
            375,
            372,
            372,
            372,
            372,
        ],
        dtype=np.double,
    )
    lf: pl.LazyFrame = _frames(rel, f1, [2050] * 21)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "KIT_ship", is_diphthong=False
    )
    in_window: NDArray[np.double] = f1[(rel >= 0.25) & (rel <= 0.75)]
    assert rows[0]["F1"] == pytest.approx(float(np.median(in_window)))
    assert cast("float", rows[0]["F1"]) > 450.0


def test_all_nan_f0_still_yields_a_point() -> None:
    # A wholly unvoiced token (seen in real data) has no F0 at all. The
    # monophthong median does not need one, so the token must still produce a
    # usable point (with NaN F0) rather than blowing up.
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 5)
    f1: NDArray[np.double] = np.array([500.0, 500.0, 700.0, 500.0, 500.0])
    lf: pl.LazyFrame = _frames(rel, f1, [1500] * 5, f0=[float("nan")] * 5)
    rows: list[dict[str, np.double | str]] = collapse_token(
        lf, "KIT_bit", is_diphthong=False
    )
    assert len(rows) == 1
    assert math.isnan(cast("float", rows[0]["F0"]))
    assert rows[0]["F1"] == pytest.approx(500.0)


def test_points_from_trajectory_classifies_then_collapses() -> None:
    n: int = 11

    traj: pl.LazyFrame = pl.concat([
        _token(0, "KIT_bit", 400, 2000),
        _token(1, "DRESS_bed", 550, 1900),
        _token(2, "TRAP_cat", 700, 1800),
        _token(3, "LOT_cot", 650, 1100),
        _token(4, "PRICE_buy", 700, np.linspace(1000, 2400, n)),  # moves -> diph
    ]).lazy()
    points: pl.LazyFrame = points_from_trajectory(traj, dialect=DEFAULT_DIALECT)
    assert set(points.collect_schema().names()) == {
        "label",
        "set",
        "word",
        "glide",
        "F0",
        "F0_ref",
        "F1",
        "F2",
        "F3",
    }
    assert points.select(pl.col("F0_ref").unique()).collect()["F0_ref"].to_list() == [
        120.0
    ]
    labels: dict[str, pl.Series] = points.select("label").collect().to_dict()
    assert "PRICE_buy:1" in labels["label"]
    assert "PRICE_buy:2" in labels["label"]
    assert "TRAP_cat" in labels["label"]
    assert "TRAP_cat:1" not in labels["label"]
    glide: dict[str, str] = dict(points.select("label", "glide").collect().iter_rows())
    assert glide["PRICE_buy:1"] == "diph"
    assert glide["TRAP_cat"] == "mono"


def _rhotic_traj() -> pl.LazyFrame:
    # A flat NORTH (no measurable glide at all) and a disyllabic leTTER, both
    # r-coloured sets in GA.
    return pl.concat([
        *_baseline_tokens(),
        _token(4, "NORTH_war", 600, 900),
        _token(5, "2leTTER_butter", 500, 1400),
    ]).lazy()


def test_rhotic_dialect_draws_r_coloured_sets_as_rhotic_arrows() -> None:
    # Under GA every r-coloured set is drawn onset -> offset as a rhotic
    # arrow, however small its displacement -- it is not a diphthong call.
    points: pl.DataFrame = points_from_trajectory(
        _rhotic_traj(), dialect=Dialect.GA
    ).collect()
    north: pl.DataFrame = points.filter(pl.col("set") == "NORTH")
    assert sorted(north["label"].to_list()) == ["NORTH_war:1", "NORTH_war:2"]
    assert north["glide"].unique().to_list() == ["rhotic"]
    # A disyllabic token is measured on one syllable only: still a point.
    letter: pl.DataFrame = points.filter(pl.col("set") == "leTTER")
    assert letter["label"].to_list() == ["2leTTER_butter"]
    assert letter["glide"].to_list() == ["mono"]


def test_non_rhotic_dialect_keeps_r_coloured_sets_as_points() -> None:
    points: pl.DataFrame = points_from_trajectory(
        _rhotic_traj(), dialect=Dialect.RP
    ).collect()
    north: pl.DataFrame = points.filter(pl.col("set") == "NORTH")
    assert north["label"].to_list() == ["NORTH_war"]
    assert north["glide"].to_list() == ["mono"]


def test_rhotic_set_is_never_promoted_to_diphthong() -> None:
    # A big F2 sweep in an r-coloured set is the rhotic, not a gliding nucleus.
    traj: pl.LazyFrame = pl.concat([
        *_baseline_tokens(),
        _token(4, "FORCE_force", 500, np.linspace(800, 2400, 11)),
    ]).lazy()
    assert classify_sets(traj, dialect=Dialect.GA)["FORCE"] is False


def test_displacement_small_for_monophthong() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    # Flat F1/F2/F3 -> onset and offset targets coincide -> ~0 displacement.
    lf: pl.LazyFrame = _frames(rel, [500.0] * 11, [1500.0] * 11)
    assert token_displacement(lf) < 0.2


def test_displacement_large_for_diphthong() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    # F2 sweeps 900 -> 2300 Hz across the token -> big Frontness change.
    f2: NDArray[np.double] = np.linspace(900.0, 2300.0, 11)
    lf: pl.LazyFrame = _frames(rel, [500.0] * 11, list(f2))
    assert token_displacement(lf) > 1.0


def test_displacement_reaches_a_late_glide_target() -> None:
    # A MOUTH-like glide: steady nucleus, then F1/F2 fall only late in the
    # word and settle at ~78%. The offset must be measured at the settled
    # target, not mid-glide (the old 0.55-0.75 offset window did the latter).
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 41)
    f1: NDArray[np.double] = np.interp(rel, [0.0, 0.5, 0.78, 1.0], [800, 800, 420, 420])
    f2: NDArray[np.double] = np.interp(
        rel, [0.0, 0.5, 0.78, 1.0], [1300, 1300, 950, 950]
    )
    lf: pl.LazyFrame = _frames(rel, list(f1), list(f2))
    ends: pl.DataFrame = add_bark_dims(
        pl.LazyFrame({
            "F0": [120.0, 120.0],
            "F1": [800.0, 420.0],
            "F2": [1300.0, 950.0],
            "F3": [2500.0, 2500.0],
        })
    ).collect()
    dims: NDArray[np.double] = ends.select(
        "Openness", "Frontness", "Roundness"
    ).to_numpy()
    nucleus_to_target: float = float(np.linalg.norm(dims[1] - dims[0]))
    assert token_displacement(lf) == pytest.approx(nucleus_to_target, abs=0.25)


def test_speaker_f0_is_median_of_voiced_frames() -> None:
    traj: pl.LazyFrame = pl.LazyFrame({
        "F0": [100.0, float("nan"), 120.0, 200.0, float("nan")],
    })
    assert speaker_f0(traj) == pytest.approx(120.0)


def test_speaker_f0_nan_when_nothing_voiced() -> None:
    traj: pl.LazyFrame = pl.LazyFrame({"F0": [float("nan")] * 3})
    assert math.isnan(speaker_f0(traj))


def test_displacement_nan_without_f0() -> None:
    rel: NDArray[np.double] = np.linspace(0.0, 1.0, 11)
    lf: pl.LazyFrame = _frames(rel, [500.0] * 11, [1500.0] * 11, f0=[float("nan")] * 11)
    assert np.isnan(token_displacement(lf))


def _col(v: float | Nums, n: int) -> list[float]:
    """Broadcast a scalar to n frames, or pass a per-frame sequence through."""
    if isinstance(v, (int, float)):
        return [float(v)] * n
    return [float(x) for x in v]


def _token(
    token_id: int,
    label: str,
    f1: float | Nums,
    f2: float | Nums,
    n: int = 11,
) -> pl.DataFrame:
    rel: list[float] = list(np.linspace(0.0, 1.0, n))
    return pl.DataFrame({
        "token_id": [token_id] * n,
        "label": [label] * n,
        "rel_time": rel,
        "F0": [120.0] * n,
        "F1_s": _col(f1, n),
        "F2_s": _col(f2, n),
        "F3_s": [2500.0] * n,
    })


# Monophthong sets carrying a realistic spread of small displacements, so the
# baseline has a meaningful Q3 and IQR rather than collapsing to zero. These
# score roughly 0.00 / 0.18 / 0.43 / 0.84 Bark, giving Q3 ~= 0.54, IQR ~= 0.49
# and therefore a far-outlier fence around 2.0.
def _baseline_tokens() -> list[pl.DataFrame]:
    return [
        _token(0, "KIT_bit", 400, 2000),
        _token(1, "DRESS_bed", 550, np.linspace(1500, 1600, 11)),
        _token(2, "TRAP_cat", 700, np.linspace(1500, 1750, 11)),
        _token(3, "LOT_cot", 650, np.linspace(1400, 1900, 11)),
    ]


def test_classify_flips_flat_canonical_diphthong_to_mono() -> None:
    # A canonical diphthong sitting inside the monophthong body flips; one that
    # sweeps far past the fence keeps its diphthong label.
    traj = pl.concat([
        *_baseline_tokens(),
        _token(4, "GOAT_goat", 500, 1200),
    ]).lazy()  # flat -> mono
    result: dict[str, bool] = classify_sets(traj, dialect=DEFAULT_DIALECT)
    assert result["GOAT"] is False
    assert result["KIT"] is False

    traj = pl.concat([
        *_baseline_tokens(),
        _token(4, "PRICE_buy", 700, np.linspace(1000, 2400, 11)),
    ]).lazy()
    assert classify_sets(traj, dialect=DEFAULT_DIALECT)["PRICE"] is True


def test_classify_keeps_borderline_at_prior() -> None:
    # MOUTH moves more than the monophthong body (above Q3) but does not clear
    # the far-outlier fence, so the dialect's expectation decides it.
    traj: pl.LazyFrame = pl.concat([
        *_baseline_tokens(),
        _token(4, "MOUTH_out", 600, np.linspace(1400, 1900, 11)),
    ]).lazy()
    assert classify_sets(traj, dialect=DEFAULT_DIALECT)["MOUTH"] is True


def test_classify_needs_strong_evidence_to_promote_a_monophthong() -> None:
    # The same borderline movement on a canonically monophthongal set is NOT
    # enough to promote it: only the far fence can override that prior.
    traj: pl.LazyFrame = pl.concat([
        *_baseline_tokens(),
        _token(4, "FLEECE_bead", 350, np.linspace(1400, 1900, 11)),
    ]).lazy()
    assert classify_sets(traj, dialect=DEFAULT_DIALECT)["FLEECE"] is False


def test_classify_flips_moving_canonical_mono_to_diph() -> None:
    traj: pl.LazyFrame = pl.concat([
        _token(0, "KIT_bit", 400, 2000),
        _token(1, "DRESS_bed", 550, 1900),
        _token(2, "TRAP_cat", 700, 1800),
        _token(3, "LOT_cot", 650, 1100),
        _token(
            4, "FLEECE_bead", 350, np.linspace(900, 2600, 11)
        ),  # strong sweep -> diph
    ]).lazy()
    result: dict[str, bool] = classify_sets(traj, dialect=DEFAULT_DIALECT)
    assert result["FLEECE"] is True


def test_diphthong_report_columns_and_flip(tmp_path, monkeypatch) -> None:
    traj: pl.LazyFrame = pl.concat([
        _token(0, "KIT_bit", 400, 2000),
        _token(1, "DRESS_bed", 550, 1900),
        _token(2, "TRAP_cat", 700, 1800),
        _token(3, "LOT_cot", 650, 1100),
        _token(4, "GOAT_goat", 500, 1200),  # flat canonical diphthong -> flips
    ]).lazy()
    d: Path = tmp_path / "sX"
    d.mkdir()
    traj.sink_parquet(d / "sX_formants.parquet")
    monkeypatch.setattr(aggregate, "session_dir", lambda _session: d)

    report: pl.DataFrame = diphthong_report("sX", dialect=DEFAULT_DIALECT)
    assert set(report.columns) == {"set", "n", "score", "canonical", "final", "flipped"}
    goat: dict[str, np.double | str] = report.filter(pl.col("set") == "GOAT").row(
        0, named=True
    )
    assert goat["canonical"] == "diphthong"
    assert goat["final"] == "monophthong"
    assert goat["flipped"] is True


def test_diphthong_report_marks_rhotic_sets(tmp_path, monkeypatch) -> None:
    d: Path = tmp_path / "sR"
    d.mkdir()
    _rhotic_traj().sink_parquet(d / "sR_formants.parquet")
    monkeypatch.setattr(aggregate, "session_dir", lambda _session: d)
    report: pl.DataFrame = diphthong_report("sR", dialect=Dialect.GA)
    final: dict[str, str] = dict(report.select("set", "final").iter_rows())
    assert final["NORTH"] == "rhotic"
    assert final["leTTER"] == "monophthong"  # disyllabic: drawn as a point


def test_baseline_bars_calculation(tmp_path, monkeypatch) -> None:
    traj: pl.LazyFrame = pl.concat([
        _token(0, "KIT_bit", 400, 2000),
        _token(1, "DRESS_bed", 550, 1900),
        _token(2, "TRAP_cat", 700, 1800),
        _token(3, "LOT_cot", 650, 1100),
        _token(4, "GOAT_goat", 500, 1200),
    ]).lazy()
    d: Path = tmp_path / "sX"
    d.mkdir()
    traj.sink_parquet(d / "sX_formants.parquet")
    monkeypatch.setattr(aggregate, "session_dir", lambda _session: d)

    q3, iqr, mono_bar, diph_bar = baseline_bars("sX", dialect=DEFAULT_DIALECT)
    # A set is monophthongal inside the baseline body and diphthongal only
    # beyond Tukey's far-outlier fence, so the bars straddle the pool.
    assert mono_bar == pytest.approx(q3)
    assert diph_bar == pytest.approx(q3 + aggregate._FAR_FENCE * iqr)
    assert diph_bar > mono_bar
