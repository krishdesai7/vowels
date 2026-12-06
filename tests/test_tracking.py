from typing import TYPE_CHECKING, Final

import numpy as np
import parselmouth
import pytest

from vowels.pipeline.formants import _gender_params
from vowels.pipeline.tracking import (
    N_FORMANTS,
    Track,
    best_track,
    pick_shared,
    pick_track,
    shared_ceiling,
    smooth_and_score,
    track_to_df,
)
from vowels.schema import Gender

if TYPE_CHECKING:
    from numpy.typing import NDArray

_FS: Final[float] = 16000.0


def _lfilter(
    b: list[float], a: list[float], x: NDArray[np.double]
) -> NDArray[np.double]:
    """Direct-form IIR filter (``a[0]`` == 1), enough for a test signal."""
    y: NDArray[np.double] = np.zeros_like(x)
    for n in range(x.size):
        acc: float = sum(b[k] * x[n - k] for k in range(len(b)) if n >= k)
        acc -= sum(a[k] * y[n - k] for k in range(1, len(a)) if n >= k)
        y[n] = acc
    return y


def _vowel(
    formants: list[tuple[float, float]], f0: float = 115.0, dur: float = 0.3
) -> parselmouth.Sound:
    """A source-filter vowel: glottal pulses through Klatt resonators.

    The impulse train is low-passed twice (about -12 dB/octave, the glottal
    source's roll-off) and differentiated once (+6 dB/octave, lip
    radiation), giving natural speech's overall spectral tilt. A bare impulse
    train is far too bright: after Praat's own pre-emphasis, F1 is buried.
    """
    n: int = int(dur * _FS)
    x: NDArray[np.double] = np.zeros(n)
    x[:: int(_FS / f0)] = 1.0
    x = _lfilter([1], [1, -0.97], _lfilter([1], [1, -0.97], x))
    for freq, bw in formants:
        c: float = -np.exp(-2 * np.pi * bw / _FS)
        b: float = 2 * np.exp(-np.pi * bw / _FS) * np.cos(2 * np.pi * freq / _FS)
        a: float = 1 - b - c
        x = _lfilter([a], [1, -b, -c], x)
    x = _lfilter([1, -1], [1], x)
    return parselmouth.Sound(x / np.abs(x).max() * 0.5, sampling_frequency=_FS)


def _median_formants(track: Track) -> NDArray[np.double]:
    m: int = track.time.size
    return np.nanmedian(track.formants[:, m // 4 : 3 * m // 4], axis=1)


@pytest.mark.parametrize(
    ("name", "formants"),
    [
        # A front vowel: wide F1-F2 gap and a high, weak F2 -- the case a
        # spare pole hijacks when the ceiling search is too low.
        ("front [e]", [(420, 60), (2250, 110), (2900, 160), (3700, 220)]),
        ("front [æ]", [(780, 80), (1750, 100), (2550, 150), (3600, 220)]),
        # A back vowel: F1 and F2 close together below 1 kHz.
        ("back [ɔ]", [(600, 70), (880, 80), (2450, 150), (3400, 220)]),
    ],
)
def test_best_track_recovers_synthetic_formants(
    name: str, formants: list[tuple[float, float]]
) -> None:
    sound: parselmouth.Sound = _vowel(formants)
    track: Track = best_track(sound, _gender_params(Gender.M))
    expected: NDArray[np.double] = np.array([f for f, _ in formants[:N_FORMANTS]])
    got: NDArray[np.double] = _median_formants(track)
    np.testing.assert_allclose(got, expected, rtol=0.08, err_msg=name)


def _fake(error: float, missing: float, ceiling: float = 5000.0) -> Track:
    t: NDArray[np.double] = np.array([0.0, 0.1])
    f: NDArray[np.double] = np.ones((N_FORMANTS, 2))
    return Track(t, f, f, f, ceiling=ceiling, error=error, missing=missing)


def _cands(errors: list[float], missing: list[float] | None = None) -> list[Track]:
    miss: list[float] = missing or [0.0] * len(errors)
    return [
        _fake(e, m, ceiling=4500.0 + 500 * i)
        for i, (e, m) in enumerate(zip(errors, miss, strict=True))
    ]


def test_shared_ceiling_outvotes_one_odd_token() -> None:
    # Two tokens are smoothest at ceiling 1; the third, alone, prefers 0.
    group: list[list[Track]] = [
        _cands([0.10, 0.01, 0.10]),
        _cands([0.10, 0.01, 0.10]),
        _cands([0.01, 0.02, 0.10]),
    ]
    assert shared_ceiling(group) == 1
    assert [t.ceiling for t in pick_shared(group)] == [5000.0] * 3


def test_shared_ceiling_uses_relative_not_absolute_error() -> None:
    # A rough token (errors ~10x the other's) must not outvote a smooth one
    # just by being rough: each counts by how much worse a ceiling is than
    # its own best.
    rough: list[Track] = _cands([1.0, 1.2])  # prefers 0, mildly
    smooth: list[Track] = _cands([0.05, 0.01])  # prefers 1, strongly
    assert shared_ceiling([rough, smooth]) == 1


def test_pick_shared_falls_back_when_shared_candidate_unusable() -> None:
    ok: list[Track] = _cands([0.10, 0.01])
    gappy: list[Track] = _cands([0.02, 0.01], missing=[0.0, 0.9])
    picks: list[Track] = pick_shared([ok, ok, gappy])
    assert [t.ceiling for t in picks] == [5000.0, 5000.0, 4500.0]


def test_pick_track_prefers_smoothest_usable() -> None:
    smooth_but_gappy: Track = _fake(error=0.001, missing=0.5)
    usable: Track = _fake(error=0.01, missing=0.0)
    rougher: Track = _fake(error=0.05, missing=0.1)
    assert pick_track([smooth_but_gappy, usable, rougher]) is usable


def test_pick_track_falls_back_to_most_complete() -> None:
    gappier: Track = _fake(error=0.001, missing=0.6)
    less_gappy: Track = _fake(error=0.5, missing=0.3)
    assert pick_track([gappier, less_gappy]) is less_gappy


def test_smooth_and_score_zero_for_a_flat_track() -> None:
    flat: NDArray[np.double] = np.tile([[500.0], [1500.0], [2500.0]], (1, 20))
    smoothed, error = smooth_and_score(flat)
    np.testing.assert_allclose(smoothed, flat)
    assert error == pytest.approx(0.0, abs=1e-12)


def test_smooth_and_score_tolerates_missing_frames() -> None:
    track: NDArray[np.double] = np.tile([[500.0], [1500.0], [2500.0]], (1, 20))
    track[1, 5] = np.nan
    smoothed, error = smooth_and_score(track)
    assert np.isfinite(error)
    assert np.isfinite(smoothed).all()


def test_track_to_df_columns() -> None:
    df = track_to_df(_fake(error=0.02, missing=0.0))
    assert set(df.columns) == {
        "time",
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
    assert df["max_formant"].to_list() == [5000.0, 5000.0]


def test_untrackable_candidate_is_unusable_not_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Praat's Track refuses outright when some frame has fewer poles than the
    # tracks requested; one such ceiling must not abort the whole extraction.
    from vowels.pipeline import tracking

    def refuse(*_a: object, **_kw: object) -> None:
        raise parselmouth.PraatError("Number of tracks (3) should not exceed ...")

    monkeypatch.setattr(tracking, "tracked_formants", refuse)
    track: Track = tracking.track_at_ceiling(
        _vowel([(500, 60), (1500, 90), (2500, 150)]), 5000.0, _gender_params(Gender.M)
    )
    assert track.missing == pytest.approx(1.0)
    assert np.isinf(track.error)
    assert pick_track([track, _fake(error=0.5, missing=0.0)]).error == pytest.approx(
        0.5
    )
