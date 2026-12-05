"""Formant tracking: pick a ceiling per token, and pick which poles are formants.

Praat's Burg analysis returns every LPC pole below the ceiling, and numbering
them F1, F2, F3 in frequency order is only right if each pole is a real
formant. It often isn't. A spare pole -- from a ceiling too low for the
formant count, or from a source resonance such as subglottal coupling --
lands in the empty stretch between F1 and F2 and pushes every real formant
up one slot. Front vowels suffer most: their F1-F2 gap is wide, and their F2
is weak, high up where the spectrum has rolled off. Back vowels, whose F1 and
F2 sit together below 1 kHz, have no gap for it to hide in.

Two defences, both general rather than per-vowel:

- **Assign formants by tracking, not by rank.** Praat's ``Formant: Track``
  chooses, by Viterbi search, which poles form F1-F3, trading off distance
  from neutral reference values, relative bandwidth, and frame-to-frame
  continuity. A broad spurious pole is penalised rather than banned, so a
  genuinely broad formant (a back vowel's F2 at a high ceiling, an r-coloured
  F2) can still be kept, and continuity carries the choice through ambiguous
  frames. A hard bandwidth cut-off fails on exactly those cases.
- **Search a wide ceiling range.** Front vowels need a higher ceiling than
  back ones, so the per-token search spans both. The winner is the candidate
  whose tracks are smoothest (fasttrackpy's DCT-regression smoother and
  log-MSE loss), as in FastTrack.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import parselmouth
import polars as pl
from fasttrackpy.processors.losses import Loss
from fasttrackpy.processors.smoothers import Smoother

if TYPE_CHECKING:
    from numpy.typing import NDArray

N_FORMANTS: Final[int] = 3
# Burg's formant count, as fasttrackpy uses it: 11 poles, so up to 5
# resonances per frame for the tracker to choose from.
_BURG_FORMANTS: Final[float] = 5.5
_TIME_STEP: Final[float] = 0.002
_PRE_EMPHASIS_FROM: Final[float] = 50.0
_N_CEILINGS: Final[int] = 26
# Praat's defaults for the three Track costs.
_FREQUENCY_COST: Final[float] = 1.0
_BANDWIDTH_COST: Final[float] = 1.0
_TRANSITION_COST: Final[float] = 1.0
# A candidate that lost a formant in more than this share of frames is not
# a usable track, however smooth the rest of it is.
_MAX_MISSING: Final[float] = 0.2


@dataclass(frozen=True)
class TrackSettings:
    min_ceiling: float
    max_ceiling: float
    window_length: float
    pitch_floor: float
    # Neutral-vowel F1-F5 that Praat's Track measures frequency cost against.
    reference: tuple[float, float, float, float, float]


@dataclass(frozen=True)
class Track:
    time: NDArray[np.double]
    formants: NDArray[np.double]  # (N_FORMANTS, n_frames), NaN where missing
    bandwidths: NDArray[np.double]
    smoothed: NDArray[np.double]
    ceiling: float
    error: float
    missing: float


def tracked_formants(
    sound: parselmouth.Sound, ceiling: float, settings: TrackSettings
) -> tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]]:
    """Times, F1-F3 and B1-B3 at one ceiling, poles assigned by Praat's Track."""
    burg: parselmouth.Formant = sound.to_formant_burg(
        time_step=_TIME_STEP,
        max_number_of_formants=_BURG_FORMANTS,
        maximum_formant=ceiling,
        window_length=settings.window_length,
        pre_emphasis_from=_PRE_EMPHASIS_FROM,
    )
    tracked: parselmouth.Formant = parselmouth.praat.call(
        burg,
        "Track",
        N_FORMANTS,
        *settings.reference,
        _FREQUENCY_COST,
        _BANDWIDTH_COST,
        _TRANSITION_COST,
    )
    times: NDArray[np.double] = np.asarray(tracked.xs(), dtype=np.double)
    freqs: NDArray[np.double] = np.array(
        [
            [tracked.get_value_at_time(k, t) for t in times]
            for k in range(1, N_FORMANTS + 1)
        ],
        dtype=np.double,
    ).reshape(N_FORMANTS, times.size)
    bands: NDArray[np.double] = np.array(
        [
            [tracked.get_bandwidth_at_time(k, t) for t in times]
            for k in range(1, N_FORMANTS + 1)
        ],
        dtype=np.double,
    ).reshape(N_FORMANTS, times.size)
    return times, freqs, bands


def smooth_and_score(
    formants: NDArray[np.double],
) -> tuple[NDArray[np.double], float]:
    """DCT-smoothed tracks and their summed log-MSE (FastTrack's criterion)."""
    smoother: Smoother = Smoother()
    smoothed: NDArray[np.double] = np.array([
        smoother.smooth(row).smoothed for row in formants
    ])
    loss: NDArray[np.double] = Loss().calculate_loss(formants, smoothed)
    error: float = float(np.sum(loss))
    return smoothed, error if np.isfinite(error) else np.inf


def track_at_ceiling(
    sound: parselmouth.Sound, ceiling: float, settings: TrackSettings
) -> Track:
    times, formants, bandwidths = tracked_formants(sound, ceiling, settings)
    missing: float = float(np.isnan(formants).any(axis=0).mean()) if times.size else 1.0
    if missing >= 1.0:
        return Track(times, formants, bandwidths, formants, ceiling, np.inf, missing)
    smoothed, error = smooth_and_score(formants)
    return Track(times, formants, bandwidths, smoothed, ceiling, error, missing)


def pick_track(candidates: list[Track]) -> Track:
    """The smoothest usable candidate.

    Candidates missing a formant in too many frames are only considered if
    every candidate is; then the most complete one wins.
    """
    usable: list[Track] = [c for c in candidates if c.missing <= _MAX_MISSING]
    if usable:
        return min(usable, key=lambda c: c.error)
    return min(candidates, key=lambda c: (c.missing, c.error))


def best_track(sound: parselmouth.Sound, settings: TrackSettings) -> Track:
    ceilings: NDArray[np.double] = np.linspace(
        settings.min_ceiling, settings.max_ceiling, _N_CEILINGS
    )
    return pick_track([track_at_ceiling(sound, c, settings) for c in ceilings])


def frame_f0(
    sound: parselmouth.Sound, times: NDArray[np.double], pitch_floor: float
) -> NDArray[np.double]:
    pitch: parselmouth.Pitch = sound.to_pitch(
        time_step=_TIME_STEP, pitch_floor=pitch_floor
    )
    return np.array([pitch.get_value_at_time(t) for t in times], dtype=np.double)


def track_to_df(track: Track) -> pl.DataFrame:
    """The winner as the per-frame columns `winner_to_rows` expects."""
    n: int = track.time.size
    cols: dict[str, NDArray[np.double]] = {"time": track.time}
    for i in range(N_FORMANTS):
        cols[f"F{i + 1}"] = track.formants[i]
        cols[f"F{i + 1}_s"] = track.smoothed[i]
        cols[f"B{i + 1}"] = track.bandwidths[i]
    cols["max_formant"] = np.full(n, track.ceiling)
    cols["error"] = np.full(n, track.error)
    return pl.DataFrame(cols, nan_to_null=False)
