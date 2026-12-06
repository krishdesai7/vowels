from typing import TYPE_CHECKING

import parselmouth
import polars as pl

from ..labels import (
    get_set_name,
    is_diphthong_set,
    normalize_label,
)
from ..paths import session_dir
from ..schema import Gender
from .tracking import (
    Track,
    TrackSettings,
    candidates,
    frame_f0,
    pick_shared,
    track_to_df,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

_MIN_DURATION: float = 0.05

# The tier detect_silences writes starts out as nothing but these two placeholders,
# and labelling overwrites the sounding ones with lexical labels. Anything still
# carrying a placeholder is audio no label was claimed for -- stray noise, a cough,
# talking after the word list -- so it is not a token.
_PLACEHOLDER_LABELS: frozenset[str] = frozenset({"silent", "sounding"})


def parse_labels(df: pl.LazyFrame) -> pl.LazyFrame:
    return (
        df
        .with_columns(pl.col.label.str.split_exact(by="_", n=1).alias(name="parts"))
        .with_columns(
            pl.col.parts.struct.field(name="field_0").alias(name="raw_set"),
            pl.col.parts.struct.field(name="field_1").alias(name="raw_word"),
        )
        .drop("parts")
        .with_columns(
            pl.col.raw_set.str
            .replace_all(pattern=r":\d+", value="")
            .str.replace(pattern=r"^2([A-Za-z])", value="$1")
            .alias(name="set"),
            pl.col.raw_word.str.replace_all(pattern=r":\d+", value="").alias(
                name="word"
            ),
        )
        .drop(["raw_set", "raw_word"])
    )


def winner_to_rows(
    winner_df: pl.DataFrame,
    f0: NDArray[np.double],
    token_id: int,
    label: str,
    t1: float,
    t2: float,
) -> list[dict]:
    if len(f0) != winner_df.height:
        raise ValueError(f"f0 length {len(f0)} != winner_df rows {winner_df.height}")
    normalized, disyll = normalize_label(label)
    set_name: str = get_set_name(label=normalized)
    word: str = normalized.split(sep="_", maxsplit=1)[1] if "_" in normalized else ""
    diph: bool = is_diphthong_set(set_name)
    # The tracker's "time" is interval-relative (starts near 0 within the
    # extracted interval), so rel_time is time / span -- NOT (time - t1),
    # which would subtract the absolute interval offset and blow rel_time far
    # outside [0, 1], disabling the steady-state window in aggregation.
    span: float = (t2 - t1) or 1.0
    rows: list[dict] = []
    for i, frame in enumerate(iterable=winner_df.iter_rows(named=True)):
        rows.append({
            "token_id": token_id,
            "label": label,
            "set": set_name,
            "word": word,
            "is_diphthong": diph,
            "is_disyllabic": disyll,
            "time": frame["time"],
            "rel_time": frame["time"] / span,
            "F0": float(f0[i]),
            "F1": frame["F1"],
            "F2": frame["F2"],
            "F3": frame["F3"],
            "F1_s": frame["F1_s"],
            "F2_s": frame["F2_s"],
            "F3_s": frame["F3_s"],
            "B1": frame["B1"],
            "B2": frame["B2"],
            "B3": frame["B3"],
            "max_formant": frame["max_formant"],
            "error": frame["error"],
        })
    return rows


def _gender_params(gender: Gender) -> TrackSettings:
    """Ceiling search range, analysis window and pitch floor per speaker type.

    The range is deliberately wide: the best ceiling differs by vowel (front
    vowels need a higher one than back vowels), and a range set too low
    leaves spare poles that get numbered as formants.
    """
    if gender == Gender.M:
        return TrackSettings(
            min_ceiling=4500,
            max_ceiling=7000,
            window_length=0.025,
            pitch_floor=75,
            reference=(500, 1500, 2500, 3500, 4500),
        )
    return TrackSettings(
        min_ceiling=5000,
        max_ceiling=8000,
        window_length=0.030,
        pitch_floor=100,
        reference=(550, 1650, 2750, 3850, 4950),
    )


def extract_formants(session: str, gender: Gender = Gender.M) -> None:
    d: Path = session_dir(session)
    wav_path: Path = d / f"{session}.wav"
    tg_path: Path = d / f"{session}_labeled.TextGrid"
    settings: TrackSettings = _gender_params(gender)
    sound: parselmouth.Sound = parselmouth.Sound(path=wav_path.as_posix())

    tg: parselmouth.TextGrid = parselmouth.read(path=tg_path.as_posix())
    labeled_tier: int = 1
    n_intervals: int = parselmouth.praat.call(
        tg, "Get number of intervals", labeled_tier
    )

    # Pass 1: every token's candidate tracks. Pass 2 picks one ceiling per
    # lexical set (see tracking.shared_ceiling), so all candidates are kept.
    tokens: list[tuple[str, float, float, parselmouth.Sound, list[Track]]] = []
    for i in range(1, n_intervals + 1):
        label: str | None = parselmouth.praat.call(
            tg, "Get label of interval", labeled_tier, i
        )
        if not label or label.lower() in _PLACEHOLDER_LABELS:
            continue
        t1: float = parselmouth.praat.call(
            tg, "Get start time of interval", labeled_tier, i
        )
        t2: float = parselmouth.praat.call(
            tg, "Get end time of interval", labeled_tier, i
        )
        if t2 - t1 < _MIN_DURATION:
            continue
        part: parselmouth.Sound = sound.extract_part(from_time=t1, to_time=t2)
        tokens.append((label, t1, t2, part, candidates(part, settings)))

    by_set: dict[str, list[int]] = {}
    for idx, (label, *_rest) in enumerate(iterable=tokens):
        by_set.setdefault(get_set_name(normalize_label(label)[0]), []).append(idx)
    chosen: dict[int, Track] = {}
    for members in by_set.values():
        picks: list[Track] = pick_shared(per_token=[tokens[m][4] for m in members])
        chosen.update(zip(members, picks, strict=True))

    rows: list[dict] = []
    for token_id, (label, t1, t2, part, _cands) in enumerate(iterable=tokens):
        track: Track = chosen[token_id]
        winner_df: pl.DataFrame = track_to_df(track)
        f0: NDArray[np.double] = frame_f0(part, track.time, settings.pitch_floor)
        rows.extend(winner_to_rows(winner_df, f0, token_id, label, t1, t2))

    if not rows:
        return
    pl.DataFrame(data=rows).write_parquet(file=d / f"{session}_formants.parquet")
