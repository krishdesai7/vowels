"""Set up a new recording session."""

import csv
import random
import re
import subprocess
from pathlib import Path
from typing import Final

from .labels import read_labels

PRAAT_BUNDLE_ID: Final[str] = "org.praat.Praat"
RECORDER_SCRIPT: Final[Path] = Path(__file__).with_name("open_recorder.praat")
_NUMBERED: Final[re.Pattern[str]] = re.compile(r"session(\d+)")


def next_session_name(sessions_root: Path) -> str:
    """Return `session<N>`, one past the highest numbered session directory."""
    numbers: list[int] = [
        int(match[1])
        for path in sessions_root.glob("session*")
        if (match := _NUMBERED.fullmatch(path.name))
    ]
    return f"session{max(numbers, default=0) + 1}"


def create_session(directory: Path, source: Path, rng: random.Random) -> Path:
    """Make a new session directory holding a shuffled copy of `source`.

    The row order of the new `labels.csv` is both what the prompter shows and
    what `label` assigns to the recording, so an existing session is never
    reshuffled: raises `FileExistsError` instead.
    """
    # Fail on a malformed list before anything is created.
    read_labels(source)

    with source.open(newline="", encoding="utf-8") as f:
        header, *rows = list(csv.reader(f))
    rng.shuffle(rows)

    directory.mkdir(parents=True)
    labels: Path = directory / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    return labels


def open_recorder() -> None:
    """Open Praat's SoundRecorder, starting Praat if necessary (macOS).

    Praat is launched through `open` rather than by running its binary, so that
    macOS asks for microphone access on Praat's behalf and not the terminal's.
    `-n` is needed for the arguments to be delivered when Praat is already
    running; `--send` then forwards the script to that instance.
    """
    subprocess.run(
        [
            "/usr/bin/open",
            "-n",
            "-b",
            PRAAT_BUNDLE_ID,
            "--args",
            "--send",
            str(RECORDER_SCRIPT),
        ],
        check=True,
    )
