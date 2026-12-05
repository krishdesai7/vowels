import random
import subprocess
from typing import Annotated

import polars as pl
import typer

from . import (
    DEFAULT_DIALECT,
    Dialect,
    Gender,
    baseline_bars,
    detect_silences,
    diphthong_report,
    extract_formants,
    label_textgrid,
    save_bark_chart,
    save_bark_projections,
    save_chart,
)
from .paths import data_dir, session_dir, sessions_dir
from .record_audio import load_words, show_prompter
from .session import create_session, next_session_name, open_recorder

app = typer.Typer(no_args_is_help=True, help="Vowel formant analysis toolkit.")

# A plain assignment, not a PEP 695 `type` alias: Typer resolves annotations
# through `typing.get_type_hints`, which hands it the unevaluated `TypeAliasType`
# and makes every command fail to build with "Type not yet supported".
DialectOption = Annotated[
    Dialect,
    typer.Option(
        "--dialect", "-d", help="Speaker dialect (GA/RP)", case_sensitive=False
    ),
]


@app.command()
def record(
    session: Annotated[
        str | None,
        typer.Argument(help="New session name [default: next sessionN]"),
    ] = None,
) -> None:
    """Create a session with a shuffled word list, then open Praat and the prompter."""
    name: str = session or next_session_name(sessions_dir)
    directory = session_dir(name)
    try:
        labels = create_session(directory, data_dir / "labels.csv", random.Random())
    except FileExistsError as error:
        typer.echo(f"Error: {directory} already exists", err=True)
        raise typer.Exit(1) from error

    wav = directory / f"{name}.wav"
    typer.echo(f"Created {labels}")
    typer.echo(f"Save the recording from Praat as:\n  {wav}")

    try:
        open_recorder()
    except subprocess.CalledProcessError:
        typer.echo("Could not open Praat; start the recorder by hand.", err=True)

    show_prompter(load_words(labels))

    if wav.exists():
        typer.echo(f"Next: uv run vowels run {name}")
    else:
        typer.echo(f"Not saved yet: {wav}")


@app.command()
def silences(
    session: str,
    min_sounding_interval: Annotated[
        float,
        typer.Option(
            "--min-sounding-interval", "-s", help="Minimum sounding interval (s)"
        ),
    ] = 0.08,
    min_silent_interval: Annotated[
        float,
        typer.Option("--min-silent-interval", "-i", help="Minimum silent interval (s)"),
    ] = 0.1,
    silence_threshold: Annotated[
        float, typer.Option("--silence-threshold", "-t", help="Silence threshold (dB)")
    ] = -25.0,
    min_pitch: Annotated[
        float, typer.Option("--min-pitch", "-p", help="Minimum pitch (Hz)")
    ] = 100.0,
) -> None:
    """Detect silences in a session WAV and write a TextGrid."""
    detect_silences(
        session,
        min_pitch=min_pitch,
        silence_threshold=silence_threshold,
        min_silent_interval=min_silent_interval,
        min_sounding_interval=min_sounding_interval,
    )


@app.command()
def label(
    session: str,
) -> None:
    """Label sounding intervals in the TextGrid from labels.csv."""
    label_textgrid(session)


@app.command()
def formants(
    session: str,
    gender: Annotated[
        Gender,
        typer.Option(
            "--gender",
            "-g",
            help="Speaker gender (M/F/C)",
            case_sensitive=False,
        ),
    ] = Gender.M,
) -> None:
    """Extract formant trajectories with fasttrackpy into the trajectory parquet."""
    extract_formants(session, gender)


@app.command()
def plot(session: str, dialect: DialectOption = DEFAULT_DIALECT) -> None:
    """Generate interactive vowel space HTML from the trajectory parquet."""
    save_chart(session, dialect)


@app.command()
def bark(session: str, dialect: DialectOption = DEFAULT_DIALECT) -> None:
    """Generate interactive Bark Z 3D vowel space HTML from the trajectory parquet."""
    save_bark_chart(session, dialect)


@app.command()
def projections(session: str, dialect: DialectOption = DEFAULT_DIALECT) -> None:
    """Generate the three 2D Bark Z projections.

    Frontness×Openness, Frontness×Roundness, and Openness×Roundness.
    """
    save_bark_projections(session, dialect)


@app.command()
def diphthongs(
    session: str,
    dialect: DialectOption = DEFAULT_DIALECT,
) -> None:
    """Report per-set mono/diphthong classification and the flips from canonical."""
    report: pl.DataFrame = diphthong_report(session, dialect)
    q3, iqr, mono_bar, diph_bar = baseline_bars(session, dialect)
    with pl.Config(tbl_rows=-1):
        typer.echo(report)
    typer.echo(
        f"baseline ({dialect.name}): Q3={q3:.3f} IQR={iqr:.3f}  "
        f"(monophthong if < {mono_bar:.3f}, diphthong if > {diph_bar:.3f})"
    )


@app.command()
def run(
    session: str,
    gender: Annotated[
        Gender,
        typer.Option(
            "--gender",
            "-g",
            help="Speaker gender (M/F/C)",
            case_sensitive=False,
        ),
    ] = Gender.M,
    min_sounding_interval: Annotated[
        float,
        typer.Option(
            "--min-sounding-interval", "-s", help="Minimum sounding interval (s)"
        ),
    ] = 0.08,
    dialect: DialectOption = DEFAULT_DIALECT,
) -> None:
    """Run the full pipeline: silences → label → formants → plots."""
    detect_silences(session, min_sounding_interval=min_sounding_interval)
    label_textgrid(session)
    extract_formants(session, gender)
    save_chart(session, dialect)
    save_bark_chart(session, dialect)
    save_bark_projections(session, dialect)
