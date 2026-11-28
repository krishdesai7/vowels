import random
from typing import TYPE_CHECKING

import pytest

from vowels.labels import read_labels
from vowels.paths import data_dir
from vowels.session import RECORDER_SCRIPT, create_session, next_session_name

if TYPE_CHECKING:
    from pathlib import Path


def test_next_session_name_starts_at_one(tmp_path: Path) -> None:
    assert next_session_name(tmp_path) == "session1"


def test_next_session_name_follows_the_highest_number(tmp_path: Path) -> None:
    for name in ("session2", "session10", "session_pilot"):
        (tmp_path / name).mkdir()
    assert next_session_name(tmp_path) == "session11"


def test_create_session_shuffles_whole_rows(tmp_path: Path) -> None:
    source: Path = data_dir / "labels.csv"
    labels: Path = create_session(tmp_path / "session1", source, random.Random(0))
    original: list[str] = read_labels(source)
    shuffled: list[str] = read_labels(labels)
    assert shuffled != original
    assert sorted(shuffled) == sorted(original)


def test_create_session_never_reshuffles(tmp_path: Path) -> None:
    source: Path = data_dir / "labels.csv"
    labels: Path = create_session(tmp_path / "session1", source, random.Random(0))
    before: str = labels.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        create_session(tmp_path / "session1", source, random.Random(1))
    assert labels.read_text(encoding="utf-8") == before


def test_create_session_leaves_nothing_behind_for_a_bad_list(tmp_path: Path) -> None:
    source: Path = tmp_path / "bad.csv"
    source.write_text("word\nhome\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        create_session(tmp_path / "session1", source, random.Random(0))
    assert not (tmp_path / "session1").exists()


def test_recorder_script_ships_with_the_package() -> None:
    assert RECORDER_SCRIPT.is_file()
