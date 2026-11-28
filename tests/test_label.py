from typing import TYPE_CHECKING

import pytest
from parselmouth.praat import call

from vowels.pipeline import label

if TYPE_CHECKING:
    from pathlib import Path


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int) -> None:
    """A session with one sounding interval and `words` labels."""
    tg = call("Create TextGrid", 0.0, 1.0, "silences", "")
    call(tg, "Set interval text", 1, 1, "sounding")
    call(tg, "Write to text file", (tmp_path / "s.TextGrid").as_posix())
    rows: str = "".join(f"1,KIT,word{i}\n" for i in range(words))
    (tmp_path / "labels.csv").write_text(f"syllable,set,word\n{rows}", "utf-8")
    monkeypatch.setattr(label, "session_dir", lambda _s: tmp_path)
    monkeypatch.setattr(label, "labels_file", lambda _s: tmp_path / "labels.csv")


@pytest.mark.parametrize(
    ("words", "cause"), [(2, "probably missed"), (0, "Noises were probably")]
)
def test_mismatch_explains_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: int, cause: str
) -> None:
    _session(tmp_path, monkeypatch, words)
    with pytest.raises(SystemExit) as excinfo:
        label.label_textgrid("s")
    message = str(excinfo.value)
    assert (
        f"found 1 sounding intervals in the TextGrid, but labels.csv has {words}"
        in (message)
    )
    assert cause in message
    assert str(tmp_path / "s_intervals.csv") in message


def test_labelling_from_an_existing_csv_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _session(tmp_path, monkeypatch, words=2)
    with pytest.raises(SystemExit):
        label.label_textgrid("s")
    label.label_textgrid("s")
    assert "stale" in capsys.readouterr().err
    assert (tmp_path / "s_labeled.TextGrid").exists()
