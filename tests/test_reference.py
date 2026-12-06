import polars as pl

from vowels.plots.reference import place_labels


def _place(rows: list[tuple[str, float, float]]) -> tuple[pl.DataFrame, ...]:
    std = pl.DataFrame(rows, schema=["label", "x", "y"], orient="row")
    return place_labels(
        std,
        "x",
        "y",
        extent=pl.DataFrame({"x": [10.0], "y": [10.0]}),
        x_reverse=True,
        width=400,
        height=400,
    )


def test_isolated_labels_stay_centred() -> None:
    single, dots, left, right = _place([("[i]", 9.0, 1.0), ("[ɑ]", 2.0, 8.0)])
    assert sorted(single["label"]) == ["[i]", "[ɑ]"]
    assert dots.is_empty() and left.is_empty() and right.is_empty()


def test_rounding_pair_flanks_its_dots() -> None:
    single, dots, left, right = _place([("[ɘ]", 7.19, 3.0), ("[ø]", 7.17, 2.9)])
    assert single.is_empty()
    assert sorted(dots["label"]) == ["[ø]", "[ɘ]"]
    assert left["label"].to_list() == ["[ɘ]"]
    assert right["label"].to_list() == ["[ø]"]


def test_same_rounding_merges_in_screen_order() -> None:
    # x is reversed, so the larger value is further left on screen.
    _, _, left, right = _place([("[ɚ]", 5.53, 3.86), ("[ɜ˞]", 5.65, 3.86)])
    assert left["label"].to_list() == ["[ɜ˞ ɚ]"]
    assert right.is_empty()


def test_neighbouring_groups_whose_labels_collide_merge() -> None:
    # Two rounding pairs 40 px apart: clear of each other as centred labels,
    # but each pair's flanking labels would run into the other's.
    _, dots, left, right = _place([
        ("[ɘ]", 5.0, 3.0),
        ("[ø]", 5.0, 3.0),
        ("[ɤ]", 4.0, 3.0),
        ("[ɵ]", 4.0, 3.0),
    ])
    assert dots.height == 4
    assert left["label"].to_list() == ["[ɘ ɤ]"]
    assert right["label"].to_list() == ["[ø ɵ]"]
