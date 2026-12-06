"""IPA reference vowels drawn behind the 2-D plots.

A 2-D plot projects away one dimension, so vowels that differ mainly along it
land on top of each other: in Frontness × Openness (or F2 × F1) that is lip
rounding, e.g. [ø]/[ɘ] and [ə]/[œ]. Labels that would collide follow the IPA
chart's convention instead: a dot marks each vowel's true position, with the
unrounded vowels written to its left and the rounded ones to its right.
"""

from itertools import combinations
from typing import Final, Literal

import altair as alt
import polars as pl

_COLOR: Final[str] = "#c0c0c0"
_FONT_SIZE: Final[int] = 11

# Vowels written with lip rounding. Everything else, the rhotic [ɚ]/[ɜ˞]
# included, counts as unrounded.
_ROUNDED: Final[frozenset[str]] = frozenset("yʉuʏʊøɵoœɞɔɶɒ")

# Rough rendered size of a label at _FONT_SIZE bold, for the collision test.
_CHAR_PX: Final[float] = 7.0
_LINE_PX: Final[float] = 13.0
# Fraction of a label's box two labels must overlap by to count as colliding.
# Merely touching labels stay apart; a full box chains groups too readily.
_OVERLAP: Final[float] = 0.75
# Gap between a pair's dot and its flanking label.
_GAP_PX: Final[int] = 5


def _symbol(label: str) -> str:
    return label.strip("[]")


def _is_rounded(label: str) -> bool:
    return _symbol(label)[0] in _ROUNDED


def _span(values: list[float]) -> float:
    # Vega includes zero in a quantitative point scale by default.
    return (max(*values, 0.0) - min(*values, 0.0)) or 1.0


def _clusters(xs: list[float], ys: list[float], widths: list[float]) -> list[list[int]]:
    """Group labels whose boxes overlap, transitively (union-find)."""
    parent: list[int] = list(range(len(xs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if (
                abs(xs[i] - xs[j]) < _OVERLAP * (widths[i] + widths[j]) / 2
                and abs(ys[i] - ys[j]) < _OVERLAP * _LINE_PX
            ):
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(len(xs)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _joined(members: list[int], labels: list[str]) -> str:
    return "[" + " ".join(_symbol(labels[i]) for i in members) + "]"


def _split(
    group: list[int], xs: list[float], labels: list[str]
) -> tuple[list[int], list[int]]:
    """A group's (unrounded, rounded) members, each in screen order."""
    ordered: list[int] = sorted(group, key=lambda i: xs[i])
    return (
        [i for i in ordered if not _is_rounded(labels[i])],
        [i for i in ordered if _is_rounded(labels[i])],
    )


def _box(
    group: list[int], xs: list[float], ys: list[float], labels: list[str]
) -> tuple[float, float, float, float]:
    """Screen footprint (x0, x1, y0, y1) of a label, or of a group's dots and labels."""
    gx: list[float] = [xs[i] for i in group]
    gy: list[float] = [ys[i] for i in group]
    if len(group) == 1:
        half: float = _CHAR_PX * len(labels[group[0]]) / 2
        x0, x1 = gx[0] - half, gx[0] + half
    else:
        unrounded, rounded = _split(group, xs, labels)
        x0 = min(gx) - (
            _GAP_PX + _CHAR_PX * len(_joined(unrounded, labels)) if unrounded else 0
        )
        x1 = max(gx) + (
            _GAP_PX + _CHAR_PX * len(_joined(rounded, labels)) if rounded else 0
        )
    return x0, x1, min(gy) - _LINE_PX / 2, max(gy) + _LINE_PX / 2


def _settle(
    groups: list[list[int]], xs: list[float], ys: list[float], labels: list[str]
) -> list[list[int]]:
    """Merge groups until no two groups' footprints overlap.

    Flanking a group's dots with its labels widens it, so it can run into a
    neighbouring group that was clear of its centred labels. Lone labels are
    never pulled in: in a compressed plot that chains whole rows together.
    """
    groups = [list(g) for g in groups]
    merged: bool = True
    while merged:
        merged = False
        for a, b in combinations(range(len(groups)), 2):
            if len(groups[a]) == 1 or len(groups[b]) == 1:
                continue
            ax0, ax1, ay0, ay1 = _box(groups[a], xs, ys, labels)
            bx0, bx1, by0, by1 = _box(groups[b], xs, ys, labels)
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                groups[a].extend(groups.pop(b))
                merged = True
                break
    return groups


def place_labels(
    std: pl.DataFrame,
    x_col: str,
    y_col: str,
    *,
    extent: pl.DataFrame,
    x_reverse: bool,
    width: float,
    height: float,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split the reference vowels into (single, dots, left, right) frames.

    `single` holds labels drawn centred on their point as before; `dots` the
    true positions of every vowel in a colliding group; `left` / `right` one
    joined label per group for its unrounded / rounded members, anchored at
    the group's outermost dot on that side. `extent` is every value the
    plot's axes must cover, to estimate the pixel scale.
    """
    labels: list[str] = std["label"].to_list()
    xv: list[float] = std[x_col].to_list()
    yv: list[float] = std[y_col].to_list()

    x_px: float = width / _span([*extent[x_col].to_list(), *xv])
    y_px: float = height / _span([*extent[y_col].to_list(), *yv])
    sign: float = -1.0 if x_reverse else 1.0
    # Screen x grows rightward; only differences matter for y.
    xs: list[float] = [sign * v * x_px for v in xv]
    ys: list[float] = [v * y_px for v in yv]
    widths: list[float] = [_CHAR_PX * len(lb) for lb in labels]

    single: list[int] = []
    dots: list[int] = []
    left: list[dict[str, float | str]] = []
    right: list[dict[str, float | str]] = []
    for group in _settle(_clusters(xs, ys, widths), xs, ys, labels):
        if len(group) == 1:
            single.extend(group)
            continue
        dots.extend(group)
        unrounded, rounded = _split(group, xs, labels)
        ordered: list[int] = sorted(group, key=lambda i: xs[i])
        for side, members, anchor in (
            (left, unrounded, ordered[0]),
            (right, rounded, ordered[-1]),
        ):
            if not members:
                continue
            side.append({
                x_col: xv[anchor],
                y_col: sum(yv[i] for i in members) / len(members),
                "label": _joined(members, labels),
            })

    schema: dict[str, type[pl.DataType]] = {
        x_col: pl.Float64,
        y_col: pl.Float64,
        "label": pl.String,
    }
    cols: list[str] = [x_col, y_col, "label"]
    return (
        std[single].select(cols),
        std[dots].select(cols),
        pl.DataFrame(left, schema=schema),
        pl.DataFrame(right, schema=schema),
    )


def reference_layers(
    std: pl.DataFrame,
    x: alt.X,
    y: alt.Y,
    x_col: str,
    y_col: str,
    *,
    extent: pl.DataFrame,
    x_reverse: bool,
    width: float,
    height: float,
    split_rounding: bool,
) -> list[alt.Chart]:
    """Grey IPA reference labels, with colliding vowels drawn as flanked dots.

    `split_rounding` only makes sense when rounding is not one of the plot's
    axes: with Roundness on an axis, overlaps come from the dimension projected
    away instead, and every label is drawn centred as before.
    """

    def text(
        df: pl.DataFrame, align: Literal["left", "center", "right"], dx: int
    ) -> alt.Chart:
        return (
            alt
            .Chart(df)
            .mark_text(
                color=_COLOR, fontSize=_FONT_SIZE, fontWeight="bold", align=align, dx=dx
            )
            .encode(x=x, y=y, text="label:N")
        )

    if not split_rounding:
        return [text(std.select(x_col, y_col, "label"), "center", 0)]
    single, dots, left, right = place_labels(
        std,
        x_col,
        y_col,
        extent=extent,
        x_reverse=x_reverse,
        width=width,
        height=height,
    )

    layers: list[alt.Chart] = [text(single, "center", 0)]
    if not dots.is_empty():
        layers.extend((
            alt
            .Chart(dots)
            .mark_circle(color=_COLOR, size=14, opacity=1)
            .encode(x=x, y=y),
            text(left, "right", -_GAP_PX),
            text(right, "left", _GAP_PX),
        ))
    return layers
