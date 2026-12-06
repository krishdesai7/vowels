import re
from typing import TYPE_CHECKING

import altair as alt
import polars as pl

from ..aggregate import GLIDE_DIPH, GLIDE_RHOTIC, load_points
from ..paths import session_dir, standards_file
from ..schema import GROUPS, Dialect, Wells
from .ellipse import precompute_ellipse

if TYPE_CHECKING:
    from pathlib import Path

_DIPH_NAMES: frozenset[str] = frozenset(s for s in GROUPS.get("Diphthongs", []))

# Arrows come in two kinds, each behind its own toggle: a gliding nucleus
# (showDiph) and, in a rhotic dialect, a vowel moving into its rhotic
# (showRhotic), drawn dashed. See aggregate.is_rhotic_glide.
GLIDE_ON: str = f'(datum.glide === "{GLIDE_RHOTIC}" ? showRhotic : showDiph)'
_DASHED: list[int] = [6, 4]
_SOLID: list[int] = [1, 0]


def glide_dash(width_scale: float = 1.0) -> dict[str, object]:
    """strokeDash encoding: dashed for rhotic arrows, solid for diphthongs."""
    return {
        "condition": {
            "test": f'datum.glide === "{GLIDE_RHOTIC}"',
            "value": [d * width_scale for d in _DASHED],
        },
        "value": _SOLID,
    }


def has_glide(lf: pl.LazyFrame, glide: str) -> bool:
    return not lf.filter(pl.col("glide") == glide).limit(1).collect().is_empty()


def domain_anchor(
    frames: list[pl.LazyFrame], x: alt.X, y: alt.Y, cols: list[str]
) -> alt.Chart:
    """Invisible, tooltip-less layer holding every toggleable mark's position.

    Toggles hide marks by filtering them out (an opacity-0 mark still answers
    hover with its tooltip), which would otherwise shrink the shared scale
    domains to whatever is left visible. This layer keeps the axes fixed.
    """
    data: pl.DataFrame = pl.concat([f.select(cols) for f in frames]).collect()
    return alt.Chart(data).mark_point(opacity=0).encode(x=x, y=y)


def _text_color(hex_color: str) -> str:
    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
    return "#333" if (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.55 else "white"


def build_chart(lf: pl.LazyFrame, session: str) -> alt.LayerChart | alt.FacetChart:
    is_diph: pl.Expr = pl.col("label").str.contains(":")
    mono_lf: pl.LazyFrame = lf.filter(~is_diph)
    diph_lf: pl.LazyFrame = lf.filter(is_diph)
    has_diph: bool = not diph_lf.limit(1).collect().is_empty()

    all_sets: list[str] = sorted(lf.select("set").unique().collect()["set"].to_list())
    color_scale: alt.Scale = alt.Scale(
        domain=all_sets,
        range=[Wells[s].color for s in all_sets],
    )

    # Granularity / type toggles
    words_param: alt.Parameter = alt.param(name="showWords", value=True)
    means_param: alt.Parameter = alt.param(name="showMeans", value=True)
    mono_param: alt.Parameter = alt.param(name="showMono", value=True)
    diph_param: alt.Parameter = alt.param(name="showDiph", value=True)
    rhotic_param: alt.Parameter = alt.param(name="showRhotic", value=True)

    # One boolean param per lexical set, toggled by injected set buttons
    set_params: dict[str, alt.Parameter] = {
        s: alt.param(name=f"show_{s}", value=True) for s in all_sets
    }

    # Each clause passes (true) for non-matching rows and gates on the param for matches
    sets: str = " && ".join(
        f'(datum.set === "{s}" ? show_{s} : true)' for s in all_sets
    )

    mono_vis: str = f"showWords && showMono && ({sets})"
    means_vis: str = f"showMeans && showMono && ({sets})"
    ellipse_vis: str = f"showMono && ({sets})"
    diph_vis: str = f"showWords && {GLIDE_ON} && ({sets})"
    diph_means_vis: str = f"showMeans && {GLIDE_ON} && ({sets})"

    # Layer 1: IPA reference text
    std_df: pl.DataFrame = pl.read_parquet(standards_file).drop_nulls(
        subset=["F1", "F2"]
    )
    ref_layer: alt.Chart = (
        alt
        .Chart(std_df)
        .mark_text(color="#c0c0c0", fontSize=11, fontWeight="bold")
        .encode(
            x=alt.X("F2:Q", scale=alt.Scale(reverse=True), title="F2 (Hz)"),
            y=alt.Y("F1:Q", scale=alt.Scale(reverse=True), title="F1 (Hz)"),
            text="label:N",
        )
    )

    # Layer 2: Confidence ellipses (monophthongs only)
    ellipse_records: list[dict] = []
    for s in sorted(mono_lf.select("set").unique().collect()["set"].to_list()):
        subset: pl.DataFrame = mono_lf.filter(pl.col("set") == s).collect()
        if subset.height < 3:
            continue
        pts: list[dict] | None = precompute_ellipse(
            subset["F2"].to_numpy(), subset["F1"].to_numpy()
        )
        if pts:
            for k, pt in enumerate(pts):
                ellipse_records.append({
                    "set": s,
                    "F2": pt["F2"],
                    "F1": pt["F1"],
                    "idx": k,
                })

    layers: list[alt.Chart] = [
        domain_anchor(
            [
                lf,
                pl.LazyFrame(
                    ellipse_records, schema={"F2": pl.Float64, "F1": pl.Float64}
                ),
            ],
            alt.X("F2:Q", scale=alt.Scale(reverse=True)),
            alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
            ["F2", "F1"],
        ),
        ref_layer,
    ]

    if ellipse_records:
        layers.append(
            alt
            .Chart(pl.DataFrame(ellipse_records))
            .mark_line(filled=True, fillOpacity=0.12, strokeWidth=1.5, opacity=0.7)
            .transform_filter(ellipse_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
                detail="set:N",
                order=alt.Order("idx:O"),
            )
        )

    layers.extend((
        # Layer 3: Monophthong tokens
        alt
        .Chart(mono_lf.collect())
        .mark_circle(size=60, stroke="white", strokeWidth=0.5, opacity=0.85)
        .transform_filter(mono_vis)
        .encode(
            x=alt.X("F2:Q", scale=alt.Scale(reverse=True), title="F2 (Hz)"),
            y=alt.Y("F1:Q", scale=alt.Scale(reverse=True), title="F1 (Hz)"),
            color=alt.Color(
                "set:N", scale=color_scale, legend=alt.Legend(title="Lexical set")
            ),
            tooltip=[
                alt.Tooltip("word:N", title="Word"),
                alt.Tooltip("set:N", title="Set"),
                alt.Tooltip("F1:Q", title="F1 (Hz)", format=".0f"),
                alt.Tooltip("F2:Q", title="F2 (Hz)", format=".0f"),
                alt.Tooltip("F3:Q", title="F3 (Hz)", format=".0f"),
            ],
        ),
        # Layer 4: Per-set means (monophthongs only)
        alt
        .Chart(
            mono_lf.group_by("set").agg(pl.col.F1.mean(), pl.col.F2.mean()).collect()
        )
        .mark_point(
            shape="diamond",
            size=200,
            filled=True,
            stroke="white",
            strokeWidth=1.5,
            opacity=1.0,
        )
        .transform_filter(means_vis)
        .encode(
            x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
            y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
            color=alt.Color("set:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("set:N", title="Set"),
                alt.Tooltip("F1:Q", title="F1 mean (Hz)", format=".0f"),
                alt.Tooltip("F2:Q", title="F2 mean (Hz)", format=".0f"),
            ],
        ),
    ))

    # Layers 5+: Diphthong tokens and mean trajectories with directional arrows
    if has_diph:
        diph_lf = diph_lf.with_columns(
            pl.col("label").str.split(":").list.first().alias("token"),
            pl
            .col("label")
            .str.split(":")
            .list.last()
            .cast(pl.Int32)
            .alias("point_num"),
        )
        diph_means_lf: pl.LazyFrame = (
            diph_lf
            .group_by(["set", "glide", "point_num"])
            .agg(pl.col.F1.mean(), pl.col.F2.mean())
            .sort(["set", "point_num"])
        )

        # Axis spans for normalising arrowhead angles into screen space.
        # x=F2 reversed → screen moves left as F2 rises; y=F1 reversed → same.
        # Chart pixel dims (650×550) are folded in so angles are visually correct.
        f2_min, f2_max, f1_min, f1_max = (
            mono_lf
            .select(
                pl.col("F2").min().alias("f2_min"),
                pl.col("F2").max().alias("f2_max"),
                pl.col("F1").min().alias("f1_min"),
                pl.col("F1").max().alias("f1_max"),
            )
            .collect()
            .row(0)
        )
        f2_rng: float = (f2_max - f2_min) or 1.0
        f1_rng: float = (f1_max - f1_min) or 1.0
        chart_w, chart_h = 650.0, 550.0

        def _angle_expr() -> pl.Expr:
            return (
                pl
                .arctan2(
                    -(pl.col("F2") - pl.col("F2_s")) / f2_rng * chart_w,
                    -(pl.col("F1") - pl.col("F1_s")) / f1_rng * chart_h,
                )
                .degrees()
                .alias("angle")
            )

        pt1_t: pl.LazyFrame = (
            diph_lf
            .filter(pl.col("point_num") == 1)
            .select("token", "set", "F1", "F2")
            .rename({"F1": "F1_s", "F2": "F2_s"})
        )
        pt2_t: pl.LazyFrame = diph_lf.filter(pl.col("point_num") == 2).select(
            "token", "set", "glide", "F1", "F2", "word"
        )
        tok_arr: pl.LazyFrame = pt2_t.join(pt1_t, on=["token", "set"]).with_columns(
            _angle_expr()
        )

        pt1_m: pl.LazyFrame = (
            diph_means_lf
            .filter(pl.col("point_num") == 1)
            .select(["set", "F1", "F2"])
            .rename({"F1": "F1_s", "F2": "F2_s"})
        )
        pt2_m: pl.LazyFrame = diph_means_lf.filter(pl.col("point_num") == 2).select([
            "set",
            "glide",
            "F1",
            "F2",
        ])
        mean_arr: pl.LazyFrame = pt2_m.join(pt1_m, on="set").with_columns(_angle_expr())

        ang_scale: alt.Scale = alt.Scale(domain=[-180, 180], range=[-180, 180])

        layers.extend((
            # Token lines
            alt
            .Chart(diph_lf.collect())
            .mark_line(strokeWidth=1.5, opacity=0.4)
            .transform_filter(diph_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
                strokeDash=glide_dash(),
                detail="token:N",
                order=alt.Order("point_num:O"),
            ),
            # Start dots at point 1
            alt
            .Chart(diph_lf.filter(pl.col("point_num") == 1).collect())
            .mark_point(shape="circle", size=25, filled=True, opacity=0.5)
            .transform_filter(diph_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
            ),
            # Arrowhead triangles at point 2
            alt
            .Chart(tok_arr.collect())
            .mark_point(shape="triangle", size=60, filled=True, opacity=0.7)
            .transform_filter(diph_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
                angle=alt.Angle("angle:Q", scale=ang_scale),
                tooltip=[
                    alt.Tooltip("word:N", title="Word"),
                    alt.Tooltip("set:N", title="Set"),
                    alt.Tooltip("F1:Q", title="F1 (Hz)", format=".0f"),
                    alt.Tooltip("F2:Q", title="F2 (Hz)", format=".0f"),
                ],
            ),
            # Mean line
            alt
            .Chart(diph_means_lf.collect())
            .mark_line(strokeWidth=5, opacity=0.9)
            .transform_filter(diph_means_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
                strokeDash=glide_dash(2.0),
                detail="set:N",
                order=alt.Order("point_num:O"),
            ),
            # Mean arrowhead at point 2
            alt
            .Chart(mean_arr.collect())
            .mark_point(
                shape="triangle",
                size=250,
                filled=True,
                stroke="white",
                strokeWidth=1.5,
                opacity=1.0,
            )
            .transform_filter(diph_means_vis)
            .encode(
                x=alt.X("F2:Q", scale=alt.Scale(reverse=True)),
                y=alt.Y("F1:Q", scale=alt.Scale(reverse=True)),
                color=alt.Color("set:N", scale=color_scale, legend=None),
                angle=alt.Angle("angle:Q", scale=ang_scale),
                tooltip=[
                    alt.Tooltip("set:N", title="Set"),
                    alt.Tooltip("F1:Q", title="F1 mean (Hz)", format=".0f"),
                    alt.Tooltip("F2:Q", title="F2 mean (Hz)", format=".0f"),
                ],
            ),
        ))

    return (
        alt
        .layer(*layers)
        .add_params(
            words_param,
            means_param,
            mono_param,
            diph_param,
            rhotic_param,
            *set_params.values(),
        )
        .resolve_scale(x="shared", y="shared")
        .properties(width=650, height=550, title=f"Vowel Space — {session}")
        .configure_view(strokeWidth=0)
    )


def _inject_controls(
    html: str, *, has_diph: bool, has_rhotic: bool, set_colors: dict[str, str]
) -> str:
    def btn(sig: str, label: str) -> str:
        return f'<button class="vt-btn active" data-signal="{sig}">{label}</button>'

    def set_btn(name: str, color: str) -> str:
        tc: str = _text_color(color)
        return (
            f'<button class="vt-set-btn active" data-signal="show_{name}" '
            f'style="background:{color};color:{tc}">{name}</button>'
        )

    display_html: str = btn("showWords", "Words") + btn("showMeans", "Set averages")
    type_html: str = btn("showMono", "Monophthongs")
    if has_diph:
        type_html += btn("showDiph", "Diphthongs")
    if has_rhotic:
        type_html += btn("showRhotic", "R-coloured")

    groups_with_data: list[tuple[str, str]] = [
        (
            grp_name,
            "".join(set_btn(s, set_colors[s]) for s in grp_sets if s in set_colors),
        )
        for grp_name, grp_sets in GROUPS.items()
    ]
    groups_with_data = [(g, b) for g, b in groups_with_data if b]
    mid: int = (len(groups_with_data) + 1) // 2
    col1_html: str = "".join(
        f'<div class="vt-group-hdr">{g}</div>{b}' for g, b in groups_with_data[:mid]
    )
    col2_html: str = "".join(
        f'<div class="vt-group-hdr">{g}</div>{b}' for g, b in groups_with_data[mid:]
    )
    set_grid: str = (
        '<div class="vt-set-cols">'
        '<div class="vt-set-col">' + col1_html + "</div>"
        '<div class="vt-set-col">' + col2_html + "</div>"
        "</div>"
    )

    sidebar: str = (
        '<div id="vt-controls">'
        '<div class="vt-section">'
        '<div class="vt-label">Display</div>' + display_html + "</div>"
        '<div class="vt-section">'
        '<div class="vt-label">Type</div>' + type_html + "</div>"
        '<div class="vt-section">'
        '<div class="vt-label">Lexical sets</div>'
        '<button class="vt-btn active" id="vt-all-btn">All</button>'
        + set_grid
        + "</div>"
        "</div>"
    )

    css: str = (
        "<style>"
        "#vt-controls{"
        "width:185px;flex-shrink:0;font-family:sans-serif;"
        "}"
        ".vt-section{margin-bottom:14px;}"
        ".vt-label{"
        "font-size:10px;font-weight:bold;color:#aaa;"
        "text-transform:uppercase;letter-spacing:.06em;margin-bottom:5px;"
        "}"
        ".vt-btn{"
        "display:block;width:100%;padding:6px 8px;margin-bottom:4px;"
        "border:none;border-radius:6px;font-size:13px;font-weight:bold;"
        "cursor:pointer;background:#2c7bb6;color:white;"
        "text-align:center;box-sizing:border-box;"
        "transition:background .15s,color .15s;"
        "}"
        ".vt-btn:not(.active){background:#c8d8e8;color:#5a7a99;}"
        ".vt-set-cols{display:flex;gap:4px;}"
        ".vt-set-col{flex:1;display:flex;flex-direction:column;gap:4px;}"
        ".vt-group-hdr{font-size:8px;color:#bbb;text-transform:uppercase;"
        "letter-spacing:.04em;margin-top:6px;margin-bottom:1px;}"
        ".vt-set-col>:first-child.vt-group-hdr{margin-top:0;}"
        ".vt-set-btn{"
        "padding:4px 2px;border:none;border-radius:4px;font-size:11px;"
        "font-weight:bold;cursor:pointer;text-align:center;"
        "transition:opacity .15s;"
        "}"
        ".vt-set-btn:not(.active){opacity:0.25;}"
        "</style>"
    )

    js: str = (
        "<script>"
        "function setupToggles(view){"
        "document.querySelectorAll('.vt-btn').forEach(function(btn){"
        "btn.addEventListener('click',function(){"
        "var sig=this.dataset.signal;"
        "if(!sig)return;"
        "var active=this.classList.toggle('active');"
        "view.signal(sig,active).run();"
        "});"
        "});"
        "var allBtn=document.getElementById('vt-all-btn');"
        "function syncAllBtn(){"
        "var setBtns=document.querySelectorAll('.vt-set-btn');"
        "var allOn=Array.from(setBtns)"
        ".every(function(b){return b.classList.contains('active');});"
        "allBtn.classList.toggle('active',allOn);"
        "}"
        "allBtn.addEventListener('click',function(){"
        "var setBtns=document.querySelectorAll('.vt-set-btn');"
        "var allOn=Array.from(setBtns)"
        ".every(function(b){return b.classList.contains('active');});"
        "var next=!allOn;"
        "this.classList.toggle('active',next);"
        "setBtns.forEach(function(btn){"
        "btn.classList.toggle('active',next);"
        "view.signal(btn.dataset.signal,next).run();"
        "});"
        "});"
        "document.querySelectorAll('.vt-set-btn').forEach(function(btn){"
        "btn.addEventListener('click',function(){"
        "var active=this.classList.toggle('active');"
        "view.signal(this.dataset.signal,active).run();"
        "syncAllBtn();"
        "});"
        "});"
        "}"
        "</script>"
    )

    html = re.sub(
        r"(vegaEmbed\(\"#vis\"[^)]*\))\s*\n(\s*\.catch)",
        r"\1\n        .then(function(result){setupToggles(result.view);})\n\2",
        html,
        count=1,
    )
    html = html.replace("</head>", css + js + "</head>", 1)

    return re.sub(
        r'(<div id="vis"></div>)',
        '<div style="display:flex;align-items:flex-start;gap:20px;padding:12px">'
        + sidebar
        + r"\1</div>",
        html,
        count=1,
    )


def save_chart(session: str, dialect: Dialect) -> None:
    lf: pl.LazyFrame = load_points(session, dialect)
    has_diph: bool = has_glide(lf, GLIDE_DIPH)
    has_rhotic: bool = has_glide(lf, GLIDE_RHOTIC)
    all_sets: list[str] = sorted(lf.select("set").unique().collect()["set"].to_list())
    set_colors: dict[str, str] = {s: Wells[s].color for s in all_sets}

    out_path: Path = session_dir(session) / f"{session}_vowel_space.html"
    html: str = build_chart(lf, session).to_html()
    html = _inject_controls(
        html, has_diph=has_diph, has_rhotic=has_rhotic, set_colors=set_colors
    )
    out_path.write_text(html)
