"""
Quality-control report of a pipeline: one HTML file with the verdict, the history, an animation, all checks, figures and settings.

The page is made from the records of the run (see :class:`manta.pipeline.StepRecord`), the figures that the steps offer and
the scenes of :meth:`manta.pipeline.PipelineRun.animation`. It knows nothing about single steps, so the reports of other
pipelines need no changes here. The file contains everything it needs, also its font, and makes no network requests.
"""
from __future__ import annotations

import base64
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from matplotlib import font_manager

from ...plotting import DOUBLE, SINGLE, Figure, Theme, get_plot_backend, get_theme, set_theme
from ...plotting.parameters import _format
from .._usage import usage_curves

__all__ = ["write_report"]

_ASSETS = Path(__file__).parent / "assets"
_FONT = _ASSETS / "inter.ttf"                          # Inter for Latin and Greek, weights 400 to 700; see inter-license.txt
_FIGURES = dict(font_family=("Inter", *Theme().font_family), primary="#1A5FA3", accent="#949494")       # blue and gray curves


@contextmanager
def figure_theme():
    """
    Theme of the figures in a report: the font of the page, and blue and gray curves.

    Values that the user changed with :func:`manta.plotting.set_theme` are kept. The former theme is active again afterwards.
    """
    given, default, fonts = get_theme(), Theme(), font_manager.fontManager
    added = []
    if not any(font.name == "Inter" for font in fonts.ttflist):                             # the layout is measured with the font of the page
        fonts.addfont(_FONT)
        regular = next(font for font in fonts.ttflist if font.name == "Inter")
        fonts.ttflist.append(replace(regular, weight=700))                                  # the file holds all weights, Matplotlib sees one
        added = [font for font in fonts.ttflist if font.name == "Inter"]
    try:
        yield set_theme(**{name: value for name, value in _FIGURES.items() if getattr(given, name) == getattr(default, name)})
    finally:
        set_theme(given)
        for font in added:
            fonts.ttflist.remove(font)


def _text(value: Any) -> str:
    """Printable value of a setting."""
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, dict):
        return ", ".join(f"{key}={_text(entry)}" for key, entry in value.items()) or "none"
    return _format(value)


def _embed(text: str) -> str:
    """JSON that can stand inside a script element: no tag can end it early."""
    return text.replace("<", "\\u003c")


def _icon(name: str) -> str | None:
    """Picture of a step for the overview, an SVG named after the step; None if there is none."""
    path = _ASSETS / "icons" / f"{name}.svg"
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _record(record, figures: list[dict[str, Any]]) -> dict[str, Any]:
    """Content of one step for the page."""
    return dict(
        icon=_icon(record.name), name=record.name, title=record.title, explanation=record.explanation, outcome=record.outcome, seconds=record.seconds, parts=list(record.parts),
        figures=figures,
        checks=[vars(check) for check in record.checks],
        stages=[dict(title=stage.title, kind=stage.kind, explanation=stage.explanation, options=[vars(option) for option in stage.options])
                for stage in record.stages],
        tables=[dict(title=table.title, explanation=table.explanation, columns=list(table.columns),
                     rows=[[str(cell) for cell in row] for row in table.rows])
                for table in record.tables],
        decisions=[dict(setting=decision.setting, value=_text(decision.value), default=_text(decision.default), origin=decision.origin,
                        reason=decision.reason)
                   for decision in record.decisions])


def write_report(run, path: str | Path, max_points: int | None = 20_000) -> Path:
    """
    Write the report of a run.

    Parameters
    ----------
    run : PipelineRun
        Finished run.
    path : str or Path
        File to write; its folder is created if needed.
    max_points : int, optional
        Largest number of cells per section in a map; None shows all of them.

    Returns
    -------
    Path
        The written file.

    Raises
    ------
    ImportError
        If Plotly is not installed.
    """
    renderer = get_plot_backend("plotly")
    from plotly.offline import get_plotlyjs

    scripts, records = [], []
    with figure_theme():
        for step, record in zip(run.steps, run.records):
            figures = []
            for exhibit in step.exhibits(run.state, max_points):
                figure, _ = Figure(exhibit.build(), width=DOUBLE if exhibit.wide else SINGLE).render(renderer)
                name = f"figure-{len(scripts)}"
                scripts.append(f'<script type="application/json" id="{name}">{_embed(figure.to_json())}</script>')
                figures.append(dict(id=name, title=exhibit.title, explanation=exhibit.explanation, width=figure.layout.width,
                                    height=figure.layout.height))
            records.append(_record(record, figures))
    content = dict(title=run.title, verdict=run.verdict, reasons=run.reasons, highlights=run.highlights, seconds=run.seconds, records=records, icon=_icon("result"), usage=usage_curves(run.records),
                   provenance=run.provenance(),
                   environment=run.environment, animation=run.animation())

    page = (_ASSETS / "page.html").read_text(encoding="utf-8")
    parts = {
        "logo": "data:image/png;base64," + base64.b64encode((_ASSETS / "logo.png").read_bytes()).decode(),
        "font": "data:font/ttf;base64," + base64.b64encode(_FONT.read_bytes()).decode(),
        "style": (_ASSETS / "style.css").read_text(encoding="utf-8"),
        "content": _embed(json.dumps(content, ensure_ascii=False, allow_nan=False)),
        "figures": "\n".join(scripts),
        "plotly": get_plotlyjs(),
        "player": (_ASSETS / "player.js").read_text(encoding="utf-8"),
        "export": (_ASSETS / "export.js").read_text(encoding="utf-8"),
        "report": (_ASSETS / "report.js").read_text(encoding="utf-8"),
    }
    pieces = page.split("%%")                                                               # text, name, text, name, ..., text
    pieces[1::2] = [parts[name] for name in pieces[1::2]]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(pieces), encoding="utf-8")
    return path
