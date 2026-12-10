"""Экспорт параметров, чисел и рисунков одного завершённого эксперимента."""
import csv
import hashlib
import io
import json
import math
import os
import platform
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import matplotlib
import numpy as np
import scipy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from experiments import Settings, make_plan, summary_row
from research_plots import FIRST, render


FORMAT = "web-study/1"


@contextmanager
def output_file(path):
    path = Path(path)
    with NamedTemporaryFile(prefix=".experiment-", dir=path.parent, suffix=path.suffix, delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def csv_bytes(headers, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=";")
    writer.writerow(headers)

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return format(value, ".16g").replace(".", ",") if math.isfinite(value) else ""
        return "" if value is None else value

    for row in rows:
        writer.writerow([cell(v) for v in row])
    return stream.getvalue().encode("utf-8-sig")


def publication_figure(study, view, index, frame=None):
    fig = Figure(figsize=(8.8, 4.35), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    render(fig, study, view, index, frame=frame)
    return fig


def save_figure(path, study, view, index, frame=None):
    with output_file(path) as destination, matplotlib.rc_context({"pdf.fonttype":42, "svg.fonttype":"none"}):
        fig = publication_figure(study, view, index, frame)
        fig.savefig(destination, dpi=350, facecolor="white")
        fig.clear()


def settings_from_file(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as package:
            item = package.getinfo("settings.json")
            if item.file_size > 2_000_000:
                raise ValueError("Файл настроек слишком велик.")
            payload = json.loads(package.read(item))
    else:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("Выберите settings.json или ZIP, сохранённый в исследовательском режиме.")
    options = payload["settings"].copy()
    if set(options) != {f.name for f in fields(Settings)}:
        raise ValueError("Неполный набор параметров эксперимента.")
    for key in ("radii", "times", "profiles", "speeds", "meshes"):
        options[key] = tuple(options[key])
    p = Settings(**options)
    make_plan(p)
    return p


def export_bundle(path, study, current_view, selected, frame=None):
    plan = study.plan
    package_views = [(name, plan.selected) for name in FIRST[plan.settings.mode]]
    selected_dependent = current_view in ("exact","algorithm","residual","dynamics","fields","slices","surface","frame")
    if current_view == "profiles":
        selected_dependent = "profiles" not in plan.groups
    if current_view not in FIRST[plan.settings.mode] or (selected_dependent and selected != plan.selected):
        package_views.append((current_view, selected))
    base = Path(__file__).resolve().parent
    hashes = {name:hashlib.sha256((base/name).read_bytes()).hexdigest()
              for name in ("main.py", "experiments.py", "research_plots.py", "exports.py", "workbench.py")}
    manifest = dict(format=FORMAT, settings=asdict(plan.settings), groups_zero_based=plan.groups,
                    selected_case_zero_based=selected, figure_cases_zero_based=package_views,
                    selected_frame_zero_based=frame if current_view == "frame" else None,
                    versions={"Python":platform.python_version(), "NumPy":np.__version__,
                              "SciPy":scipy.__version__, "Matplotlib":matplotlib.__version__},
                    sha256=hashes, mesh="0 <= s <= length; 0 <= t <= T; both endpoints included",
                    reduction="100 * (1 - J_final / J_free), undefined when J_free = 0",
                    norm="trapezoidal L2 weights", statuses="converged, iteration_limit, line_search_failed, reference",
                    case_files=[f"fields/case_{i+1:03d}.npz" for i in range(len(study.records))])
    rows = [summary_row(study, r) for r in study.records]
    keys = list(rows[0])
    with output_file(path) as temporary, ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        archive.writestr("settings.json", json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
        archive.writestr("results.csv", csv_bytes(["case"]+keys, ([i+1]+[r[k] for k in keys] for i,r in enumerate(rows))))
        keys = list(study.records[0].profiles)
        keys.remove("s")
        archive.writestr("profiles.csv", csv_bytes(["case", "s"]+keys,
            ([i+1, s]+[r.profiles[key][j] for key in keys]
             for i, r in enumerate(study.records) for j, s in enumerate(r.profiles["s"]))))
        if plan.settings.mode != "exact":
            archive.writestr("iterations.csv", csv_bytes(["case", "k", "J", "projection_residual", "threshold", "accepted_alpha"],
                ([i+1, k, cost, r.residuals[k], r.metrics["threshold"], r.alphas[k-1] if k else None]
                 for i,r in enumerate(study.records) for k,cost in enumerate(r.history))))
        for i, name in enumerate(manifest["case_files"]):
            archive.write(study.path(i), name, compress_type=ZIP_STORED)
        buffer = io.BytesIO()
        with matplotlib.rc_context({"pdf.fonttype":42}), PdfPages(buffer, metadata={"Title":"Исследование движущегося полотна"}) as pdf:
            for view, index in package_views:
                fig = publication_figure(study, view, index, frame if view=="frame" else None)
                pdf.savefig(fig, dpi=300)
                fig.clear()
        archive.writestr("figures.pdf", buffer.getvalue())
