"""Графики для окна программы и для экспорта в публикацию."""
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

from experiments import STATUSES, spatial_norm


BLUE, ORANGE, INK, TEAL = "#146386", "#ae5126", "#253d4a", "#267563"
COLORS = (ORANGE, BLUE, TEAL, "#746098", "#8e6244", "#334e73", "#926879")
STYLES = ("-.", "-", "--", ":", "-", "--", "-.")
LABELS = {
    "profiles": "Конечное отклонение и скорость",
    "parameters": "Влияние R и T на функционал",
    "algorithm": "Нагрузка и ход минимизации",
    "radius": "Функционал и норма нагрузки по R",
    "time": "Функционал и норма нагрузки по T",
    "speed": "Функционал и норма нагрузки по v₀",
    "histories": "Сравнение итераций в серии",
    "mesh": "Чувствительность к сетке",
    "map": "Карта снижения функционала",
    "exact": "Точный и численный профили",
    "errors": "Ошибки при сгущении сетки",
    "residual": "Проекционная невязка и шаг",
    "dynamics": "Нормы отклонения и скорости во времени",
    "fields": "Поля отклонения и скорости",
    "slices": "Профили в разные моменты времени",
    "surface": "3D · отклонение и нагрузка",
    "frame": "Анимация · движение полотна",
}
FIRST = {"article": ["profiles", "parameters", "algorithm"], "single": ["profiles", "algorithm"],
         "radius": ["radius", "profiles"], "time": ["time"], "speed": ["speed"], "map": ["map"],
         "mesh": ["mesh"], "exact": ["exact", "errors"]}
SERIES_TOOLS = {"article": ["time", "radius", "histories"], "time": ["histories"],
                "radius": ["histories"], "speed": ["histories"], "mesh": ["histories"]}
LOCAL = ["profiles", "algorithm", "residual", "dynamics", "fields", "slices", "surface", "frame"]
ARRAY_VIEWS = {"algorithm", "dynamics", "fields", "slices", "surface", "frame"}


def views(mode):
    extra = [] if mode == "exact" else LOCAL
    return list(dict.fromkeys(FIRST[mode] + SERIES_TOOLS.get(mode, []) + extra))


def number(x, pos=None):
    return f"{x:.5g}".replace(".", ",").replace("-", "−")


def axes_style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b3c2c8")
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    ax.yaxis.set_major_formatter(FuncFormatter(number))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4e7", linewidth=0.6)


def pair(fig, names):
    axes = fig.subplots(1, 2)
    for ax, title in zip(axes, names):
        axes_style(ax)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    return axes


def legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=7.5, frameon=False, ncol=2 if len(handles) > 4 else 1)


def log_if_positive(ax, data):
    finite = np.asarray(data, dtype=float)
    if finite.size and np.all(np.isfinite(finite)) and np.min(finite) > 0 and np.max(finite) > 3*np.min(finite):
        ax.set_yscale("log")


def note(ax, message):
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes,
            color=INK, fontsize=9, wrap=True)


def terminal(fig, records):
    axes = pair(fig, ("а   Конечное отклонение", "б   Конечная скорость"))
    for ax, key, ylabel in zip(axes, ("x", "v"), ("x(s,T)", "∂x/∂t(s,T)")):
        base = records[0].profiles
        xi = base["s"]/base["s"][-1]
        ax.plot(xi, base["free_"+key], color=INK, linestyle="--", lw=1.65, label="Свободное движение")
        for i, rec in enumerate(r for r in records if r.case.R != 0):
            mark = " *" if rec.metrics["status"] != "converged" else ""
            ax.plot(xi, rec.profiles[key], color=COLORS[i % len(COLORS)], ls=STYLES[i % len(STYLES)],
                    lw=1.9, label=f"R = {number(rec.case.R)}{mark}")
        ax.plot(xi, base["target_"+key], color="#6e777c", ls=":", lw=1.15, label="Цель")
        ax.set(xlabel="s / ℓ", ylabel=ylabel, xlim=(0, 1))
    legend(axes[0])


def metric_line(ax, rows, key, metric, label, color=BLUE):
    xs = [getattr(r.case, key) for r in rows]
    ys = np.array([r.metrics.get(metric) for r in rows], dtype=float)
    good = np.array([r.metrics["status"] in ("converged", "reference") for r in rows])
    ax.plot(xs, np.where(good, ys, np.nan), color=color, lw=1.65, marker="o",
            ms=4.5, markerfacecolor="white", label=label)
    invalid = ~good & np.isfinite(ys)
    if invalid.any():
        ax.scatter(np.array(xs)[invalid], ys[invalid], marker="x", c=color, s=32)
    if not np.isfinite(ys).any():
        note(ax, "Доля не определена при J₀ = 0")


def parameters(fig, study):
    axes = pair(fig, ("а   Допустимая нагрузка", "б   Время управления"))
    groups = study.plan.groups
    for ax, group, key, xlabel, color in zip(axes, ("radius", "time"), ("R", "T"),
                                         ("Радиус R", "Конечное время T"), (BLUE, ORANGE)):
        rows = [study.records[i] for i in groups[group]]
        metric_line(ax, rows, key, "reduction_pct", "Снижение", color)
        ax.set(xlabel=xlabel, ylabel="Снижение J, %", ylim=(-3, 104))


def series_metrics(fig, rows, key):
    axes = pair(fig, ("а   Терминальный функционал", "б   Допустимая и достигнутая нормы"))
    xlabel = {"T": "Конечное время T", "R": "Радиус R", "v0": "Скорость полотна v₀"}[key]
    metric_line(axes[0], rows, key, "J_free", "Без нагрузки", INK)
    metric_line(axes[0], rows, key, "J_final", "С управлением")
    metric_line(axes[1], rows, key, "norm_u", "‖u‖")
    axes[1].plot([getattr(r.case, key) for r in rows], [r.case.R for r in rows],
                 ls="--", color=ORANGE, lw=1.4, label="Граница R")
    for ax, ylabel in zip(axes, ("J", "Норма в L²(Q)")):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        legend(ax)


def heat(fig, ax, data, field):
    values = data[field]
    vmax = float(np.max(np.abs(values)))
    # При нулевом поле показываем единственное физическое значение на шкале.
    limit = vmax if vmax > 0 else 1.0
    ax.grid(False)
    mesh = ax.pcolormesh(data["t"], data["s"]/data["s"][-1], values,
                         shading="nearest", cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.025, ticks=[0] if vmax == 0 else None)
    bar.ax.tick_params(labelsize=7.5)
    bar.outline.set_visible(False)
    ax.set(xlabel="Время t", ylabel="s / ℓ", xlim=(0, data["t"][-1]), ylim=(0, 1))


def algorithm(fig, rec, data):
    field, hist = pair(fig, ("а   Распределённая нагрузка u(s,t)", "б   Значения на принятых шагах"))
    heat(fig, field, data, "u")
    values = rec.history
    if values[0] > 0:
        values = values/values[0]*100
        ylabel = "100 Jₖ / J₀, %"
    else:
        ylabel = "Jₖ"
    hist.plot(range(len(values)), values, color=BLUE, lw=1.8)
    hist.plot(len(values)-1, values[-1], "o", color=BLUE, ms=4)
    log_if_positive(hist, values)
    hist.set(xlabel="Принятый шаг k", ylabel=ylabel)


def convergence(fig, rec):
    first, second = pair(fig, ("а   Проекционная невязка", "б   Принятый шаг Армихо"))
    first.plot(range(len(rec.residuals)), rec.residuals, color=BLUE, marker=".", ms=3)
    first.axhline(rec.metrics["threshold"], ls="--", color=ORANGE, label="Порог")
    first.set(xlabel="Номер k", ylabel="‖uₖ − P(uₖ − gₖ)‖")
    log_if_positive(first, np.r_[rec.residuals, rec.metrics["threshold"]])
    legend(first)
    if rec.alphas.size:
        second.plot(np.arange(1, len(rec.alphas)+1), rec.alphas, color=TEAL, marker=".", ms=4)
        log_if_positive(second, rec.alphas)
    else:
        note(second, "Начальный режим удовлетворяет критерию" if rec.metrics["status"] == "converged"
             else "Нет принятых шагов")
    second.set(xlabel="Номер принятого шага", ylabel="α")


def exact_profiles(fig, rec):
    axes = pair(fig, ("а   Конечное отклонение", "б   Конечная скорость"))
    data = rec.profiles
    xi = data["s"]/data["s"][-1]
    for ax, key in zip(axes, ("x", "v")):
        ax.plot(xi, data["exact_"+key], color=INK, ls="--", lw=1.6, label="Точное решение")
        ax.plot(xi, data[key], color=BLUE, lw=1.3, marker="o", fillstyle="none",
                ms=4, markevery=max(1,len(xi)//13), label="Численное решение")
        ax.set(xlabel="s / ℓ", ylabel="x(s,T)" if key == "x" else "∂x/∂t(s,T)")
    legend(axes[0])


def plot_map(fig, records):
    ax = fig.subplots()
    axes_style(ax)
    usable = [r for r in records if r.metrics["status"] == "converged" and r.metrics["reduction_pct"] is not None]
    other = [r for r in records if r.metrics["status"] != "converged"]
    undefined = [r for r in records if r.metrics["status"] == "converged" and r.metrics["reduction_pct"] is None]
    if usable:
        points = ax.scatter([r.case.T for r in usable], [r.case.R for r in usable],
                            c=[r.metrics["reduction_pct"] for r in usable], marker="s", s=110,
                            vmin=0, vmax=100, cmap="viridis")
        fig.colorbar(points, ax=ax, label="Снижение J, %")
    if other:
        ax.scatter([r.case.T for r in other], [r.case.R for r in other], c=ORANGE, marker="x", s=58,
                   label="Точность не достигнута")
    if undefined:
        ax.scatter([r.case.T for r in undefined], [r.case.R for r in undefined], facecolors="none",
                   edgecolors=INK, marker="s", s=70, label="J₀ = 0")
    ax.margins(0.12)
    ax.set(xlabel="Конечное время T", ylabel="Радиус R")
    legend(ax)


def surfaces(fig, data):
    s, t = data["s"], data["t"]
    ts, ss = np.meshgrid(t, s/s[-1])
    for j, (field, title, zlabel) in enumerate((("x", "а   Отклонение", "x(s,t)"),
                                                ("u", "б   Нагрузка", "u(s,t)")),1):
        ax = fig.add_subplot(1, 2, j, projection="3d")
        values = data[field]
        span = float(np.max(np.abs(values))) or 1.0
        ax.plot_surface(ts, ss, values, cmap="RdBu_r", vmin=-span, vmax=span, rcount=48, ccount=60,
                        antialiased=True, linewidth=0, rasterized=True)
        ax.set(xlabel="t", ylabel="s / ℓ", zlabel=zlabel, xlim=(t[0],t[-1]), ylim=(0,1))
        ax.set_box_aspect((1.2,1,0.85), zoom=0.84)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
            axis.labelpad = 1
        ax.tick_params(labelsize=7)
        ax.set_title(title, loc="left", fontsize=10)
        ax.view_init(elev=27, azim=-58)


def motion_frame(fig, data, frame):
    # Постоянные пределы по всем кадрам позволяют сравнивать амплитуды.
    axes = pair(fig, ("а   Отклонение", "б   Скорость"))
    for ax, key, ylabel in zip(axes, ("x","v"), ("x(s,t)","∂x/∂t(s,t)")):
        lo = min(data[key].min(), data["free_"+key].min())
        hi = max(data[key].max(), data["free_"+key].max())
        margin = 0.06*(hi-lo) if hi>lo else 0.1
        xi = data["s"]/data["s"][-1]
        ax.plot(xi, data["free_"+key][:,frame], color=INK, ls="--", label="Без нагрузки")
        ax.plot(xi, data[key][:,frame], color=BLUE, lw=1.8, label="С управлением")
        ax.set(xlabel="s / ℓ", ylabel=ylabel, xlim=(0,1), ylim=(lo-margin,hi+margin))
    legend(axes[0])


def render(fig, study, view, selected, data=None, frame=None):
    fig.clear()
    fig.set_layout_engine("constrained")
    rec = study.records[selected]
    k = rec.case
    groups = study.plan.groups
    p = study.plan.settings
    rows = [rec]
    caption = f"T = {number(k.T)}    ·    v₀ = {number(k.v0)}    ·    {k.nx} × {k.nt}"
    if k.R is not None:
        caption = f"R = {number(k.R)}    ·    " + caption
    if view in ARRAY_VIEWS and data is None:
        data = study.arrays(selected)
    if view == "profiles":
        if "profiles" in groups:
            rows = [study.records[i] for i in groups["profiles"]]
            caption = f"T = {number(p.T)}    ·    v₀ = {number(p.v0)}    ·    {rows[0].case.nx} × {rows[0].case.nt}"
        terminal(fig, rows)
    elif view == "parameters":
        parameters(fig, study)
        rows = [study.records[i] for i in set(groups["time"]+groups["radius"])]
        caption = f"Слева T = {number(p.T)}    ·    справа R = {number(p.time_radius)}    ·    Nx = {p.nx}"
    elif view in ("time", "radius", "speed"):
        key = {"time":"T", "radius":"R", "speed":"v0"}[view]
        rows = [study.records[i] for i in groups[view]]
        first = rows[0].case
        caption = {"time":f"R = {number(first.R)}   ·   v₀ = {number(first.v0)}",
                   "radius":f"T = {number(first.T)}   ·   v₀ = {number(first.v0)}",
                   "speed":f"T = {number(first.T)}   ·   R = {number(first.R)}"}[view]
        series_metrics(fig, rows, key)
    elif view == "histories":
        ax = fig.subplots()
        axes_style(ax)
        group = next(g for g in ("time", "radius", "speed", "mesh") if g in groups)
        prop, label = {"time":("T","T"), "radius":("R","R"), "speed":("v0","v₀"), "mesh":("nx","Nx")}[group]
        rows = [study.records[i] for i in groups[group]]
        for i, r in enumerate(rows):
            star = " *" if r.metrics["status"] != "converged" else ""
            ax.plot(range(len(r.history)), r.history, color=COLORS[i%len(COLORS)], ls=STYLES[i%len(STYLES)],
                    marker="." if len(r.history)==1 else None, label=f"{label} = {number(getattr(r.case, prop))}{star}")
        log_if_positive(ax, np.concatenate([r.history for r in rows]))
        legend(ax)
        ax.set(xlabel="Принятый шаг k", ylabel="Jₖ")
        caption = f"Изменение {label}    ·    начальное управление u = 0"
        if group == "time":
            caption += f"    ·    R = {number(rows[0].case.R)}"
    elif view == "algorithm":
        algorithm(fig, rec, data)
    elif view == "residual":
        convergence(fig, rec)
    elif view == "map":
        rows = study.records
        caption = f"v₀ = {number(p.v0)}    ·    Nx = {p.nx}    ·    один маркер на расчёт"
        plot_map(fig, rows)
    elif view in ("mesh", "errors"):
        rows = [study.records[i] for i in groups["mesh"]]
        if view == "mesh":
            metrics = ("J_final", "norm_u")
            titles = ("а   Конечный функционал", "б   Норма найденной нагрузки")
            names = ("J", "‖u‖")
            caption = f"T = {number(p.T)}    ·    R = {number(p.R)}    ·    совместное сгущение по s и t"
        else:
            metrics = ("error_x", "error_v")
            titles = ("а   Ошибка отклонения", "б   Ошибка скорости")
            names = ("‖x − xточн‖", "‖xₜ − xₜ,точн‖")
            caption = f"Прямая задача    ·    T = {number(p.T)}    ·    абсолютная норма L² по координате"
        for ax, metric, name in zip(pair(fig, titles), metrics, names):
            metric_line(ax, rows, "nx", metric, name)
            if view == "errors":
                log_if_positive(ax, [r.metrics[metric] for r in rows])
            ax.set(xlabel="Число узлов Nx", ylabel=name)
    elif view == "exact":
        exact_profiles(fig, rec)
    elif view == "fields":
        for ax, key in zip(pair(fig, ("а   Отклонение x(s,t)", "б   Скорость ∂x/∂t(s,t)")), ("x", "v")):
            heat(fig, ax, data, key)
    elif view == "dynamics":
        for ax, key, ylabel in zip(pair(fig, ("а   Норма отклонения", "б   Норма скорости")),
                                   ("x", "v"), ("‖x(·,t)‖", "‖xₜ(·,t)‖")):
            for name, label, color, style in (("free_"+key, "Без нагрузки", INK, "--"), (key,"С управлением",BLUE,"-")):
                ax.plot(data["t"], spatial_norm(data[name],data["s"]), color=color, ls=style, label=label)
            ax.set(xlabel="Время t", ylabel=ylabel)
        legend(fig.axes[0])
    elif view == "slices":
        axes = pair(fig, ("а   Отклонение", "б   Скорость"))
        ids = np.unique(np.rint(np.array([0, 0.125, 0.25, 0.5, 1])*(k.nt-1)).astype(int))
        for ax, name in zip(axes, ("x", "v")):
            for j, ix in enumerate(ids):
                ax.plot(data["s"]/p.length, data[name][:, ix], color=COLORS[j], ls=STYLES[j],
                        label=f"t = {number(data['t'][ix])}")
            ax.set(xlabel="s / ℓ", ylabel="x(s,t)" if name=="x" else "∂x/∂t(s,t)")
        legend(axes[0])
    elif view == "surface":
        surfaces(fig, data)
    elif view == "frame":
        frame = k.nt-1 if frame is None else max(0,min(k.nt-1,int(frame)))
        motion_frame(fig, data, frame)
        caption += f"    ·    t = {number(data['t'][frame])}"
    else:
        raise ValueError("Неизвестный тип рисунка.")
    incomplete = sum(r.metrics["status"] not in ("converged","reference") for r in rows)
    if incomplete:
        caption += (f"    ·    {STATUSES[rows[0].metrics['status']]}" if len(rows)==1
                    else f"\n* / ×  Порог не достигнут в {incomplete} из {len(rows)} режимов")
    return fig.suptitle(LABELS[view] + "\n" + caption, fontsize=10.5, color=INK, fontweight="medium")
