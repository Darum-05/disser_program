"""Планы и результаты воспроизводимых экспериментов с движущимся полотном."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import trapezoid


MODES = {
    "article": "Рисунки статьи",
    "single": "Один расчёт",
    "radius": "Серия по норме нагрузки R",
    "time": "Серия по времени T",
    "speed": "Серия по скорости полотна v₀",
    "map": "Карта режимов R × T",
    "mesh": "Сгущение сетки",
    "exact": "Проверка на точном решении",
}
STATUSES = {"converged": "Точность достигнута", "iteration_limit": "Лимит шагов",
            "line_search_failed": "Поиск шага остановлен", "reference": "Прямая задача"}


@dataclass(frozen=True)
class Settings:
    mode: str = "article"
    length: float = 3.14159
    v0: float = 0.15
    c: float = 1.0
    D: float = 0.005
    m: float = 1.0
    A0: float = 1.0
    T: float = 2.0
    R: float = 0.8
    nx: int = 81
    nt: int = 321
    tol: float = 1e-6
    limit: int = 1000
    radii: tuple = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
    times: tuple = (0.625, 1.25, 2.0, 2.5, 5.0)
    profiles: tuple = (0.4, 0.8)
    time_radius: float = 0.1
    speeds: tuple = (0.0, 0.15, 0.5, 1.0)
    meshes: tuple = (41, 81, 161)


@dataclass(frozen=True)
class Case:
    T: float
    R: float | None
    v0: float
    nx: int
    nt: int


@dataclass
class Plan:
    settings: Settings
    cases: list
    groups: dict
    selected: int


def make_plan(p):
    if p.mode not in MODES:
        raise ValueError("Выберите вид эксперимента.")
    numbers = [p.length, p.v0, p.c, p.D, p.m, p.A0, p.T, p.R, p.time_radius, p.tol]
    if not all(np.isfinite(v) for v in numbers):
        raise ValueError("Параметры модели должны быть конечными числами.")
    if min(p.length, p.c, p.D, p.m, p.T, p.tol) <= 0 or min(p.v0, p.R, p.time_radius) < 0:
        raise ValueError("Длина, T, c, D, m и допуск должны быть положительными. R и v₀ ≥ 0.")
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in (p.nx,p.nt,p.limit)):
        raise ValueError("Числа узлов и лимит шагов должны быть целыми числами.")
    if p.nx < 3 or p.nt < 2 or p.limit < 1:
        raise ValueError("Нужны как минимум три узла по длине, два по времени и один шаг оптимизации.")
    cases, index, groups = [], {}, {}

    def add(group, horizon, radius, speed, nx):
        values = (horizon, speed, nx)
        if not all(np.isfinite(v) for v in values) or horizon <= 0 or speed < 0 or nx < 3 or int(nx) != nx:
            raise ValueError("В серии нужны T > 0, v₀ ≥ 0 и целые размеры сеток от трёх.")
        if radius is not None and (not np.isfinite(radius) or radius < 0):
            raise ValueError("Все значения R в серии должны быть конечными и неотрицательными.")
        # Для произвольного T округляем число интервалов и сохраняем точный конец времени.
        intervals = (p.nt-1) * (horizon/p.T) * ((nx-1)/(p.nx-1))
        if not np.isfinite(intervals) or (max(1, round(intervals))+1)*nx > 4_000_000 or nx > 10000:
            raise ValueError("Слишком большая сетка одного расчёта. Для хранения полей выберите Nx ≤ 10 000 и Nx·Nt ≤ 4 000 000.")
        nt = max(1, round(intervals)) + 1
        case = Case(horizon, radius, speed, int(nx), nt)
        if case not in index:
            index[case] = len(cases)
            cases.append(case)
        member = index[case]
        if group:
            members = groups.setdefault(group, [])
            if member not in members:
                members.append(member)
        return member

    mode = p.mode
    if mode in ("article", "radius", "map") and not p.radii:
        raise ValueError("Введите хотя бы один радиус R.")
    if mode in ("article", "time", "map") and not p.times:
        raise ValueError("Введите хотя бы один горизонт T.")
    if mode == "article" and not p.profiles:
        raise ValueError("Заполните список R для рисунка 1.")
    if mode in ("article", "radius"):
        for radius in sorted(set(p.radii)):
            add("radius", p.T, radius, p.v0, p.nx)
    if mode in ("article", "time"):
        radius = p.time_radius if mode == "article" else p.R
        for horizon in sorted(set(p.times)):
            add("time", horizon, radius, p.v0, p.nx)
    if mode == "article":
        for radius in sorted(set(p.profiles)):
            add("profiles", p.T, radius, p.v0, p.nx)
    elif mode == "radius":
        groups["profiles"] = groups["radius"].copy()
    elif mode == "speed":
        for speed in sorted(set(p.speeds)):
            add("speed", p.T, p.R, speed, p.nx)
    elif mode == "map":
        for horizon in sorted(set(p.times)):
            for radius in sorted(set(p.radii)):
                add("map", horizon, radius, p.v0, p.nx)
    elif mode in ("mesh", "exact"):
        for nx in sorted(set(p.meshes)):
            add("mesh", p.T, None if mode == "exact" else p.R, p.v0, nx)
    if mode in ("single", "article"):
        selected = add(None, p.T, p.R, p.v0, p.nx)
    elif cases:
        # Предпочитаем заданный основной случай, если он попал в серию.
        selected = next((i for i, k in enumerate(cases)
                         if k.T == p.T and k.R in (p.R, None) and k.nx == p.nx and k.v0 == p.v0), 0)
    else:
        raise ValueError("Список режимов для расчёта пуст.")
    return Plan(p, cases, groups, selected)


def spatial_norm(y, s):
    return np.sqrt(np.maximum(trapezoid(y*y, x=s, axis=0), 0.0))


def exact_fields(p, case, s, t, forward, check):
    xi = s/p.length
    poly = np.polynomial.Polynomial([0., 0., 2., -4/3, 1/3])
    shape, ds, dss, d4 = (p.A0*poly.deriv(i)(xi)/p.length**i for i in (0, 1, 2, 4))
    f = np.cos(2*t) + 0.3*np.sin(2*t)
    ft = -2*np.sin(2*t) + 0.6*np.cos(2*t)
    force = ((-4*shape + (case.v0**2-p.c**2)*dss + (p.D/p.m)*d4)[:, None]*f
             + 2*case.v0*ds[:, None]*ft)
    x, v = forward(shape*f[0], shape*ft[0], force, s, t, case.v0, p.c, p.D, p.m,
                   cancel_check=check)
    return dict(s=s, t=t, x=x, v=v, u=force, exact_x=shape[:, None]*f, exact_v=shape[:, None]*ft)


@dataclass
class Record:
    case: Case
    metrics: dict
    profiles: dict
    history: np.ndarray = field(default_factory=lambda: np.empty(0))
    residuals: np.ndarray = field(default_factory=lambda: np.empty(0))
    alphas: np.ndarray = field(default_factory=lambda: np.empty(0))


class Study:
    def __init__(self, plan):
        self.plan = plan
        self.records = []
        self.temp = TemporaryDirectory(prefix="web-research-")

    def path(self, index):
        return Path(self.temp.name) / f"case_{index+1:03d}.npz"

    def arrays(self, index):
        with np.load(self.path(index), allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def close(self):
        self.temp.cleanup()


class Progress:
    """Переводит сообщения одиночного решателя в прогресс серии."""
    def __init__(self, notify, number, total, case):
        self.notify, self.number, self.total = notify, number, total
        self.caption = f"{number+1}/{total} · T={case.T:g} · Nx={case.nx}"
        if case.R is not None:
            self.caption += f" · R={case.R:g}"

    def emit(self, part, message):
        self.notify(round((self.number+part/100)*100/self.total), f"{self.caption}   {message}")


def run_study(plan, solver, forward, notify, check):
    p = plan.settings
    study = Study(plan)
    try:
        for i, case in enumerate(plan.cases):
            check()
            progress = Progress(notify, i, len(plan.cases), case)
            progress.emit(0, "")
            s = np.linspace(0, p.length, case.nx)
            t = np.linspace(0, case.T, case.nt)
            if case.R is None:
                arrays = exact_fields(p, case, s, t, forward, check)
                profiles = {k: arrays[k][:, -1].copy() for k in ("x", "v", "exact_x", "exact_v")}
                metrics = dict(status="reference", error_x=float(spatial_norm(profiles["x"]-profiles["exact_x"], s)),
                               error_v=float(spatial_norm(profiles["v"]-profiles["exact_v"], s)))
                record = Record(case, metrics, profiles)
            else:
                run = solver(s, t, v0=case.v0, c=p.c, D=p.D, m=p.m, R=case.R, A0=p.A0,
                             tol=p.tol, max_iter=p.limit, progress_cb=progress, cancel_check=check)
                arrays = dict(s=s, t=t, x=run["x_opt"], v=run["xt_opt"], free_x=run["x_free"],
                              free_v=run["xt_free"], u=run["u_k"], target_x=run["y0"], target_v=run["y1"])
                profiles = {k: arrays[k][:, -1].copy() for k in ("x", "v", "free_x", "free_v")}
                profiles.update(target_x=arrays["target_x"], target_v=arrays["target_v"])
                history = np.asarray(run["J_hist"])
                initial, final = float(history[0]), float(history[-1])
                metrics = dict(status=run["status"], J_free=initial, J_final=final,
                               reduction_pct=100*(1-final/initial) if initial > 0 else None,
                               norm_x=float(spatial_norm(profiles["x"], s)), norm_v=float(spatial_norm(profiles["v"], s)),
                               norm_x_free=float(spatial_norm(profiles["free_x"], s)),
                               norm_v_free=float(spatial_norm(profiles["free_v"], s)), norm_u=float(run["control_norm"]),
                               steps=run["iterations"], residual=run["projected_gradient_norm"],
                               threshold=run["stopping_threshold"])
                record = Record(case, metrics, profiles, history, np.asarray(run["residual_hist"]),
                                np.asarray(run["alpha_hist"]))
                del run
            check()
            record.profiles["s"] = s
            np.savez_compressed(study.path(i), **arrays)
            study.records.append(record)
            del arrays
        check()
        notify(100, "Расчёт завершён")
        return study
    except BaseException:
        study.close()
        raise


def summary_row(study, record):
    k = record.case
    return {**asdict(k), "ds": study.plan.settings.length/(k.nx-1), "dt": k.T/(k.nt-1), **record.metrics}
