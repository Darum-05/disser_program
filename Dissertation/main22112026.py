#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║  Программный комплекс                                                ║
║  «Математическое моделирование гиперболических                       ║
║  процессов со смешанной производной по времени»                      ║
║                                                                      ║
║  РГУ им. А.Н. Косыгина студент: Даудов М.Г.                          ║
║  Науч. рук.: Романенков А.М.                                         ║
╚══════════════════════════════════════════════════════════════════════╝
"""
import sys, os, json, platform, traceback
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout, QScrollArea,
    QLabel, QLineEdit, QPushButton, QComboBox, QCheckBox,
    QGroupBox, QProgressBar, QStatusBar, QFrame,
    QSizePolicy, QMessageBox, QAction, QFileDialog, QTabWidget
)
from PyQt5.QtCore  import Qt, QThread, QObject, pyqtSignal, QRegExp
from PyQt5.QtGui   import QFont, QRegExpValidator, QIntValidator, QColor
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure    import Figure
from matplotlib.animation import FuncAnimation


# ══════════════════════════════════════════════════════════════
# СТИЛЬ
# ══════════════════════════════════════════════════════════════
LIGHT = """
QLabel, QGroupBox, QCheckBox, QRadioButton, QComboBox { color: #000000; }
QMainWindow, QWidget          { background:#ffffff; color:#000000; font-size:13px; }
QMainWindow { border: 2px solid #000000; }
QTabWidget::pane              { border:2px solid #000000; border-radius:6px; background:#ffffff; }
QTabBar::tab                  { background:#f0f0f0; color:#000000; padding:9px 20px;
                                 border:1px solid #000000; border-radius:4px 4px 0 0; margin-right:3px; }
QTabBar::tab:selected         { background:#000000; color:#ffffff; font-weight:bold; }
QTabBar::tab:hover:!selected  { background:#e0e0e0; }
QPushButton                   { background:#f0f0f0; color:#000000; border:2px solid #000000;
                                 border-radius:6px; padding:7px 16px; min-width:80px;
                                 font-weight:500; }
QPushButton:hover             { background:#e0e0e0; border-color:#000000; }
QPushButton:pressed           { background:#000000; color:#ffffff; }
QPushButton:disabled          { color:#999999; border-color:#999999; background:#f5f5f5; }
QPushButton#btn_plot          { background:#2E7D32; color:#ffffff; font-weight:bold; border:2px solid #000000; }
QPushButton#btn_plot:hover    { background:#1B5E20; }
QPushButton#btn_clear         { background:#C62828; color:#ffffff; font-weight:bold; border:2px solid #000000; }
QPushButton#btn_clear:hover   { background:#B71C1C; }
QPushButton#btn_save          { background:#E65100; color:#ffffff; font-weight:bold; border:2px solid #000000; }
QPushButton#btn_save:hover    { background:#BF360C; }
QPushButton#btn_home          { background:#6A1B9A; color:#ffffff; font-weight:bold; border:2px solid #000000; }
QPushButton#btn_home:hover    { background:#4A148C; }
QLineEdit                     { background:#ffffff; color:#000000; border:2px solid #000000;
                                 border-radius:4px; padding:5px 9px; }
QLineEdit:focus               { border-color:#000000; background:#ffffcc; }
QComboBox                     { background:#ffffff; color:#000000; border:2px solid #000000;
                                 border-radius:4px; padding:5px 9px; }
QComboBox::drop-down          { border:none; width:22px; }
QComboBox QAbstractItemView   { background:#ffffff; color:#000000;
                                 selection-background-color:#000000; selection-color:#ffffff; }
QGroupBox                     { border:2px solid #000000; border-radius:8px; margin-top:12px;
                                 padding-top:8px; font-weight:bold; color:#000000; }
QGroupBox::title              { subcontrol-origin:margin; left:12px; padding:0 5px; }
QScrollArea                   { border:2px solid #000000; background:transparent; }
QScrollArea {
    border: 2px solid #000000;
    background: #f5f5f5;
}
QScrollBar:vertical {
    border: 1px solid #000000;
    background: #f0f0f0;
    width: 16px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #999999;
    min-height: 30px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #666666;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QCheckBox                     { spacing:7px; color:#000000; }
QCheckBox::indicator          { width:16px; height:16px; border:2px solid #000000;
                                 border-radius:3px; background:#ffffff; }
QCheckBox::indicator:checked  { background:#000000; border-color:#000000; }
QStatusBar                    { background:#f0f0f0; color:#000000; border-top:2px solid #000000; }
QStatusBar QLabel             { color:#000000; }
QProgressBar                  { background:#f0f0f0; border:2px solid #000000; border-radius:5px;
                                 text-align:center; color:#000000; height:16px; font-size:11px; }
QProgressBar::chunk           { background:#000000; border-radius:3px; }
QMenuBar                      { background:#f0f0f0; color:#000000; border-bottom:2px solid #000000; }
QMenuBar::item:selected       { background:#e0e0e0; }
QMenu                         { background:#ffffff; color:#000000; border:2px solid #000000; }
QMenu::item:selected          { background:#000000; color:#ffffff; }
QToolTip                      { background:#ffffcc; color:#000000; border:2px solid #000000;
                                 border-radius:4px; padding:4px 8px; font-size:12px; }
QLabel                        { color:#000000; }
"""


# ══════════════════════════════════════════════════════════════
# АНАЛИТИЧЕСКИЕ РЕШЕНИЯ
# ══════════════════════════════════════════════════════════════
# Каждая функция принимает (x, t, params) и возвращает 2D массив u[i,j]
# x — 1D, t — 1D, u[i,j] = u(x[i], t[j])

def _theta(c, D, m, lam):
    return np.sqrt(1.0 - D * lam**2 / (m * c**2))

# ── Задача 1 ──────────────────────────────────────────────────
# Упругое полотно с однородными условиями Дирихле свободного опирания. Начальный sin
def solve_task1(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, **kw):
    lam = 1j
    th  = _theta(c, D, m, lam)
    cth = c * th
    X, T = np.meshgrid(x, t, indexing='ij')
    a = 1 + v0/cth
    b = 1 - v0/cth
    u = 0.5*(a*np.sin(X + T*(cth - v0)) + b*np.sin(X - T*(cth + v0)))
    return u

# ── Задача 2 ──────────────────────────────────────────────────
# Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальный cos
def solve_task2(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, **kw):
    lam = 1j
    th = _theta(c, D, m, lam)
    cth = c * th
    X, T = np.meshgrid(x, t, indexing='ij')
    a = 1 + v0 / cth
    b = 1 - v0 / cth
    u = 0.5*(a*np.cos(X + T*(cth - v0)) + b*np.cos(X - T*(cth + v0)))
    return u

# ── Задача 3 ──────────────────────────────────────────────────
# Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальные cos и cos
def solve_task3(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    # Инициализация решения нулями
    u = np.zeros_like(X, dtype=complex)
    for n in range(1, 101):
        A = B = np.pi*n/l
        lamA = A*1j
        lamB = B*1j
        tha = _theta(c, D, m, lamA)
        thb = _theta(c, D, m, lamB)
        a = 1 + v0 / c*tha
        b = 1 - v0 / c*tha
        u_n = 0.5 * (a * np.cos(A*(T*(c*tha - v0)+X)) + b * np.cos(A*(T*(c*tha + v0)-X))) + 0.5*(1/(B*c*thb)*(np.sin(B*(T*(c*thb-v0)+X))+np.sin(B*(T*(c*thb+v0)-X))))
        u += u_n
    return u

# ── Задача 4 ──────────────────────────────────────────────────
# Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальный x^4(l-x)^4
def solve_task4(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X, dtype=complex)
    coeff = 960.0 * l ** 8 / np.pi ** 8
    u_const = l ** 8 / 630.0
    for n in range(1, 101):
        A = np.pi * n / l
        lamA = A * 1j
        tha = _theta(c, D, m, lamA)
        a = 1 + v0 / c * tha
        b = 1 - v0 / c * tha
        an = ((-1) ** n + 1) / n ** 8 * (np.pi ** 2 * n ** 2 - 42)
        u_n = an * 0.5 * (a * np.cos(A*(T*(c*tha - v0)+X)) + b * np.cos(A*(T*(c*tha + v0)-X)))
        u += u_n
    u = u_const + coeff * u
    return u

# ── Задача 5 ──────────────────────────────────────────────────
# Упругое полотно со смешанными однородными условиями: шарнир слева – свободный конец справа. Начальный sin
def solve_task5(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    lam = np.pi/(2*l)*1j
    th = _theta(c, D, m, lam)
    cth = c * th
    a = 1 + v0/cth
    b = 1 - v0/cth
    u = 0.5*(a*np.sin(np.pi/(2*l)*(T*(cth - v0) + X)) - b*np.sin(np.pi/(2*l)*(T*(cth + v0) - X)))
    return u

# ── Задача 6 ──────────────────────────────────────────────────
# Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания. Начальный sin
def solve_task6(x, t, v0=0.15, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    ny = np.pi/(2*l)
    y = np.sqrt(v0**2+(D/m)*(ny**2/l**2))
    a = 1 + v0 / y
    b = 1 - v0 / y
    u = 0.5 * (a * np.sin(ny/l * (T * (y - v0) + X)) - b * np.sin(ny/l * (T * (y + v0) - X)))
    return u

# ── Задача 7 ──────────────────────────────────────────────────
# Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания. Начальный ch
def solve_task7(x, t, v0=0.15, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    ny = np.pi / (2*l) * 1j
    tay = np.sqrt(v0 ** 2 - (D / m) * (ny ** 2 / l ** 2))
    a = 1 + v0 / tay
    b = 1 - v0 / tay
    u = 0.5 * (a * np.cosh(ny / l * (T * (tay - v0) + X)) + b * np.cosh(ny / l * (T * (tay + v0) - X)))
    return u

# ── Задача 8 ──────────────────────────────────────────────────
# Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец). Начальный кубический sin
def solve_task8(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    q = 1/2
    s = np.sqrt(1+(D/(m*c**2))*q**2)
    a = 1 + v0 / c*s
    b = 1 - v0 / c*s
    u = 3/8 * (a * np.sin(q * (X - T * (v0 - c*s))) + b * np.sin(q * (X - T * (v0+c*s))))
    return u

# ── Задача 9 ─────────────────────────────────────────────────
# Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец). Начальный x^3(pi-x)^3
def solve_task9(x, t, v0=0.15, c=1.0, D=0.005, m=1.0, l=np.pi, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X, dtype=complex)
    for n in range(1, 101):
        q = 1 / 2
        s = np.sqrt(1 + (D / (m * c ** 2)) * q ** 2)
        a = 1 + v0 / c*s
        b = 1 - v0 / c * s
        an = ((-1) ** n - 1) / n ** 7 * (np.pi ** 2 * n ** 2 - 10)
        u_n = an * 0.5 * (a * np.sin(q*n * (X - T * (v0 - c*s))) + b * np.sin(q*n * (X - T * (v0+c*s))))
        u += u_n
    u = 72/np.pi * u
    return u

# ── Задача 10 ─────────────────────────────────────────────────
# Вязкоупругая балка с однородными условиями Дирихле свободного опирания. Начаьный sin
def solve_task10(x, t, alpha=1.0, E=2e11, I=1e-7, rho=7850, A=8e-4, l=np.pi, C1=1.0, C2=1.0, N=20, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X)

    for n in range(1, N + 1):
        lam = n * np.pi / l
        lam4 = lam ** 4
        Sn = alpha * E*I * lam4 / (2 * rho*A)
        if abs(Sn) > 1e-15:
            Kn = 1 - (2 / alpha) * (1 / Sn)
        else:
            Kn = 0
        sin_term = np.sin(lam * X)
        if Kn < 0:
            # Комплексно-сопряжённые корни (колебания с затуханием)
            omega = np.sqrt(-Kn) * Sn
            decay = np.exp(-Sn * T)
            u += (C1 * np.sin(omega * T) + C2 * np.cos(omega * T)) * decay * sin_term
        elif Kn > 0:
            # Действительные корни (экспоненциальный рост/затухание)
            sqrtKn = np.sqrt(Kn)
            exp1 = np.exp(sqrtKn * T)
            exp2 = np.exp(-sqrtKn * T)
            decay = np.exp(-Sn * T)
            u += (C1 * exp1 + C2 * exp2) * decay * sin_term
        else:  # Kn == 0
            # Критический случай
            decay = np.exp(-Sn * T)
            u += (C1 * T + C2) * decay * sin_term
    return u

# ── Задача 11 ─────────────────────────────────────────────────
# Короткая балка с однородными условиями Дирихле свободного опирания высших порядков. Начальный sin
def solve_task11(x, t, rho=7850, A=8e-4, I=1e-7, k=0.833, G=8e10, E=2e11, l=np.pi,
                 C1=1.0, C2=1.0, N=20, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X)
    EI = E * I
    GA = G * A
    A_over_I = A / I
    for n in range(1, N + 1):
        lam = n * np.pi / l
        lam2 = lam ** 2
        lam4 = lam2 ** 2
        inertia = rho * (A_over_I + lam2)
        stiffness = E * lam4 * (1 + (k * EI / GA) * lam2)
        if inertia > 0 and stiffness > 0:
            delta = np.sqrt(stiffness / inertia)
        else:
            delta = 0
        sin_term = np.sin(lam * X)
        time_term = C1 * np.sin(delta * T) + C2 * np.cos(delta * T)
        u += time_term * sin_term
    return u

# ── Задача 12 ─────────────────────────────────────────────────
# Вязкоупругое полотно с защемлено–просто поддерживаемыми (clamped–simply supported) условиями.
def solve_task12(x, t, c=1.0, y=1.0, alpha=0.5, C1=1.0, C2=1.0, l=np.pi, N = 20, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X)

    # Функция для нахождения корней методом Ньютона
    def find_roots(N_roots, l, c, alpha):
        roots = []
        c2_1 = c ** 2 - 1
        alpha_l2 = alpha / l ** 2

        # Начальные приближения
        tau_guess = [3.92, 7.06, 10.21, 13.35, 16.49, 19.63, 22.78, 25.92, 29.06, 32.20]

        for n in range(N_roots):
            if n < len(tau_guess):
                tau = tau_guess[n]
            else:
                tau = np.pi * (n + 0.25)

            # Метод Ньютона
            for _ in range(100):
                delta2 = tau ** 2 + c2_1 * l ** 2 / alpha
                if delta2 < 0:
                    delta = np.sqrt(-delta2)
                    # Комплексный случай
                    break
                delta = np.sqrt(delta2)

                # F(tau) = τ/δ * tg(δ) - th(τ)
                # Используем δl? Уточним: δ = δ * l, τ = θ * l
                # В безразмерном виде: (τ/δ) * tg(δ) = th(τ)
                # где δ = sqrt(τ^2 + (c^2-1)l^2/α)

                # Для устойчивости используем tanh и tan
                try:
                    tan_delta = np.tan(delta)
                    tanh_tau = np.tanh(tau)

                    if abs(tan_delta) > 1e10:
                        break

                    F = (tau / delta) * tan_delta - tanh_tau

                    # Производная (приближённая)
                    eps = 1e-7
                    delta_eps = np.sqrt((tau + eps) ** 2 + c2_1 * l ** 2 / alpha)
                    F_eps = ((tau + eps) / delta_eps) * np.tan(delta_eps) - np.tanh(tau + eps)
                    F_prime = (F_eps - F) / eps

                    if abs(F_prime) < 1e-12:
                        break

                    tau_new = tau - F / F_prime

                    if abs(tau_new - tau) < 1e-10:
                        tau = tau_new
                        break
                    tau = tau_new
                except:
                    break

            roots.append(tau)

        return roots

    # Находим корни
    roots_tau = find_roots(N, l, c, alpha)

    for n in range(N):
        tau = roots_tau[n]

        # Вычисляем θ и δ
        theta = tau / l
        delta2 = theta ** 2 + (c ** 2 - 1) / alpha
        if delta2 < 0:
            continue
        delta = np.sqrt(delta2)

        # Коэффициенты для собственной функции
        ch_theta_l = np.cosh(theta * l)
        cos_delta_l = np.cos(delta * l)
        sh_theta_l = np.sinh(theta * l)
        sin_delta_l = np.sin(delta * l)

        # Знаменатель для коэффициента
        denom = sh_theta_l - (theta / delta) * sin_delta_l
        if abs(denom) < 1e-12:
            coef = 0
        else:
            coef = (ch_theta_l - cos_delta_l) / denom

        # Собственная функция X(x)
        Xx = (np.cosh(theta * X) - np.cos(delta * X)) - coef * (
                    np.sinh(theta * X) - (theta / delta) * np.sin(delta * X))

        # Собственное значение λ_n
        lam_n = -(c ** 2 - 1) * delta ** 2 + alpha * delta ** 4
        if lam_n < 0:
            lam_n = 0

        # Нормировка (приближённая)
        X2 = np.sum(Xx ** 2)
        if X2 > 1e-12:
            Xx = Xx / np.sqrt(X2)

        # Коэффициенты A_n, B_n (начальные условия: u(x,0)=sin(pi*x/l), u_t(x,0)=0)
        fx = np.sin(np.pi * X / l)
        gx = np.zeros_like(X)

        # Вычисляем интегралы (приближённо)
        A_n = np.sum(fx * Xx) / len(x)
        B_n = np.sum(gx * Xx) / len(x)

        # Временная часть
        sqrt_lam = np.sqrt(lam_n)
        Tn = A_n * np.cos(sqrt_lam * T) + B_n * np.sin(sqrt_lam * T)

        u += Tn * Xx
    return u

# ── Задача 13 ─────────────────────────────────────────────────
# Вязкоупругое полотно со смешанными однородными условиями: заделка (защемление) слева – свободный конец справа.
def solve_task13(x, t, c=1.0, y=1.0, alpha=0.5, C1=1.0, C2=1.0, l=np.pi, N = 20, **kw):
    X, T = np.meshgrid(x, t, indexing='ij')
    u = np.zeros_like(X)

    # Функция для нахождения корней методом Ньютона
    # Уравнение: ch(τ)cos(τ) = -1
    def find_roots_newton(N_roots):
        roots = []
        # Начальные приближения для корней
        # τ1 ≈ 1.875, τ2 ≈ 4.375, τ3 ≈ 7.000, τ4 ≈ 10.000, ...
        tau_guess = [1.875104, 4.694091, 7.854757, 10.995541, 14.137168,
                     17.278760, 20.420352, 23.561945, 26.703537, 29.845130]

        for n in range(N_roots):
            if n < len(tau_guess):
                tau = tau_guess[n]
            else:
                # Для больших n: τ ≈ π*(2n-1)/2
                tau = np.pi * (2 * (n + 1) - 1) / 2

            # Метод Ньютона для уравнения F(τ) = ch(τ)*cos(τ) + 1 = 0
            for _ in range(100):
                try:
                    ch_tau = np.cosh(tau)
                    sh_tau = np.sinh(tau)
                    cos_tau = np.cos(tau)
                    sin_tau = np.sin(tau)

                    # F(τ) = ch(τ)*cos(τ) + 1
                    F = ch_tau * cos_tau + 1

                    # F'(τ) = sh(τ)*cos(τ) - ch(τ)*sin(τ)
                    F_prime = sh_tau * cos_tau - ch_tau * sin_tau

                    if abs(F_prime) < 1e-12:
                        break

                    tau_new = tau - F / F_prime

                    if abs(tau_new - tau) < 1e-10:
                        tau = tau_new
                        break
                    tau = tau_new
                except:
                    break

            roots.append(tau)

        return roots

    # Находим корни
    roots_tau = find_roots_newton(N)

    for n in range(N):
        tau = roots_tau[n]

        # Вычисляем θ и δ
        theta = tau / l

        # δ² = θ² + (c²-1)/α
        delta2 = theta ** 2 + (c ** 2 - 1) / alpha
        if delta2 < 0:
            # Комплексный случай (осцилляции с затуханием)
            delta = np.sqrt(-delta2)
            # Используем гиперболические функции для комплексного аргумента
            is_complex = True
        else:
            delta = np.sqrt(delta2)
            is_complex = False

        # Вычисляем коэффициенты для собственной функции
        # X(x) = (ch(θx) - cos(δx)) - ((ch(θl) + cos(δl))/(sh(θl) + sin(δl))) * (sh(θx) - sin(δx))

        ch_theta_l = np.cosh(theta * l)
        sh_theta_l = np.sinh(theta * l)

        if is_complex:
            # Для комплексного случая
            cos_delta_l = np.cosh(delta * l)
            sin_delta_l = np.sinh(delta * l)
            cos_delta_x = np.cosh(delta * X)
            sin_delta_x = np.sinh(delta * X)
        else:
            cos_delta_l = np.cos(delta * l)
            sin_delta_l = np.sin(delta * l)
            cos_delta_x = np.cos(delta * X)
            sin_delta_x = np.sin(delta * X)

        # Знаменатель для коэффициента
        denom = sh_theta_l + sin_delta_l
        if abs(denom) < 1e-12:
            coef = 0
        else:
            coef = (ch_theta_l + cos_delta_l) / denom

        # Собственная функция X(x)
        Xx = (np.cosh(theta * X) - cos_delta_x) - coef * (np.sinh(theta * X) - sin_delta_x)

        # Собственное значение λ_n
        if is_complex:
            lam_n = -(c ** 2 - 1) * (-delta2) + alpha * delta ** 4
        else:
            lam_n = -(c ** 2 - 1) * delta ** 2 + alpha * delta ** 4

        if lam_n < 0:
            lam_n = 0

        # Нормировка
        X2 = np.sum(Xx ** 2)
        if X2 > 1e-12:
            Xx = Xx / np.sqrt(X2)

        # Начальные условия: u(x,0) = sin(π*x/l), u_t(x,0) = 0
        fx = np.sin(np.pi * X / l)
        gx = np.zeros_like(X)

        # Вычисляем коэффициенты A_n, B_n
        A_n = np.sum(fx * Xx) / len(x)
        B_n = np.sum(gx * Xx) / len(x)

        # Временная часть
        sqrt_lam = np.sqrt(lam_n)
        Tn = A_n * np.cos(sqrt_lam * T) + B_n * np.sin(sqrt_lam * T)

        u += Tn * Xx
    return u

# ── Оптимальное управление (градиентный метод) ────────────────
def _web_matrices(s, v0, a, b):
    """Матрицы формы (w, x_tt + 2v0*x_st + a*x_ss) + b*(w_ss, x_ss)."""
    from scipy.sparse import coo_matrix

    # Четыре точки Гаусса точно интегрируют произведения кубических функций.
    points, weights = np.polynomial.legendre.leggauss(4)
    r = (points + 1.0) / 2.0
    weights = weights / 2.0
    linear = np.column_stack((1 - r, r))
    widths = np.diff(s)
    values = np.column_stack((1 - 3*r**2 + 2*r**3, r - 2*r**2 + r**3,
                              3*r**2 - 2*r**3, -r**2 + r**3))
    first = np.column_stack((-6*r + 6*r**2, 1 - 4*r + 3*r**2,
                             6*r - 6*r**2, -2*r + 3*r**2))
    second = np.column_stack((-6 + 12*r, -4 + 6*r, 6 - 12*r, -2 + 6*r))

    mass, damping, stiffness, load = [], [], [], []
    for length in widths:
        # Узловые степени свободы — отклонение и наклон на каждом конце элемента.
        scale = np.array([1.0, length, 1.0, length])
        basis = values * scale
        d1 = first * scale / length
        d2 = second * scale / length**2
        quadrature = (weights * length)[:, None]
        mass.append(basis.T @ (quadrature * basis))
        damping.append(2*v0 * (basis.T @ (quadrature * d1)))
        stiffness.append(a * (basis.T @ (quadrature * d2))
                         + b * (d2.T @ (quadrature * d2)))
        load.append(basis.T @ (quadrature * linear))

    # Удаляем только отклонение и наклон в левом узле. Интегрирование
    # изгибного члена по частям учитывает естественные условия справа.
    nodes = np.arange(len(widths))[:, None]
    dofs = 2*nodes + np.arange(4)
    count = 2 * len(s)
    rows = np.repeat(dofs, 4, axis=1).ravel()
    cols = np.tile(dofs, (1, 4)).ravel()

    def assemble(blocks):
        matrix = coo_matrix((np.ravel(blocks), (rows, cols)), shape=(count, count))
        return matrix.tocsr()[2:, 2:]

    load_rows = np.repeat(dofs, 2, axis=1).ravel()
    load_cols = np.tile(nodes + np.arange(2), (1, 4)).ravel()
    load_matrix = coo_matrix((np.ravel(load), (load_rows, load_cols)),
                             shape=(count, len(s))).tocsr()[2:, :]
    return assemble(mass), assemble(damping), assemble(stiffness), load_matrix


def _grid_weights(grid):
    """Узловые веса составной формулы трапеций."""
    widths = np.diff(grid)
    weights = np.zeros(len(grid))
    weights[:-1] += 0.5 * widths
    weights[1:] += 0.5 * widths
    return weights


def _control_inner(left, right, space_weights, time_weights):
    # Скалярные веса поддерживают существующий вызов проекции из задачи балки.
    density = np.asarray(space_weights).reshape(-1, 1) * left * right
    return float(np.sum(density * np.asarray(time_weights)))


def _proj(u, R, ds, dt):
    norm = np.sqrt(_control_inner(u, u, ds, dt))
    if not np.isfinite(norm):
        raise FloatingPointError("Норма управления вне числового диапазона.")
    if norm > R:
        return (R / norm) * u
    return u.copy()


class _WebDiscretization:
    """Кубические элементы Эрмита и неявный метод средней точки по времени."""

    def __init__(self, s, tv, v0, c, D, m):
        from scipy.sparse.linalg import splu

        self.s = np.asarray(s, dtype=float)
        self.tv = np.asarray(tv, dtype=float)
        for grid in (self.s, self.tv):
            if (grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid))
                    or not np.all(np.diff(grid) > 0)):
                raise ValueError("Узлы по координате и времени должны строго возрастать.")
        self.ns, self.nt = len(self.s), len(self.tv)
        self.dt = (self.tv[-1] - self.tv[0]) / (self.nt - 1)
        if not np.allclose(np.diff(self.tv), self.dt, rtol=1e-9, atol=1e-12*self.dt):
            raise ValueError("Для этой схемы нужна равномерная временная сетка.")
        if not np.all(np.isfinite([v0, c, D, m])) or v0 < 0 or min(c, D, m) <= 0:
            raise ValueError("Требуются v₀ ≥ 0, c > 0, D > 0 и m > 0.")

        self.ws = _grid_weights(self.s)
        self.wt = _grid_weights(self.tv)
        self.mass, damping, self.stiffness, self.load = _web_matrices(
            self.s, v0, v0**2 - c**2, D/m)
        gamma = self.dt / 2
        midpoint = self.mass + gamma*damping + gamma**2*self.stiffness
        self.factor = splu(midpoint.tocsc())
        self.mass_t = self.mass.T.tocsr()
        self.stiffness_t = self.stiffness.T.tocsr()
        self.load_t = self.load.T.tocsr()

    def profile(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (self.ns,) or not np.all(np.isfinite(values)):
            raise ValueError("Профиль должен задавать конечное число в каждом узле.")
        return values

    def initial_state(self, phi0, phi1):
        from scipy.interpolate import CubicSpline

        displacement = self.profile(phi0)
        if abs(displacement[0]) > 1e-12 * max(1.0, np.max(abs(displacement))):
            raise ValueError("При жёстком закреплении начальное отклонение слева равно нулю.")

        def coefficients(values):
            values = self.profile(values).copy()
            values[0] = 0.0
            slopes = CubicSpline(self.s, values, bc_type=((1, 0.0), (2, 0.0)))(self.s, 1)
            return np.column_stack((values[1:], slopes[1:])).ravel()

        return coefficients(displacement), coefficients(phi1)

    def forward(self, initial_state, control, *, terminal_only=False):
        control = np.asarray(control, dtype=float)
        if control.shape != (self.ns, self.nt) or not np.all(np.isfinite(control)):
            raise ValueError("Для управления нужен конечный массив размера Ns × Nt.")
        q, velocity = initial_state
        if not terminal_only:
            x = np.zeros((self.ns, self.nt))
            xt = np.zeros_like(x)
            x[1:, 0], xt[1:, 0] = q[::2], velocity[::2]

        gamma = self.dt / 2
        for k in range(self.nt - 1):
            # v_mid = (v_k + v_{k+1})/2,  x_mid = x_k + gamma*v_mid.
            force = self.load @ (0.5 * (control[:, k] + control[:, k+1]))
            rhs = self.mass @ velocity + gamma * (force - self.stiffness @ q)
            v_mid = self.factor.solve(rhs)
            q = q + self.dt * v_mid
            velocity = 2*v_mid - velocity
            if not terminal_only:
                x[1:, k+1], xt[1:, k+1] = q[::2], velocity[::2]

        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(velocity))):
            raise FloatingPointError("Решение вышло за числовой диапазон. Проверьте параметры.")
        if terminal_only:
            return np.r_[0.0, q[::2]], np.r_[0.0, velocity[::2]]
        return x, xt

    def objective(self, end, targets):
        r0, r1 = end[0] - targets[0], end[1] - targets[1]
        value = float(self.ws @ (r0**2 + r1**2))
        if not np.isfinite(value):
            raise FloatingPointError("Терминальный функционал вышел за числовой диапазон.")
        return value

    def gradient(self, end, targets):
        q_bar = np.zeros(self.mass.shape[0])
        v_bar = np.zeros_like(q_bar)
        q_bar[::2] = (2*self.ws*(end[0] - targets[0]))[1:]
        v_bar[::2] = (2*self.ws*(end[1] - targets[1]))[1:]
        gradient = np.zeros((self.ns, self.nt))
        gamma = self.dt / 2
        for k in range(self.nt-2, -1, -1):
            # Транспонируем ровно те три операции, которые выполнены в forward.
            dual = self.factor.solve(self.dt*q_bar + 2*v_bar, trans="T")
            contribution = (gamma/2) * (self.load_t @ dual)
            gradient[:, k] += contribution
            gradient[:, k+1] += contribution
            q_bar = q_bar - gamma * (self.stiffness_t @ dual)
            v_bar = self.mass_t @ dual - v_bar

        # Представитель Рисса в том же дискретном L², что и ограничение (7).
        gradient /= self.ws[:, None]
        gradient /= self.wt
        if not np.all(np.isfinite(gradient)):
            raise FloatingPointError("Дискретный градиент вышел за числовой диапазон.")
        return gradient


def _fwd(phi0, phi1, u_ctrl, s, tv, v0, c, D, m):
    model = _WebDiscretization(s, tv, v0, c, D, m)
    return model.forward(model.initial_state(phi0, phi1), u_ctrl)


def _adj(xsol, xtsol, y0, y1, s, tv, v0, c, D, m):
    """Дискретный L²-градиент терминального функционала на узлах управления."""
    model = _WebDiscretization(s, tv, v0, c, D, m)
    end = model.profile(xsol[:, -1]), model.profile(xtsol[:, -1])
    return model.gradient(end, (model.profile(y0), model.profile(y1)))


def solve_optimal(s, tv, v0=0.15, c=1.0, D=0.005, m=1.0, R=5.0,
                  max_iter=60, progress_cb=None, *, A0=1.0, tol=1e-7,
                  phi0=None, phi1=None, y0=None, y1=None, **kw):
    """Задача (2)–(7). История начинается в u=0 и включает все принятые шаги."""
    if (not np.isfinite(R) or R < 0 or not np.isfinite(tol) or tol <= 0
            or not isinstance(max_iter, (int, np.integer)) or max_iter < 0):
        raise ValueError("Требуются R ≥ 0, tol > 0 и целое max_iter ≥ 0.")
    model = _WebDiscretization(s, tv, v0, c, D, m)
    if not np.isfinite(A0):
        raise ValueError("Амплитуда A₀ должна быть конечной.")
    xi = (model.s - model.s[0]) / (model.s[-1] - model.s[0])
    phi0 = model.profile((A0/3)*xi**2*(6 - 4*xi + xi**2) if phi0 is None else phi0)
    zeros = np.zeros(model.ns)
    phi1 = model.profile(zeros if phi1 is None else phi1)
    targets = (model.profile(zeros if y0 is None else y0),
               model.profile(zeros if y1 is None else y1))
    initial = model.initial_state(phi0, phi1)
    control = np.zeros((model.ns, model.nt))
    free_x, free_xt = model.forward(initial, control)
    end = free_x[:, -1], free_xt[:, -1]
    value = model.objective(end, targets)
    history = [value]
    alpha = 1.0
    last_step = previous_grad = None

    def inner(left, right):
        return _control_inner(left, right, model.ws, model.wt)

    for iteration in range(max_iter + 1):
        grad = model.gradient(end, targets)
        mapping = control - _proj(control - grad, R, model.ws, model.wt)
        residual = np.sqrt(inner(mapping, mapping))
        if iteration == 0:
            threshold = tol * max(1.0, residual)
        if residual <= threshold:
            status = "converged"
            break
        if iteration == max_iter:
            status = "iteration_limit"
            break
        if progress_cb is not None:
            progress_cb.emit(int(95*iteration/max_iter), f"Итерация {iteration}, J={value:.5g}")

        # Шаг Барзилая–Борвейна задаёт первую пробу. Принимается только шаг Армихо.
        if last_step is not None:
            curvature = inner(last_step, grad - previous_grad)
            if curvature > 0:
                alpha = float(np.clip(inner(last_step, last_step) / curvature, 1e-12, 1e6))
        for _ in range(40):
            trial = _proj(control - alpha*grad, R, model.ws, model.wt)
            direction = trial - control
            slope = inner(grad, direction)
            if slope < 0:
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        trial_end = model.forward(initial, trial, terminal_only=True)
                        trial_value = model.objective(trial_end, targets)
                except FloatingPointError:
                    alpha *= 0.5
                    continue
                if trial_value <= value + 1e-4*slope:
                    last_step, previous_grad = direction, grad
                    control, end, value = trial, trial_end, trial_value
                    history.append(value)
                    alpha = min(2*alpha, 1e6)
                    break
            alpha *= 0.5
        else:
            status = "line_search_failed"
            break

    reasons = {"converged": "Достигнута точность проекционного градиента",
               "iteration_limit": "Достигнут лимит итераций",
               "line_search_failed": "Не найден шаг с достаточным убыванием"}
    if len(history) > 1:
        x_opt, xt_opt = model.forward(initial, control)
    else:
        x_opt, xt_opt = free_x.copy(), free_xt.copy()
    message = f"{reasons[status]}. Шагов {len(history)-1}, J={history[-1]:.5g}"
    if progress_cb is not None:
        progress_cb.emit(100, message)
    return dict(x_opt=x_opt, xt_opt=xt_opt, x_free=free_x, xt_free=free_xt,
                u_k=control, J_hist=history, phi0=free_x[:, 0].copy(), phi1=free_xt[:, 0].copy(),
                y0=targets[0], y1=targets[1], J_final=history[-1],
                control_norm=np.sqrt(inner(control, control)), status=status,
                status_text=message, iterations=len(history)-1,
                projected_gradient_norm=residual, stopping_threshold=threshold)


# ══════════════════════════════════════════════════════════════
#  ОПТИМАЛЬНОЕ УПРАВЛЕНИЕ — КОРОТКАЯ БАЛКА ТИМОШЕНКО
#
#  Уравнение (6-й порядок по x):
#    w_tt - (1/k_s + E*I/(k_s*G*A)) * w_xxtt
#          + (E*I*rho)/(k_s*G*A) * w_tttt/... → сводится к системе
#
#  Упрощённая модель (балка Эйлера-Бернулли с распределённым управлением):
#    rho*A * w_tt + E*I * w_xxxx = u(x,t)
#
#  Граничные условия (шарнирное закрепление обоих концов):
#    w(0,t)=0,  w_xx(0,t)=0
#    w(l,t)=0,  w_xx(l,t)=0
#
#  Начальные условия:
#    w(x,0) = sin(pi*x/l),  w_t(x,0) = 0
#
#  Функционал:
#    J(u) = int_0^l [(w(x,T)-0)^2 + (w_t(x,T)-0)^2] dx -> min
#    ||u||_{L2([0,l]x[0,T])} <= R
#
#  Схема: явная разностная (leapfrog) с Кранк-Николсон стабилизацией
#  Сопряжённая задача решается назад по времени
# ══════════════════════════════════════════════════════════════

def _beam_dxxxx(u, dx):
    """d4/dx4 с фиктивными узлами для шарнирных ГУ:
       w(0)=w(l)=0, w_xx(0)=w_xx(l)=0
       => фиктивные: u[-1] = -u[1], u[N] = -u[N-2]"""
    N = len(u)
    r = np.zeros(N)
    # Фиктивные значения (отражение для шарнира)
    u_ext = np.concatenate([-u[1:2], u, -u[-2:-1]])  # длина N+2
    # u_ext[0]=u[-1_fict], u_ext[1..N]=u[0..N-1], u_ext[N+1]=u[N_fict]
    for i in range(N):
        r[i] = (u_ext[i] - 4*u_ext[i+1-1+1] + 6*u_ext[i+1] - 4*u_ext[i+2] + u_ext[i+3]) / dx**4 \
               if False else 0.0
    # Правильная индексация:
    for i in range(N):
        r[i] = (u_ext[i] - 4*u_ext[i+1] + 6*u_ext[i+2] - 4*u_ext[i+3] + u_ext[i+4]) / dx**4
    # Граничные узлы: w=0 значит r[0]=r[N-1]=0 (ГУ уже выполнено)
    r[0]   = 0.0
    r[N-1] = 0.0
    return r

def _beam_thomas_hinged(rhs, r4h, dx, N):
    """Трёхдиагональная система для (I + r4h*d4/dx4)*w = rhs
       при шарнирных ГУ — через разложение по синусам (быстро и точно).
       Решаем прямым методом через DST (дискретное синус-преобразование)."""
    from numpy.fft import rfft, irfft
    # Собственные значения d4/dx4 для шарнира: lambda_n = (n*pi/l)^4
    # Решаем: (1 + r4h*(n*pi/(N-1)*dx)^4) * W_n = RHS_n
    l = (N-1)*dx
    # DST-I через rfft с отражением
    n = np.arange(1, N-1)
    # Внутренние узлы (без граничных)
    rhs_in = rhs[1:-1]
    M = len(rhs_in)
    # Расширяем для синус-ряда
    rhs_ext = np.zeros(2*(M+1))
    rhs_ext[1:M+1] = rhs_in
    rhs_ext[M+2:]  = -rhs_in[::-1]
    F = np.fft.rfft(rhs_ext)
    lam = (np.arange(1, M+1)*np.pi/l)**4
    filter_coeff = 1.0 / (1.0 + r4h * lam)
    # Применяем фильтр к синус-коэффициентам
    # Синус-коэффициенты — мнимая часть rfft (с нужной нормировкой)
    # Используем scipy если доступна, иначе простой цикл
    try:
        from scipy.fft import dst, idst
        W_in = idst(dst(rhs_in, type=1) * filter_coeff, type=1) / (2*(M+1))
    except ImportError:
        # Fallback: прямое решение трёхдиагонального — не используем d4 Thomas,
        # а просто возвращаем rhs (нет стабилизации 4-го порядка)
        W_in = rhs_in.copy()
    w = np.zeros(N)
    w[1:-1] = W_in
    return w

def _beam_fwd(phi0, phi1, u_ctrl, x, tv, rhoA, EI):
    """Прямой решатель для балки Эйлера-Бернулли.
       rho*A * w_tt + E*I * w_xxxx = u
       Схема leapfrog: w^{n+1} - 2w^n + w^{n-1} = dt^2/rhoA*(u^n - EI*w^n_xxxx)
       Граничные условия: шарнир (w=0, w_xx=0 на обоих концах)"""
    Nx, Nt = len(x), len(tv)
    dx = x[1]-x[0]; dt = tv[1]-tv[0]
    w = np.zeros((Nx, Nt))
    w[:,0] = phi0.copy()

    # w[:,1] из НУ и уравнения движения (1 шаг Тейлора)
    wtt0 = (u_ctrl[:,0] - EI*_beam_d4(phi0, dx)) / rhoA
    w[:,1] = phi0 + dt*phi1 + 0.5*dt**2*wtt0
    w[0,1]=0.; w[-1,1]=0.

    for k in range(1, Nt-1):
        force = u_ctrl[:,k] - EI*_beam_d4(w[:,k], dx)
        w_new = 2*w[:,k] - w[:,k-1] + dt**2/rhoA * force
        w_new[0]=0.; w_new[-1]=0.
        w[:,k+1] = w_new

    # Скорость w_t через центральные разности
    wt = np.zeros((Nx, Nt))
    wt[:,0] = phi1.copy()
    wt[:,1:-1] = (w[:,2:] - w[:,:-2]) / (2*dt)
    wt[:,-1]   = (w[:,-1] - w[:,-2]) / dt
    return w, wt

def _beam_d4(u, dx):
    """d4/dx4 для шарнирных ГУ (фиктивные узлы из условия w_xx=0)."""
    N = len(u)
    # На краях w=0 и w_xx=0 => u[-1]=−u[1], u[N]=−u[N-2]
    u_m1 = -u[1]   # фиктивный u[-1]
    u_N  = -u[-2]  # фиктивный u[N]
    r = np.zeros(N)
    # i=1
    r[1] = (u_m1 - 4*u[0] + 6*u[1] - 4*u[2] + u[3]) / dx**4
    # i=2..N-3
    r[2:-2] = (u[:-4] - 4*u[1:-3] + 6*u[2:-2] - 4*u[3:-1] + u[4:]) / dx**4
    # i=N-2
    r[-2] = (u[-4] - 4*u[-3] + 6*u[-2] - 4*u[-1] + u_N) / dx**4
    # Граничные узлы (w=0)
    r[0]=0.; r[-1]=0.
    return r

def _beam_adj(w_sol, wt_sol, y0, y1, x, tv, rhoA, EI):
    """Сопряжённая задача для балки (решается назад по времени).
       rho*A * p_tt + E*I * p_xxxx = 0
       Терминальные условия:
         p(x,T)   = 2*(wt(x,T) - y1)
         p_t(x,T) = -2*(w(x,T) - y0)
    """
    Nx, Nt = len(x), len(tv)
    dx = x[1]-x[0]; dt = tv[1]-tv[0]
    p = np.zeros((Nx, Nt))
    C1 =  2*(wt_sol[:,-1] - y1)   # p(T)
    C0 =  2*(w_sol[:,-1]  - y0)   # -p_t(T)
    p[:,-1] = C1
    # p(T-dt) ≈ p(T) + dt*p_t(T) = C1 - dt*C0
    p[:,-2] = C1 - dt*C0
    p[0,-2]=0.; p[-1,-2]=0.

    for k in range(Nt-2, 0, -1):
        force = -EI * _beam_d4(p[:,k], dx)
        p_new = 2*p[:,k] - p[:,k+1] + dt**2/rhoA * force
        p_new[0]=0.; p_new[-1]=0.
        p[:,k-1] = p_new
    return p

def solve_optimal_beam(x, tv, rhoA=1.0, EI=0.01, R=5.0,
                       max_iter=60, progress_cb=None, **kw):
    """
    Оптимальное управление колебаниями короткой балки.
    Модель: ρA·w_tt + EI·w_xxxx = u(x,t)
    Шарнирные ГУ: w(0)=w_xx(0)=0, w(l)=w_xx(l)=0
    J(u) = ∫₀ˡ[(w(x,T))²+(wₜ(x,T))²]dx → min, ||u||≤R
    """
    def emit(p, msg):
        if progress_cb: progress_cb.emit(p, msg)

    Nx, Nt = len(x), len(tv)
    dx = x[1]-x[0]; dt = tv[1]-tv[0]
    l  = x[-1]

    # НУ: первая мода синуса
    phi0 = np.sin(np.pi*x/l)
    phi1 = np.zeros(Nx)
    y0   = np.zeros(Nx)
    y1   = np.zeros(Nx)

    u_k = np.zeros((Nx, Nt))
    J_hist = []; alpha = 1.0

    emit(3, 'Проверка прямого решателя…')
    w_test, wt_test = _beam_fwd(phi0, phi1, np.zeros((Nx,Nt)), x, tv, rhoA, EI)
    J0 = float(np.sum(w_test[:,-1]**2 + wt_test[:,-1]**2)*dx)
    emit(6, f'J(u=0) = {J0:.4e}')

    for it in range(max_iter):
        wk, vtk = _beam_fwd(phi0, phi1, u_k, x, tv, rhoA, EI)
        J = float(np.sum((wk[:,-1]-y0)**2 + (vtk[:,-1]-y1)**2)*dx)
        if not np.isfinite(J): break
        J_hist.append(J)
        emit(6 + int(84*it/max_iter), f'Итер. {it}/{max_iter}   J={J:.4e}')

        grad   = _beam_adj(wk, vtk, y0, y1, x, tv, rhoA, EI)
        gn2    = np.sum(grad**2)*dx*dt
        if gn2 < 1e-20: break

        a = alpha
        for _ in range(25):
            ut   = _proj(u_k - a*grad, R, dx, dt)
            w2,v2= _beam_fwd(phi0, phi1, ut, x, tv, rhoA, EI)
            Jt   = float(np.sum((w2[:,-1]-y0)**2+(v2[:,-1]-y1)**2)*dx)
            if np.isfinite(Jt) and Jt < J - 1e-4*a*gn2: break
            a *= 0.5
        else:
            a = 0.0

        u_new = _proj(u_k-a*grad, R, dx, dt) if a>0 else u_k.copy()
        dn    = float(np.sqrt(np.sum((u_new-u_k)**2)*dx*dt))
        u_k   = u_new; alpha = a
        if dn < 1e-9: break

    emit(93, 'Финальные решения…')
    w_opt,  wt_opt  = _beam_fwd(phi0, phi1, u_k,               x, tv, rhoA, EI)
    w_free, wt_free = _beam_fwd(phi0, phi1, np.zeros((Nx,Nt)), x, tv, rhoA, EI)
    emit(100, '✓ Готово')
    return dict(
        x_opt=w_opt,   xt_opt=wt_opt,
        x_free=w_free, xt_free=wt_free,
        u_k=u_k, J_hist=J_hist,
        phi0=phi0, y0=y0,
    )



# ══════════════════════════════════════════════════════════════
# ВОРКЕР (расчёт в отдельном потоке)
# ══════════════════════════════════════════════════════════════
class Worker(QObject):
    finished = pyqtSignal(object)
    progress = pyqtSignal(int, str)
    error    = pyqtSignal(str)

    def __init__(self, func, kwargs):
        super().__init__()
        self.func   = func
        self.kwargs = kwargs

    def run(self):
        try:
            r = self.func(progress_cb=self.progress, **self.kwargs)
            self.finished.emit(r)
        except Exception:
            self.error.emit(traceback.format_exc())


# ══════════════════════════════════════════════════════════════
# ВИДЖЕТ ГРАФИКА (белый фон)
# ══════════════════════════════════════════════════════════════
class PlotWidget(QWidget):
    def __init__(self, mode='2d', parent=None):
        super().__init__(parent)
        self.mode  = mode
        self._anim = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        self.figure = Figure(facecolor='white')
        self.setStyleSheet("border: 2px solid #000000;")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet('background:white;')
        lay.addWidget(self.canvas)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet(
            'QToolBar{background:#f5f5f5;border:none;spacing:2px;}'
            'QToolButton{color:#333;background:transparent;border-radius:4px;padding:4px;}'
            'QToolButton:hover{background:#ddd;}')
        lay.addWidget(self.toolbar)
        self._placeholder()

    def _ax(self, proj=None):
        ax = self.figure.add_subplot(111, projection=proj)
        ax.set_facecolor('white')
        if hasattr(ax,'spines'):
            for sp in ax.spines.values(): sp.set_color('#bbb')
        ax.tick_params(colors='#444', labelsize=9)
        return ax

    def _placeholder(self):
        self.figure.clear()
        ax = self._ax('3d' if self.mode=='3d' else None)
        ax.set_title('Введите параметры и нажмите  ▶  Построить',
                     color='#000000', fontsize=10)
        xs = np.linspace(0,1,60)
        if self.mode == '3d':
            X,Y=np.meshgrid(xs,xs); ax.plot_wireframe(X,Y,np.sin(2*np.pi*X)*0.3,
                                                       color='#000000',lw=0.5)
        else:
            ax.plot(xs, np.sin(2*np.pi*xs)*0.3, color='#000000', lw=1)
        self.figure.tight_layout(); self.canvas.draw()

    # ── поверхность ───────────────────────────────────────────
    def plot_surface(self, S, T, U, title='', xl='s', yl='t', zl='u'):
        self.clear()
        ax = self._ax('3d')
        rs = max(1, S.shape[0] // 40); cs = max(1, S.shape[1] // 40)
        ax.plot_wireframe(S, T, U, rstride=rs, cstride=cs,
                          color='#000000', lw=0.8, alpha=1.0)  # ← чёрный цвет
        ax.set_xlabel(xl,fontsize=10,labelpad=7)
        ax.set_ylabel(yl,fontsize=10,labelpad=7)
        ax.set_zlabel(zl,fontsize=10,labelpad=7)
        ax.set_title(title, fontsize=11, pad=10)
        for a in ('xaxis','yaxis','zaxis'):
            p=getattr(ax,a).pane; p.fill=False; p.set_edgecolor('#e0e0e0')
        ax.grid(color='#e8e8e8',linestyle='--',lw=0.3)
        self.figure.tight_layout(); self.canvas.draw()

    # ── 2D срезы ──────────────────────────────────────────────
    def plot_2d(self, x, curves, title='', xl='x', yl='u(x,t)'):
        self.clear()
        ax = self._ax()
        COLORS = ['#000000', '#333333', '#666666', '#999999', '#CCCCCC']
        LINESTYLES = ['-','--', '-.', ':', (0, (1, 1)), (0, (3, 1, 1, 1))]
        for i, (y, lbl, *rest) in enumerate(curves):
            col = rest[0] if rest else COLORS[i % len(COLORS)]
            ls = LINESTYLES[i % len(LINESTYLES)]
            ax.plot(x, y, lw=2, color=col, linestyle=ls, label=lbl)
        ax.set_xlabel(xl,fontsize=10); ax.set_ylabel(yl,fontsize=10)
        ax.set_title(title,fontsize=11)
        ax.grid(color='#ebebeb',linestyle='--',lw=0.5)
        if any(lb for _,lb,*_ in curves): ax.legend(fontsize=9,framealpha=0.9)
        self.figure.tight_layout(); self.canvas.draw()

    # ── анимация ──────────────────────────────────────────────
    def plot_anim(self, x, frames, title='', xl='x', yl='u',
                  frames2=None, lbl1='u(x,t)', lbl2=''):
        self.clear()
        ax = self._ax()
        curves = list(frames) + (list(frames2) if frames2 else [])
        mn = min(np.min(curve) for curve in curves)
        mx = max(np.max(curve) for curve in curves)
        mg = (mx-mn)*0.15 if mx!=mn else 0.5
        line, = ax.plot([],[],lw=2,color='#1565C0',label=lbl1)
        line2 = None
        if frames2:
            line2, = ax.plot([],[],lw=1.5,color='#E53935',
                             linestyle='--',label=lbl2)
        ax.set_xlim(float(x[0]),float(x[-1]))
        ax.set_ylim(mn-mg, mx+mg)
        ax.set_xlabel(xl,fontsize=10); ax.set_ylabel(yl,fontsize=10)
        ax.set_title(title,fontsize=11)
        ax.grid(color='#ebebeb',linestyle='--',lw=0.5)
        if frames2: ax.legend(fontsize=9)
        self.figure.tight_layout()

        def animate(i):
            line.set_data(x, frames[i])
            if line2 and frames2: line2.set_data(x, frames2[i])
            return (line,line2) if line2 else (line,)

        self._anim = FuncAnimation(self.figure, animate,
                                   frames=len(frames), interval=40, blit=True)
        self.canvas.draw()

    # ── произвольный plot (для J-сходимости) ──────────────────
    def plot_convergence(self, J_hist):
        self.clear()
        ax = self._ax()
        if len(J_hist)>1 and all(j>0 for j in J_hist):
            ax.semilogy(J_hist, color='#1565C0', lw=2)
        else:
            ax.plot(J_hist, color='#1565C0', lw=2)
        ax.set_xlabel('Итерация k',fontsize=10)
        ax.set_ylabel('J(uₖ)',fontsize=10)
        ax.set_title('Сходимость градиентного метода',fontsize=11)
        ax.grid(color='#ebebeb',linestyle='--',lw=0.5)
        self.figure.tight_layout(); self.canvas.draw()

    def clear(self):
        if self._anim:
            try: self._anim.event_source.stop()
            except: pass
            self._anim = None
        self.figure.clear(); self.canvas.draw()

    def save_figure(self): self.toolbar.save_figure()


# ══════════════════════════════════════════════════════════════
# СТАРТОВАЯ СТРАНИЦА
# ══════════════════════════════════════════════════════════════
class _Card(QFrame):
    clicked = pyqtSignal(int)
    def __init__(self, idx, icon, title, eq, color, parent=None):
        super().__init__(parent)
        self.idx = idx
        self.setStyleSheet(f"""
            QFrame{{background:#f8f9fa;border:1px solid #dee2e6;border-radius:10px;}}
            QFrame:hover{{background:#e9ecef;border:1px solid #000000;}}
        """)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(150)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16,14,16,14); lay.setSpacing(5)
        top = QHBoxLayout()
        il = QLabel(icon); il.setFont(QFont('',22)); il.setFixedWidth(44)
        tl = QLabel(title); tl.setFont(QFont('',12,QFont.Bold))
        tl.setStyleSheet(f'color:{color};'); tl.setWordWrap(True)
        top.addWidget(il); top.addWidget(tl,1)
        lay.addLayout(top)
        el = QLabel(eq)
        el.setStyleSheet('color:#000000;font-size:11px;')
        el.setWordWrap(True); lay.addWidget(el)
        btn = QPushButton('Открыть →')
        btn.setStyleSheet(f'background:{color};color:#FFFFFF;font-weight:bold;'
                          'border:none;border-radius:5px;padding:5px 14px;')
        btn.clicked.connect(lambda: self.clicked.emit(self.idx))
        lay.addWidget(btn, alignment=Qt.AlignRight)
    def mousePressEvent(self,e): self.clicked.emit(self.idx); super().mousePressEvent(e)


class HomePage(QWidget):
    task_selected = pyqtSignal(int)
    TASKS = [
        ('1–ая','Задача','Упругое полотно с однородными условиями Дирихле свободного опирания. Начальный sin','#000000'),
        ('2–ая','Задача','Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальный cos','#000000'),
        ('2–ая','Задача','Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальные cos и cos','#000000'),
        ('2–ая','Задача','Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления). Начальный x^4(l-x)^4','#000000'),
        ('3–ая','Задача','Упругое полотно со смешанными однородными условиями: шарнир слева – свободный конец справа. Начальный sin','#000000'),
        ('4–ая','Задача','Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания. Начальный sin','#000000'),
        ('4–ая','Задача','Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания. Начальный ch','#000000'),
        ('5–ая','Задача','Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец). Начальный кубический sin','#000000'),
        ('5–ая','Задача','Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец). Начальный x^3(pi-x)^3','#000000'),
        ('6–ая','Задача','Вязкоупругая балка с однородными условиями Дирихле свободного опирания. Начаьный sin','#000000'),
        ('7–ая', 'Задача', 'Короткая балка с однородными условиями Дирихле свободного опирания высших порядков. Начаьный sin', '#000000'),
        ('8–ая', 'Задача', 'Вязкоупругое полотно с защемлено–просто поддерживаемыми (clamped–simply supported) условиями.', '#000000'),
        ('9–ая', 'Задача', 'Вязкоупругое полотно со смешанными однородными условиями: заделка (защемление) слева – свободный конец справа.', '#000000'),
        ('Упр','Оптимальное управление – Полотно','Гашение колебаний упругого полотна','#000000'),
        ('Упр','Оптимальное управление – Балка','Короткая балка Эйлера-Бернулли','#000000'),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(50,30,50,30); root.setSpacing(16)
        h1 = QLabel('Моделирование гиперболических процессов')
        h1.setFont(QFont('',20,QFont.Bold)); h1.setStyleSheet('color:#000000;')
        h1.setAlignment(Qt.AlignCenter)
        h2 = QLabel('со смешанной производной по времени')
        h2.setFont(QFont('',14)); h2.setStyleSheet('color:#000000;')
        h2.setAlignment(Qt.AlignCenter)
        h3 = QLabel('РГУ им. А.Н. Косыгина · Даудов М.Г. · Науч. рук.: Романенков А.М.')
        h3.setStyleSheet('color:#000000;font-size:11px;'); h3.setAlignment(Qt.AlignCenter)
        div = QFrame(); div.setFrameShape(QFrame.HLine); div.setStyleSheet('color:#45475a;')
        for w in (h1,h2,h3,div): root.addWidget(w)

        lbl = QLabel('Выберите задачу:')
        lbl.setStyleSheet('color:#000000;font-size:13px;'); lbl.setAlignment(Qt.AlignCenter)
        root.addWidget(lbl)

        # Сетка карточек
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); grid = QGridLayout(inner); grid.setSpacing(12)
        for i,(icon,title,eq,color) in enumerate(self.TASKS):
            card = _Card(i, icon, title, eq, color)
            card.clicked.connect(self.task_selected)
            grid.addWidget(card, i//3, i%3)
        for c in range(3): grid.setColumnStretch(c,1)
        scroll.setWidget(inner); root.addWidget(scroll,1)


# ══════════════════════════════════════════════════════════════
#  § 6  ВКЛАДКА ЗАДАЧИ
# ══════════════════════════════════════════════════════════════
_REX = QRegExp(r"-?\d{0,15}(?:[.,]\d{0,12})?(?:[eE][+\-]?\d{1,4})?")

def _sci(default, tip=''):
    w = QLineEdit(str(default)); w.setToolTip(tip)
    w.setValidator(QRegExpValidator(_REX, w)); return w

def _int_f(default, tip='', lo=1, hi=10000):
    w = QLineEdit(str(default)); w.setToolTip(tip)
    w.setValidator(QIntValidator(lo,hi)); return w

def _fv(w):   return float(w.text().replace(',','.'))
def _iv(w):   return int(w.text())


class TaskPage(QWidget):
    """Страница одной задачи: левая панель + белый график справа."""
    status_changed = pyqtSignal(str)

    # ── ТЕСТ 1: таблица амплитуда vs v0 ──────────────────────────────
    def _test_amplitude_table(self):
        """Выводит таблицу зависимости максимальной амплитуды от v0"""
        try:
            x = np.linspace(_fv(self._f_x0), _fv(self._f_x1), _iv(self._f_Nx))
            t = np.linspace(_fv(self._f_t0), _fv(self._f_t1), _iv(self._f_Nt))

            params = {}
            for k, v in self._fields.items():
                if k in ('N', 'max_iter'):
                    params[k] = _iv(v)
                else:
                    params[k] = _fv(v)

            c = params.get('c', 1.0)
            D = params.get('D', 0.005)
            m = params.get('m', 1.0)

            # Список решателей для задач 0-12
            solvers = [solve_task1, solve_task2, solve_task3, solve_task4, solve_task5,
                       solve_task6, solve_task7, solve_task8, solve_task9, solve_task10,
                       solve_task11, solve_task12, solve_task13]

            if self.task_id < len(solvers):
                solver = solvers[self.task_id]
            else:
                QMessageBox.information(self, "Тест 1", "Тест доступен только для задач 1-13")
                return

            v0_values = [0.005, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
            results = []
            for v0 in v0_values:
                U = solver(x, t, v0=v0, c=c, D=D, m=m)
                max_amp = float(np.max(np.abs(U)))
                results.append((v0, max_amp))

            table = "\n"
            table += "=" * 60 + "\n"
            table += "  ТЕСТ 1: Зависимость максимальной амплитуды от v₀\n"
            table += f"  Задача {self.task_id + 1}, c={c}, D={D}, m={m}\n"
            table += "=" * 60 + "\n"
            table += f"{'v₀':>12} | {'max|u(x,t)|':>20}\n"
            table += "-" * 60 + "\n"
            for v0, amp in results:
                table += f"{v0:>12.4f} | {amp:>20.6e}\n"
            table += "=" * 60 + "\n"

            msg = QMessageBox(self)
            msg.setWindowTitle("Тест 1: Амплитуда vs v₀")
            msg.setText(table)
            msg.exec()

        except Exception as e:
            QMessageBox.warning(self, "Ошибка теста", str(e))

    # ── ТЕСТ 2: сходимость градиентного метода ──────────────────────
    def _test_gradient_table(self):
        if self.task_id not in (13, 14):
            QMessageBox.information(self, "Тест 2", "Таблица доступна для задач 14 и 15.")
            return
        self._run(show_table=True)

    def _show_gradient_table(self, result):
        history = result["J_hist"]
        if not history:
            QMessageBox.warning(self, "Тест 2", "Нет конечных значений функционала.")
            return
        lines = [f"{'Итерация':>8} | {'J(uₖ)':>14} | {'Уменьшение, %':>14}"]
        previous = history[0]
        for k, value in enumerate(history):
            decrease = 100*(previous-value)/previous if previous > 0 else 0.0
            lines.append(f"{k:8d} | {value:14.7e} | {decrease:14.5f}")
            previous = value
        total = 100*(history[0]-history[-1])/history[0] if history[0] > 0 else 0.0
        lines.append(f"Общее уменьшение {total:.4f}%")
        if "status_text" in result:
            lines.extend([result["status_text"], f"Норма управления {result['control_norm']:.8g}",
                          f"Норма проекционного градиента {result['projected_gradient_norm']:.5g}"])
        QMessageBox.information(self, "Тест 2. Сходимость", "\n".join(lines))

    def __init__(self, task_id, title, eq_text, solver_func, param_defs, parent=None):
        """
        task_id     — int (0–14)
        title       — строка
        eq_text     — краткое описание формулы
        solver_func — функция (x,t,**params) -> 2D array  ИЛИ специальная
        param_defs  — список [(name, label, default, tip), ...]
        """
        super().__init__(parent)
        self.task_id     = task_id
        self.solver_func = solver_func
        self._result     = None
        self._thread     = None
        self._worker     = None
        self._fields     = {}   # name -> QLineEdit

        root = QHBoxLayout(self)
        root.setSpacing(0); root.setContentsMargins(0,0,0,0)

        # ── Левая панель ──────────────────────────────────────
        left = QWidget()
        left.setFixedWidth(340)
        left.setStyleSheet('background:#f5f5f5; border-right:1px solid #dee2e6;')
        ll = QVBoxLayout(left); ll.setContentsMargins(12,12,12,12); ll.setSpacing(8)

        tl = QLabel(title); tl.setFont(QFont('',13,QFont.Bold))
        tl.setStyleSheet('color:#000000;'); tl.setWordWrap(True); ll.addWidget(tl)

        eq = QLabel(eq_text)
        eq.setStyleSheet('color:#000000;background:#ffffff;border:1px solid #dee2e6;'
                         'border-radius:5px;padding:6px 10px;font-size:11px;')
        eq.setWordWrap(True); ll.addWidget(eq)

        # ========== ОБЛАСТЬ ПАРАМЕТРОВ С ПРОКРУТКОЙ ==========
        params_scroll = QScrollArea()
        params_scroll.setWidgetResizable(True)
        params_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        params_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        params_container = QWidget()
        params_layout = QVBoxLayout(params_container)
        params_layout.setContentsMargins(0, 0, 0, 0)
        params_layout.setSpacing(8)

        # Параметры
        pg = QGroupBox('Параметры')
        pg_lay = QGridLayout(pg)
        pg_lay.setSpacing(8)
        pg_lay.setColumnStretch(1, 1)

        for row, (name, lbl, default, tip) in enumerate(param_defs):
            label = QLabel(lbl)
            label.setStyleSheet('color:#000000;')
            label.setToolTip(tip)
            pg_lay.addWidget(label, row, 0)

            field = _sci(default, tip)
            field.setToolTip(tip)
            pg_lay.addWidget(field, row, 1)
            self._fields[name] = field

        params_layout.addWidget(pg)

        # Сетка
        sg = QGroupBox('Сетка')
        sl = QGridLayout(sg)
        sl.setSpacing(8)

        self._f_Nx = _int_f(50, 'Точек по x', 10, 1000)
        self._f_Nt = _int_f(200, 'Точек по t', 10, 2000)
        self._f_x0 = _sci('0.0', 'Начало x')
        self._f_x1 = _sci('3.14159', 'Конец x (по умолчанию π)')
        self._f_t0 = _sci('0.0', 'Начало t')
        self._f_t1 = _sci('5.0', 'Конец t')

        row = 0
        for lbl, w in [('Nx:', self._f_Nx), ('Nt:', self._f_Nt),
                       ('x₀:', self._f_x0), ('x₁:', self._f_x1),
                       ('t₀:', self._f_t0), ('t₁:', self._f_t1)]:
            label = QLabel(lbl)
            label.setStyleSheet('color:#000000;')
            sl.addWidget(label, row, 0)
            sl.addWidget(w, row, 1)
            row += 1

        params_layout.addWidget(sg)

        # Тип графика
        vg = QGroupBox('Вид графика')
        vh = QHBoxLayout(vg)
        self._combo_view = QComboBox()
        self._combo_view.addItems(['3D поверхность', '2D срезы по t', 'Анимация по t'])
        vh.addWidget(self._combo_view)
        params_layout.addWidget(vg)
        if task_id in (13, 14):
            vg.hide()

        # Если оптимальное управление — доп. параметры
        if task_id in (13, 14):
            og = QGroupBox('Оптимизация')
            ol = QGridLayout(og)
            ol.setSpacing(8)
            self._f_R = _sci('5.0', 'Ограничение R')
            self._f_iter = _int_f('40', 'Максимум принятых шагов', 1, 5000 if task_id == 13 else 500)
            self._combo_opt = QComboBox()
            self._combo_opt.addItems(['3D: x(s,t) с управлением', '2D: сравнение x(s,T)',
                                      'Анимация: с/без управления', 'Сходимость J(k)',
                                      '3D: управление uₖ(s,t)'])
            ol.addWidget(QLabel('R:'), 0, 0)
            ol.addWidget(self._f_R, 0, 1)
            ol.addWidget(QLabel('Итер.:'), 0, 2)
            ol.addWidget(self._f_iter, 0, 3)
            ol.addWidget(QLabel('График:'), 1, 0, 1, 1)
            ol.addWidget(self._combo_opt, 1, 1, 1, 3)
            params_layout.addWidget(og)

        params_layout.addStretch()
        params_scroll.setWidget(params_container)
        ll.addWidget(params_scroll, 1)

        # Кнопки
        br = QVBoxLayout()
        self._btn_plot  = QPushButton('▶  Построить'); self._btn_plot.setObjectName('btn_plot'); self._btn_plot.setStyleSheet("color: #000000;")
        self._btn_clear = QPushButton('✕  Очистить');  self._btn_clear.setObjectName('btn_clear'); self._btn_clear.setStyleSheet("color: #000000;")
        self._btn_save  = QPushButton('💾  Сохранить'); self._btn_save.setObjectName('btn_save'); self._btn_save.setStyleSheet("color: #000000;")
        self._btn_test1 = QPushButton('📊  Тест 1: Амплитуда vs v₀'); self._btn_test1.setObjectName('btn_test1'); self._btn_test1.setStyleSheet("color: #000000;")
        self._btn_test2 = QPushButton('📈  Тест 2: Сходимость (%)'); self._btn_test2.setObjectName('btn_test2'); self._btn_test2.setStyleSheet("color: #000000;")

        br1 = QHBoxLayout()
        br1.addWidget(self._btn_plot)
        br1.addWidget(self._btn_clear)
        br1.addWidget(self._btn_save)
        br.addLayout(br1)
        br.addWidget(self._btn_test1)
        br.addWidget(self._btn_test2)
        ll.addLayout(br)

        # Прогресс
        self._prog = QProgressBar(); self._prog.setValue(0); self._prog.setVisible(False)
        self._plbl = QLabel(''); self._plbl.setAlignment(Qt.AlignCenter)
        self._plbl.setWordWrap(True)
        self._plbl.setStyleSheet('color:#000000;font-size:12px;')
        ll.addWidget(self._prog); ll.addWidget(self._plbl)
        ll.addStretch()

        # ── Правая часть: график ──────────────────────────────
        self._right = QWidget(); self._right.setStyleSheet('background:white;')
        rl = QVBoxLayout(self._right); rl.setContentsMargins(0,0,0,0)
        self._plot = PlotWidget(mode='3d')
        rl.addWidget(self._plot); self._rl = rl

        root.addWidget(left); root.addWidget(self._right, 1)

        # Сигналы
        self._btn_plot.clicked.connect(self._run)
        self._btn_clear.clicked.connect(self._clear)
        self._btn_save.clicked.connect(lambda: self._plot.save_figure())
        self._btn_test1.clicked.connect(self._test_amplitude_table)
        self._btn_test2.clicked.connect(self._test_gradient_table)
        selector = self._combo_opt if self.task_id in (13, 14) else self._combo_view
        selector.currentIndexChanged.connect(self._on_view_changed)

    def _on_view_changed(self, idx):
        if self._result is not None:
            self._draw()

    def _swap_plot(self, mode):
        if self._plot.mode == mode:
            return
        self._plot.clear()
        self._rl.removeWidget(self._plot)
        self._plot.deleteLater()
        self._plot = PlotWidget(mode=mode)
        self._rl.addWidget(self._plot)

    # ── Запуск ────────────────────────────────────────────────
    def _run(self, checked=False, *, show_table=False):
        if self._thread is not None and self._thread.isRunning():
            return
        try:
            x  = np.linspace(_fv(self._f_x0), _fv(self._f_x1), _iv(self._f_Nx))
            t  = np.linspace(_fv(self._f_t0), _fv(self._f_t1), _iv(self._f_Nt))
            INT_PARAMS = {'N', 'max_iter'}
            kw = {k: (_iv(v) if k in INT_PARAMS else _fv(v))
                  for k,v in self._fields.items()}
            if self.task_id in (13, 14):
                kw['R'] = _fv(self._f_R)
                kw['max_iter'] = _iv(self._f_iter)
        except Exception as e:
            QMessageBox.warning(self,'Параметры',str(e)); return

        if self.task_id == 13:
            # Оптимальное управление — полотно
            func = lambda progress_cb, **kwargs: solve_optimal(x, t, progress_cb=progress_cb, **kwargs)
        elif self.task_id == 14:
            # Оптимальное управление — короткая балка
            func = lambda progress_cb, **kwargs: solve_optimal_beam(x, t, progress_cb=progress_cb, **kwargs)
        else:
            func = lambda progress_cb, **kwargs: self.solver_func(x, t, **kwargs)

        self._want_table = show_table
        self._pending_grid = (x, t)
        self._btn_plot.setEnabled(False)
        self._btn_test2.setEnabled(False)
        self._prog.setValue(0); self._prog.setVisible(True); self._plbl.setText('⏳ Расчёт…')
        self._thread = QThread()
        self._worker = Worker(func, kw)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_prog)
        self._worker.finished.connect(self._on_done)
        self._worker.error.connect(self._on_err)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.finished.connect(lambda: self._btn_plot.setEnabled(True))
        self._thread.finished.connect(lambda: self._btn_test2.setEnabled(True))
        self._thread.start()

    def _on_prog(self, p, msg):
        self._prog.setValue(p); self._plbl.setText(msg); self.status_changed.emit(msg)

    def _on_done(self, result):
        self._x, self._t = self._pending_grid
        self._result = result
        message = result.get("status_text", "✅ Готово") if isinstance(result, dict) else "✅ Готово"
        self._prog.setVisible(False)
        self._plbl.setText(message)
        self.status_changed.emit(message)
        if self._want_table and self._combo_opt.currentIndex() != 3:
            self._combo_opt.setCurrentIndex(3)  # Сигнал также обновляет график.
        else:
            self._draw()
        if self._want_table:
            self._show_gradient_table(result)

    def _on_err(self, msg):
        self._prog.setVisible(False); self._plbl.setText('')
        QMessageBox.critical(self,'Ошибка',msg)

    def _clear(self):
        self._result = None
        self._plot.clear(); self._plot._placeholder()
        self._prog.setValue(0); self._prog.setVisible(False); self._plbl.setText('')

    # ── Отрисовка ─────────────────────────────────────────────
    def _draw(self):
        if self._result is None: return
        x = self._x; t = self._t

        # ── Обычные задачи (1–13) ──────────────────
        if self.task_id not in (13, 14):
            U = self._result   # 2D array [Nx, Nt]
            idx = self._combo_view.currentIndex()

            if idx == 0:   # 3D
                S,T = np.meshgrid(x, t, indexing='ij')
                self._swap_plot('3d')
                self._plot.plot_surface(S, T, U,
                    title=f'u(x,t) — Задача {self.task_id+1}')

            elif idx == 1: # 2D срезы
                self._swap_plot('2d')
                idxs = np.linspace(0, len(t)-1, 7, dtype=int)
                curves = [(U[:,i], f't={t[i]:.2f}') for i in idxs]
                self._plot.plot_2d(x, curves,
                    title=f'u(x,t) — срезы по t, Задача {self.task_id+1}')

            elif idx == 2: # Анимация
                self._swap_plot('anim')
                stride = max(1, U.shape[1]//120)
                frames = [U[:,k] for k in range(0, U.shape[1], stride)]
                self._plot.plot_anim(x, frames,
                    title=f'u(x,t) — анимация, Задача {self.task_id+1}')

        # ── Оптимальное управление ────────────────────────────
        else:
            r   = self._result
            opt_idx = self._combo_opt.currentIndex() if hasattr(self,'_combo_opt') else 0
            S,T = np.meshgrid(x, t, indexing='ij')

            if opt_idx == 0:   # 3D x_opt
                self._swap_plot('3d')
                self._plot.plot_surface(S, T, r['x_opt'],
                    title='x(s,t) — с расчётным управлением')

            elif opt_idx == 1: # 2D сравнение
                self._swap_plot('2d')
                curves = [
                    (r['phi0'],          'φ₀(s) начало',        '#888'),
                    (r['x_free'][:,-1],  'Без управления (t=T)', '#E53935'),
                    (r['x_opt'][:,-1],   'С управлением (t=T)',  '#1565C0'),
                    (r['y0'],            'Цель y₀=0',            '#43A047'),
                ]
                self._plot.plot_2d(x, curves, title='Смещение x(s,T): сравнение')

            elif opt_idx == 2: # Анимация
                self._swap_plot('anim')
                stride = max(1, r['x_opt'].shape[1]//120)
                indices = list(range(0, len(t)-1, stride)) + [len(t)-1]
                frames  = [r['x_opt'][:,k] for k in indices]
                frames2 = [r['x_free'][:,k] for k in indices]
                self._plot.plot_anim(x, frames, title='Гашение колебаний',
                                     frames2=frames2,
                                     lbl1='С управлением', lbl2='Без управления')

            elif opt_idx == 3: # Сходимость J
                self._swap_plot('2d')
                self._plot.plot_convergence(r['J_hist'])

            elif opt_idx == 4: # 3D управление
                self._swap_plot('3d')
                self._plot.plot_surface(S, T, r['u_k'],
                    title='Рассчитанное управление uₖ(s,t)', zl='uₖ')


# ══════════════════════════════════════════════════════════════
#  § 7  MAIN WINDOW
# ══════════════════════════════════════════════════════════════

# Описание всех задач: (заголовок, формула, solver_func, [(name,label,default,tip),...])
TASK_DEFS = [
    # ── Задача 1 ──
    (
        'Задача 1–ая',
        'Упругое полотно с однородными условиями Дирихле свободного опирания.\n'
        'Начальный sin.',
        solve_task1,
        [('v0','v₀ (скорость):','0.15','Скорость движения полотна'),
         ('c', 'c (волна):',    '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):','0.005','Изгибная жёсткость'),
         ('m', 'm (плотность):','1.0', 'Линейная плотность')]
    ),
    # ── Задача 2 ──
    (
        'Задача 2–ая',
        'Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления).\n'
        'Начальный cos.',
        solve_task2,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность')]
    ),
    # ── Задача 3 ──
    (
        'Задача 2–ая',
        'Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления).\n'
        'Начальные cos и cos.',
        solve_task3,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 4 ──
    (
        'Задача 2–ая',
        'Упругое полотно с однородными условиями Дирихле и Неймана жесткой заделки (защемления).\n'
        'Начальный x^4(l-x)^4.',
        solve_task4,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 5 ──
    (
        'Задача 3–ая',
        'Упругое полотно со смешанными однородными условиями: шарнир слева – свободный конец справа.\n'
        'Начальный sin',
        solve_task5,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 6 ──
    (
        'Задача 4–ая',
        'Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания.\n'
        'Начальный sin',
        solve_task6,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 7 ──
    (
        'Задача 4–ая',
        'Упругое полотно при совпадении v0=c с однородными условиями Дирихле свободного опирания.\n'
        'Начальный ch',
        solve_task7,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 8 ──
    (
        'Задача 5–ая',
        'Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец).\n'
        'Начальный кубический sin',
        solve_task8,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 9 ──
    (
        'Задача 5–ая',
        'Упругое полотно со смешанными однородными условиями: шарнир слева – заделка справа (защемленный конец).\n'
        'Начальный кубический x^3(pi-x)^3',
        solve_task9,
        [('v0', 'v₀ (скорость):', '0.15', 'Скорость движения полотна'),
         ('c', 'c (волна):', '1.0', 'Скорость возмущений, c > v₀'),
         ('D', 'D (жёсткость):', '0.005', 'Изгибная жёсткость'),
         ('m', 'm (плотность):', '1.0', 'Линейная плотность'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления')]
    ),
    # ── Задача 10 ──
    (
        'Задача 6–ая',
        'Вязкоупругая балка с однородными условиями Дирихле свободного опирания.\n'
        'Начаьный sin',
        solve_task10,
        [('alpha', 'a (вязкость):', '1.0', 'Коэффициент вязкости'),
         ('E', 'E (упругость):', '1.0', 'Модуль упругости Юнга'),
         ('rho', 'r (плотность):', '1.0', 'Массовая плотность'),
         ('I', 'I (инерция):', '1.0', 'Момент инерции'),
         ('A', 'A (площадь):', '1.0', 'Площадь поперечного сечения'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления'),
         ('C1', 'С1 (коэфф):', '1.0', 'Коэффициент'),
         ('C2', 'С2 (коэфф):', '1.0', 'Коэффициент'),
         ('N', 'N (сумма):', '20', 'Кол-во слагаемых в сумме')]
    ),
    # ── Задача 11 ──
    (
        'Задача 7–ая',
        'Короткая балка с однородными условиями Дирихле свободного опирания высших порядков.\n'
        'Начаьный sin',
        solve_task11,
        [('G', 'G (сдвиг):', '1.0', 'Модуль сдвига'),
         ('k', 'k (сдвиг):', '1.0', 'Коэффициент сдвига'),
         ('E', 'E (упругость):', '1.0', 'Модуль упругости Юнга'),
         ('rho', 'r (плотность):', '1.0', 'Массовая плотность'),
         ('I', 'I (инерция):', '1.0', 'Момент инерции'),
         ('A', 'A (площадь):', '1.0', 'Площадь поперечного сечения'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления'),
         ('C1', 'С1 (коэфф):', '1.0', 'Коэффициент'),
         ('C2', 'С2 (коэфф):', '1.0', 'Коэффициент'),
         ('N', 'N (сумма):', '20', 'Кол-во слагаемых в сумме')]
    ),
    # ── Задача 12 ──
    (
        'Задача 8–ая',
        'Вязкоупругое полотно с защемлено–просто поддерживаемыми (clamped–simply supported) условиями.',
        solve_task12,
        [('c', 'c (скорость):', '1.0', 'Скорость продольного движения'),
         ('y', 'y (время):', '1.0', 'Время запаздывания'),
         ('alpha', 'a (упругость):', '1.0', 'Параметр упругости'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления'),
         ('C1', 'С1 (коэфф):', '1.0', 'Коэффициент'),
         ('C2', 'С2 (коэфф):', '1.0', 'Коэффициент'),
         ('N', 'N (сумма):', '20', 'Кол-во слагаемых в сумме')]
    ),
    # ── Задача 13 ──
    (
        'Задача 9–ая',
        'Вязкоупругое полотно со смешанными однородными условиями: заделка (защемление) слева – свободный конец справа',
        solve_task13,
        [('c', 'c (скорость):', '1.0', 'Скорость продольного движения'),
         ('y', 'y (время):', '1.0', 'Время запаздывания'),
         ('alpha', 'a (упругость):', '1.0', 'Параметр упругости'),
         ('l', 'l (длина):', '3.141592', 'Длина закрепления'),
         ('C1', 'С1 (коэфф):', '1.0', 'Коэффициент'),
         ('C2', 'С2 (коэфф):', '1.0', 'Коэффициент'),
         ('N', 'N (сумма):', '20', 'Кол-во слагаемых в сумме')]
    ),
    # ── Задача 14 ──
    (
        'Оптимальное управление — Полотно',
        'x_tt+2v₀x_st+(v₀²-c²)x_ss+(D/m)x_ssss = u(s,t)\n'
        'J(u)=∫[(x(s,T)-y₀)²+(xₜ-y₁)²]ds → min,  ||u||≤R\n',
        None,   # специальный вызов
        [('v0','v₀:','0.15',''),('c','c:','1.0',''),
         ('D','D:','0.005',''),('m','m:','1.0',''),
         ('A0','A₀:','1.0','Начальное отклонение на свободном конце'),
         ('tol','Точность:','1e-7','Порог для нормы проекционного градиента')]
    ),
    # ── Задача 15 ──
    (
        'Оптимальное управление — Короткая балка',
        'ρA·w_tt + EI·w_xxxx = u(x,t)\n'
        'Шарнирные ГУ: w(0)=w_xx(0)=0, w(l)=w_xx(l)=0\n'
        'J(u)=∫[(w(x,T))²+(wₜ(x,T))²]dx → min,  ||u||≤R\n',
        None,   # специальный вызов
        [('rhoA','ρA (кг/м):','1.0','Погонная масса ρA'),
         ('EI',  'EI (Н·м²):','0.01','Изгибная жёсткость EI')]
    ),
]


class MainWindow(QMainWindow):
    NAMES = [
        'Задача 1','Задача 2','Задача 3','Задача 4',
        'Задача 5','Задача 6','Задача 7','Задача 8',
        'Задача 9','Задача 10','Задача 11','Задача 12',
        'Задача 13','Опт. управление','Опт. балка',
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Гиперболические процессы — Даудов М.Г.')
        self.setGeometry(0, 0, 1500, 800)
        self._build()
        self.setMaximumHeight(800)  # ← максимальная высота
        self.setMinimumHeight(200)  # ← минимальная
        #self.centralWidget().setStyleSheet("border: 1px solid #000000;")


    def _build(self):
        cw = QWidget(); self.setCentralWidget(cw)
        root = QVBoxLayout(cw); root.setSpacing(0); root.setContentsMargins(0,0,0,0)

        # TopBar
        top = QWidget(); top.setFixedHeight(44)
        top.setStyleSheet('background:#f0f0f0;border-bottom:2px solid #000000;')
        tl = QHBoxLayout(top); tl.setContentsMargins(16,0,16,0); tl.setSpacing(8)
        logo = QLabel('⚗  Гиперболические процессы со смешанной производной')
        logo.setFont(QFont('', 11, QFont.Bold)); logo.setStyleSheet('color:#000000;')
        self._task_lbl = QLabel(''); self._task_lbl.setStyleSheet('color:#000000;font-size:11px;')
        self._btn_home = QPushButton('🏠  Главная'); self._btn_home.setObjectName('btn_home')
        self._btn_home.setFixedHeight(30)
        self._btn_home.setStyleSheet("color: #000000;")
        tl.addWidget(logo); tl.addStretch()
        tl.addWidget(self._task_lbl); tl.addWidget(self._btn_home)
        root.addWidget(top)

        # Стек
        self._stack = QStackedWidget(); root.addWidget(self._stack, 1)

        # Страницы
        self._home = HomePage(); self._stack.addWidget(self._home)  # idx 0

        self._pages = []
        for i,(title,eq,solver,params) in enumerate(TASK_DEFS):
            page = TaskPage(i, title, eq, solver, params)
            page.status_changed.connect(self._status.showMessage
                                        if hasattr(self,'_status') else lambda x:None)
            self._pages.append(page)
            self._stack.addWidget(page)   # idx 1..11

        # Статус-бар
        self._status = QStatusBar(); self.setStatusBar(self._status)
        self._status.showMessage('Выберите задачу')
        for p in self._pages:
            p.status_changed.connect(self._status.showMessage)

        # Меню
        mb = self.menuBar()
        fm = mb.addMenu('Файл')
        fm.addAction(QAction('Главная', self, triggered=self._go_home))
        fm.addSeparator()
        fm.addAction(QAction('Выход', self, triggered=self.close))
        tm = mb.addMenu('Задачи')
        for i,name in enumerate(self.NAMES):
            a = QAction(name, self); a.triggered.connect(lambda _,idx=i: self._open(idx))
            tm.addAction(a)
        hm = mb.addMenu('Справка')
        hm.addAction(QAction('О программе', self, triggered=self._about))

        # Сигналы
        self._home.task_selected.connect(self._open)
        self._btn_home.clicked.connect(self._go_home)
        self._go_home()

    def _open(self, idx):
        self._stack.setCurrentIndex(idx+1)
        self._task_lbl.setText(f'/  {self.NAMES[idx]}')
        self._status.showMessage(f'Открыта: {self.NAMES[idx]}')

    def _go_home(self):
        self._stack.setCurrentIndex(0)
        self._task_lbl.setText('')
        self._status.showMessage('Выберите задачу')

    def _about(self):
        QMessageBox.information(self,'О программе',
            'Программный комплекс\n'
            '«Математическое моделирование гиперболических процессов\n'
            'со смешанной производной по времени»\n\n'
            'Задачи 1–13 — аналитические решения\n'
            'Оптимальное управление — градиентный метод\n\n'
            'РГУ им. А.Н. Косыгина\n'
            'Студент: Даудов М.Г.\n'
            'Науч. рук.: Романенков А.М.')


# ══════════════════════════════════════════════════════════════
# ТОЧКА ВХОДА
# ══════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(LIGHT)
    fnt = QFont()
    fnt.setPointSize(12 if platform.system()=='Darwin' else 10)
    app.setFont(fnt)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()