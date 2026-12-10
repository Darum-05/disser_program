"""Проверки задачи №14. Запуск из PyCharm или командой python verify_web.py."""
import json
import platform
from unittest.mock import patch
import numpy as np
import scipy
from numpy.polynomial import Polynomial
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from main import _fwd, _adj, _WebDiscretization, solve_optimal

PARAMETERS = (0.15, 1.0, 0.005, 1.0)


def integral_q(value, s, t):
    return float(trapezoid(trapezoid(value, x=t, axis=1), x=s))


def terminal_cost(x, v, targets, s):
    return float(trapezoid((x[:, -1]-targets[0])**2 + (v[:, -1]-targets[1])**2, x=s))


def manufactured(ns, nt, *, free_end, speed=0.15):
    length = np.pi
    s = np.linspace(0.0, length, ns)
    t = np.linspace(0.0, 0.2, nt)
    r = Polynomial([0.0, 1.0/length])
    if free_end:
        shape = (6*r**2-4*r**3+r**4)/3
        beta = 0.3
    else:
        shape = (4*r*(1-r))**6
        beta = 0.0
    p, ps, pss, p4 = (shape.deriv(n)(s) for n in (0, 1, 2, 4))
    f = np.cos(2*t) + beta*np.sin(2*t)
    ft = -2*np.sin(2*t) + 2*beta*np.cos(2*t)
    force = ((-4*p + (speed**2-1)*pss + 0.005*p4)[:, None] * f
             + 2*speed*ps[:, None]*ft)
    x, v = _fwd(p*f[0], p*ft[0], force, s, t, speed, 1.0, 0.005, 1.0)
    assert np.all(x[0] == 0) and np.all(v[0] == 0)
    np.testing.assert_allclose(x[1:, 0], p[1:]*f[0])
    np.testing.assert_allclose(v[1:, 0], p[1:]*ft[0])
    def relative(actual, exact):
        # Та же прямоугольная норма, что в старом контрольном тесте.
        return float(np.linalg.norm(actual-exact)/np.linalg.norm(exact))
    return dict(Ns=ns, Nt=nt, e_x=relative(x[:, -1], p*f[-1]),
                e_xt=relative(v[:, -1], p*ft[-1]))


def gradient_test():
    s = np.linspace(0, np.pi, 25)
    t = np.linspace(0, 0.4, 101)
    r = s / s[-1]
    phi0 = (6*r**2-4*r**3+r**4)/3
    phi1 = 0.2*phi0
    targets = 0.1+0.2*r, -0.15+0.4*r
    control = 0.25*(1+r[:, None])*np.cos(2*t)
    direction = (0.3 + r[:, None]**2)*(1+t)
    direction /= np.sqrt(integral_q(direction**2, s, t))
    def state(u):
        return _fwd(phi0, phi1, u, s, t, *PARAMETERS)
    x, v = state(control)
    value = terminal_cost(x, v, targets, s)
    gradient = _adj(x, v, *targets, s, t, *PARAMETERS)
    pairing = integral_q(gradient*direction, s, t)
    eps = 1e-4
    def cost(delta):
        return terminal_cost(*state(control+delta*direction), targets, s)
    difference = (cost(eps)-cost(-eps))/(2*eps)
    np.testing.assert_allclose(pairing, difference, rtol=1e-7, atol=5e-10)

    errors = [abs(cost(step)-value-step*pairing) for step in (.04, .02, .01, .005)]
    orders = np.log2(np.array(errors[:-1])/errors[1:])
    np.testing.assert_allclose(orders, 2.0, atol=2e-5)
    # Отдельные узлы на четырёх углах проверяют половинные веса по s и t.
    corner_error = []
    for i, j in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
        d = np.zeros_like(control)
        d[i, j] = 1.0
        z, zt = _fwd(np.zeros_like(s), np.zeros_like(s), d, s, t, *PARAMETERS)
        exact = 2*trapezoid((x[:, -1]-targets[0])*z[:, -1]
                            + (v[:, -1]-targets[1])*zt[:, -1], x=s)
        corner_error.append(abs(integral_q(gradient*d, s, t)-exact))
    assert max(corner_error) < 1e-11
    return dict(central=difference, adjoint=pairing, difference=abs(difference-pairing),
                orders=orders.tolist(), corner_max_abs=float(max(corner_error)))


def ball_test():
    # На малой сетке собираем терминальный оператор прямыми решениями на базисе.
    # Это позволяет независимо проверить минимум через SVD при обоих режимах R.
    s, t = np.linspace(0, 1, 5), np.linspace(0, 1.5, 13)
    ns, nt = len(s), len(t)
    ws = np.full(ns, s[1]-s[0])
    wt = np.full(nt, t[1]-t[0])
    ws[[0, -1]] *= 0.5
    wt[[0, -1]] *= 0.5
    wc = np.sqrt(ws[:, None]*wt).ravel()
    wy = np.sqrt(np.r_[ws, ws])
    zeros = np.zeros(ns)
    phi0 = (6*s**2-4*s**3+s**4)/3
    free_x, free_v = _fwd(phi0, zeros, np.zeros((ns, nt)), s, t, *PARAMETERS)
    free = wy * np.r_[free_x[:, -1], free_v[:, -1]]
    response = np.empty((2*ns, ns*nt))
    for j in range(ns*nt):
        d = np.zeros((ns, nt))
        d.flat[j] = 1/wc[j]
        z, zt = _fwd(zeros, zeros, d, s, t, *PARAMETERS)
        response[:, j] = wy * np.r_[z[:, -1], zt[:, -1]]
    left, singular, right = np.linalg.svd(response, full_matrices=False)
    kept = singular > 1e-12*singular[0]
    singular, right = singular[kept], right[kept]
    projected = left[:, kept].T @ free
    def solution(multiplier):
        return -right.T @ (singular * projected / (singular**2+multiplier))

    results = []
    for radius in (0.08, 5.0):
        best = solution(0.0)
        if np.linalg.norm(best) > radius:
            upper = 1.0
            while np.linalg.norm(solution(upper)) > radius:
                upper *= 2
            penalty = brentq(lambda mu: np.linalg.norm(solution(mu))-radius, 0.0, upper)
            best = solution(penalty)
        benchmark = float(np.linalg.norm(free + response @ best)**2)
        result = solve_optimal(s, t, R=radius, max_iter=3000, tol=1e-8)
        hist = result['J_hist']
        value = terminal_cost(result['x_opt'], result['xt_opt'], (zeros, zeros), s)
        norm = np.sqrt(integral_q(result['u_k']**2, s, t))
        np.testing.assert_allclose(value, hist[-1], atol=2e-12)
        np.testing.assert_allclose(hist[0], free@free, atol=2e-12)
        np.testing.assert_allclose(value, benchmark, atol=2e-9, rtol=1e-8)
        assert np.all(np.diff(hist) <= 2e-14) and norm <= radius+2e-12
        assert len(hist) == result['iterations']+1
        assert (result['status']=='converged'
                and result['projected_gradient_norm'] <= result['stopping_threshold'])
        if radius == 0.08:
            np.testing.assert_allclose(norm, radius, atol=1e-9)
        else:
            assert norm < radius-1e-5
        results.append(dict(R=radius, J0=hist[0], J=value, J_svd=benchmark,
                            norm=norm, steps=result['iterations'], status=result['status']))
    zero = solve_optimal(s, t, R=0.0, max_iter=25)
    assert zero['status']=='converged' and len(zero['J_hist'])==1
    assert np.count_nonzero(zero['u_k'])==0
    limited = solve_optimal(s, t, R=5.0, max_iter=1, tol=1e-14)
    assert limited['status']=='iteration_limit' and len(limited['J_hist'])==2
    # Имитируем отказ всех проб Армихо, чтобы проверить сообщение об остановке.
    with patch.object(_WebDiscretization, 'objective', return_value=0.0):
        rejected = solve_optimal(s, t, R=5.0, max_iter=1)
        assert rejected['status']=='line_search_failed' and rejected['iterations']==0
    return results


def run():
    compact = [manufactured(n, nt, free_end=False) for n, nt in [(21,201),(41,801),(81,3201)]]
    tip = [manufactured(n, nt, free_end=True) for n, nt in [(21,81),(41,161),(81,321)]]
    for table in (compact, tip):
        for coarse, fine in zip(table, table[1:]):
            assert fine['e_x'] < coarse['e_x']/3 and fine['e_xt'] < coarse['e_xt']/3
    for speed in (0.0, 1.0, 1.25):
        check = manufactured(41, 161, free_end=True, speed=speed)
        assert max(check['e_x'],check['e_xt']) < 0.008
    return dict(Python=platform.python_version(), NumPy=np.__version__, SciPy=scipy.__version__,
                nominal=dict(v0=0.15,c=1.0,D=0.005,m=1.0,l=np.pi),
                compact=compact, free_end=tip, gradient=gradient_test(), ball=ball_test())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False, allow_nan=False))
