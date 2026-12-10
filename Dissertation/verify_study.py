"""Проверка режимов статьи, нулевого управления и точного решения без запуска окна."""
from dataclasses import replace

import numpy as np

from experiments import Settings, make_plan, run_study
from main import _fwd, solve_optimal


def compute(p):
    return run_study(make_plan(p), solve_optimal, _fwd, lambda percent, text: None, lambda: None)


def main():
    study = compute(Settings())
    try:
        assert len(study.records) == 10
        by_pair = {(r.case.T, r.case.R): r for r in study.records}
        for r in study.records:
            m = r.metrics
            assert m["status"] == "converged" and m["residual"] <= m["threshold"]
            np.testing.assert_allclose(m["J_final"], m["norm_x"]**2 + m["norm_v"]**2)
            assert m["norm_u"] <= r.case.R + 1e-10
            assert len(r.history) == len(r.residuals) == len(r.alphas)+1
            assert np.all(np.diff(r.history) <= 1e-12)
        for key, expected in (((2, .4), 81.44723), ((2, .8), 98.51969), ((5, .1), 92.97451)):
            np.testing.assert_allclose(by_pair[key].metrics["reduction_pct"], expected, atol=0.002, rtol=0)
        assert by_pair[2, .4].metrics["norm_v"] > by_pair[2, 0].metrics["norm_v"]
        print("Серия статьи — 10 расчётов, проверены нормы, критерий остановки и три контрольные точки.")
    finally:
        study.close()
    p = replace(Settings(), mode="exact", T=0.2, nx=41, nt=161, meshes=(21,41,81), length=np.pi)
    study = compute(p)
    try:
        for coarse, fine in zip(study.records,study.records[1:]):
            for key in ("error_x","error_v"):
                assert fine.metrics[key] < coarse.metrics[key]/3
        print("На контрольной задаче ошибки x и xₜ уменьшились более чем втрое при каждом сгущении.")
    finally:
        study.close()


if __name__ == "__main__":
    main()
