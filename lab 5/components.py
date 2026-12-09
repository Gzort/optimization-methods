"""
Отдельные компоненты гибрида варианта 9: ACO_R и имитация отжига.
Используются для сравнения с гибридом при одинаковом бюджете.
"""
import numpy as np


def _check_bounds(bounds):
    """Проверяет и разбирает границы области поиска."""

    b = np.asarray(bounds, dtype=float)
    if b.shape != (2, 2) or not np.all(np.isfinite(b)):
        raise ValueError("Ожидается массив границ формы (2, 2) с конечными значениями")
    if np.any(b[:, 0] >= b[:, 1]):
        raise ValueError("Каждая верхняя граница должна быть строго больше нижней")
    return b[:, 0], b[:, 1]


def _weights(k, q):
    """Веса рангов архива ACO_R."""

    ranks = np.arange(1, k + 1)
    w = np.exp(-((ranks - 1) ** 2) / (2.0 * (q * k) ** 2))
    return w / w.sum()


def aco_r(f, bounds, max_nfe=10_000, seed=None, *,
          archive=25, ants=5, q=0.2, xi=1.0):
    """
    Муравьиный алгоритм ACO_R для непрерывной задачи.

    Каждый муравей выбирает решение-ядро из архива по весам рангов и
    строит гауссова кандидата. Кандидат всегда попадает в архив,
    худшее решение уходит. Возвращает dict(x, f, nfe).
    """

    lo, hi = _check_bounds(bounds)
    if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
        raise ValueError("Бюджет должен быть целым и положительным")
    rng = np.random.default_rng(seed)
    k = min(archive, max_nfe)
    pts = rng.uniform(lo, hi, size=(k, 2))
    vals = np.array([float(f(p.copy())) for p in pts])
    cum = np.cumsum(_weights(k, q))
    nfe = k
    while nfe < max_nfe:
        for _ in range(min(ants, max_nfe - nfe)):
            j = min(int(np.searchsorted(cum, rng.random(), side="right")), k - 1)
            if k > 1:
                dist = np.sum(np.abs(pts - pts[j]), axis=0) / (k - 1)
            else:
                dist = 0.05 * (hi - lo)
            cand = np.clip(pts[j] + rng.normal(size=2) * xi * dist, lo, hi)
            fv = float(f(cand.copy()))
            nfe += 1
            # новое решение всегда принимается, худшее покидает архив
            pts = np.vstack((pts, cand))
            vals = np.append(vals, fv)
            keep = np.argsort(vals, kind="stable")[:k]
            pts, vals = pts[keep], vals[keep]
    best = int(np.argmin(vals))
    return {"x": pts[best].copy(), "f": float(vals[best]), "nfe": nfe}


def annealing(f, bounds, max_nfe=10_000, seed=None, *,
              t_start=0.4, t_end=1e-8, step0=0.08, step1=1e-5):
    """
    Имитация отжига с гауссовым шагом и геометрическим охлаждением.

    Возвращает dict(x, f, nfe) - лучшую посещенную точку.
    """

    lo, hi = _check_bounds(bounds)
    if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
        raise ValueError("Бюджет должен быть целым и положительным")
    rng = np.random.default_rng(seed)
    x = rng.uniform(lo, hi)
    fx = float(f(x.copy()))
    bx, bf = x.copy(), fx
    span = hi - lo
    for i in range(1, max_nfe):
        part = i / max(1, max_nfe - 1)
        temp = t_start * (t_end / t_start) ** part
        step = step0 * (step1 / step0) ** part
        y = np.clip(x + rng.normal(size=2) * step * span, lo, hi)
        fy = float(f(y.copy()))
        # улучшение принимается сразу, ухудшение - по Метрополису
        if fy - fx <= 0 or rng.random() < np.exp(-(fy - fx) / temp):
            x, fx = y, fy
        if fy < bf:
            bx, bf = y.copy(), fy
    return {"x": bx, "f": bf, "nfe": max_nfe}
