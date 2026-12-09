"""
Запуск гибрида и отдельных методов на тестовых функциях.

    python run.py --func cross_in_tray --seed 1       # один запуск
    python run.py --func cross_in_tray --runs 30      # серия со статистикой
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # один поток, как в протоколе битвы

import numpy as np

from components import aco_r, annealing
from functions import get_function
from optimizer import optimize

HERE = Path(__file__).resolve().parent
PLAN = {"hybrid": optimize, "aco": aco_r, "sa": annealing}


class OverBudget(RuntimeError):
    """Превышен внешний лимит вычислений функции."""


def trial(method, tf, max_nfe, seed, method_params=None):
    """
    Один запуск под внешним контролем: счетчик, границы, таймер.
    Возвращает строку измерений и сырой результат метода.
    """

    calls = 0
    reach = 0

    def wrapped(x):
        nonlocal calls, reach
        x = np.asarray(x, dtype=float)
        if x.shape != (2,) or not np.all(np.isfinite(x)):
            raise ValueError("метод передал некорректную точку")
        if np.any(x < tf.lower) or np.any(x > tf.upper):
            raise ValueError("метод вышел за границы области")
        if calls >= max_nfe:
            raise OverBudget("превышен бюджет вычислений")
        calls += 1
        v = tf(x)
        if reach == 0 and tf.error(v) <= tf.eps and tf.is_feasible(x):
            reach = calls
        return v

    t0 = time.perf_counter()
    raw = method(wrapped, list(tf.bounds), max_nfe=max_nfe, seed=seed,
                 **(method_params or {}))
    dt = time.perf_counter() - t0
    if dt > 60:
        raise RuntimeError("тайм-аут 60 секунд")

    x = np.asarray(raw["x"], dtype=float)
    if x.shape != (2,) or not tf.is_feasible(x):
        raise RuntimeError("метод вернул недопустимую точку")
    check = tf(x)  # контрольный пересчет вне таймера
    if calls != raw["nfe"] or not np.isclose(check, raw["f"], rtol=1e-12, atol=1e-14):
        raise RuntimeError("несовпадение значения или счетчика с внешней проверкой")
    diag = raw.get("diagnostics", {})
    row = {
        "seed": seed, "x1": float(x[0]), "x2": float(x[1]),
        "f": float(check), "err": float(tf.error(check)),
        "nfe": calls, "time": dt,
        "ok": int(tf.error(check) <= tf.eps),
        "reach": reach,
        "metro_checks": diag.get("checks", 0),
        "metro_worse": diag.get("replaced_worse", 0),
        "metro_better": diag.get("replaced_better", 0),
    }
    return row, raw


def batch(method, tf, runs, max_nfe, seed0=1, method_params=None):
    """Прогрев плюс серия запусков с последовательными зернами."""

    if runs < 1:
        raise ValueError("число запусков должно быть положительным")
    if tf.constraints:
        raise ValueError("вариант 9 не рассчитан на функции с ограничениями")
    kw = method_params or {}
    method(tf, tf.bounds, max_nfe=min(100, max_nfe), seed=0, **kw)  # прогрев
    return [trial(method, tf, max_nfe, s, method_params)[0]
            for s in range(seed0, seed0 + runs)]


def table(rows):
    """Сводные показатели серии для таблицы отчета."""

    fs = np.array([r["f"] for r in rows])
    es = np.log10(np.maximum([r["err"] for r in rows], 1e-12))
    return {"best": fs.min(), "median": np.median(fs), "worst": fs.max(),
            "rate": np.mean([r["ok"] for r in rows]),
            "time": np.mean([r["time"] for r in rows]),
            "nfe": np.mean([r["nfe"] for r in rows]),
            "med_lg": np.median(es), "iqr_lg": np.ptp(np.quantile(es, [0.25, 0.75]))}


def dump(path, rows):
    """Сохраняет измерения в CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="ЛР5, вариант 9: ACO_R + отжиг")
    ap.add_argument("--func", default="cross_in_tray")
    ap.add_argument("--method", choices=PLAN, default="hybrid")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    try:
        tf = get_function(a.func)
        rows = batch(PLAN[a.method], tf, a.runs, a.nfe, a.seed)
    except (ValueError, KeyError) as e:
        ap.error(str(e))
    for r in rows:
        tag = "успех" if r["ok"] else "не достигнут порог"
        print(f"seed={r['seed']}  x=({r['x1']:.8g}, {r['x2']:.8g})  "
              f"f={r['f']:.10g}  NFE={r['nfe']}  t={r['time']:.4f} c  {tag}")
        print("JSON:", json.dumps({"func": a.func, "method": a.method, **r},
                                  ensure_ascii=False))
    if a.runs > 1:
        s = table(rows)
        p = HERE / "results" / f"{a.method}_{a.func}.csv"
        dump(p, rows)
        print("| f лучш | f медиан | f худш | успех | время, c | NFE |")
        print("|---|---|---|---|---|---|")
        print(f"| {s['best']:.6g} | {s['median']:.6g} | {s['worst']:.6g} | "
              f"{s['rate']:.2f} | {s['time']:.4f} | {s['nfe']:.0f} |")
        print("Сохранено:", p)


if __name__ == "__main__":
    main()
