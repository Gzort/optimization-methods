"""
Рисунки для отчета: поверхность, архив на линиях уровня, сходимость,
сравнение методов. Все серии запусков выполняются здесь же.

    python demo.py --func cross_in_tray --runs 30
"""
import argparse
import os

os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from functions import get_function
from run import PLAN, HERE, batch, dump, table, trial


def surface_grid(tf, n=401):
    """Сетка значений функции для фоновых рисунков."""

    xs = np.linspace(*tf.bounds[0], n)
    ys = np.linspace(*tf.bounds[1], n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.array([tf(p) for p in np.column_stack((X.ravel(), Y.ravel()))])
    return X, Y, Z.reshape(X.shape)


def fig_surface(tf, out):
    """3D-поверхность."""

    X, Y, Z = surface_grid(tf, 201)
    fig = plt.figure(figsize=(7, 5.5), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="plasma", rcount=120, ccount=120, linewidth=0)
    ax.set(xlabel="x1", ylabel="x2", title=f"Поверхность {tf.title}")
    fig.savefig(out / "surface.png", dpi=150)
    plt.close(fig)


def fig_contour(tf, out, raw):
    """Архив в четыре момента поиска и след рекорда."""

    snaps = raw["snapshots"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), constrained_layout=True)
    X, Y, Z = surface_grid(tf, 201)
    levels = np.linspace(Z.min(), 0.0, 35)
    for k, (ax, (nfe, label, pts)) in enumerate(zip(axes.flat, snaps)):
        ax.contourf(X, Y, Z, levels=levels, cmap="plasma")
        trace = np.array([p for n, p in raw["trajectory"] if n <= nfe])
        ax.plot(trace[:, 0], trace[:, 1], "c-", lw=1.1, label="след рекорда")
        ax.scatter(pts[:, 0], pts[:, 1], s=16, c="lime", edgecolors="k",
                   linewidths=0.3, zorder=3, label="архив")
        ax.scatter(*trace[-1], marker="*", s=150, c="gold", edgecolors="k",
                   linewidths=0.5, zorder=4, label="рекорд")
        ax.set(xlabel="x1", ylabel="x2", title=f"{label}, NFE={nfe}",
               xlim=(tf.lower[0], tf.upper[0]), ylim=(tf.lower[1], tf.upper[1]))
        ax.legend(loc="upper right", fontsize=7)
    fig.savefig(out / "contour.png", dpi=150)
    plt.close(fig)


def fig_convergence(tf, out, raw):
    """Ошибка рекорда по вычислениям, события отжига и порог успеха."""

    h = np.asarray(raw["history"])
    e = np.maximum((h - tf.f_star) / max(1.0, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.5, label="ошибка рекорда")
    ups = [n for n, name in raw["switches"] if name == "отжиг принял худшее решение"]
    for i, n in enumerate(ups):
        ax.axvline(n, color="tab:orange", alpha=0.35, lw=1,
                   label="принято ухудшение" if i == 0 else None)
    ax.axhline(tf.eps, color="r", ls="--", label="порог успеха")
    ax.set(xlabel="число вычислений f", ylabel="max(e, 1e-12)",
           title="Сходимость гибрида, seed=1")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)


def fig_boxplot(tf, out, series):
    """Ящики с диаграммами ошибки трех методов."""

    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    data = [np.log10(np.maximum([r["err"] for r in rows], 1e-12))
            for rows in series.values()]
    ax.boxplot(data, tick_labels=["ACO_R + SA", "ACO_R", "SA"])
    ax.axhline(np.log10(tf.eps), color="r", ls="--", label="порог успеха")
    ax.set(ylabel="lg max(e, 1e-12)",
           title=f"Ошибки за {len(next(iter(series.values())))} запусков")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(out / "boxplot.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Рисунки и серии, вариант 9")
    ap.add_argument("--func", default="cross_in_tray")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    if a.runs < 30:
        ap.error("нужно не меньше 30 запусков")
    try:
        tf = get_function(a.func)
        if tf.constraints:
            raise ValueError("вариант 9 без дополнительных ограничений")
    except (ValueError, KeyError) as e:
        ap.error(str(e))

    img = HERE / "img"
    if a.func != "cross_in_tray":
        img = img / a.func.replace("~", "_")
    img.mkdir(parents=True, exist_ok=True)

    series = {}
    for name, method in PLAN.items():
        rows = batch(method, tf, a.runs, a.nfe)
        series[name] = rows
        dump(HERE / "results" / f"{name}_{a.func}.csv", rows)
        print(name, table(rows), flush=True)
    summary = [{"method": n, **table(rows)} for n, rows in series.items()]
    dump(HERE / "results" / f"summary_{a.func}.csv", summary)

    _, raw = trial(PLAN["hybrid"], tf, a.nfe, seed=1)  # seed=1 только для рисунков
    fig_surface(tf, img)
    fig_contour(tf, img, raw)
    fig_convergence(tf, img, raw)
    fig_boxplot(tf, img, series)
    print("Готово:", img)


if __name__ == "__main__":
    main()
