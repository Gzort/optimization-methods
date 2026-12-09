"""
Самостоятельная часть: сравнение компонентов по отдельности и
исследование чувствительности параметров ACO_R.

    python study.py
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from components import aco_r, annealing
from functions import get_function
from run import HERE, batch, dump, table


TF = get_function("cross_in_tray")
RUNS, NFE = 30, 10_000


def compare(out_results, out_img):
    """Оба компонента по отдельности на Cross-in-tray."""

    rows_aco = batch(aco_r, TF, RUNS, NFE)
    rows_sa = batch(annealing, TF, RUNS, NFE)
    dump(out_results / "aco_alone.csv", rows_aco)
    dump(out_results / "sa_alone.csv", rows_sa)
    dump(out_results / "components_alone.csv",
         [{"method": n, **table(r)} for n, r in (("ACO_R", rows_aco), ("SA", rows_sa))])
    print("ACO_R:", table(rows_aco), flush=True)
    print("SA:   ", table(rows_sa), flush=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    data = [np.log10(np.maximum([r["err"] for r in rows], 1e-16))
            for rows in (rows_aco, rows_sa)]
    ax.boxplot(data, tick_labels=["ACO_R", "SA"])
    ax.axhline(np.log10(TF.eps), color="r", ls="--", label="порог успеха")
    ax.set(ylabel="lg max(e, 1e-16)", title="Компоненты по отдельности")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(out_img / "components.png", dpi=150)
    plt.close(fig)
    return rows_aco


def sweep(base_rows, out_results, out_img):
    """Доля успехов ACO_R при изменении одного параметра."""

    # для этого метода выбраны: острота весов q, число муравьев m, доля ядер xi
    grid = {
        "q": ([0.05, 0.1, 0.2, 0.5, 1.0, 2.0], 0.2),
        "ants": ([1, 2, 5, 10, 20, 40], 5),
        "xi": ([0.2, 0.5, 0.75, 1.0, 1.5, 2.5], 1.0),
    }
    titles = {"q": "острота весов q", "ants": "муравьев на итерацию m",
              "xi": "ширина ядер xi"}
    summary, all_rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, (name, (values, default)) in zip(axes, grid.items()):
        rates = []
        for v in values:
            rows = base_rows if v == default else batch(aco_r, TF, RUNS, NFE,
                                                        method_params={name: v})
            rate = float(np.mean([r["ok"] for r in rows]))
            rates.append(rate)
            summary.append({"parameter": name, "value": v, "rate": rate,
                            "median_f": float(np.median([r["f"] for r in rows]))})
            all_rows += [{"parameter": name, "value": v, **r} for r in rows]
            print(name, v, rate, flush=True)
        ax.plot(values, rates, "s-", color="tab:purple")
        ax.set(xlabel=titles[name], ylabel="доля успехов", ylim=(-0.05, 1.05))
        ax.grid(alpha=0.3)
    fig.savefig(out_img / "sensitivity.png", dpi=150)
    plt.close(fig)
    dump(out_results / "sensitivity_sweep.csv", summary)
    dump(out_results / "sensitivity_sweep_runs.csv", all_rows)


def main():
    results = HERE / "results"
    img = HERE / "img"
    results.mkdir(exist_ok=True)
    img.mkdir(exist_ok=True)
    base_rows = compare(results, img)
    sweep(base_rows, results, img)
    print("Самостоятельная часть готова")


if __name__ == "__main__":
    main()
