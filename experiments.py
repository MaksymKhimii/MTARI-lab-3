"""
Експерименти ЛР №3 (варіант 5, функція Гріванка, ABC).
Кожна конфігурація — 30 незалежних прогонів (seed = 0..29).

Запуск:  python experiments.py          (кілька хвилин)
         python experiments.py --show   (вивести збережені результати)
Результати: results/summary.json, графіки — figures/*.png
"""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abc_algorithm import ABCConfig, run_abc
from pso import PSOConfig, run_pso

SEEDS = range(30)
TARGET = 1e-6          # поріг «успіху»: знайдено глобальний мінімум
STUCK = 5e-3           # найближчий локальний мінімум має f ≈ 0.0074
BUDGET = 40040         # бюджет оцінок f, як у PSO з ЛР №2
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

CLASSIC = ABCConfig()
D = CLASSIC.d


CACHE = {}             # та сама конфігурація в різних таблицях рахується один раз


def run_many(cfg):
    key = repr(cfg)
    if key not in CACHE:
        CACHE[key] = _run_many(cfg)
    return CACHE[key]


def _run_many(cfg):
    if isinstance(cfg, PSOConfig):
        runs = [run_pso(replace(cfg, seed=s)) for s in SEEDS]
        n = cfg.n_particles
        evals = n + n * np.arange(1, cfg.max_iter + 1)
        all_evals = [evals] * len(runs)
    else:
        runs = [run_abc(replace(cfg, seed=s)) for s in SEEDS]
        all_evals = [r.evals_history for r in runs]
    f = np.array([r.best_f for r in runs])
    # скільки оцінок f знадобилось, щоб best-so-far став < TARGET
    hit = [int(e[np.argmax(r.history < TARGET)])
           for r, e in zip(runs, all_evals) if r.best_f < TARGET]
    best_run = runs[int(np.argmin(f))]
    s = {
        "best": float(f.min()), "mean": float(f.mean()), "std": float(f.std()),
        "median": float(np.median(f)), "worst": float(f.max()),
        "success": int((f < TARGET).sum()), "stuck": int((f > STUCK).sum()),
        "evals_to_target": float(np.mean(hit)) if hit else None,
        "iters": len(best_run.history),
        "evals": float(np.mean([r.n_evals for r in runs])),
        "time": float(np.mean([r.time_s for r in runs])),
        "best_seed": int(np.argmin(f)), "best_x": best_run.best_x.tolist(),
        "all_f": f.tolist(),
    }
    curves = {"hist": np.array([r.history for r in runs]), "evals": all_evals[0]}
    if not isinstance(cfg, PSOConfig):
        s["scouts"] = float(np.mean([r.n_scouts for r in runs]))
        curves["div"] = np.array([r.diversity for r in runs])
        m = np.median(curves["div"], axis=0)
        s["diversity"] = {p: float(m[int(len(m) * p / 100) - 1]) for p in (10, 25, 50, 75, 100)}
    return s, curves


HEADER = (f"  {'':<28} {'best':>7} {'mean ± std':>15} {'медіана':>7} {'f<1e-6':>6} "
          f"{'за оцін.':>8} {'f>0.005':>7} {'scout':>5} {'оцінок':>6} {'час,с':>5}")


def fmt(s):
    to_target = f"{s['evals_to_target']:.0f}" if s["evals_to_target"] else "-"
    scouts = f"{s['scouts']:.1f}" if "scouts" in s else "-"
    return (f"{s['best']:>7.1e} {s['mean']:.4f} ± {s['std']:.4f} {s['median']:>7.1e} "
            f"{s['success']:>3}/{len(SEEDS)} {to_target:>8} {s['stuck']:>7} {scouts:>5} "
            f"{s['evals']:>6.0f} {s['time']:>5.2f}")


def conv_plot(curves, title, fname, key="hist", by_evals=False,
              ylabel="best-so-far f (медіана, 30 прогонів)"):
    plt.figure(figsize=(7, 4))
    lo = max(min(np.median(c[key], axis=0).min() for c in curves.values()) / 10, 1e-14)
    for label, c in curves.items():
        med = np.median(c[key], axis=0)
        q1, q3 = np.percentile(c[key], [25, 75], axis=0)
        it = c["evals"] if by_evals else np.arange(1, len(med) + 1)
        line, = plt.semilogy(it, np.maximum(med, lo), label=label, lw=1.8)
        plt.fill_between(it, np.maximum(q1, lo), np.maximum(q3, lo),
                         color=line.get_color(), alpha=0.15)
    plt.xlabel("Кількість оцінок f" if by_evals else "Ітерація")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(bottom=lo)
    plt.grid(alpha=0.3, which="both")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/{fname}", dpi=150)
    plt.close()


def experiment(name, configs, title, fname, by_evals=False):
    print(f"\n=== {name} ===\n{HEADER}", flush=True)
    out, curves = {}, {}
    for label, cfg in configs.items():
        out[label], curves[label] = run_many(cfg)
        print(f"  {label:<28} {fmt(out[label])}", flush=True)
    conv_plot(curves, title, fname, by_evals=by_evals)
    return out, curves


TITLES = {"main": "Класичний ABC vs ABC + gbest (d = 30)", "limit": "Вплив limit",
          "sn": "Розмір колонії (однаковий бюджет оцінок f)",
          "improve": "Вдосконалення", "pso": "ABC vs PSO (≈ 40 000 оцінок f)"}


def show_saved():
    """Виводить збережені результати останнього запуску без перерахунку."""
    with open("results/summary.json", encoding="utf-8") as fh:
        saved = json.load(fh)
    print("Збережені результати з results/summary.json")
    for key, group in saved.items():
        print(f"\n=== {TITLES[key]} ===\n{HEADER}")
        for label, s in group.items():
            print(f"  {label:<28} {fmt(s)}")


if __name__ == "__main__":
    if "--show" in sys.argv:
        show_saved()
        sys.exit()

    summary = {}

    # 1. Основний експеримент варіанта: класичний ABC vs ABC + gbest
    summary["main"], _ = experiment(
        "Класичний ABC vs ABC + gbest (d = 30)",
        {"класичний ABC": CLASSIC,
         **{f"ABC + gbest, c = {c}": replace(CLASSIC, c=c) for c in (0.1, 0.3, 0.5)}},
        "Гріванк, d = 30: класичний ABC vs ABC + gbest", "conv_main.png")

    # 2. Вплив limit (класичний ABC)
    summary["limit"], _ = experiment(
        "Вплив limit",
        {f"limit = {k}d = {int(k * D)}": replace(CLASSIC, limit=k * D)
         for k in (0.5, 1, 2, 5, 10, 20)},
        "Вплив limit (класичний ABC, SN = 20, d = 30)", "conv_limit.png")

    # 3. Розмір колонії при однаковому бюджеті оцінок f
    summary["sn"], _ = experiment(
        "Розмір колонії (однаковий бюджет оцінок f)",
        {f"SN = {n}": replace(CLASSIC, sn=n, max_iter=None, max_evals=BUDGET)
         for n in (10, 20, 50)},
        "Розмір колонії (класичний ABC, d = 30)", "conv_sn.png", by_evals=True)

    # 4. Вдосконалення: амплітуда кроку, адаптивний limit, вибір сусіда
    summary["improve"], cur = experiment(
        "Вдосконалення",
        {"класичний ABC": CLASSIC,
         "a(t) = 1 − t/T": replace(CLASSIC, step="linear"),
         "a(t) + gbest, c = 0.5": replace(CLASSIC, step="linear", c=0.5),
         "сусід P(k) ~ 1/f": replace(CLASSIC, neighbour="better"),
         "limit(t), limit0 = 0.5d": replace(CLASSIC, limit=0.5 * D, limit_schedule="linear"),
         "limit(t), limit0 = 1d": replace(CLASSIC, limit=D, limit_schedule="linear")},
        "Вдосконалення ABC (SN = 20, d = 30)", "conv_improve.png")
    conv_plot(cur, "Різноманітність колонії", "diversity.png", key="div",
              ylabel="середня відстань до центру (медіана)")

    # 5. ABC vs PSO з ЛР №2 (той самий бюджет)
    summary["pso"], _ = experiment(
        "ABC vs PSO (≈ 40 000 оцінок f)",
        {"класичний ABC": CLASSIC,
         "ABC + gbest, c = 0.5": replace(CLASSIC, c=0.5),
         "PSO ω = 0.7": PSOConfig(mode="classic", w=0.7, c1=1.5, c2=1.5),
         "PSO Clerc": PSOConfig(mode="clerc", chi=0.729, c1=2.05, c2=2.05),
         "PSO Clerc, кільце (4 сусіди)": PSOConfig(mode="clerc", chi=0.729, c1=2.05, c2=2.05,
                                                   topology="ring", ring_k=2)},
        "ABC vs PSO (d = 30)", "conv_pso.png", by_evals=True)

    with open("results/summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("\nЗбережено results/summary.json і figures/*.png")
