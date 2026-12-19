"""
Візуалізація роботи ABC на 2D-функції Гріванка: контури функції, джерела колонії
і траєкторія найкращого джерела по ітераціях. Верхній ряд — класичний ABC,
нижній — ABC + gbest (c = 0.5).

Запуск:  python animate.py   →  figures/abc_griewank_2d.gif, figures/trajectory_2d.png
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from abc_algorithm import ABCConfig, run_abc
from pso import griewank

os.makedirs("figures", exist_ok=True)
ITERS, SN, SEED, ZOOM = 100, 10, 2, 12
NAMES = ["Класичний ABC", "ABC + gbest, c = 0.5"]
runs = [run_abc(ABCConfig(d=2, sn=SN, max_iter=ITERS, limit=20, c=c, seed=SEED,
                          record_positions=True)) for c in (0.0, 0.5)]
paths = [np.array(r.best_path) for r in runs]           # (ITERS+1, 2)
hists = [griewank(p) for p in paths]
for name, r, p in zip(NAMES, runs, paths):
    moves = int((np.abs(np.diff(p, axis=0)).sum(axis=1) > 0).sum())
    print(f"{name}: f* = {r.best_f:.2e} у точці {np.round(r.best_x, 4)}, "
          f"змін найкращого джерела: {moves}, scout: {r.n_scouts}")

# один прогін може бути випадковістю, тому перевіряємо ще й 30 прогонів
for name, c in zip(NAMES, (0.0, 0.5)):
    f = np.array([run_abc(ABCConfig(d=2, sn=SN, max_iter=ITERS, limit=20, c=c, seed=s)).best_f
                  for s in range(30)])
    print(f"{name}, 30 прогонів (d = 2): медіана f = {np.median(f):.1e}, "
          f"f < 1e-6: {(f < 1e-6).sum()}, f > 0.005: {(f > 5e-3).sum()}")


def grid(lim, n=300):
    a = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(a, a)
    return X, Y, griewank(np.stack([X, Y], axis=-1))


GRIDS = [(600, grid(600)), (ZOOM, grid(ZOOM))]


def draw_background():
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row, name in enumerate(NAMES):
        for col, (lim, g) in enumerate(GRIDS):
            a = axes[row, col]
            a.contourf(*g, 40, cmap="viridis")
            a.plot(0, 0, "w*", ms=13, mec="k", zorder=5)
            a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
            a.set_title(f"{name}: область ±{lim}", fontsize=11)
        a = axes[row, 2]
        a.set_yscale("log"); a.set_xlim(0, ITERS)
        a.set_ylim(max(min(h.min() for h in hists), 1e-16) / 3, max(h.max() for h in hists) * 3)
        a.set_title("Збіжність: best-so-far f", fontsize=11); a.set_xlabel("Ітерація")
        a.grid(alpha=0.3, which="both")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, axes


def draw_dynamic(axes):
    """Порожні об'єкти, які оновлюються на кожному кадрі."""
    art = []
    for row in range(2):
        pts = [axes[row, c].scatter([], [], c="red", s=22, edgecolors="white", linewidths=0.5, zorder=4)
               for c in range(2)]
        tr = [axes[row, c].plot([], [], "-o", c="orange", lw=1.3, ms=3, zorder=3)[0] for c in range(2)]
        conv, = axes[row, 2].plot([], [], "C1-", lw=2)
        art.append((pts, tr, conv))
    return art


def set_frame(art, t):
    for (pts, tr, conv), r, p, h in zip(art, runs, paths, hists):
        for s in pts:
            s.set_offsets(r.positions[t])
        for l in tr:
            l.set_data(p[:t + 1, 0], p[:t + 1, 1])
        conv.set_data(np.arange(t + 1), np.maximum(h[:t + 1], 1e-16))


# статичний рисунок для звіту
fig, axes = draw_background()
art = draw_dynamic(axes)
set_frame(art, ITERS)
fig.suptitle(f"Траєкторія найкращого джерела (помаранчева) і джерела після {ITERS} ітерацій (червоні)")
fig.savefig("figures/trajectory_2d.png", dpi=130)
plt.close(fig)

# анімація
fig, axes = draw_background()
art = draw_dynamic(axes)
title = fig.suptitle("")


def update(t):
    set_frame(art, t)
    title.set_text(f"ABC на функції Гріванка, d = 2 — ітерація {t}")
    return []


FuncAnimation(fig, update, frames=ITERS + 1, interval=150).save(
    "figures/abc_griewank_2d.gif", writer=PillowWriter(fps=7), dpi=70)
plt.close(fig)
print("Збережено figures/abc_griewank_2d.gif і figures/trajectory_2d.png")
