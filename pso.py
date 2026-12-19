"""
Particle Swarm Optimization (неперервний PSO) для мінімізації функції Гріванка.

Підтримує:
  * класичне оновлення з інерцією ω (const / лінійне спадання / випадкова);
  * констрікшн-фактор Клерка–Кеннеді χ;
  * обмеження швидкості v_max = k·(ub − lb);
  * топології gbest (повна) та lbest (кільце);
  * утримання області пошуку відсіканням (clip) з обнуленням швидкості.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import numpy as np


# функція мети
def griewank(x: np.ndarray) -> np.ndarray:
    """f(x) = 1/4000·Σx_i² − Π cos(x_i/√i) + 1.  x: (..., d) → (...)"""
    x = np.asarray(x, dtype=float)
    i = np.arange(1, x.shape[-1] + 1)
    return 1.0 + np.sum(x * x, axis=-1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=-1)


LB, UB = -600.0, 600.0


# налаштування
@dataclass
class PSOConfig:
    d: int = 30                  # розмірність
    n_particles: int = 40        # розмір рою
    max_iter: int = 1000         # кількість ітерацій
    mode: str = "classic"        # "classic" (ω, c1, c2) або "clerc" (χ, c1, c2)
    w: float = 0.7               # інерція для classic (ω = const)
    w_schedule: str = "const"    # "const" | "linear" | "random"
    w_max: float = 0.9           # для linear / random
    w_min: float = 0.4
    chi: float = 0.729           # констрікшн-фактор
    c1: float = 1.5              # когнітивний коефіцієнт
    c2: float = 1.5              # соціальний коефіцієнт
    vmax_frac: float | None = None   # v_max = vmax_frac·(ub − lb); None — без обмеження
    topology: str = "gbest"      # "gbest" | "ring"
    ring_k: int = 1              # кільце: k сусідів з кожного боку
    init_lb: float = LB          # межі ініціалізації (для експерименту
    init_ub: float = UB          # з несиметричним стартом)
    lb: float = LB
    ub: float = UB
    seed: int = 0
    record_positions: bool = False   # зберігати позиції для анімації


@dataclass
class PSOResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray          # best-so-far після кожної ітерації
    n_evals: int
    time_s: float
    positions: list = field(default_factory=list)


# алгоритм
def _inertia(cfg: PSOConfig, t: int, rng) -> float:
    if cfg.w_schedule == "const":
        return cfg.w
    if cfg.w_schedule == "linear":                      # 0.9 → 0.4
        return cfg.w_max - (cfg.w_max - cfg.w_min) * t / (cfg.max_iter - 1)
    if cfg.w_schedule == "random":                      # ω ∈ [0.4, 0.9]
        return rng.uniform(cfg.w_min, cfg.w_max)
    raise ValueError(cfg.w_schedule)


def _neighbourhood_best(pbest_x, pbest_f, cfg: PSOConfig):
    """Повертає для кожної частинки позицію найкращого сусіда (lbest або gbest)."""
    n = len(pbest_f)
    if cfg.topology == "gbest":
        g = np.argmin(pbest_f)
        return np.broadcast_to(pbest_x[g], pbest_x.shape)
    if cfg.topology == "ring":
        offs = np.arange(-cfg.ring_k, cfg.ring_k + 1)
        idx = (np.arange(n)[:, None] + offs[None, :]) % n      # (n, 2k+1)
        best_local = idx[np.arange(n), np.argmin(pbest_f[idx], axis=1)]
        return pbest_x[best_local]
    raise ValueError(cfg.topology)


def run_pso(cfg: PSOConfig, f=griewank) -> PSOResult:
    rng = np.random.default_rng(cfg.seed)
    n, d = cfg.n_particles, cfg.d
    span = cfg.ub - cfg.lb
    vmax = None if cfg.vmax_frac is None else cfg.vmax_frac * span

    t0 = time.perf_counter()
    # ініціалізація позицій і швидкостей
    x = rng.uniform(cfg.init_lb, cfg.init_ub, size=(n, d))
    v = rng.uniform(-1, 1, size=(n, d)) * 0.1 * span
    if vmax is not None:
        v = np.clip(v, -vmax, vmax)
    fx = f(x)
    n_evals = n
    pbest_x, pbest_f = x.copy(), fx.copy()
    g = np.argmin(pbest_f)
    gbest_x, gbest_f = pbest_x[g].copy(), pbest_f[g]

    history = np.empty(cfg.max_iter)
    positions = [x.copy()] if cfg.record_positions else []

    for t in range(cfg.max_iter):
        nbest = _neighbourhood_best(pbest_x, pbest_f, cfg)
        r1 = rng.random((n, d))
        r2 = rng.random((n, d))
        cognitive = cfg.c1 * r1 * (pbest_x - x)
        social = cfg.c2 * r2 * (nbest - x)

        if cfg.mode == "classic":
            w = _inertia(cfg, t, rng)
            v = w * v + cognitive + social
        elif cfg.mode == "clerc":
            v = cfg.chi * (v + cognitive + social)
        else:
            raise ValueError(cfg.mode)

        if vmax is not None:
            v = np.clip(v, -vmax, vmax)

        x = x + v
        # утримання в області: відсікання + обнулення швидкості по порушеній координаті
        out = (x < cfg.lb) | (x > cfg.ub)
        x = np.clip(x, cfg.lb, cfg.ub)
        v[out] = 0.0

        fx = f(x)
        n_evals += n
        improved = fx < pbest_f
        pbest_x[improved] = x[improved]
        pbest_f[improved] = fx[improved]
        g = np.argmin(pbest_f)
        if pbest_f[g] < gbest_f:
            gbest_f, gbest_x = pbest_f[g], pbest_x[g].copy()
        history[t] = gbest_f
        if cfg.record_positions:
            positions.append(x.copy())

    return PSOResult(gbest_x, float(gbest_f), history, n_evals,
                     time.perf_counter() - t0, positions)


if __name__ == "__main__":
    cfg = PSOConfig(mode="clerc", chi=0.729, c1=2.05, c2=2.05, seed=1)
    r = run_pso(cfg)
    print(f"f* = {r.best_f:.3e}, оцінок = {r.n_evals}, час = {r.time_s:.2f} c")
