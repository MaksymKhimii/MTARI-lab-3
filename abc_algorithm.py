"""
Artificial Bee Colony (неперервний ABC) для мінімізації функції Гріванка.

Підтримує:
  * класичне оновлення  v_ij = x_ij + φ_ij (x_ij − x_kj);
  * підтягування до глобально найкращого джерела  − c·r (x_ij − g_j)  (елемент PSO);
  * динамічну амплітуду кроку φ ~ U(−a(t), a(t)),  a(t) = 1 − t/T;
  * адаптивний limit(t) = limit0·(1 + 0.5·t/T);
  * вибір сусіда: рівномірний або з імовірністю P(k) ~ 1/f(x_k);
  * зупинку за кількістю ітерацій або за бюджетом оцінок функції.

Файл не названо abc.py, бо це ім'я зайняте стандартним модулем Python.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import numpy as np

from pso import griewank, LB, UB      # та сама функція й область, що в ЛР №2


# налаштування
@dataclass
class ABCConfig:
    d: int = 30                      # розмірність
    sn: int = 20                     # кількість джерел = employed = onlooker
    max_iter: int | None = 1000      # кількість ітерацій (циклів із трьох фаз)
    max_evals: int | None = None     # або бюджет оцінок f
    limit: float = 300               # невдалих спроб до покидання джерела (10d)
    c: float = 0.0                   # підтягування до gbest; 0 — класичний ABC
    step: str = "const"              # "const" | "linear": a(t) = 1 − t/T
    limit_schedule: str = "const"    # "const" | "linear": limit0·(1 + 0.5·t/T)
    neighbour: str = "uniform"       # "uniform" | "better": P(k) ~ 1/f(x_k)
    lb: float = LB
    ub: float = UB
    seed: int = 0
    record_positions: bool = False   # зберігати джерела для анімації


@dataclass
class ABCResult:
    best_x: np.ndarray
    best_f: float
    history: np.ndarray              # best-so-far після кожної ітерації
    evals_history: np.ndarray        # скільки оцінок f витрачено на цей момент
    diversity: np.ndarray            # середня відстань джерел до їхнього центру
    n_evals: int
    n_scouts: int                    # скільки джерел було покинуто
    time_s: float
    positions: list = field(default_factory=list)
    best_path: list = field(default_factory=list)


def fitness(fx):
    """Придатність джерела: fit = 1/(1 + f) для f ≥ 0, інакше 1 + |f|."""
    return np.where(fx >= 0, 1.0 / (1.0 + np.abs(fx)), 1.0 + np.abs(fx))


# алгоритм
def run_abc(cfg: ABCConfig, f=griewank) -> ABCResult:
    rng = np.random.default_rng(cfg.seed)
    sn, d = cfg.sn, cfg.d
    # T потрібне для a(t) і limit(t); при зупинці за бюджетом оцінюємо його як budget / 2SN
    T = cfg.max_iter or cfg.max_evals // (2 * sn)

    t0 = time.perf_counter()
    # ініціалізація джерел
    x = rng.uniform(cfg.lb, cfg.ub, size=(sn, d))
    fx = f(x)
    trials = np.zeros(sn, dtype=int)
    n_evals, n_scouts = sn, 0
    b = int(np.argmin(fx))
    best_x, best_f = x[b].copy(), float(fx[b])

    def choose_neighbour(i):
        if cfg.neighbour == "uniform":
            k = rng.integers(sn - 1)
            return k + (k >= i)
        w = 1.0 / (fx + 1e-12)                    # "better": кращі джерела частіше
        w[i] = 0.0
        cum = np.cumsum(w)
        return min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), sn - 1)

    def try_source(i, a):
        """Нове джерело поруч з i-м + жадібний відбір."""
        nonlocal n_evals, best_x, best_f
        j = rng.integers(d)                       # змінюється одна координата
        k = choose_neighbour(i)                   # сусід k ≠ i
        phi = rng.uniform(-a, a)
        v = x[i].copy()
        v[j] += phi * (x[i, j] - x[k, j])
        if cfg.c > 0:                             # підтягування до gbest
            v[j] -= cfg.c * rng.random() * (x[i, j] - best_x[j])
        v[j] = min(max(v[j], cfg.lb), cfg.ub)

        fv = float(f(v))
        n_evals += 1
        if fv < fx[i]:
            x[i], fx[i], trials[i] = v, fv, 0
            if fv < best_f:
                best_x, best_f = v.copy(), fv
        else:
            trials[i] += 1

    history, evals_history, diversity = [], [], []
    positions = [x.copy()] if cfg.record_positions else []
    best_path = [best_x.copy()]

    t = 0
    while (cfg.max_iter is None or t < cfg.max_iter) and \
          (cfg.max_evals is None or n_evals + 2 * sn <= cfg.max_evals):
        a = 1.0 - t / T if cfg.step == "linear" else 1.0
        limit = cfg.limit * (1 + 0.5 * t / T) if cfg.limit_schedule == "linear" else cfg.limit

        # фаза employed: кожна бджола покращує своє джерело
        for i in range(sn):
            try_source(i, a)

        # фаза onlooker: джерела вибираються з імовірністю p_i = fit_i / Σ fit_j
        fit = fitness(fx)
        for i in rng.choice(sn, size=sn, p=fit / fit.sum()):
            try_source(i, a)

        # фаза scout: найбільш «вичерпане» джерело замінюється випадковим
        w = int(np.argmax(trials))
        if trials[w] > limit:
            x[w] = rng.uniform(cfg.lb, cfg.ub, size=d)
            fx[w] = float(f(x[w]))
            trials[w] = 0
            n_evals += 1
            n_scouts += 1
            if fx[w] < best_f:
                best_x, best_f = x[w].copy(), float(fx[w])

        history.append(best_f)
        evals_history.append(n_evals)
        diversity.append(np.linalg.norm(x - x.mean(axis=0), axis=1).mean())
        best_path.append(best_x.copy())
        if cfg.record_positions:
            positions.append(x.copy())
        t += 1

    return ABCResult(best_x, best_f, np.array(history), np.array(evals_history),
                     np.array(diversity), n_evals, n_scouts,
                     time.perf_counter() - t0, positions, best_path)


if __name__ == "__main__":
    r = run_abc(ABCConfig(seed=1))
    print(f"f* = {r.best_f:.3e}, оцінок = {r.n_evals}, час = {r.time_s:.2f} c")
