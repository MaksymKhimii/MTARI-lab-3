"""
Основний запуск ЛР №3, варіант 5: мінімізація функції Гріванка (d = 30) методом ABC.
Порівнюються класичний ABC і ABC з підтягуванням до gbest (c = 0.5); 30 прогонів (seed 0..29).

Запуск:  python main.py
"""
from dataclasses import replace

import numpy as np
from abc_algorithm import ABCConfig, run_abc

RUNS = 30
CONFIGS = {
    "Класичний ABC": ABCConfig(),
    "ABC + gbest, c = 0.5": ABCConfig(c=0.5),
}

if __name__ == "__main__":
    print(f"Функція Гріванка, d = 30, x_i ∈ [-600, 600], SN = 20, limit = 300, 1000 ітерацій, {RUNS} прогонів")
    for name, base in CONFIGS.items():
        runs = [run_abc(replace(base, seed=s)) for s in range(RUNS)]
        f = np.array([r.best_f for r in runs])
        b = runs[int(np.argmin(f))]
        print(f"\n{name}")
        print("  f по прогонах:")
        for i in range(0, RUNS, 10):
            print("   " + " ".join(f"{v:.1e}" for v in f[i:i + 10]))
        print(f"  best = {f.min():.3e}   mean ± std = {f.mean():.4f} ± {f.std():.4f}   медіана = {np.median(f):.2e}")
        print(f"  прогонів з f < 1e-6: {(f < 1e-6).sum()} із {RUNS}")
        print(f"  оцінок f за прогін = {b.n_evals},  середній час = {np.mean([r.time_s for r in runs]):.3f} с")
        print(f"  x* (найкращий прогін, seed = {int(np.argmin(f))}):")
        xs = b.best_x
        for i in range(0, len(xs), 6):
            print("   " + "  ".join(f"x{j + 1:<2}={xs[j]: .1e}" for j in range(i, min(i + 6, len(xs)))))
