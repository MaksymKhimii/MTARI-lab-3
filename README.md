# ЛР №3 — Artificial Bee Colony (варіант 5, функція Гріванка)

Мінімізація f(x) = 1/4000·Σx_i² − Π cos(x_i/√i) + 1, x_i ∈ [-600, 600], d = 30.
Основний експеримент варіанта: класичний ABC проти ABC з підтягуванням до глобально
найкращого джерела: v_ij = x_ij + φ_ij (x_ij − x_kj) − c·r (x_ij − g_j).

| Файл | Що робить |
|---|---|
| `abc_algorithm.py` | алгоритм ABC: класичний, + gbest, a(t), limit(t), вибір сусіда |
| `pso.py` | функція Гріванка і PSO з ЛР №2 (для порівняння) |
| `main.py` | основний запуск: 30 прогонів для двох конфігурацій, виводить x* |
| `experiments.py` | усі експерименти → `results/summary.json`, `figures/*.png` |
| `animate.py` | 2D-візуалізація → `figures/trajectory_2d.png`, `figures/abc_griewank_2d.gif` |

```bash
pip install -r requirements.txt
python main.py
python experiments.py          # кілька хвилин
python experiments.py --show   # вивести збережені результати
python animate.py
```
