"""
Лабораторная работа № 5, вариант 9: гибрид ACO_R + имитация отжига.

Операторная схема: муравей выбирает решение-ядро из архива и строит рядом
кандидата. Замена ядра кандидатом принимается по критерию Метрополиса:
улучшение принимается всегда, ухудшение - с вероятностью exp(-delta / T).
Ширина гауссовых ядер, играющая роль испарения феромона, привязана
к температуре: пропорциональна корню из отношения текущей температуры
к начальной. Охлаждение линейное по доле израсходованного бюджета.

Интерфейс (по заданию):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params)
"""
import numpy as np


# ============================ параметры метода ============================

DEFAULTS = dict(
    archive=25,   # размер архива решений
    ants=5,      # муравьев на итерацию
    q=0.2,       # острота весов рангов
    xi=1.0,      # базовая ширина ядер относительно среднего разброса архива
    t_share=0.15,  # начальная температура как доля разброса значений архива
    w_floor=0.35,  # нижняя граница относительной ширины ядер
)


def _rank_weights(k, q):
    """Нормированные веса решений архива по методу Socha-Dorigo."""

    ranks = np.arange(1, k + 1)
    w = np.exp(-((ranks - 1) ** 2) / (2.0 * (q * k) ** 2))
    return w / w.sum()


# ======================= счетчик вычислений и рекорд ======================

class Budget:
    """Считает обращения к f, хранит рекорд и данные для рисунков."""

    def __init__(self, f, bounds, max_nfe):
        b = np.asarray(bounds, dtype=float)
        if b.shape != (2, 2) or not np.all(np.isfinite(b)):
            raise ValueError("Ожидается массив границ формы (2, 2) с конечными значениями")
        if np.any(b[:, 0] >= b[:, 1]):
            raise ValueError("Каждая верхняя граница должна быть строго больше нижней")
        if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
            raise ValueError("Бюджет должен быть целым и положительным")
        self.f = f
        self.max_nfe = int(max_nfe)
        self.lo = b[:, 0]
        self.hi = b[:, 1]
        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self.path = []       # траектория улучшений рекорда
        self.switches = []   # события для графика сходимости
        self.snapshots = []  # снимки архива для рисунка

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def eval(self, x):
        """Единственная точка обращения к f: клип по границам, рекорд, история."""

        if self.left <= 0:
            raise RuntimeError("Вычислительный бюджет исчерпан")
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        self.nfe += 1
        v = float(self.f(x.copy()))
        if not np.isfinite(v):
            raise ValueError("Функция вернула нечисловое значение")
        if v < self.best_f:
            self.best_f = v
            self.best_x = x.copy()
            self.path.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return v

    def snap(self, label, points):
        self.snapshots.append((self.nfe, label, np.array(points, dtype=float)))

    def pack(self):
        return {"x": self.best_x.copy(), "f": self.best_f, "nfe": self.nfe,
                "history": self.history, "trajectory": self.path,
                "switches": self.switches, "snapshots": self.snapshots}


# ============================== сам гибрид ================================

def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """
    Глобальный минимум f гибридом ACO_R + SA, вариант 9.

    f           -- функция двух переменных, доступна только через вычисление
    bounds      -- [(a1, b1), (a2, b2)]
    max_nfe     -- бюджет вычислений f
    seed        -- зерно генератора случайных чисел
    constraints -- допускается None или пустой список
    params      -- переопределения параметров из DEFAULTS

    Возвращает dict с ключами x, f, nfe, history, switches, snapshots
    и диагностикой работы оператора Метрополиса.
    """

    if constraints:
        raise ValueError("Для варианта 9 дополнительные ограничения не предусмотрены")
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError("Переданы неизвестные параметры: " + ", ".join(sorted(unknown)))
    cfg = dict(DEFAULTS, **params)

    k = cfg["archive"]
    m = cfg["ants"]
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Размер архива должен быть натуральным числом")
    if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("Число муравьев должно быть натуральным числом")
    scalars = np.array([cfg["q"], cfg["xi"], cfg["t_share"], cfg["w_floor"]])
    if not np.all(np.isfinite(scalars)) or np.any(scalars <= 0):
        raise ValueError("Параметры q, xi, t_share, w_floor должны быть положительными")
    if cfg["w_floor"] > 1:
        raise ValueError("w_floor не должен превышать единицу")

    B = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    width = B.hi - B.lo

    # --- начальный архив ---
    k_eff = min(k, max_nfe)
    arch = rng.uniform(B.lo, B.hi, size=(k_eff, 2))
    vals = np.array([B.eval(p) for p in arch])
    order = np.argsort(vals, kind="stable")
    arch, vals = arch[order], vals[order]
    B.snap("старт", arch)

    cum_weights = np.cumsum(_rank_weights(k_eff, cfg["q"]))

    # --- температура: доля от текущего разброса архива, линейное охлаждение ---
    def spread_now():
        # защита от нулевого разброса в полностью сошедшемся архиве
        floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(vals))))
        return max(float(np.ptp(vals)), floor)

    spent0, rest0 = B.nfe, B.left
    marks = [spent0 + rest0 / 3, spent0 + 2 * rest0 / 3]
    stage = 0
    kernel_scale = cfg["xi"]
    checks = better = worse = 0
    B.switches.append((B.nfe, "старт: архив + оператор Метрополиса"))

    while B.left:
        # доля израсходованного бюджета
        part = (B.nfe - spent0) / rest0
        # линейный закон охлаждения: T = T0 * (1 - part), где T0 привязана
        # к текущему разбросу значений архива, а не к известному минимуму
        t_start = cfg["t_share"] * spread_now()
        temp = t_start * (1.0 - part)
        # испарение феромона: ширина ядер убывает как корень из отношения
        # текущей температуры к стартовой, пол не дает ядрам сжаться в точку
        kernel_scale = cfg["xi"] * max(cfg["w_floor"],
                                       np.sqrt(max(temp, 0.0) / t_start))
        for _ in range(min(m, B.left)):
            r = rng.random()
            j = int(np.searchsorted(cum_weights, r, side="right"))
            j = min(j, k_eff - 1)
            if k_eff > 1:
                mean_dist = np.sum(np.abs(arch - arch[j]), axis=0) / (k_eff - 1)
            else:
                mean_dist = 0.05 * width
            cand = np.clip(arch[j] + rng.normal(size=2) * kernel_scale * mean_dist,
                           B.lo, B.hi)
            fcand = B.eval(cand)
            # кандидат сравнивается с замещаемым худшим решением архива
            worst = k_eff - 1
            delta = fcand - vals[worst]
            checks += 1
            if delta <= 0 or rng.random() < np.exp(-delta / max(temp, 1e-300)):
                # принятое решение занимает место по рангу, худшее уходит из архива
                arch = np.vstack((arch[:worst], cand))
                vals = np.append(vals[:worst], fcand)
                order = np.argsort(vals, kind="stable")
                arch, vals = arch[order], vals[order]
                if delta <= 0:
                    better += 1
                else:
                    worse += 1
                    B.switches.append((B.nfe, "отжиг принял худшее решение"))
        if stage == 0 and B.nfe >= marks[0]:
            B.snap("треть бюджета", arch)
            stage = 1
        elif stage == 1 and B.nfe >= marks[1]:
            B.snap("две трети бюджета", arch)
            stage = 2

    B.snap("финиш", arch)
    res = B.pack()
    res["diagnostics"] = {
        "checks": checks,
        "replaced_better": better,
        "replaced_worse": worse,
        "t_first": cfg["t_share"] * spread_now(),
    }
    return res
