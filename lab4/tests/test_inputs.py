import pytest

from criteria import BayesCriterion
from model import Instrument, StageParams
from solver import BellmanSolver, TransitionModel


def asset(name="A", package=10.0, floor=0.0, fee=0.0):
    return Instrument(name=name, package=package, min_volume=floor, commission=fee)


class TestInvalidInputs:
    def test_probs_must_sum_to_one(self):
        stages = (StageParams((0.5, 0.4), ((1.1,), (1.0,))),)
        with pytest.raises(ValueError):
            TransitionModel((asset(),), stages, (0.0, 10.0))

    def test_commission_must_be_below_one(self):
        with pytest.raises(ValueError):
            TransitionModel((asset(fee=1.0),), (StageParams((1.0,), ((1.0,),)),), (0.0, 10.0))

    def test_negative_start_state(self):
        with pytest.raises(ValueError):
            TransitionModel((asset(),), (StageParams((1.0,), ((1.0,),)),), (-5.0, 10.0))

    def test_negative_min_volume(self):
        with pytest.raises(ValueError):
            TransitionModel((asset(floor=-1.0),), (StageParams((1.0,), ((1.0,),)),), (0.0, 10.0))

    def test_bad_package(self):
        with pytest.raises(ValueError):
            TransitionModel((asset(package=0.0),), (StageParams((1.0,), ((1.0,),)),), (0.0, 10.0))

    def test_infeasible_start_raises_runtime(self):
        tight = asset(package=10.0, floor=100.0)
        stages = (StageParams((1.0,), ((1.05,),)),)
        with pytest.raises(RuntimeError):
            BellmanSolver(TransitionModel((tight,), stages, (10.0, 0.0))).solve(BayesCriterion())


class TestZeroData:
    def test_zero_capital_no_trades_zero_income(self):
        stages = (StageParams((1.0,), ((1.1,),)),)
        sol = BellmanSolver(TransitionModel((asset(),), stages, (0.0, 0.0))).solve(BayesCriterion())
        assert sol.root_value == pytest.approx(0.0)
        assert sol.paths[0].controls[0] == (0,)

    def test_zero_growth_commissions_kill_trading(self):
        stages = tuple(StageParams((1.0, 0.0), ((1.0,), (1.0,))) for _ in range(2))
        sol = BellmanSolver(TransitionModel((asset(fee=0.05),), stages, (50.0, 50.0))).solve(BayesCriterion())
        assert sol.root_value == pytest.approx(0.0)
        for path in sol.paths:
            assert path.controls[0] == (0,)


class TestAllResourceToOneProject:
    def test_dominant_asset_takes_all_cash(self):
        weak = asset("Слабый", package=10.0, fee=0.0)
        strong = asset("Сильный", package=10.0, fee=0.0)
        stages = (StageParams((1.0,), ((1.01, 2.0),)),)
        tm = TransitionModel((weak, strong), stages, (0.0, 0.0, 60.0))
        sol = BellmanSolver(tm).solve(BayesCriterion())
        assert sol.paths[0].controls[0] == (0, 6)
        assert sol.root_value == pytest.approx(60.0)
        vals = {}
        for row in tm.enumerate_controls((0.0, 0.0, 60.0)):
            row = tuple(int(x) for x in row)
            after, cash = tm.apply_control((0.0, 0.0, 60.0), row)
            vals[row] = after[0] * 1.01 + after[1] * 2.0 + cash - 60.0
        best = max(vals.values())
        assert vals[(0, 6)] == pytest.approx(best)
        assert all(v <= best + 1e-9 for v in vals.values())


class TestMultipleOptima:
    def test_symmetric_assets_alternative_optima(self):
        left = asset("L", package=10.0, fee=0.0)
        right = asset("R", package=10.0, fee=0.0)
        stages = (StageParams((1.0,), ((2.0, 2.0),)),)
        tm = TransitionModel((left, right), stages, (10.0, 10.0, 10.0))
        sol = BellmanSolver(tm).solve(BayesCriterion())
        u = sol.paths[0].controls[0]
        vals = {}
        for row in tm.enumerate_controls((10.0, 10.0, 10.0)):
            row = tuple(int(x) for x in row)
            after, cash = tm.apply_control((10.0, 10.0, 10.0), row)
            vals[row] = (after[0] + after[1]) * 2.0 + cash - 30.0
        best = max(vals.values())
        assert vals[u] == pytest.approx(best)
        assert sum(1 for v in vals.values() if v == pytest.approx(best)) >= 2


class TestBruteForce:
    """Независимый полный перебор двухэтапной задачи.

    Формулы реализованы в самом тесте по постановке задачи и НЕ используют
    методы TransitionModel: денежный поток T(u) = u*h*(1+c) при покупке и
    u*h*(1-c) при продаже, допустимость (деньги после сделок >= 0, объёмы
    >= минимума), переход s' = (s + u*h)*k, доход этапа w = W' - W и свёртка
    Байеса E[w1 + max E[w2]]. Совпадение значения и управления с решателем
    подтверждает корректность реализации динамического программирования.
    """

    H = 10.0      # размер пакета
    MINV = 0.0    # минимальный объём
    FEE = 0.0     # комиссия
    K = (2.0, 1.0)   # коэффициенты ситуаций
    P = (0.5, 0.5)   # вероятности ситуаций

    def flow(self, u: int) -> float:
        rate = (1.0 + self.FEE) if u > 0 else (1.0 - self.FEE)
        return u * self.H * rate

    def controls(self, s: float, cash: float) -> list[int]:
        lo = -int(s // self.H)
        hi = int(cash // (self.H * (1.0 + self.FEE)))
        out = []
        for u in range(lo, hi + 1):
            if s + u * self.H < self.MINV - 1e-9:
                continue
            if cash - self.flow(u) < -1e-9:
                continue
            out.append(u)
        return out

    def step(self, s: float, cash: float, u: int, k: float):
        s_after = s + u * self.H
        cash_after = cash - self.flow(u)
        w = s_after * k + cash_after - (s + cash)
        return w, s_after * k, cash_after

    def test_two_stage_brute_force_with_independent_formulas(self):
        stages = (StageParams((0.5, 0.5), ((2.0,), (1.0,))),
                  StageParams((0.5, 0.5), ((2.0,), (1.0,))))
        start = (10.0, 10.0)

        def v2(s: float, cash: float) -> float:
            best = -1e18
            for u in self.controls(s, cash):
                e = sum(p * self.step(s, cash, u, k)[0]
                        for p, k in zip(self.P, self.K))
                best = max(best, e)
            return best

        best_total, best_u = -1e18, None
        table = {}
        for u1 in self.controls(start[0], start[1]):
            total = 0.0
            for p1, k1 in zip(self.P, self.K):
                w1, s2, c2 = self.step(start[0], start[1], u1, k1)
                total += p1 * (w1 + v2(s2, c2))
            table[u1] = total
            if total > best_total:
                best_total, best_u = total, (u1,)

        # Справочные значения перебора для отчёта (вход: s = 10, деньги = 10)
        assert self.controls(start[0], start[1]) == [-1, 0, 1]
        assert table == pytest.approx({-1: 10.0, 0: 17.5, 1: 25.0})
        assert best_total == pytest.approx(25.0)
        assert best_u == (1,)

        sol = BellmanSolver(TransitionModel((asset(),), stages, start)).solve(BayesCriterion())
        assert sol.root_value == pytest.approx(best_total, abs=1e-9)
        assert sol.paths[0].controls[0] == best_u
