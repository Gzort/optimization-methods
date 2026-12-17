import numpy as np
import pytest

from model import CB1, CB2, DEP, STAGES, XI1_VALUES
from solver import TransitionModel


@pytest.fixture()
def tm() -> TransitionModel:
    return TransitionModel(instruments=(CB1, CB2, DEP), stages=STAGES, xi1_values=XI1_VALUES)


class TestCashFlow:
    def test_buy_commission_added(self, tm):
        assert tm.cash_flow(2, CB1) == pytest.approx(52.0)

    def test_sell_commission_deducted(self, tm):
        assert tm.cash_flow(-1, DEP) == pytest.approx(-95.0)

    def test_sell_cb2(self, tm):
        assert tm.cash_flow(-3, CB2) == pytest.approx(-558.0)

    def test_zero_packages_no_flow(self, tm):
        assert tm.cash_flow(0, CB1) == 0.0


class TestApplyControl:
    def test_mixed_buy_sell(self, tm):
        after, cash = tm.apply_control(XI1_VALUES, (2, -3, 0))
        assert after == pytest.approx((150.0, 200.0, 400.0))
        assert cash == pytest.approx(1106.0)

    def test_rejects_credit(self, tm):
        assert tm.apply_control(XI1_VALUES, (0, 0, 7)) is None

    def test_rejects_below_min_volume(self, tm):
        assert tm.apply_control(XI1_VALUES, (-3, 0, 0)) is None
        assert tm.apply_control(XI1_VALUES, (-2, 0, 0)) is not None

    def test_sell_funded_buy_allowed(self, tm):
        assert tm.apply_control(XI1_VALUES, (-2, 3, 0)) is not None


class TestEnumerateControls:
    def test_bounds_use_sale_budget(self, tm):
        bounds = tm.control_bounds(XI1_VALUES)
        assert bounds[1][1] >= 3

    def test_zero_control_feasible_at_start(self, tm):
        U = tm.enumerate_controls(XI1_VALUES)
        assert (U == 0).all(axis=1).any()

    def test_all_rows_feasible(self, tm):
        U = tm.enumerate_controls(XI1_VALUES)
        assert U.shape[0] > 1000
        for u in U:
            assert tm.apply_control(XI1_VALUES, tuple(int(x) for x in u)) is not None

    def test_sells_fund_beyond_cash(self, tm):
        U = tm.enumerate_controls(XI1_VALUES)
        assert (U[:, 1] >= 3).any()

    def test_forced_buy_when_below_min(self, tm):
        state = (100.0, 100.0, 400.0, 600.0)
        U = tm.enumerate_controls(state)
        assert U.shape[0] > 0
        assert (U[:, 1] >= 1).all()

    def test_no_controls_when_cash_insufficient(self, tm):
        state = (50.0, 100.0, 100.0, 10.0)
        assert tm.enumerate_controls(state).shape[0] == 0

    def test_forced_buy_funded_by_cash_near_min(self, tm):
        # Состояние (21; 150; 100; 26): ЦБ1 ниже минимума, но денег ровно
        # хватает на восстановительный пакет (26 д.е.). Дефицит ЦБ1 не должен
        # вычитаться из бюджета покупок: иначе состояние ошибочно считалось
        # безвыходным.
        state = (21.0, 150.0, 100.0, 26.0)
        U = tm.enumerate_controls(state)
        assert U.shape[0] == 1
        assert tuple(int(x) for x in U[0]) == (1, 0, 0)
        assert tm.apply_control(state, (1, 0, 0)) == ((46.0, 150.0, 100.0), 0.0)


class TestStageIncomeExact:
    def test_zero_control_favorable(self, tm):
        assert tm.stage_income(XI1_VALUES, (0, 0, 0), 0, 0) == pytest.approx(128.0)

    def test_zero_control_negative(self, tm):
        assert tm.stage_income(XI1_VALUES, (0, 0, 0), 0, 2) == pytest.approx(-60.0)

    def test_optimal_buy_favorable_matches_manual(self, tm):
        w = tm.stage_income(XI1_VALUES, (14, 0, 2), 0, 0)
        grown = 450 * 1.20 + 800 * 1.10 + 600 * 1.07 + 26
        assert w == pytest.approx(grown - 1900.0)
        assert w == pytest.approx(188.0)

    def test_sell_to_min_negative_exact(self, tm):
        w = tm.stage_income(XI1_VALUES, (-2, -3, -3), 0, 2)
        assert w == pytest.approx(-79.0)


class TestStageTransitions:
    def test_shapes(self, tm):
        U, F, Next = tm.stage_transitions(0, XI1_VALUES)
        assert U.shape[1] == 3 and F.shape == (U.shape[0], 3)
        assert Next.shape == (U.shape[0], 3, 4)

    def test_income_matches_scalar(self, tm):
        U, F, Next = tm.stage_transitions(0, XI1_VALUES)
        row = int(np.where((U == np.array([14, 0, 2])).all(axis=1))[0][0])
        assert F[row, 0] == pytest.approx(188.0)
        assert tuple(Next[row, 0]) == pytest.approx((540.0, 880.0, 642.0, 26.0))

    def test_next_states_exact_no_rounding(self, tm):
        U, F, Next = tm.stage_transitions(0, XI1_VALUES)
        row = int(np.where((U == 0).all(axis=1))[0][0])
        assert tuple(Next[row, 0]) == pytest.approx((120.0, 880.0, 428.0, 600.0))

    def test_last_stage(self, tm):
        U, F, Next = tm.stage_transitions(2, XI1_VALUES)
        assert U.shape[0] > 0 and F.shape[0] == U.shape[0]
