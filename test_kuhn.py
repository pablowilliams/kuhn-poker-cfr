"""Checks against the known Nash equilibrium of Kuhn poker.

Run:  python -m unittest test_kuhn.py
"""
import unittest

from kuhn import exploitability, expected_value, main

UNIFORM = {k: [0.5, 0.5] for k in
           ["J", "Q", "K", "Jpb", "Qpb", "Kpb", "Jp", "Qp", "Kp", "Jb", "Qb", "Kb"]}


class TestHarness(unittest.TestCase):
    """The evaluator has to be right before it can judge the solver."""

    def test_random_play_is_exploitable(self):
        self.assertGreater(exploitability(UNIFORM), 0.1)

    def test_always_check_is_worth_zero(self):
        # Every hand goes to showdown for the ante; each card wins as often as it loses.
        passive = {k: [1.0, 0.0] for k in UNIFORM}
        self.assertAlmostEqual(expected_value(passive), 0.0, places=9)

    def test_always_bet_always_call_is_worth_zero(self):
        aggressive = {k: [0.0, 1.0] for k in UNIFORM}
        self.assertAlmostEqual(expected_value(aggressive), 0.0, places=9)


class TestSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = main(20_000)

    def test_game_value_is_minus_one_eighteenth(self):
        self.assertAlmostEqual(self.r["value"], -1 / 18, delta=0.003)

    def test_nearly_unexploitable(self):
        self.assertLess(self.r["exploitability"], 0.005)

    def test_bluffs_with_jack_a_third_as_often_as_it_bets_king(self):
        self.assertAlmostEqual(self.r["bet_j"], self.r["bet_k"] / 3, delta=0.02)

    def test_never_calls_a_bet_holding_jack(self):
        self.assertLess(self.r["strategy"]["Jb"][1], 0.01)

    def test_always_calls_a_bet_holding_king(self):
        self.assertGreater(self.r["strategy"]["Kb"][1], 0.99)


if __name__ == "__main__":
    unittest.main()
