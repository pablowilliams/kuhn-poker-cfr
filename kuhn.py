"""Kuhn poker solved by counterfactual regret minimisation (CFR).

Three cards (J, Q, K), two players, one chip ante, one bet size. Actions are
"p" (pass: check or fold) and "b" (bet: bet or call). Standard library only.

Run:  python kuhn.py            (trains, prints the strategy and the checks)
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

CARDS = "JQK"
ACTIONS = "pb"
DEALS = list(itertools.permutations(range(3), 2))  # six equally likely deals


def is_terminal(h: str) -> bool:
    return h in ("pp", "bp", "bb", "pbp", "pbb")


def payoff(h: str, cards: tuple[int, int]) -> int:
    """Chips won by player 0 at a terminal history."""
    higher = 1 if cards[0] > cards[1] else -1
    if h == "pp":
        return higher            # both checked: showdown for the ante
    if h == "bp":
        return 1                 # player 1 folded to a bet
    if h == "pbp":
        return -1                # player 0 folded to a bet
    return 2 * higher            # bet and call: showdown for two chips


class Node:
    __slots__ = ("regret", "strategy_sum")

    def __init__(self) -> None:
        self.regret = [0.0, 0.0]
        self.strategy_sum = [0.0, 0.0]

    def strategy(self) -> list[float]:
        pos = [max(r, 0.0) for r in self.regret]
        total = sum(pos)
        return [p / total for p in pos] if total > 0 else [0.5, 0.5]

    def average(self) -> list[float]:
        total = sum(self.strategy_sum)
        return [s / total for s in self.strategy_sum] if total > 0 else [0.5, 0.5]


class KuhnCFR:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}

    def cfr(self, cards, h: str, p0: float, p1: float) -> float:
        """Returns the expected value for the player to act at history h."""
        player = len(h) % 2
        if is_terminal(h):
            u0 = payoff(h, cards)
            return u0 if player == 0 else -u0
        key = CARDS[cards[player]] + h
        node = self.nodes.setdefault(key, Node())
        strat = node.strategy()
        reach_me, reach_opp = (p0, p1) if player == 0 else (p1, p0)

        util = [0.0, 0.0]
        node_util = 0.0
        for i, a in enumerate(ACTIONS):
            if player == 0:
                util[i] = -self.cfr(cards, h + a, p0 * strat[i], p1)
            else:
                util[i] = -self.cfr(cards, h + a, p0, p1 * strat[i])
            node_util += strat[i] * util[i]

        for i in range(2):
            node.regret[i] += reach_opp * (util[i] - node_util)
            node.strategy_sum[i] += reach_me * strat[i]
        return node_util

    def train(self, iterations: int) -> float:
        total = 0.0
        for _ in range(iterations):
            for cards in DEALS:  # enumerate chance exactly: no sampling noise
                total += self.cfr(cards, "", 1.0, 1.0) / len(DEALS)
        return total / iterations

    def average_strategy(self) -> dict[str, list[float]]:
        return {k: n.average() for k, n in sorted(self.nodes.items())}


# --- Evaluation: value and exploitability of a fixed strategy profile --------

INFOSETS = {0: ["J", "Q", "K", "Jpb", "Qpb", "Kpb"], 1: ["Jp", "Qp", "Kp", "Jb", "Qb", "Kb"]}


def expected_value(strategy: dict[str, list[float]]) -> float:
    """Expected chips for player 0 when both players follow `strategy`."""

    def walk(cards, h: str) -> float:
        if is_terminal(h):
            return payoff(h, cards)
        player = len(h) % 2
        probs = strategy[CARDS[cards[player]] + h]
        return sum(probs[i] * walk(cards, h + a) for i, a in enumerate(ACTIONS))

    return sum(walk(c, "") for c in DEALS) / len(DEALS)


def best_response_value(strategy: dict[str, list[float]], player: int) -> float:
    """Most `player` can win against the other side of `strategy`.

    Each player has six information sets with two actions, so there are only
    64 pure strategies: we try them all rather than write a clever solver.
    """
    best = -float("inf")
    for choice in itertools.product((0, 1), repeat=6):
        profile = dict(strategy)
        for key, a in zip(INFOSETS[player], choice):
            profile[key] = [1.0 - a, float(a)]
        v = expected_value(profile)
        best = max(best, v if player == 0 else -v)
    return best


def exploitability(strategy: dict[str, list[float]]) -> float:
    """Average chips per hand a perfect opponent wins over the game value. 0 = Nash."""
    return (best_response_value(strategy, 0) + best_response_value(strategy, 1)) / 2


def main(iterations: int = 20_000) -> dict:
    solver = KuhnCFR()
    solver.train(iterations)
    strat = solver.average_strategy()
    value = expected_value(strat)
    expl = exploitability(strat)

    print(f"Trained {iterations:,} iterations of CFR\n")
    print("Information set   P(pass)  P(bet)")
    for key, (pp, pb) in strat.items():
        print(f"  {key:<14} {pp:7.3f} {pb:7.3f}")
    bet_j, bet_k = strat["J"][1], strat["K"][1]
    print(f"\nGame value for player 0:  {value:+.4f}  (theory: -1/18 = {-1/18:+.4f})")
    print(f"Exploitability:           {expl:.5f} chips/hand  (0 = unexploitable)")
    print(f"Bluff: P(bet | J) = {bet_j:.3f},  P(bet | K) = {bet_k:.3f},  ratio = {bet_j / bet_k:.3f}  (theory: 1/3)")
    result = {"iterations": iterations, "value": value, "theory_value": -1 / 18, "exploitability": expl,
              "bet_j": bet_j, "bet_k": bet_k, "bluff_ratio": bet_j / bet_k,
              "strategy": {k: {"pass": pp, "bet": pb} for k, (pp, pb) in strat.items()}}
    (Path(__file__).resolve().parent / "results.json").write_text(json.dumps(result, indent=2))
    return {"value": value, "exploitability": expl, "bet_j": bet_j, "bet_k": bet_k, "strategy": strat}


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20_000)
