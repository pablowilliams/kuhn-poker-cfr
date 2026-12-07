# Kuhn poker AI that learns to bluff

**Dashboard:** https://pablowilliams.github.io/kuhn-poker-cfr/

Counterfactual regret minimisation (CFR) on Kuhn poker: three cards, two players,
one bet size. Pure Python standard library, trains in under a second.

```bash
python kuhn.py          # train 20,000 iterations and print the strategy
python -m unittest test_kuhn.py
```

## What it shows

After each hand the solver asks, for every decision point, how much better each
other action would have been (the *regret*), and plays the actions it regrets
not taking more often. The **average** strategy converges to a Nash equilibrium.

Nobody tells it to bluff. It ends up betting the Jack (the worst card) about a
third as often as it bets the King, the ratio game theory says cannot be
exploited.

## Result (20,000 iterations, deterministic: chance is enumerated, not sampled)

| Check | Result | Theory |
|---|---|---|
| Game value for the first player | −0.0556 | −1/18 = −0.0556 |
| Exploitability (chips/hand a perfect opponent gains) | 0.0016 | 0 |
| P(bet with J) / P(bet with K) | 0.335 | 1/3 |
| Calls a bet holding J / K | 0.000 / 1.000 | 0 / 1 |

Exploitability is measured exactly: each player has 6 decision points with 2
actions, so the test tries all 64 pure counter-strategies.

## Scope

This is the toy game. Six-player no-limit hold'em (Pluribus) needs Monte Carlo
CFR, abstraction and depth-limited search.
