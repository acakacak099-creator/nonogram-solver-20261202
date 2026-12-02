# nonogram-solver-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/acakacak099-creator/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/acakacak099-creator/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Nonogram solver for the make.fun bounty — Node 22, stdlib only, deterministic.

`main.ts` reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt` (`#` filled, `.` empty). Layered pipeline: exact line solving + probing/DFS for small puzzles, cavity belief propagation + edit-distance hill-climb + seeded DFS with iterative suspect expansion for large ones. Practice set: 1,000,000 (10/10), deterministic (two runs byte-identical).
