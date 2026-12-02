# Nonogram solver

[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Flowjack94/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Flowjack94/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver written from first principles for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

## Method

- **Exact line solving.** For each row and column, a forward/backward dynamic
  program over block placements computes, without enumerating placements,
  exactly which cells are filled in every consistent placement and which are
  empty in every one. Forced cells are fixed; a line with no consistent
  placement is a contradiction.
- **Propagation.** Line solving iterates to a fixed point over all rows and
  columns through a worklist, so only lines touching a changed cell are
  re-solved.
- **Search.** When propagation stalls, depth-first search branches on the
  first unknown cell of the most-constrained line (fewest unknowns), filled
  first, then empty, propagating at every node.
- **Deterministic.** No clock is read anywhere; the only budget is a count of
  search nodes, so two runs write identical bytes.

## Run

`node main.ts` reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row), or
`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` to override the directories.
One run answers all 10 puzzles of a set.

## License

MIT
