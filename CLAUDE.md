# CLAUDE.md

## What it is
LGMCTS (IROS 2024): language-guided Monte-Carlo tree search for tabletop rearrangement. A language model turns the request into
pattern goals (line, circle, rectangle, tower, spatial relation); MCTS samples poses from the pattern distributions, moves
obstacles away and returns pick-and-place actions, which run in a PyBullet scene (UR5, derived from VIMA-Bench).
The repository has no licence file.

## Layout
- `lgmcts/algorithm/`: `mcts.py` (search), `planner.py` (interface), `region_sampler.py` (2D occupancy grid, pose sampling)
- `lgmcts/components/patterns.py`: `gen_prior` (sampling distribution) and `check` (success test) of every pattern
- `lgmcts/tasks/struct_rearrange.py`: scene generation, `check_success`; configuration in `tasks/partition_files/train.yaml`
- `lgmcts/scripts/data_generation/gen_lgmcts.py`, `lgmcts/scripts/eval/eval_lgmcts*.py`: entry points
- `lfsp_*.py`: baseline that needs an OpenAI key

## Docker (replication files, not from the authors)
- `docker build -t osrr/changhaonan__lgmcts-d:demo .` then
  `docker run --rm --init --network none osrr/changhaonan__lgmcts-d:demo` (CPU only, ends by itself, prints PASS/FAIL)
- `docker/replicate.py`: runner for generated scenes (`gen`, `elgr`, `repeat`) and StructFormer test scenes (`struct`)
- `docker/own_check.py`: success test independent of the authors' one; `docker/analyse.py`: tables

## Known traps
- `eval_lgmcts.py` forces `use_llm=run_llm=True` (needs a key); call `eval_offline(..., use_llm=False, run_llm=False)`.
  Its last statement uses an undefined name, after the result file is written.
- `check_success` skips spatial goals and uses a 0.1 m threshold; circles of up to 3 objects always pass.
- `eval_lgmcts_struct.py` evaluates one scene and does not unpack the `(success, actions)` result of `plan()`.
- `plan(seed=...)` does not seed the pose sampler (`region_sampler.rng`).
- `gen_lgmcts.py` needs an existing `output/struct_rearrange` folder and draws scene seeds from 0-99 only.
- Rectangle goals call `cv2.imshow`, which needs a display (the runner replaces it).
