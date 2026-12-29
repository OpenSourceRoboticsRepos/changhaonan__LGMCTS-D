---
venue: IROS
year: 2024
repo: changhaonan__LGMCTS-D
url: https://github.com/changhaonan/LGMCTS-D
commit: a68cef7
paper: "LGMCTS: Language-Guided Monte-Carlo Tree Search for Executable Semantic Object Rearrangement"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/ (replicate.py, own_check.py, analyse.py, demo.py)
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: "ELGR-Bench not available (public folder is empty), scenes generated; StructFormer test split, 1200 scenes sampled from the 12 GB zip (1.3 GB), 600 used"
demo: generates 5 scenes with the authors' code, plans and executes them with LGMCTS, checks the result, saves a figure
run_command: docker build -t osrr/changhaonan__lgmcts-d:demo . && docker run --rm --init --network none osrr/changhaonan__lgmcts-d:demo
result: partial
result_detail: "Table I LGMCTS on 150 scenes per pattern: line 91.3% (paper 95.99), circle 95.3% (95.25), tower 100% (100), dinner 99.3% (100); Table II not reproducible (benchmark not public), LGMCTS 96.5% on 200 generated scenes, but random start layouts pass the same test in 53.5%"
fixes: perfect goals instead of GPT; own runner for the struct evaluation (one-scene line, unpacked plan result); own converter from StructFormer h5; cv2 windows replaced for headless use
image_size: 2.89 GB
build_minutes: 5
work_minutes: 95
date: "2026-12-29"
---

## Summary
The planner runs headless on CPU. The LGMCTS row of Table I is reproduced on a random sample of the paper's test scenes. Table II cannot be reproduced: ELGR-Bench is not public. On newly generated scenes LGMCTS succeeds in 96.5%, but the authors' execution test is loose: 53.5% of the random **start** layouts already pass it. The comparison with PMCTS was not completed (7 scenes). No language model, learned baseline or robot was used. **The repository has no licence file; the image is not to be published.**
## Repository
MCTS over pick-and-place actions with pattern priors (`lgmcts/algorithm`, `components/patterns.py`), a PyBullet UR5 scene, a scene generator, and evaluation scripts. The goal parser and the LFSP baseline need an OpenAI key. Structformer and StructDiffusion are not included.
## Steps
1. **Data.** Both Google Drive folders of the README open without an account but list no files (two public views checked). The StructFormer README links the original test split (12 GB). It has exactly the scene counts of Table I (4295/3416/1335/2440). 300 random scenes per pattern were read with HTTP ranges, without the full download. No stored Structformer or StructDiffusion poses exist there.
2. **Conversion (mine).** The authors' converted files (`obj_pcd_list.pkl`, ...) are not public. `replicate.py struct` rebuilds the object clouds following StructFormer's data loader (1024 points per object).
3. **Build.** `torch==2.1.1` from the CPU index alone failed (`No matching distribution found for flit_core`); PyPI was added as the main index.
4. **Released scripts**: `eval_lgmcts.py` ends with `NameError: task_goals` after writing its result; it also forces the GPT step. From the code: `eval_lgmcts_struct.py` evaluates one fixed scene with the Structformer method, and its MCTS branch does not unpack the `(success, actions)` result of `plan()`; `gen_lgmcts.py` needs a folder that is not in the repository and draws scene seeds from 0-99 only, so at most 100 different seeds. My runner uses one new seed per scene.
5. **Criterion** written before the first run. Amendment 1 (before the main run, for time): 150 scenes per pattern instead of 300. Amendment 2 (after it): radius limit of my own circle test for Table I.
6. **Main run**, stopped by its 72 min limit. Not done: most of PMCTS, Set B (rectangle and stacked scenes: 2 of 60), repeatability with 5 seeds, `convex_hull`, the released generator loop. I ordered the runs badly: the LGMCTS runs took longer than estimated and PMCTS came last.
## Result
**Table I, LGMCTS** (authors' planner and test, 150 random scenes per pattern, Wilson 95%):

| Pattern | Paper | Here | Verdict (interval or 5 points) | Random placement passes | Dataset's own goal layout passes |
|---|---|---|---|---|---|
| Line | 95.99 | 91.3 [85.7-94.9] | reproduced by the 5-point rule only | 2.7 | 82.0 |
| Circle | 95.25 | 95.3 [90.7-97.7] | reproduced | 32.7 | 89.3 |
| Tower | 100 | 100 [97.5-100] | reproduced | 0.7 | 98.7 |
| Dinner | 100 | 99.3 [96.3-99.9] | reproduced | 8.0 | 80.0 |

- Line failures are mostly scenes with 7 objects (8/18 succeed); 9 of 150 plans reached the 10,000-step cap.
- The collision test only looks at goal objects, inside a 2 x 2 m region centred on them; other objects of the scene are ignored. Line layouts are 1.3 m long (median), so they may not fit a real table.
- The authors score LGMCTS on a 1 cm grid but the baselines at 2 mm. At 2 mm even the dataset's correct layouts pass only 80-99% (my conversion, partial views).
- My own test (3 cm residual, outlines at the final poses) agrees with the authors' in 134/141 line (9 without a complete plan), 142/150 circle, and all tower and dinner scenes. With my first radius limit (0.5 m) circle agreement was only 76/150.

**Table II (not the paper's scenes).** Set A: released configuration, 200 generated scenes, goals taken from the scene files (upper bound, no parser errors):

| | Paper SRp / SRep | Here SRp | Here SRep | Actions |
|---|---|---|---|---|
| LGMCTS | 90.9 / 79.2 | 98.0 [95.0-99.2] | 96.5 [93.0-98.3] | 5.6 |
| PMCTS | 82.9 / 74.1 | 5/7 | 3/7 | - |

- Set A has only circle or line plus a spatial goal and no stacking, so it is probably easier than the benchmark. No crashes. Circle+spatial 88/91, line+spatial 102/106.
- Ordering LGMCTS > PMCTS: **not decided** (7 paired scenes, same direction).
- An extra (obstacle) move was needed in 1 of 196 successful plans: these scenes hardly test obstacle removal. Median 516 planning steps; 4 scenes hit the cap.
- **The execution test is loose.** Threshold 10 cm in a 0.4 x 0.8 m area; circles of up to 3 objects always pass; spatial goals are skipped. Random start layouts pass in 107/200 (53.5%; circle 87%, line 26%), against 10/200 with my test. My test gives LGMCTS 172/200 (86.0%); agreement 170/200 (85%), below the 90% set in the criterion.
- **Axes differ.** The generator labels left/right along world x and front/back along y; planner and checker use the other axes. All 200 generated goal layouts meet their shape goal, but only 27/197 meet the spatial goal as the planner reads it. LGMCTS meets 194/197 in its own reading.
- Repeatability (README question): not measured. In the code, `plan(seed=...)` seeds only the tree; the pose sampler's generator is never reset, so a plan depends on the scenes run before it.

Demo (offline, 2 min 25 s): `[demo] 4 of 5 scenes planned and executed` / `[demo] RESULT: PASS`
## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/changhaonan__LGMCTS-D.git
cd changhaonan__LGMCTS-D
docker build -t osrr/changhaonan__lgmcts-d:demo .
docker run --rm --init --network none osrr/changhaonan__lgmcts-d:demo
```
More runs, inside the image: `python docker/replicate.py gen <data> 200 A`, `... elgr <data> 200 mcts raw_mask <out>/A_mcts.json` (`gt` for PMCTS), `... struct <h5 folder> line <out>/sf_line.json`, then `python docker/analyse.py <out>`. The h5 files come from the test split linked in the StructFormer README.
## Limitations / notes
- Not run: GPT parsing, LFSP, Structformer, StructDiffusion, real robot. Set A is not ELGR-Bench.
- Planner times were taken on two shared cores (load 2-4) and are not compared with the paper.
- Review (main session): the shape rules were written again from the source and applied to the raw poses: random start layouts pass 28/109 (line) and 79/91 (circle), together 107/200 as above; all 200 final layouts pass the loose shape rule. Table I counts recomputed from the raw flags (137, 143, 150, 149 of 150); all 141 completed line plans meet the 5 cm line rule, so the line losses are 9 plans that hit the step cap and 4 collisions. In the source, the execution test skips spatial goals (`FIXME` comment) and accepts any circle of up to 3 objects (24 of 200 scenes).
- The authors measure a line from the two farthest objects, which is stricter than a best-fit line (56/109 random layouts would pass with the latter).
- The h5 conversion, the collision test and the axis comparison were not recomputed. The line cell is "reproduced" only by the 5-point rule: the paper's value is outside the interval, and the conversion is ours.
