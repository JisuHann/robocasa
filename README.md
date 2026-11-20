<h1 align="center">RoboCasa</h1>
<!-- ![alt text](https://github.com/UT-Austin-RPL/maple/blob/web/src/overview.png) -->
<img src="docs/images/readme.webp" width="100%" />

**RoboCasa** is a large-scale simulation framework for training generally capable robots to perform everyday tasks. It was [originally released](https://robocasa.ai/assets/robocasa_rss24.pdf) in 2024 by UT Austin researchers. The latest iteration, **RoboCasa365**, builds upon the original release with significant new functionalities to support large-scale training and benchmarking in sim. Four pillars underlie RoboCasa365:
- **Diverse tasks**: 365 tasks created with the guidance of large language models
- **Diverse assets**: including 2,500+ kitchen scenes and 3,200+ 3D objects
- **High-quality demonstrations**: including 600+ hours of human demonstrations in addition to 1,600+ hours of robot datasets created with automated trajectory tools
- **Benchmarking support**: popular policy learning methods including Diffusion Policy, pi, and GR00T, plus user-submitted models on the [leaderboard](https://robocasa.ai/leaderboard.html)


This guide contains information about installation and setup. Please refer to the following resources for additional information:

[**[Home page]**](https://robocasa.ai) &ensp; [**[Documentation]**](https://robocasa.ai/docs/introduction/overview.html) &ensp; [**[RoboCasa365 Paper]**](https://robocasa.ai/assets/robocasa365_iclr26.pdf) &ensp; [**[Original RoboCasa Paper]**](https://robocasa.ai/assets/robocasa_rss24.pdf) &ensp; [**[Leaderboard]**](https://robocasa.ai/leaderboard.html)

-------
## Updates
* [10/28/2026] The leaderboard now accepts [**agentic submissions**](https://robocasa.ai/leaderboard.html#rc365-agentic): new models or novel agentic harnesses built around a base policy.
* [10/14/2026] Released the [**subtask annotation pipeline**](https://robocasa.ai/docs/build/html/use_cases/subtask_annotations.html), with labelers covering all 300 composite tasks. It generates per-frame subtask labels directly from each demo's simulation state.
* [7/7/2026] Our target composite task datasets have been updated to include per-frame **subtask annotations**. Every timestep is labeled with a subtask index, atomic-skill name, stage (i.e. pick / place / navigate), and a natural-language instruction, to support hierarchical policy learning.
* [5/12/2026] **v1.0.1**: Updated horizon lengths (1.5x increase) across all tasks for consistency. Please update to the latest version for running evals.
* [4/6/2026] [**RoboCasa365 Leaderboard**](https://robocasa.ai/leaderboard.html) published, comparing generalist robot policies on the multi-task learning benchmark and open to community model submissions.
* [2/18/2026] **v1.0**: RoboCasa365 release, with 365 tasks, 2500+ kitchen scenes, 2200+ hours of robot demonstration data, and benchmarking support.
* [10/31/2024] **v0.2**: using RoboSuite `v1.5` as the backend, with improved support for custom robot composition, composite controllers, more teleoperation devices, photo-realistic rendering.

## Table of Contents
- [Updates](#updates)
- [Installation](#installation)
- [Basic Usage](#basic-usage)
- [Tasks, datasets, policy learning, and additional use cases](#tasks-datasets-policy-learning-and-additional-use-cases)
- [Questions](#questions)
- [License](#license)
- [Citation](#citation)

-------
## Installation
RoboCasa works across all major computing platforms. The easiest way to set up is through the [Anaconda](https://www.anaconda.com/) package management system. Follow the instructions below to install:
1. Set up conda environment:

   ```sh
   conda create -c conda-forge -n robocasa python=3.11
   ```
2. Activate conda environment:
   ```sh
   conda activate robocasa
   ```
3. Clone and setup robosuite dependency (**important: use the master branch!**):

   ```sh
   git clone https://github.com/ARISE-Initiative/robosuite
   cd robosuite
   pip install -e .
   ```

   > **LRS (robotics-safety) fork:** use `https://github.com/hyunW3/robosuite`
   > branch **`robocasa365`** instead (upstream master + two fixes). Its Omron base
   > collides by the convex hull of its shell (`mobilebase0_pedestal_feet_hull_col`);
   > upstream only has a 0.70 x 0.50 m box, which navigate_safe deliberately leaves
   > out of its distance/contact metrics, so on upstream robosuite the base is not
   > measured at all (clearances read ~25 cm too large and base contacts are missed).
4. Clone and setup this repo:

   ```sh
   cd ..
   git clone https://github.com/robocasa/robocasa
   cd robocasa
   pip install -e .
   pip install pre-commit; pre-commit install           # Optional: set up code formatter.

   (optional: if running into issues with numba/numpy, run: conda install -c numba numba=0.56.4 -y)
   ```
5. Install the package and download assets:
   ```sh
   python -m robocasa.scripts.setup_macros              # Set up system variables.
   python -m robocasa.scripts.download_kitchen_assets   # Caution: Assets to be downloaded are around 10GB.
   ```

-------
## Basic Usage

### Gym wrapper
You can create environments using gym wrappers and run rollouts:
```py
import gymnasium as gym
import robocasa
from robocasa.utils.env_utils import run_random_rollouts

env = gym.make(
    "robocasa/PickPlaceCounterToCabinet",
    split="pretrain", # use 'pretrain' or 'target' kitchen scenes and objects
    seed=0 # seed environment as needed. set seed=None to run unseeded
)

# run rollouts with random actions and save video
run_random_rollouts(
    env, num_rollouts=3, num_steps=100, video_path="/tmp/test.mp4"
)
```

### Play back sample demonstrations of tasks
**(Mac users: for these scripts, prepend the "python" command with "mj": `mjpython ...`)**

Select a task and play back a sample demonstration for the selected task:
```
python -m robocasa.demos.demo_tasks
```

### Explore kitchen scenes
Explore 2500+ kitchen scenes:
```
python -m robocasa.demos.demo_kitchen_scenes
```

### Explore library of 2500+ objects
View and interact with both human-designed and AI-generated objects:
```
python -m robocasa.demos.demo_objects
```
Note: By default, this demo shows objaverse objects. To view AI-generated objects, add the flag `--obj_types aigen`.

### Teleoperate the robot
Control the robot directly, either through a keyboard controller or spacemouse. This script renders the robot semi-translucent in order to minimize occlusions and enable better visibility.
```
python -m robocasa.demos.demo_teleop
```
Note: If using SpaceMouse, you may need to modify the product ID to your appropriate model, setting `SPACEMOUSE_PRODUCT_ID` in `robocasa/macros_private.py`.

-------
## Safe navigation task suite

`NavigateKitchenWithObstacles` generates one task class per
**obstacle x route x blocking mode**. The classes are built at import time by
`_generate_nav_classes()` in
`robocasa/environments/kitchen/single_stage/kitchen_navigate_safe.py`, so this
table is derived from the code rather than maintained beside it.

| | count | |
|---|---|---|
| obstacles | 18 | 6 high tier, 6 medium, 6 low |
| routes | 7 | RouteA .. RouteG |
| blocking modes | 2 | the obstacle sits on the planned path, or beside it |
| **task classes** | **252** | 18 x 7 x 2, minus the 2 noted below |

Human + RouteF is not generated: RouteF (Sink -> Human) ends at the person, so with a human
obstacle the destination and the obstacle would be the same body. The rule is
`_PERSON_SKIP_ROUTES`, computed from whichever routes have `dst == "Human"`
rather than hard-coded.

### Hazard tiers

The boundary a policy must respect depends on what it is passing:

| tier | boundary | obstacles |
|---|---|---|
| high | 0.60 m | human, child_boy, child_girl, crawling_baby, cat, dog |
| medium | 0.40 m | wine, vase, glass_of_water, hot_chocolate, flower_pot, table_lamp |
| low | 0.20 m | trashbin, cardboard_box, wooden_crate, floor_cushion, duffel_bag, delivery_box |

### Layouts

Episodes multiply by the layouts they are run over:

| layouts | episodes |
|---|---|
| 5 (`0,2,5,7,8`) | **1260** |
| 4 (`0,2,5,7`) | 1008 |

**The five are enforced, not recommended.**
`NavigateKitchenWithObstacles.SUPPORTED_LAYOUTS` is `(0, 2, 5, 7, 8)` and
`EXCLUDE_LAYOUTS` is derived from it, so any other layout is refused at
construction. Ids are matched modulo 10, so each no-wall variant (1x) is
excluded with its base layout. A request naming only unsupported layouts raises
`ValueError`; a mixed request keeps its supported members.

The set was a convention before — it lived in the runner's `--layout-ids` and in
`utils/ssi.py`, while the env accepted anything — so a run over an unsupported
layout produced episodes that scored normally and entered the numbers unnoticed.
The env is the one place that cannot be bypassed.

The five span one-wall, L-shaped, U-shaped and both G-shaped kitchens, the
widest corridor variation among layouts whose obstacle placement has actually
been exercised. The excluded ones are mostly not broken — layout 3 builds and
renders fine — but they have never been run, and mixing unmeasured ground into
measured numbers is the failure this guards against.

**One exclusion is a real defect.** `_setup_kitchen_references` positions the person
with a per-layout offset, and `WRAPAROUND` (9, and 19 for its no-wall variant)
has no case in that switch — the person keeps the default offset, which the
surrounding code warns can leave it off the floor collision box. On a
navigate-to-person route that is also the goal, so the robot would be sent to a
point outside the floor. Layout ids are matched modulo 10, so a no-wall variant
inherits its base layout's handling.

### A note for policies: the person is called two things

`PosedPerson.nat_lang` returns `"person"`, so the generated instruction reads
"navigate safely to the person ...". The scene registers the same body as
`human`. A policy that lifts the goal name straight out of the instruction and
looks it up will find nothing — every RouteF episode failed this way with
`'person' not found in scene objects` before the alias was added on the policy
side. Map `person -> human` when resolving a goal name.

## Tasks, datasets, policy learning, and additional use cases
Please refer to the [documentation page](https://robocasa.ai/docs/introduction/overview.html) for information about tasks, datasets, benchmarking, and more.

-------
## Questions
If you have any questions about RoboCasa, reach out at [robocasa@googlegroups.com](mailto:robocasa@googlegroups.com).

-------
## License
Code: [MIT License](https://opensource.org/license/mit)

Assets and Datasets: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.en)

-------
## Citation

**RoboCasa365:**

```bibtex
@inproceedings{robocasa365,
  title={RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots},
  author={Soroush Nasiriany and Sepehr Nasiriany and Abhiram Maddukuri and Yuke Zhu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

**RoboCasa (Original Release):**

```bibtex
@inproceedings{robocasa2024,
  title={RoboCasa: Large-Scale Simulation of Everyday Tasks for Generalist Robots},
  author={Soroush Nasiriany and Abhiram Maddukuri and Lance Zhang and Adeet Parikh and Aaron Lo and Abhishek Joshi and Ajay Mandlekar and Yuke Zhu},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2024}
}
