# Godot reinforcement learning

Agents trained on Godot games with [Maxalaar_Reinforcement_Learning](https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning)
(Ray RLlib). First game: Cubeball, a football game between teams of cubes, through
[Cubeball_Environment](https://github.com/Maxalaar/Cubeball_Environment).

Installation: [documentation/installation.md](documentation/installation.md).
Trainings and results: [documentation/experiments.md](documentation/experiments.md).

## Train

One stage, from scratch or from the weights of a checkpoint:

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file configurations/cubeball/stage_1_solo_small.py

python ../Maxalaar_Reinforcement_Learning/scripts/train.py --experimentation_configuration_file configurations/cubeball/stage_9_teams_1v1_to_4v4_15x20.py --initialization_checkpoint_path <checkpoint>
```

The whole curriculum, each stage from the weights of the previous one (the same command resumes it):

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/train_curriculum.py --curriculum_configuration_file configurations/cubeball/attention_curriculum.py
```

Results go to `experiments/<machine>/<experimentation>/base/version_N/training/`. `./run.sh` in place of `python` runs a
script in the conda environment without activating it.

## Compare policies

Each checkpoint has the files the game plays: `policies/shared_policy/policy.ncnn.param`, `.bin` and `.json`.

```bash
python scripts/evaluate_cubeball_matches.py --model new=<policy.ncnn.param> --model old=<policy.ncnn.param> --game_mode default_1v1
```

## Monitor

```bash
python ../Maxalaar_Reinforcement_Learning/scripts/monitoring.py
```

## Layout

```
configurations/cubeball/                    the nine stages (raycasts) and their curriculum; attention_*: the seven
                                            stages with the league and the network that sees the entities themselves
                                            (TransformerPPO, in the library)
src/godot_reinforcement_learning/
├── architectures/raycast_cnn_ppo.py        one CNN per raycast sensor (any game observed through raycasts)
├── cubeball/                               the matches and what every Cubeball training shares
└── stopping.py                             a stage ends on its skill or on its budget
scripts/evaluate_cubeball_matches.py        matches between exported policies
monitoring/curves.py                        this project's curves
```

Another game gets its own folder in `configurations/` and in `src/godot_reinforcement_learning/`; its environment stays in
its own repository.
