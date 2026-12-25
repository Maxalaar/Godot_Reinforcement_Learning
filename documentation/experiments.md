# Trainings and results

## Before this repository

The nine stages of `configurations/cubeball/` were trained in the thesis repository from 2026-10-12 to 2026-11-03, with
Ray 2.59. Stages 1 to 8 are finished; stage 9 (the game's default match, 1v1 to 4v4) had no end and stopped on
2026-11-03, after about 49 million environment steps over its 28 runs. Their checkpoints are on the training machine
only.

## 2026-12-24: trial of stage 9 in this repository

From the last checkpoint of stage 9 (version_27, checkpoint_000012). The trial's results are not kept.

- The checkpoint made with Ray 2.59 loads in Ray 2.54: the 70 weights are the same.
- Killed (`kill -9`) after 3 iterations, the training resumed from its last checkpoint and ended.
- 2.9 GB of graphics memory out of 6 during a full iteration (one only).
- An iteration took 534 s against 57 s before: the graphics processor was held at 10 W instead of 35 W. The thesis's
  environment was as slow on a small benchmark: it is the machine, not the code.

Matches against the game's current network (`raycast_cnn/shared_policy_v2`), 120 per mode, first goal wins. Stage 9's
policy is the checkpoint above after 6 light iterations (1 epoch, 1024 environment steps), so nearly the same:

| Match | Won by stage 9 | 95 % interval |
|---|---|---|
| 1v1 | 38 % | 30-47 % |
| 3v3 | 63 % | 54-71 % |

## 2026-12-24: trials of the attention network and the league

The entities themselves in place of the raycasts (`use_attention`: the game's token observation, TransformerPPO), from
scratch. Trials of a few iterations to check that everything works, not trainings; their results are not kept.

- The observation is the match's real state, alone and up to 4v4, on both sides (error below 1e-6). The exported network
  gives the same outputs in the game as in PyTorch (5e-4 at most), in ~0.05 ms per decision.
- An iteration takes ~57 s (~26 s of learning, ~30 s of sampling) with 1 GB of graphics memory (raycasts, stage 9, same
  day: 40 to 45 s, 2.7 GB; other matches, other batch).
- The league runs in 1v1 and with teams of 1 to 3.
- After 8 iterations alone and 6 in 1v1, against `raycast_cnn/shared_policy_v2`: 15 matches won out of 64 on the small
  level (23 %, 95 % interval 15-35 %), 0 out of 8 in 2v2 on the default match, never seen in training.

## Since 2026-12-24 21:14: the attention curriculum (attention_curriculum, version_0)

From scratch, the seven stages of `attention_curriculum`: the attention network, and the league from stage 3 on. Before
it, a rehearsal went through the seven stages (2 or 3 iterations each, 3 epochs, real batch sizes): 2.6 GB of graphics
memory and 11.4 GB of memory at most. Expected, from the speeds measured: 2 to 3 days before the last stage, which runs
until it is stopped.

The log is `experiments/attention_curriculum.log`. After a reboot of the machine, the command of the README resumes it.

### Results by stage

Matches of the last checkpoint of the stage, first goal wins, 95 % interval in brackets.

| Stage | End | Against `shared_policy_v2`, small 1v1 (150) | Against `shared_policy_v2`, default 1v1 (60) |
|---|---|---|---|
| 3 | 2026-12-25 03:01 | 47 % (40-55) | 7 % (3-16) |
| 4 | 2026-12-25 09:12 | 50 % (42-58) | 8 % (4-18) |

Stage 4 against stage 3, default 1v1: 78 % (66-87, 60 matches). The agent improves on the default match, by too little
to show against `shared_policy_v2` yet.
