"""The game's default match from 1v1 to 4v4. The last stage: no stopping criterion, it runs until it is stopped.

The weights are per episode: a 4v4 gives four times the samples of a 1v1, so 1v1 is drawn more often to keep a fair
share of the batch (about 19 % 1v1, 24 % 2v2, 29 % 3v3, 29 % 4v4 of the samples)."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_long_episodes,
    use_teams_of_different_sizes,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range

stage_9_teams_1v1_to_4v4_15x20 = create_cubeball_experimentation(
    "cubeball/stage_9_teams_1v1_to_4v4_15x20",
    GameModeRangeMixture(
        [
            (0.40, default_game_mode_range(1)),
            (0.25, default_game_mode_range(2)),
            (0.20, default_game_mode_range(3)),
            (0.15, default_game_mode_range(4)),
        ]
    ),
)
use_teams_of_different_sizes(stage_9_teams_1v1_to_4v4_15x20)
use_long_episodes(stage_9_teams_1v1_to_4v4_15x20)

configuration = stage_9_teams_1v1_to_4v4_15x20.reinforcement_learning_configuration
# A fixed number of steps per batch: complete 4v4 episodes, longer as the agents improved, grew the batch up to ~48 000
# agent steps and ran the 6 GB graphics processor out of memory (27 crashes from 2026-10-27 to 2026-11-02).
configuration.batch_mode = "truncate_episodes"
# It runs for days and self-play can degenerate: every checkpoint is kept (~6 MB each, one every ~40 minutes), to pick
# the best one afterwards.
configuration.checkpoint_frequency = 50
configuration.number_checkpoint_to_keep = None
