"""The game's default match from 1v1 to 4v4. The last stage: no stopping criterion, it runs until it is stopped.

1v1 stays drawn the most: stage 9 with the raycasts was weaker there than in teams."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_attention,
    use_default_matches,
    use_league,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range

attention_stage_7_teams_default = create_cubeball_experimentation(
    "cubeball/attention_stage_7_teams_default",
    GameModeRangeMixture(
        [
            (0.40, default_game_mode_range(1)),
            (0.25, default_game_mode_range(2)),
            (0.20, default_game_mode_range(3)),
            (0.15, default_game_mode_range(4)),
        ]
    ),
)
use_attention(attention_stage_7_teams_default)
use_league(attention_stage_7_teams_default)
use_default_matches(attention_stage_7_teams_default, environment_steps_per_batch=2048 * 3)

configuration = attention_stage_7_teams_default.reinforcement_learning_configuration
# It runs for days and self-play can degenerate: every checkpoint is kept, to pick the best one afterwards.
configuration.checkpoint_frequency = 50
configuration.number_checkpoint_to_keep = None
