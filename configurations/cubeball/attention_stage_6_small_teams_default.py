"""The game's default match, half in 1v1 and half in 2v2."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_attention,
    use_default_matches,
    use_league,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range

attention_stage_6_small_teams_default = create_cubeball_experimentation(
    "cubeball/attention_stage_6_small_teams_default",
    GameModeRangeMixture([(0.5, default_game_mode_range(1)), (0.5, default_game_mode_range(2))]),
    {"num_env_steps_sampled_lifetime": 15_000_000},
)
use_attention(attention_stage_6_small_teams_default)
use_league(attention_stage_6_small_teams_default)
use_default_matches(attention_stage_6_small_teams_default, environment_steps_per_batch=2048 * 4)
