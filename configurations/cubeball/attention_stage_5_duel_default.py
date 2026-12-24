"""1v1, mostly the game's default match."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_attention,
    use_default_matches,
    use_league,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range, medium_duel

attention_stage_5_duel_default = create_cubeball_experimentation(
    "cubeball/attention_stage_5_duel_default",
    GameModeRangeMixture([(0.7, default_game_mode_range(1)), (0.3, medium_duel())]),
    {"num_env_steps_sampled_lifetime": 15_000_000},
)
use_attention(attention_stage_5_duel_default)
use_league(attention_stage_5_duel_default)
use_default_matches(attention_stage_5_duel_default, environment_steps_per_batch=2048 * 6)
