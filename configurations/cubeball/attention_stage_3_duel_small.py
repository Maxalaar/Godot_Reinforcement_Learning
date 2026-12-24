"""1v1 on the small level: play the ball against someone. From here on, half of the matches are against past versions of
the policy (the league)."""

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_attention,
    use_league,
)
from godot_reinforcement_learning.cubeball.game_modes import small_level

attention_stage_3_duel_small = create_cubeball_experimentation(
    "cubeball/attention_stage_3_duel_small",
    small_level(((1, 1), (1, 1))),
    {"num_env_steps_sampled_lifetime": 2_000_000},
)
use_attention(attention_stage_3_duel_small)
use_league(attention_stage_3_duel_small)
