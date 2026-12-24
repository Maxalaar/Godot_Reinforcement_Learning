"""1v1, varied sizes of levels and goals: attack and defend."""

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_attention,
    use_league,
)
from godot_reinforcement_learning.cubeball.game_modes import create_game_mode_range

attention_stage_4_duel_varied = create_cubeball_experimentation(
    "cubeball/attention_stage_4_duel_varied",
    create_game_mode_range(
        level_size=((5, 4, 7.5), (15, 4, 20)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        players_number=((1, 1), (1, 1)),
    ),
    {"num_env_steps_sampled_lifetime": 5_000_000},
)
use_attention(attention_stage_4_duel_varied)
use_league(attention_stage_4_duel_varied)
