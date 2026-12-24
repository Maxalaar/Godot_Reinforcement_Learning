"""Alone, varied sizes of levels and goals: learn to move and to aim."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation, use_attention
from godot_reinforcement_learning.cubeball.game_modes import create_game_mode_range
from godot_reinforcement_learning.stopping import SkillOrBudget

attention_stage_2_solo_varied = create_cubeball_experimentation(
    "cubeball/attention_stage_2_solo_varied",
    create_game_mode_range(
        level_size=((5, 4, 7.5), (15, 4, 20)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        players_number=((1, 1), (0, 0)),
    ),
    SkillOrBudget("episode_return_mean", 0.85, minimum_iterations=20, maximum_environment_steps=3_000_000),
)
use_attention(attention_stage_2_solo_varied)
