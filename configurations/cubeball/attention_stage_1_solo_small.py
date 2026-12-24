"""Alone on the small level: learn to push the ball in."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation, use_attention
from godot_reinforcement_learning.cubeball.game_modes import small_level
from godot_reinforcement_learning.stopping import SkillOrBudget

attention_stage_1_solo_small = create_cubeball_experimentation(
    "cubeball/attention_stage_1_solo_small",
    small_level(((1, 1), (0, 0))),
    SkillOrBudget("episode_return_mean", 0.9, minimum_iterations=20, maximum_environment_steps=3_000_000),
)
use_attention(attention_stage_1_solo_small)
