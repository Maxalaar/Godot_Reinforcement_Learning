"""Alone on a small level, standard goal (as wide as the end wall here): learn to push the ball in."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation
from godot_reinforcement_learning.cubeball.game_modes import small_level
from godot_reinforcement_learning.stopping import SkillOrBudget

stage_1_solo_small = create_cubeball_experimentation(
    "cubeball/stage_1_solo_small",
    small_level(((1, 1), (0, 0))),
    SkillOrBudget("episode_return_mean", 0.9, minimum_iterations=20, maximum_environment_steps=3_000_000),
)
