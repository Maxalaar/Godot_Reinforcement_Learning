"""Alone on a small level, standard goal (as wide as the end wall here): learn to push the ball in."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation
from godot_reinforcement_learning.cubeball.game_modes import create_game_mode_range
from godot_reinforcement_learning.stopping import SkillOrBudget

stage_1_solo_small = create_cubeball_experimentation(
    "cubeball/stage_1_solo_small",
    create_game_mode_range(
        level_size=((5, 4, 7.5), (5, 4, 7.5)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        players_number=((1, 1), (0, 0)),
        cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
    ),
    SkillOrBudget("episode_return_mean", 0.9, minimum_iterations=20, maximum_environment_steps=3_000_000),
)
