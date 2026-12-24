"""1v1, varied sizes of levels, large goals."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation
from godot_reinforcement_learning.cubeball.game_modes import create_game_mode_range
from godot_reinforcement_learning.stopping import SkillOrBudget

stage_4_duel_varied = create_cubeball_experimentation(
    "cubeball/stage_4_duel_varied",
    create_game_mode_range(
        level_size=((5, 4, 7.5), (15, 4, 20)),
        goal_size=((3, 4, 8), (3, 4, 15)),
        players_number=((1, 1), (1, 1)),
    ),
    SkillOrBudget("goal_rate", 0.75, minimum_iterations=100, maximum_environment_steps=5_000_000),
)
