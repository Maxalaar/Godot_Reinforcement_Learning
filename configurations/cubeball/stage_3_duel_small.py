"""1v1 on the small level with standard goals: a short warm-up to an opponent. The matches end in ~1.5 s (the first on
the ball scores), so goal_rate is ~1 from the start: it mostly runs for its minimum number of iterations."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation
from godot_reinforcement_learning.cubeball.game_modes import create_game_mode_range
from godot_reinforcement_learning.stopping import SkillOrBudget

stage_3_duel_small = create_cubeball_experimentation(
    "cubeball/stage_3_duel_small",
    create_game_mode_range(
        level_size=((5, 4, 7.5), (5, 4, 7.5)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        players_number=((1, 1), (1, 1)),
        cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
    ),
    SkillOrBudget("goal_rate", 0.9, minimum_iterations=30, maximum_environment_steps=3_000_000),
)
