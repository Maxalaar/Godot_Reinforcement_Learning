"""The game's default match, half in 1v1 and half in 2v2.
Its budget is what it was trained for in the thesis repository (2026-10-20)."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_long_episodes,
    use_teams_of_different_sizes,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range

stage_8_teams_15x20 = create_cubeball_experimentation(
    "cubeball/stage_8_teams_15x20",
    GameModeRangeMixture([(0.5, default_game_mode_range(1)), (0.5, default_game_mode_range(2))]),
    {"num_env_steps_sampled_lifetime": 8_000_000},
)
use_teams_of_different_sizes(stage_8_teams_15x20)
use_long_episodes(stage_8_teams_15x20)
