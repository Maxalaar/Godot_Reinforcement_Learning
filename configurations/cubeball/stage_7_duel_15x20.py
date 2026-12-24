"""The 1v1 of the game's default match, half of the episodes; the other half keeps the mix of stage 6, not to forget it.
Its budget is what it was trained for in the thesis repository (2026-10-19)."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_long_episodes,
    use_teams_of_different_sizes,
)
from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range, large_teams, medium_duel

stage_7_duel_15x20 = create_cubeball_experimentation(
    "cubeball/stage_7_duel_15x20",
    GameModeRangeMixture(
        [
            (0.50, default_game_mode_range(1)),
            (0.15, medium_duel()),
            (0.15, large_teams(2, 2)),
            (0.20, large_teams(1, 2)),
        ]
    ),
    {"num_env_steps_sampled_lifetime": 22_000_000},
)
use_teams_of_different_sizes(stage_7_duel_15x20)
use_long_episodes(stage_7_duel_15x20)
