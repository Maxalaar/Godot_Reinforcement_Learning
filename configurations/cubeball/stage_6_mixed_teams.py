"""One third 1v1 on medium levels, one third 2v2 on large ones, one third one or two players per team on large ones.
Its budget is what it was trained for in the thesis repository (2026-10-16)."""

from cubeball import GameModeRangeMixture

from godot_reinforcement_learning.cubeball.experimentation import (
    create_cubeball_experimentation,
    use_teams_of_different_sizes,
)
from godot_reinforcement_learning.cubeball.game_modes import large_teams, medium_duel

stage_6_mixed_teams = create_cubeball_experimentation(
    "cubeball/stage_6_mixed_teams",
    GameModeRangeMixture([(1.0, medium_duel()), (1.0, large_teams(2, 2)), (1.0, large_teams(1, 2))]),
    {"num_env_steps_sampled_lifetime": 16_000_000},
)
use_teams_of_different_sizes(stage_6_mixed_teams)
