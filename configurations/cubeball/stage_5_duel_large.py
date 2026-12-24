"""1v1 on larger levels than stage 4: the goal is further, so defending pays off. Ends on its budget (in self-play the
metrics do not measure the skill)."""

from godot_reinforcement_learning.cubeball.experimentation import create_cubeball_experimentation
from godot_reinforcement_learning.cubeball.game_modes import medium_duel

stage_5_duel_large = create_cubeball_experimentation(
    "cubeball/stage_5_duel_large",
    medium_duel(),
    {"num_env_steps_sampled_lifetime": 2_000_000},
)
