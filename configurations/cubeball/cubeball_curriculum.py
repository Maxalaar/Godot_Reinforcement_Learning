"""The nine stages of Cubeball, from pushing the ball alone to 4v4 matches, each starting from the previous one."""

from pathlib import Path

from maxalaar_reinforcement_learning.configuration.curriculum_configuration import CurriculumConfiguration

STAGES = [
    "stage_1_solo_small",
    "stage_2_solo_varied",
    "stage_3_duel_small",
    "stage_4_duel_varied",
    "stage_5_duel_large",
    "stage_6_mixed_teams",
    "stage_7_duel_15x20",
    "stage_8_teams_15x20",
    "stage_9_teams_1v1_to_4v4_15x20",
]

cubeball_curriculum = CurriculumConfiguration(
    curriculum_name="cubeball/cubeball_curriculum",
    stages=[Path("configurations/cubeball") / f"{stage}.py" for stage in STAGES],
)
cubeball_curriculum.checkpoint_frequency = 10
