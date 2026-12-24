"""Seven stages with the attention network, from pushing the ball alone to 4v4 matches, with the league as soon as there
is an opponent. Each stage starts from the previous one."""

from pathlib import Path

from maxalaar_reinforcement_learning.configuration.curriculum_configuration import CurriculumConfiguration

STAGES = [
    "attention_stage_1_solo_small",
    "attention_stage_2_solo_varied",
    "attention_stage_3_duel_small",
    "attention_stage_4_duel_varied",
    "attention_stage_5_duel_default",
    "attention_stage_6_small_teams_default",
    "attention_stage_7_teams_default",
]

attention_curriculum = CurriculumConfiguration(
    curriculum_name="cubeball/attention_curriculum",
    stages=[Path("configurations/cubeball") / f"{stage}.py" for stage in STAGES],
)
attention_curriculum.checkpoint_frequency = 10
