from pathlib import Path

import numpy as np
import pytest
from maxalaar_reinforcement_learning.training.curriculum_training import check_stages
from maxalaar_reinforcement_learning.utilities.save.get_configuration_class import get_configuration_class

ROOT = Path(__file__).parents[1]
CURRICULA = ["cubeball_curriculum", "attention_curriculum"]


@pytest.fixture(scope="module", params=CURRICULA)
def curriculum(request):
    return get_configuration_class(str(ROOT / f"configurations/cubeball/{request.param}.py"))


@pytest.fixture(scope="module")
def stages(curriculum):
    return [get_configuration_class(str(ROOT / stage)) for stage in curriculum.stages]


def test_the_stages_follow_each_other(curriculum, stages):
    check_stages(curriculum, stages)


def test_every_stage_gives_a_match_the_environment_can_play(stages):
    for stage in stages:
        game_mode_range = stage.environment_configuration["game_mode_range"]
        largest = game_mode_range.max_game_mode()
        generator = np.random.default_rng(0)
        for _ in range(20):
            game_mode = game_mode_range.sample(generator)
            assert len(game_mode.team_list) == len(largest.team_list) == 2
            assert 1 <= sum(team.players_number for team in game_mode.team_list) <= 8
