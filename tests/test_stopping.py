from godot_reinforcement_learning.stopping import SkillOrBudget

criterion = SkillOrBudget("goal_rate", 0.9, minimum_iterations=20, maximum_environment_steps=1000)


def result(goal_rate, iteration, steps=0):
    return {
        "env_runners": {"goal_rate": goal_rate},
        "training_iteration": iteration,
        "num_env_steps_sampled_lifetime": steps,
    }


def test_ends_once_the_skill_is_there_after_the_minimum_number_of_iterations():
    assert criterion("", result(0.95, 20))
    assert not criterion("", result(0.95, 19))
    assert not criterion("", result(0.85, 20))


def test_ends_on_its_budget_without_the_skill():
    assert criterion("", result(0.1, 5, steps=1000))
    assert not criterion.is_mastered(result(0.1, 5, steps=1000))


def test_reads_flattened_results_too():
    assert criterion("", {"env_runners/goal_rate": 0.95, "training_iteration": 20})


def test_no_metric_yet():
    assert not criterion("", {"training_iteration": 20})
