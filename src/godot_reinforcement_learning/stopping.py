"""When a training ends: a stopping criterion that a dictionary of thresholds cannot express."""


def _metric(result: dict, name: str):
    """env_runners/<name>, in a result as RLlib reports it (nested) or flattened ('env_runners/<name>')."""
    return result.get("env_runners", {}).get(name, result.get(f"env_runners/{name}"))


class SkillOrBudget:
    """Ends when the skill is there (``metric`` of the environment runners at least ``threshold``, after
    ``minimum_iterations``), or when the budget is spent (``maximum_environment_steps``), so that a stage that never
    gets there still ends."""

    def __init__(self, metric: str, threshold: float, minimum_iterations: int, maximum_environment_steps: int):
        self.metric = metric
        self.threshold = threshold
        self.minimum_iterations = minimum_iterations
        self.maximum_environment_steps = maximum_environment_steps

    def is_mastered(self, result: dict) -> bool:
        value = _metric(result, self.metric)
        return (
            value is not None
            and result.get("training_iteration", 0) >= self.minimum_iterations
            and value >= self.threshold
        )

    def __call__(self, trial_id: str, result: dict) -> bool:
        steps = result.get("num_env_steps_sampled_lifetime", 0)
        return self.is_mastered(result) or steps >= self.maximum_environment_steps

    def __repr__(self) -> str:
        return (
            f"{self.metric} >= {self.threshold} after {self.minimum_iterations} iterations, "
            f"or {self.maximum_environment_steps} environment steps"
        )
