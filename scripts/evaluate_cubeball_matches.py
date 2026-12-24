"""Matches between Cubeball policies exported to ncnn, played like the game does (InferenceManager / NcnnModel): argmax
for the discrete actions, the mean for the others, the LSTM's state at zero at each episode. The game stacks
ENVIRONMENT_FRAME_STACK_SIZE frames (oldest first, per observation key): a model reads its last N frames, N deduced from
the size of its input; an attention model reads the entities (its inputs carry their names). The sides swap at each
episode.

    python scripts/evaluate_cubeball_matches.py \\
        --model new=<checkpoint>/policies/shared_policy/policy.ncnn.param \\
        --model v1=<Godot project>/assets/ncnn/4_frame_stack/raycast_cnn/shared_policy_v1.ncnn.param \\
        --game_mode default_1v1 --pairs first_vs_others --episodes 200
"""

import argparse
import itertools
import json
import math
import multiprocessing
import time
from pathlib import Path

import numpy as np

from godot_reinforcement_learning.cubeball.game_modes import default_game_mode_range, large_teams, small_level

ENVIRONMENT_FRAME_STACK_SIZE = 4
# The game's TOKEN observation (TokenObservation in the Godot project): the agent, then the groups of entities.
ENTITY_KEYS = ("self", "cuboid", "ball", "obstacle", "goal")
ENTITY_DISTANCE_FEATURE = 3


GAME_MODES = {
    "small_1v1": lambda: small_level(((1, 1), (1, 1))),
    "default_1v1": lambda: default_game_mode_range(1),
    "default_2v2": lambda: default_game_mode_range(2),
    "default_3v3": lambda: default_game_mode_range(3),
    "default_4v4": lambda: default_game_mode_range(4),
    # The 2v2 of the curriculum's stages 6 and 7.
    "mixed_2v2": lambda: large_teams(2, 2),
}


class NcnnPolicy:
    def __init__(self, param_path: str):
        import ncnn

        base_path = param_path[: -len(".param")]
        self.metadata = json.loads(Path(base_path + ".json").read_text())
        self.net = ncnn.Net()
        self.net.opt.use_fp16_packed = False
        self.net.opt.use_fp16_storage = False
        self.net.opt.use_fp16_arithmetic = False
        self.net.opt.num_threads = 1
        self.net.load_param(param_path)
        self.net.load_model(base_path + ".bin")
        self.is_stateful = self.metadata["is_stateful"]
        self.reads_entities = self.metadata["inputs"][0]["name"] in ENTITY_KEYS
        self.observation_size = int(self.metadata["inputs"][0]["shape"][0])
        self.state_size = int(self.metadata["inputs"][1]["shape"][0]) if self.is_stateful else 0
        self.frame_stack_size = None

    def initial_state(self):
        if not self.is_stateful:
            return None
        return np.zeros(self.state_size, np.float32), np.zeros(self.state_size, np.float32)

    def entities(self, observation: dict) -> list[np.ndarray]:
        """One array per input of the model, each group cut or filled to the model's number of slots: the nearest
        entities, as the game does."""
        slots = {entry["name"]: entry["shape"][0] for entry in self.metadata["inputs"]}
        arrays = {"self": np.asarray(observation["self"], np.float32)}
        for key in ENTITY_KEYS[1:]:
            if key not in slots:
                continue
            present = np.asarray(observation[key], np.float32)[np.asarray(observation[key + "_mask"]) == 1]
            present = present[np.argsort(present[:, ENTITY_DISTANCE_FEATURE])][: slots[key]]
            arrays[key] = np.zeros((slots[key], present.shape[1]), np.float32)
            arrays[key][: len(present)] = present
            arrays[key + "_mask"] = (np.arange(slots[key]) < len(present)).astype(np.float32)
        return [arrays[entry["name"]] for entry in self.metadata["inputs"]]

    def flat_observation(self, observation: dict) -> np.ndarray:
        observation = {key: value for key, value in observation.items() if key.removesuffix("_mask") not in ENTITY_KEYS}
        if self.frame_stack_size is None:
            frame_size = sum(np.asarray(value)[0].size for value in observation.values())
            if (
                self.observation_size % frame_size != 0
                or self.observation_size // frame_size > ENVIRONMENT_FRAME_STACK_SIZE
            ):
                raise ValueError(f"Model input of {self.observation_size} for frames of {frame_size}.")
            self.frame_stack_size = self.observation_size // frame_size
        # Godot flattens the keys in sorted order.
        return np.concatenate(
            [
                np.asarray(observation[key], np.float32)[-self.frame_stack_size :].reshape(-1)
                for key in sorted(observation)
            ]
        )

    def act(self, observation: dict, state):
        import ncnn

        extractor = self.net.create_extractor()
        inputs = self.entities(observation) if self.reads_entities else [self.flat_observation(observation)]
        if self.is_stateful:
            inputs += list(state)
        for specification, value in zip(self.metadata["inputs"], inputs, strict=True):
            extractor.input(specification["blob"], ncnn.Mat(np.ascontiguousarray(value)).clone())
        outputs = [
            np.array(extractor.extract(specification["blob"])[1]).reshape(-1)
            for specification in self.metadata["outputs"]
        ]

        action = {}
        for entry in self.metadata["actions"]:
            values = outputs[0][entry["offset"] : entry["offset"] + entry["size"]]
            if entry["type"] == "discrete":
                action[entry["name"]] = entry["start"] + int(np.argmax(values))
            else:
                action[entry["name"]] = values.astype(np.float32)
        new_state = (outputs[1].astype(np.float32), outputs[2].astype(np.float32)) if self.is_stateful else None
        return action, new_state


def play_matches(job):
    name_a, path_a, name_b, path_b, game_mode, number_episodes, first_episode, seed = job
    from cubeball import Cubeball
    from cubeball.reward_functions import GoalReward

    class RecordingGoalReward(GoalReward):
        # Keeps the info bundle: the team of each agent and the goal events.
        last_information = None

        def reset(self, information):
            RecordingGoalReward.last_information = information

        def compute_rewards(self, information):
            RecordingGoalReward.last_information = information
            return super().compute_rewards(information)

    environment = Cubeball(
        {
            "game_mode_range": GAME_MODES[game_mode](),
            "reward_function": RecordingGoalReward,
            "seed": seed,
            "action_repeat": 8,
            "speedup": 20,
            "observation_mode": "raycast_and_token",
            "frame_stack_size": ENVIRONMENT_FRAME_STACK_SIZE,
            "cpu_affinity_cores_per_instance": None,
        }
    )
    policies = {name_a: NcnnPolicy(path_a), name_b: NcnnPolicy(path_b)}

    results = {"a_wins": 0, "b_wins": 0, "draws": 0, "steps": 0}
    start_time = time.time()
    try:
        for episode in range(first_episode, first_episode + number_episodes):
            observations, _ = environment.reset()
            agent_team = {
                entity["agent_id"]: entity["team_name"]
                for entity in RecordingGoalReward.last_information["entities"]
                if entity["entity_type"] == "CUBOID"
            }
            team_names = sorted(set(agent_team.values()))
            team_policy = {team_names[episode % 2]: name_a, team_names[1 - episode % 2]: name_b}
            agent_policy = {agent: policies[team_policy[team]] for agent, team in agent_team.items()}
            states = {agent: agent_policy[agent].initial_state() for agent in agent_team}

            receiving_team = None
            while True:
                actions = {}
                for agent, observation in observations.items():
                    actions[agent], states[agent] = agent_policy[agent].act(observation, states[agent])
                observations, _, dones, _, _ = environment.step(actions)
                results["steps"] += 1
                goal_events = RecordingGoalReward.last_information["goal_events"]
                if goal_events and receiving_team is None:
                    receiving_team = goal_events[0]["receiving_team_name"]
                if dones["__all__"]:
                    break

            if receiving_team is None:
                results["draws"] += 1
            elif team_policy[receiving_team] == name_b:
                results["a_wins"] += 1
            else:
                results["b_wins"] += 1

            played = episode - first_episode + 1
            if played % 25 == 0:
                print(
                    f"[{name_a} vs {name_b}, {game_mode}, from episode {first_episode}] {played}/{number_episodes} "
                    f"({results['a_wins']}/{results['b_wins']}/{results['draws']} W/L/D, "
                    f"{time.time() - start_time:.0f} s)",
                    flush=True,
                )
    finally:
        environment.close()
    return name_a, name_b, results


def wilson_interval(wins: int, total: int, z: float = 1.96):
    if total == 0:
        return 0.0, 1.0
    proportion = wins / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return centre - margin, centre + margin


def evaluate(models: dict, game_mode: str, pairs: str, number_episodes: int, instances_per_pair: int) -> dict:
    names = list(models)
    if pairs == "round_robin":
        matchups = list(itertools.combinations(names, 2))
    else:
        matchups = [(names[0], name) for name in names[1:]]

    # Each instance plays an even number of episodes, so the sides stay balanced.
    episodes_per_instance = max(2, 2 * math.ceil(number_episodes / instances_per_pair / 2))
    jobs = []
    for matchup_index, (name_a, name_b) in enumerate(matchups):
        for instance in range(instances_per_pair):
            jobs.append(
                (
                    name_a,
                    models[name_a],
                    name_b,
                    models[name_b],
                    game_mode,
                    episodes_per_instance,
                    instance * episodes_per_instance,
                    1000 * matchup_index + instance,
                )
            )

    with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
        job_results = pool.map(play_matches, jobs)

    totals = {}
    for name_a, name_b, results in job_results:
        total = totals.setdefault((name_a, name_b), {"a_wins": 0, "b_wins": 0, "draws": 0, "steps": 0})
        for key in total:
            total[key] += results[key]

    report = []
    for (name_a, name_b), total in totals.items():
        decisive = total["a_wins"] + total["b_wins"]
        played = decisive + total["draws"]
        low, high = wilson_interval(total["a_wins"], decisive)
        report.append(
            {
                "a": name_a,
                "b": name_b,
                "game_mode": game_mode,
                **total,
                # Win 1, draw 0.5.
                "a_score": (total["a_wins"] + 0.5 * total["draws"]) / played,
                "a_win_rate_decisive": total["a_wins"] / decisive if decisive else None,
                "a_win_rate_decisive_ci95": [low, high],
            }
        )
    return {"game_mode": game_mode, "models": models, "matchups": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Matches between Cubeball policies exported to ncnn.")
    parser.add_argument(
        "--model", type=str, action="append", required=True, help="name=path/to/model.ncnn.param, at least two."
    )
    parser.add_argument("--game_mode", type=str, choices=GAME_MODES, default="default_1v1")
    parser.add_argument("--pairs", type=str, choices=("first_vs_others", "round_robin"), default="first_vs_others")
    parser.add_argument("--episodes", type=int, default=200, help="Per matchup.")
    parser.add_argument("--instances_per_pair", type=int, default=3, help="Godot instances per matchup.")
    parser.add_argument("--output", type=str, default=None, help="JSON report.")
    arguments = parser.parse_args()

    models = dict(model.split("=", 1) for model in arguments.model)
    if len(models) < 2:
        parser.error("Give at least two models.")

    evaluation = evaluate(
        models, arguments.game_mode, arguments.pairs, arguments.episodes, arguments.instances_per_pair
    )

    print()
    for matchup in evaluation["matchups"]:
        rate = matchup["a_win_rate_decisive"]
        low, high = matchup["a_win_rate_decisive_ci95"]
        print(
            f"{matchup['a']} vs {matchup['b']} ({evaluation['game_mode']}): "
            f"{matchup['a_wins']}/{matchup['b_wins']}/{matchup['draws']} W/L/D, score {100 * matchup['a_score']:.1f}%, "
            f"{'-' if rate is None else f'{100 * rate:.1f}%'} of the decided matches [{100 * low:.0f}-{100 * high:.0f}]"
        )
    if arguments.output is not None:
        Path(arguments.output).write_text(json.dumps(evaluation, indent=2))
