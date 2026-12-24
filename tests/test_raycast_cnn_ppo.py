import gymnasium as gym
import numpy as np
import torch
from ray.rllib.core.columns import Columns
from torch.nn import LeakyReLU

from godot_reinforcement_learning.architectures.raycast_cnn_ppo import RaycastCnnPPO

FRAMES = 4
LAYOUT = [("ballraycast", (20, 7, 1)), ("dash_cooldown", 1), ("goalraycast", (7, 7, 2)), ("timer", 1)]
FRAME_SIZE = 20 * 7 + 1 + 7 * 7 * 2 + 1


def create_module(**options) -> RaycastCnnPPO:
    return RaycastCnnPPO(
        observation_space=gym.spaces.Box(-np.inf, np.inf, (FRAMES * FRAME_SIZE,), np.float32),
        action_space=gym.spaces.Dict({"dash": gym.spaces.Discrete(2), "speed": gym.spaces.Box(-1, 1, (1,))}),
        model_config={"observation_layout": LAYOUT, "activation_function_class": LeakyReLU, **options},
    )


def test_outputs_one_distribution_input_per_action_and_one_value():
    for share in (False, True):
        module = create_module(share_encoder_actor_critic=share)
        batch = {Columns.OBS: torch.randn(3, FRAMES * FRAME_SIZE)}
        # 2 logits for the discrete action, a mean and a deviation for the other.
        assert module.forward_train(batch)[Columns.ACTION_DIST_INPUTS].shape == (3, 4)
        assert module.compute_values(batch).shape == (3,)


def test_a_layout_that_does_not_match_the_observation_is_refused():
    try:
        create_module(observation_layout=[*LAYOUT, ("other", 1)])
    except ValueError as error:
        assert "observation_layout" in str(error)
    else:
        raise AssertionError("accepted")
