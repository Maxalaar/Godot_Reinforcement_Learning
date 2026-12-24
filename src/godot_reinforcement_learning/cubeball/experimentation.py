"""What every Cubeball training shares: self-play of one policy, PPO, on a 6 GB graphics processor."""

from cubeball import GameModeRange, GameModeRangeMixture, GoalRateCallback
from cubeball.reward_functions import GoalReward
from maxalaar_reinforcement_learning.architectures.transformer_ppo import TransformerPPO
from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration
from maxalaar_reinforcement_learning.configuration.league_configuration import LeagueConfiguration
from torch.nn import GELU, LeakyReLU

from godot_reinforcement_learning.architectures.raycast_cnn_ppo import RaycastCnnPPO

POLICY = "shared_policy"

# The flattened observation, in the order it is flattened (alphabetical keys): a raycast sensor is (directions,
# heights, values per ray), a plain feature its size per frame.
OBSERVATION_LAYOUT = [
    ("ballfrontraycast", (16, 7, 1)),
    ("ballraycast", (20, 7, 1)),
    ("cuboidraycast", (20, 5, 3)),
    ("dash_cooldown", 1),
    ("goalraycast", (7, 7, 2)),
    ("obstacleraycast", (7, 7, 1)),
    ("timer", 1),
]


def policy_mapping_function(agent_id, episode, **kwargs) -> str:
    return POLICY


def create_cubeball_experimentation(
    experimentation_name: str,
    game_mode_range: GameModeRange | GameModeRangeMixture,
    stopping_criterion=None,
) -> ExperimentationConfiguration:
    experimentation = ExperimentationConfiguration(
        experimentation_name=experimentation_name,
        environment_name="cubeball.Cubeball",
        environment_configuration={
            "show_window": False,
            "action_repeat": 8,
            "speedup": 20,
            "frame_stack_size": 4,
            "reward_function": GoalReward,
            "game_mode_range": game_mode_range,
        },
    )

    configuration = experimentation.reinforcement_learning_configuration
    configuration.disable_environment_checking = True
    configuration.flatten_observations = True
    configuration.compress_observations = False
    configuration.normalize_actions = True

    configuration.number_learners = 1
    configuration.number_gpus_per_learner = 1
    configuration.number_cpus_per_learner = 1
    configuration.number_environment_runners = 12
    configuration.number_gpus_per_environment_runners = 0
    configuration.number_cpus_per_environment_runners = 1

    configuration.batch_mode = "complete_episodes"
    configuration.sample_timeout_s = 60
    # Counted in agent steps: the batch keeps the same number of samples alone and in 1v1 (in environment steps, a
    # duel doubles it, which ran the 6 GB graphics processor out of memory).
    configuration.count_steps_by = "agent_steps"
    configuration.train_batch_size = 2048 * 10
    configuration.minibatch_size = 512
    configuration.clip_policy_parameter = 0.2
    configuration.entropy_coefficient = 0.005
    configuration.gradient_clip = 0.5
    configuration.lambda_gae = 0.95

    configuration.architecture = RaycastCnnPPO
    configuration.architecture_configuration = {
        "observation_layout": OBSERVATION_LAYOUT,
        "configuration_cnn": [(16, (3, 3)), (8, (3, 3))],
        "branch_embedding_size": 32,
        "configuration_hidden_layers": [256, 128],
        "activation_function_class": LeakyReLU,
        "share_encoder_actor_critic": False,
    }

    configuration.is_multi_agents = True
    configuration.policies = {POLICY}
    configuration.policy_mapping_function = policy_mapping_function
    configuration.callback = GoalRateCallback
    configuration.stopping_criterion = stopping_criterion

    # In self-play the return says nothing (one side wins what the other loses): no evaluation during the training,
    # the exported policies play against each other afterwards (scripts/evaluate_cubeball_matches.py).
    configuration.evaluation_interval = None
    configuration.checkpoint_frequency = 10
    # The last checkpoints are the ones kept.
    configuration.checkpoint_score_attribute = "env_runners/num_episodes_lifetime"
    # The files the game plays (assets/ncnn), beside each checkpoint.
    configuration.export_policies_at_checkpoint = True
    configuration.exported_policy_formats = ["ncnn"]
    # A trial that fails goes on from its last checkpoint.
    configuration.maximum_trial_failures = 20

    # Training leaves these to the game's training mode (cameras, scenery and interface off): on again to watch.
    experimentation.display_episodes_configuration.environment_configuration = {
        "game_mode_range": game_mode_range,
        "disable_post_goal_duration": False,
        "disable_ui": False,
        "disable_goal_nets": False,
        "disable_cameras": False,
        "disable_environment": False,
    }
    return experimentation


def use_attention(experimentation: ExperimentationConfiguration) -> None:
    """The players, the ball and the goals themselves in place of the raycasts, and self-attention between them."""
    environment_configuration = experimentation.environment_configuration
    environment_configuration["observation_mode"] = "token"
    # The entities come with their speed: no past frames.
    del environment_configuration["frame_stack_size"]

    configuration = experimentation.reinforcement_learning_configuration
    configuration.flatten_observations = False
    configuration.architecture = TransformerPPO
    configuration.architecture_configuration = {
        "decision_token_key": "self",
        "dimension_token": 64,
        "token_projector_hidden_layers": [64],
        "number_transformer_layers": 2,
        "number_heads": 4,
        "dimension_feedforward": 128,
        "action_hidden_layers": [64],
        "critic_hidden_layers": [64],
        "activation_function_class": GELU,
    }


def use_league(experimentation: ExperimentationConfiguration) -> None:
    """Half of the matches against past versions of the policy, those it loses to more often. Two teams at least."""
    experimentation.reinforcement_learning_configuration.league = LeagueConfiguration(
        self_play_share=0.5, checkpoint_frequency=50, number_checkpoints_to_keep=20
    )


def use_default_matches(experimentation: ExperimentationConfiguration, environment_steps_per_batch: int) -> None:
    """For the game's default match (200 s) with the attention network. Batches of a fixed number of environment steps,
    episodes cut: complete ones make batches of any size. Choose ``environment_steps_per_batch`` for about 20 000 agent
    steps: a match against the league counts for one team."""
    use_teams_of_different_sizes(experimentation)
    use_long_episodes(experimentation)
    configuration = experimentation.reinforcement_learning_configuration
    configuration.train_batch_size = environment_steps_per_batch
    configuration.batch_mode = "truncate_episodes"
    # A goal counts ~27 s ahead (7.5 decisions per second) instead of ~13 s with RLlib's 0.99.
    configuration.gamma = 0.995


def use_teams_of_different_sizes(experimentation: ExperimentationConfiguration) -> None:
    """For a mixture of team sizes: the batch in environment steps. Ray cannot count it in agent steps (an agent that
    does not play in a 1v1 has a NaN step count, which crashes the sampling loop)."""
    configuration = experimentation.reinforcement_learning_configuration
    configuration.count_steps_by = "env_steps"
    configuration.train_batch_size = 2048 * 2


def use_long_episodes(experimentation: ExperimentationConfiguration) -> None:
    """For matches of 200 s: without a goal, 1500 steps, minutes for an environment runner."""
    experimentation.reinforcement_learning_configuration.sample_timeout_s = 600
