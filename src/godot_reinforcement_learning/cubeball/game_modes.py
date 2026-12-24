"""The matches the agents train and are evaluated on."""

from cubeball import GameModeRange, GameModeTeamRange


def create_game_mode_range(
    level_size,
    goal_size,
    players_number,
    cuboid_field_margin=((6, 0, 6), (6, 0, 6)),
    max_duration_seconds=(30, 30),
    chaotic_spawn_positions=None,
) -> GameModeRange:
    """One ball, no obstacle, the episode ends on the first goal.

    ``level_size``, ``goal_size``, ``cuboid_field_margin``: (smallest, largest). ``players_number``: one (min, max)
    per team, ((1, 1), (0, 0)) alone, ((1, 2), (1, 2)) one or two per team. ``chaotic_spawn_positions``: False is the
    game's balanced spawn (each team in its half, the ball at the centre), None spawns at random.
    """
    return GameModeRange(
        level_size=level_size,
        cuboid_field_margin=cuboid_field_margin,
        goal_size=goal_size,
        ball_number=(1, 1),
        obstacle_number=(0, 0),
        max_duration_seconds=max_duration_seconds,
        max_goal=(1, 1),
        team_list=[GameModeTeamRange(players_number=players) for players in players_number],
        fit_level_to_goal=True,
        chaotic_spawn_positions=chaotic_spawn_positions,
    )


def default_game_mode_range(team_size: int) -> GameModeRange:
    """The game's default match (level 15 x 8 x 20, goals 5 wide, balanced spawn, 200 s) with teams of ``team_size``,
    ended on the first goal (fewer draws)."""
    return create_game_mode_range(
        level_size=((15, 8, 20), (15, 8, 20)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        players_number=((team_size, team_size), (team_size, team_size)),
        max_duration_seconds=(200, 200),
        chaotic_spawn_positions=False,
    )


def small_level(players_number) -> GameModeRange:
    """The smallest level, with standard goals (as wide as the end wall here) and no margin around the field."""
    return create_game_mode_range(
        level_size=((5, 4, 7.5), (5, 4, 7.5)),
        goal_size=((3, 4, 5), (3, 4, 5)),
        players_number=players_number,
        cuboid_field_margin=((0, 0, 0), (0, 0, 0)),
    )


def medium_duel() -> GameModeRange:
    return create_game_mode_range(
        level_size=((10, 4, 15), (20, 4, 25)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        players_number=((1, 1), (1, 1)),
    )


def large_teams(smallest_team: int, largest_team: int) -> GameModeRange:
    """Large levels; the size of each team is drawn on its own."""
    return create_game_mode_range(
        level_size=((15, 4, 20), (25, 4, 30)),
        goal_size=((3, 4, 3), (3, 4, 12)),
        players_number=((smallest_team, largest_team), (smallest_team, largest_team)),
    )
