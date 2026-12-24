"""What this project adds to the monitoring pages (read by Maxalaar_Reinforcement_Learning's monitoring/curves.py):
curve name -> function of a training iteration's result giving a number, or None. Plain python: the monitoring runs it
without this repository's packages."""

curves = {
    # Cubeball's GoalRateCallback: the fraction of the episodes with a goal, the others end on their time limit.
    "environment/goal_rate": lambda result: result.get("env_runners", {}).get("goal_rate"),
}
