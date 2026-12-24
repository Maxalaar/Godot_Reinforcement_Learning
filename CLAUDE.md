# Godot_Reinforcement_Learning

Agents trained on Godot games: the bridge between the games' environments and the user's reinforcement learning library.
Created on 2026-12-24 from the Cubeball trainings of the thesis repository (Clustering_Agent_Latent_Space, archived).

## Conventions
- Discuss with the user in French. Names in full, no acronyms in file, folder and identifier names.
- Conda environment `Godot_Reinforcement_Learning` (documentation/installation.md). Scripts run from this repository's
  root; the trainings use the scripts of ../Maxalaar_Reinforcement_Learning.
- Configuration files define a variable named like the file.
- Public repository; the game's (Cubeball) is private: no game code or asset here.

## Repositories
- <game>_Environment: the game's environment only. Maxalaar_Reinforcement_Learning: the generic library, knows no game.
  This one: depends on both. Generic code goes to the library.
- The environment is named by class path (`cubeball.Cubeball`).

## Trainings
- Never start a real training before the user says so. Add each one to documentation/experiments.md.
- They run on a laptop reached remotely (20 threads, 31 GB, 6 GB graphics processor), whose disk is nearly full.
- Self-play: the return does not measure the skill; compare exported policies (scripts/evaluate_cubeball_matches.py).
