# Installation

The three repositories side by side, in this project's conda environment (Linux, Python 3.12):

```bash
conda create -n Godot_Reinforcement_Learning python=3.12
conda activate Godot_Reinforcement_Learning
git clone https://github.com/Maxalaar/Cubeball_Environment.git
git clone https://github.com/Maxalaar/Maxalaar_Reinforcement_Learning.git
git clone https://github.com/Maxalaar/Godot_Reinforcement_Learning.git
pip install -e Cubeball_Environment -e "Maxalaar_Reinforcement_Learning[export,monitoring]" -e "Godot_Reinforcement_Learning[development]"
python Maxalaar_Reinforcement_Learning/scripts/install_ray_patch.py
```

The environment runs the exported game, `Cubeball_Environment/cubeball_godot/Cubeball.x86_64`: export it from the game's
repository (private) with Godot and its preset "Linux", or make `cubeball_godot` a link to the folder of the export.

Tests, without the game: `pytest`.
