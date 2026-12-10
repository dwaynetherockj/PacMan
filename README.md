# Adaptive Pac-Man: Do Players Notice and Enjoy Adaptive Difficulty?

This repository holds the code for an adaptive version of Pac-Man and the scripts used in a small
user study asking: *do players notice and enjoy adaptive difficulty?*

After every life, a Random Forest classifier judges the player as **casual** or **skilled** from
how they played their last three lives, and the ghosts' speed for the next life is set to match:

| Player judged as | Ghost speed |
|---|---|
| Casual | 0.75× (easy) |
| Skilled | 1.25× (hard) |
| First life (no information yet) | 1.0× (normal) |

The new speed is applied at the "Ready!" screen, never mid-chase. Frightened ghosts and eaten
ghosts' eyes always keep their original speed.

> The original game's README is kept as **README_MathMark_original.md**.

---

## Based on

**MathMark/PacMan** (https://github.com/MathMark/PacMan), a Pac-Man game written in Python
with Pygame, used under its MIT licence. The ghosts keep the original game's behaviour
(chase, scatter, frightened, eaten); only their speed changes.

Main changes to the base game:
- **Ghost speed dial:** ghosts take their normal 2-pixel step more or less often rather than
  bigger or smaller steps, so they stay lined up with the maze.
- **Win screen:** a "Board Cleared!" screen, because the original game kept running after
  every pellet was eaten.
- **Logging:** every life's length, points, pellets eaten and ghost speed are recorded, with the
  speed stored as a code so players cannot tell which game is adaptive.

---

## Running the study games

Requirements: Python 3.12, `pygame`, `numpy`, `scikit-learn`, `joblib`

```
pip install pygame numpy scikit-learn joblib
```

| Command | Game | Ghost speed |
|---|---|---|
| `python game_A.py` | Game A: original | Normal all game |
| `python game_B.py` | Game B: adaptive | Set after every life by the classifier |
| `python game_C.py` | Game C: fixed hard | Hard all game |

Controls: arrow keys to move, SPACE to restart after a game ends.
All three games are built from the same file (`study_game.py`) and log in exactly the same way.

---

## Main files

**Adaptive system**
| File | What it does |
|---|---|
| `study_game.py` | Shared code for Games A, B and C (play, logging, win screen) |
| `rl_env/controller.py` | After each life: averages the last three lives' features, asks the classifier, sets ghost speed |
| `player_model_2class.joblib` | The trained Random Forest used by Game B |

**Bots and classifier**
| File | What it does |
|---|---|
| `rl_env/bots.py` | Rule-based bots with a 0–1 skill setting (mistake chance, ghost awareness, blue-ghost hunting) |
| `make_player_data.py` | Plays 140 bot games at each of five skill levels and saves one row per life |
| `train_classifier_2class.py` | Trains and saves the casual/skilled Random Forest used in Game B |
| `compare_models.py` | Fair test: 5-fold cross-validation split by game; compares models and averaging windows |
| `train_classifier.py` | Earlier three-class version (casual/middle/hardcore) |

**Study analysis**
| File | What it does |
|---|---|
| `analyse_sessions.py` | Reads the game logs and summarises each game (scores, lives, speeds) |
| `make_figures.py` | Makes all paper and appendix figures from the results and survey files |
| `check_speed.py` | Measures the ghosts' real speed in pixels per tick (2.0 / 1.5 / 2.5) |
| `file_sessions.py` | Run after each player finishes: moves their three game logs into a folder under their ID |

**Testing the adaptive system with bots** (no window needed)
| File | What it does |
|---|---|
| `test_adaptation.py` | A bot plays weak for five lives, then strong: shows the controller switch from easy to hard |
| `test_controller.py` | One bot game: prints each guess and the ghost speed it set |
| `test_plan_b.py` | Weak and strong bots play full games: checks the right speed is set and that it changes how often they are caught |
| `run_bot_games.py` | Bots of each skill level play the original game: checks weaker bots do worse |

**Earlier experiments (not used in the final study)**
The project first tried training the ghosts with reinforcement learning (PPO, Stable-Baselines3).
These files are kept as a record of that work:
- Environment and checks: `rl_env/pacman_ghost_env.py`, `rl_env/maze_distance.py`, `smoke_test.py`, `test_env.py`
- Training: `train.py`, `train_experiment.py`, `train_curriculum.py`, `train_vs_bots.py`, `train_cohort.py`
- Evaluation: `evaluate_blinky.py`, `evaluate_experiment.py`, `evaluate_cohorts.py`, `measure_catch_time.py`,
  `test_single_distance.py`, `test_distance_diagnostic.py`, `test_mode_diagnostic.py`
- Saved models and results: `solo_*.zip`, `solo_*_stats.pkl`, `results_*.csv`

Running these also needs `stable-baselines3`, `gymnasium` and `torch`.

---

## Results in brief

- Random Forest accuracy on unseen bot games: **80.8%** (three-life average), against 56.5%
  for always guessing the more common group.
- 16 participants played Games A, B and C in a fixed order. Game B was rated most fun
  (mean 6.63 out of 10) and preferred by 10 of 16 players.
- 7 of the 15 players whose game changed named Game B as the one that changed.

---

## Data and privacy

No participant data is stored in this repository. Players were identified only by an ID
(e.g. P01) and no names were recorded.
`make_figures.py` expects `results_sessions.csv` and `PacMan_Gameplay_Feedback_Survey.csv`
in the same folder, so it can only be run with those files.
