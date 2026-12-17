# Racing Lab

Watch twelve different approaches learn the same racing task, and look inside while they do it.

## What it does

A car sees nine distances and its own speed, and if you like, how they have just changed. It has to get round a track quickly without hitting anything. How it learns that is up to you: copy an instructor, evolve, or learn by trial and error.

- **Watch:** twelve cars drive without a break and get better while you look. Drag the learning curve to see how they drove earlier.
- **Explain one update:** walks through a real update in three steps: drive, judge, change.
- **Look inside:** neurons, weights, Q-values, tree questions or nearest memories behind the current decision.
- **Understand:** every approach has a lesson, every setting and curve has an explanation, and the real code is one click away. A coach says in words what the numbers mean.
- **Train further:** a saved driver stays the same model on its course. On another course a new model branches off.
- **Records:** the goal “Fastest lap” goes for the record, which is kept for every course.
- **Race:** give several algorithms the same training, then let up to twelve drivers race on one course or in a championship on all. They see each other, can collide, and are ranked over several heats.
- **Compare:** learning curves of saved runs, and their test drives as ghosts.

The lessons link to the matching chapters of [Machine Learning Explained in 27 Minutes](https://www.youtube.com/watch?v=w073xC1JBos) by Codist. The many parallel cars, the distance sensors, the first six levels and PPO come from the Circle Dot project.

## Run locally

Needs [uv](https://docs.astral.sh/uv/). It installs everything else, including the right Python version.

```sh
git clone https://github.com/SeniorNoobNoob/racing-lab.git && cd racing-lab
uv run racing-lab                                    # open the app on http://127.0.0.1:8765
uv run racing-lab train ppo --level 3 --minutes 2    # train without a browser
uv run racing-lab train ppo --level 3 --from RUN_ID  # train a saved driver further
uv run racing-lab exam RUN_ID                        # drive a saved model on all levels
```

Runs are saved in `runs/`. Everything stays on this computer.

## In the app

1. Choose who learns and which track: *Teach PPO to drive Curves*. Press **Start**.
2. Watch the cars leave the start line. Red crosses show where others crashed before.
3. Press **Explain one update** to see how the driver learns from its drives.
4. Open **Lesson**, **Brain**, **Numbers**, **Tests** or **Code** for more. Click a car to follow it.

The learning speed starts calm so that you can follow. At full speed most drivers are trained within seconds.

## New to training? Read in this order

Each file can be read from top to bottom and starts with the idea in a few lines.

1. `world/race.py`: the loop of seeing, acting and being rewarded
2. `approaches/rules.py`: a driver without learning, and the shape that all approaches share
3. `imitation/linear.py`: loss, gradient and learning rate in about 20 lines
4. `imitation/network.py`: backpropagation by hand
5. `approaches/evolution.py`, then `approaches/neat.py`: learning without gradients
6. `approaches/q_table.py`: learning from rewards with a table
7. `approaches/dqn.py`, then `approaches/reinforce.py`: the two roads to modern methods
8. `approaches/ppo.py`: both combined
9. `approaches/sac.py`: PPO's free steering with DQN's memory

The Learn page in the app suggests experiments to go with them.

## Structure

```
src/racing_lab/
  world/        tracks, car physics, sensors, rewards, levels, instructor. Nothing learns here.
  approaches/   rules, evolution, NEAT, Q-table, DQN, REINFORCE, PPO, SAC: one file each
  imitation/    linear regression, nearest neighbours, random forest, neural network by hand
  training/     training loop, test drives, saved runs, coach, live show, story of one update, camp, races
  analysis/     decision map, k-means and PCA
  lessons/      all texts of the app (TOML)
  server/       HTTP only
  static/       the web page, plain JavaScript without a build step
  registry.py   the list of approaches
cloud/          optional AWS SageMaker runs, a separate project
tests/  docs/  scripts/check.sh
```

Everything in one place, with diagrams and measurements: [docs/REFERENCE.md](docs/REFERENCE.md). How the parts work together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Why it is built this way: [docs/DECISIONS.md](docs/DECISIONS.md).

## The levels

| Level | New difficulty |
|---|---|
| 1 Oval | steering at all |
| 2 Curves | left and right |
| 3 Hairpins | braking early |
| 4 Obstacles | the best line is blocked |
| 5 Moving obstacles | the same spot is not always free |
| 6 Unknown tracks | training on 12 tracks, test on 8 others |
| 7 Traffic | four cars share the road and can collide |
| 8 All courses | levels 1 to 5 and five random tracks at the same time |

## What to expect

Average lap time in seconds from one benchmark: 40 seconds of training or 200 updates for the imitators, default settings, seed 1. It is the best test drive in which all 12 cars finished. "–" means that never happened. Another seed gives other numbers, so compare the pattern, not the decimals. NEAT and SAC are newer than this benchmark, and so is the fairer selection of Evolution on level 6.

| Approach | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Hand-written rules | 19.8 | 26.8 | 40.2 | – | – | 24.8 |
| Linear regression | 14.4 | 20.7 | – | – | – | 17.3 |
| Nearest neighbours | 14.4 | 21.4 | 30.9 | 21.7 | – | 17.2 |
| Random forest | 14.4 | 21.5 | 30.6 | 21.1 | – | 17.1 |
| Neural network by hand | 14.3 | 20.4 | 30.0 | 20.9 | – | 16.7 |
| Evolution | 13.1 | 16.3 | 27.2 | 25.8 | – | 15.1 |
| Q-table | 14.6 | 28.8 | 38.7 | – | – | 21.2 |
| DQN | 13.9 | 17.6 | 28.7 | – | – | 15.1 |
| REINFORCE | 13.1 | 16.4 | 27.0 | – | – | 14.9 |
| PPO | 13.3 | 16.2 | 26.2 | 17.3 | – | 14.8 |

- **Imitators** are quick to train and settle near the instructor, who needs 14.4 s on the oval and 21.4 s on the curves.
- **Trial and error** takes longer but finds faster lines than the instructor.
- **Level 5** needs patience: PPO got all cars round for the first time after about 2.7 million steps, a few minutes of training.
- **DQN** keeps losing what it had learned. That is typical, not a bug.

## AWS SageMaker (optional)

Off unless you ask for it. See [cloud/README.md](cloud/README.md).

## Add your own approach

1. Subclass `Approach` (`approaches/base.py`) and fill in its methods.
2. Add it to `registry.py`.
3. Write `lessons/<id>.toml`.

The app, the charts and the shared tests pick it up from there.

## Privacy and secrets

The lab has no secrets and contacts nobody. Only the optional `cloud/` folder reads AWS access from `cloud/.env`, which git ignores.

## Tests

```sh
scripts/check.sh            # format, lint, tests
scripts/check.sh --cloud    # also the SageMaker folder, without contacting AWS
```

## Troubleshooting

- **"Address already in use":** the app is already running, or start it with `--port 8766`.
- **"The numbers exploded":** the learning rate is too high. That is a lesson, not a crash.
- **It suddenly drives worse:** pick an earlier test drive with the slider to see what it could do before.
