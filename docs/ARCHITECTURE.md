# Architecture

## Layers

Each layer only uses the ones below it.

| Layer | Folders | Job |
|---|---|---|
| Interface | `static/`, `server/`, `cli.py` | show things, pass on wishes |
| Running | `training/`, `analysis/` | train, test, save, explain |
| Learning | `approaches/`, `imitation/` | get better at driving |
| World | `world/` | say what happens when somebody steers |

## One update, from start to screen

1. `LiveSession` (its own thread) calls `Trainer.advance()`.
2. The trainer calls `train_step()` of the approach. The approach drives its cars in a `Race` and learns from that.
3. Every few updates `evaluate()` sends the approach on test drives: same starts for everyone, no random actions.
4. The session saves the run and sends the numbers, recordings and a film of the training cars to all open browser tabs.
5. `train-page.js` passes each message on to the charts, the track and the coach's box.

## Shapes

Everything in the world is a tensor with one row per car. `observe()` returns `[cars, 10]`, `step()` takes `[cars, 2]`. There is no loop over cars.

## Threads

Only the training thread touches a model. Web requests that need it ("what would you do here?") go through `LiveSession.ask()`, are answered between two updates, and so never see a half-updated network.

## A run on disk

`runs/<time>-<approach>-level<n>/` holds `run.json` (settings, curves), `replay-<update>.json` (test drives) and `model.pt` (tensors only, loaded without running any code).
