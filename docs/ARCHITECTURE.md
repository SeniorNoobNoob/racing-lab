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
4. The session saves the run and sends the numbers to all open browser tabs.
5. The live show gets a copy of the new knowledge. Its cars keep rolling.

## What you see is the show, not the training

Training runs much faster than real time, with hundreds of cars that start anywhere. Nobody can follow that. `training/show.py` therefore drives twelve cars of its own with a copy of the driver, at a steady pace and always from the start line. It continues while the learning is paused.

`training/story.py` does the opposite: it records one real update with the real training cars, how each decision was judged (`approach.judgement`), and what the driver does differently afterwards.

In the browser, `lab-page.js` receives all messages. `stage-player.js` decides what is on the track (live, past or story) and keeps a small reserve of steps, so that a short delay does not stop the picture. `track-view.js` only draws.

## Shapes

Everything in the world is a tensor with one row per car. `observe()` returns `[cars, 10]`, or 10 more for every earlier moment with “Looks back”, `step()` takes `[cars, 2]`. There is no loop over cars.

Normally every car is alone on its own copy of the track. With `rivals`, each group of neighbouring rows shares one track: the cars show up in each other's sensors and can collide. Level 7 trains that way, and `training/grand_prix.py` lets saved drivers race that way, one group per heat.

## Threads

- **Training thread:** the only one that touches the learning model. Requests that need it go through `LiveSession.ask()` and are answered between two updates, so nobody sees a half-updated network.
- **Show thread:** has its own copy, guarded by a lock. The Brain panel asks this copy, because it belongs to the cars on screen.

## A run on disk

`runs/<time>-<approach>-level<n>/` holds `run.json` (settings, curves), `replay-<update>.json` (test drives) and `model.pt` (tensors only, loaded without running any code).
