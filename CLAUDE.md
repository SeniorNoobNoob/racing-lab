# Racing Lab

Educational project: readers are developers who have never trained a model. Clarity beats speed and beats cleverness. General rules: the owner's coding conventions.

## Rules here

- **One approach, one file**, readable from top to bottom, starting with the idea in a few lines.
- Algorithms are written out. PyTorch only for gradients and optimizers. No RL or ML libraries.
- Every `Setting` and `Metric` explains itself in plain words. Every claim in `lessons/` has been tried out, so run the experiment before changing one.
- Compare approaches with `evaluate()`, never with training rewards.
- One seed proves nothing. Check changes to defaults with at least three.
- No text from the video in the repository, only links.
- New dependencies need the owner's OK.

## Cloud

`cloud/launch.py submit` costs money. **Never run it unless the owner asks for that specific job.** `preview` and the tests are safe. Nothing outside `cloud/` may import from it.

## Check

`scripts/check.sh`, with `--cloud` after changes in `cloud/`.

## Deploy

None. Runs locally with `uv run racing-lab`. A push deploys nothing.
