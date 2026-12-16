# Testing

`scripts/check.sh` covers logic, every approach, the live session, saved runs and the HTTP interface.

## By hand, after changes to the page

Last done 2026-12-16 with headless Chromium, 1600 × 1000, light and dark.

- [ ] Start PPO on level 2: cars move, curves grow, the coach says something.
- [ ] Test drive: rays end at the walls, the slider shows older drives.
- [ ] Decision: bars and network move along with the car.
- [ ] Colour the road by steering, throttle, expected reward.
- [ ] Pause, One update (counter goes up by one), Resume.
- [ ] Test on all levels and Find situations show results.
- [ ] Compare: two runs of the same level race, different levels are refused.

## Not tested

- A real SageMaker job and training on a GPU.
- Firefox, Safari and phones.
