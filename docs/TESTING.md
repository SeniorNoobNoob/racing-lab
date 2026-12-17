# Testing

`scripts/check.sh` covers logic, every approach, the live session, saved runs and the HTTP interface.

## By hand, after changes to the page

Last done 2026-12-16 in Firefox (headless), light and dark, 1600, 1440 and 420 pixels wide.

- [ ] Start PPO on Curves: cars leave the start line one by one, the picture never stops.
- [ ] Pause learning: the cars go on, the update number stays.
- [ ] Explain one update: drive, judge, change, next update, back to live.
- [ ] Drag the learning curve: older test drives and their headline, then back to live.
- [ ] Brain: beams and network follow the orange car, the road can be coloured, another car can be clicked.
- [ ] Numbers, Tests, Code, Lesson open and close.
- [ ] Level 6: switch between training and unseen tracks.
- [ ] Race, step 1: train two approaches for a minute, reload the page meanwhile, stop. Afterwards they are selected.
- [ ] Race: championship and a single course, several saved drivers, with and without contact; the film, the order and the ranking agree.
- [ ] Choose a saved driver under “with”, train it on another level (new run) and on the same one (same run).
- [ ] Compare: two runs of the same level race, different levels are refused.

## Not tested

- A real SageMaker job and training on a GPU.
- Safari and real phones.
