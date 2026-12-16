# Decisions

Newest first.

## 2026-12-16

**The live view is a separate show.** The first version played short clips of the real training. They froze at the end and continued somewhere else, because training is far ahead by then. Measured in Firefox after the change: 60 new pictures per second, never more than 19 ms without movement, also at full learning speed.

**Calm learning speed by default.** At most one update every 0.6 s. At full speed PPO masters the curves in about three seconds, and there is nothing to watch.

**Track first, details on request.** One screen with one sentence to choose, one curve and few buttons. Everything else opens in the side panel.

**One simulator in PyTorch.** Circle Dot had the physics twice, for training and for evaluation, and a test to keep them equal. One copy is easier to follow and runs on CPU and GPU.

**PyTorch and NumPy are the only dependencies** (approved by the owner). PyTorch is used for gradients and the optimizer. All algorithms are written out, and `imitation/network.py` does even the gradients by hand.

**CPU by default, four threads.** 512 cars take about 2.5 ms per step with four threads and 2.0 ms with eight, against 5.5 ms with one (Ryzen 7 9800X3D).

**Drivers do not see the map.** Only distances and speed, as in Circle Dot from level 3 on. That is why knowledge carries over to unknown tracks.

**Level 5 hides something on purpose.** One observation does not show in which direction an obstacle moves. It makes the level hard, and a good starting point for own experiments, such as adding the previous observation.

**Training has no finish line.** Cars start anywhere and drive until a crash or the time limit. If a lap ended the attempt, finishing would cut off all further reward and become something to avoid. Lap times come from the test drives.

**Reaching the time limit is not a crash.** PPO adds the critic's estimate of what would have followed. The reward chart shows the reward without it.

**Network inputs are centred and spread out.** PPO on the hairpins, three seeds, 200 updates: 26.1 to 26.3 s per lap with it, 26.6 to 26.8 s without.

**The test for the sensor rays stays.** A wrong sign once made every ray test a mirrored copy of each wall piece. Readings were only slightly off and the cars still learned, but the hairpins looked almost impossible. Tuning settings seemed to help and only hid the bug. After the fix, PPO solved the level in 20 updates instead of 70 to 190. When learning fails, check the data first.

**No transcript in the repository.** The lessons are written for this project and link to the video's chapters.

**The cloud part is a separate project.** Own dependencies, no import in either direction except the job's entry file, and typing the job name as confirmation.
