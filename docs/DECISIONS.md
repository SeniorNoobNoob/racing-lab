# Decisions

Newest first.

## 2026-12-17

**The goal “Fastest lap” rewards the square of speed.** PPO on the hairpins, three seeds, 250 updates, best average lap: 26.05, 25.78 and 25.87 s with it, against 26.15, 26.33 and 26.14 s with plain progress. No penalty for crashes made almost no difference (26.07 to 26.17 s), a higher one neither. On the curves the goal brought nothing: 15.96, 16.13 and 16.24 s against 16.03, 16.06 and 16.10 s. There is hardly a straight on which higher speed could pay off. Not measured on all courses.

**Every run keeps its best version.** Trial-and-error learners can get worse again. The version with the best test drive (most cars finish, then the fastest average lap) is the one that races and is trained further.

**One model per course.** Training further on the same course continues the same run. Another course starts a new run, so there is always one to go back to.

**Level 8 mixes all courses but has no traffic.** Five named courses and five random tracks, so that the random ones do not outweigh the rest. Traffic would put a driver's cars of evolution and NEAT all on one track.

**The championship has two tracks that no training uses.** Otherwise it would reward learning the courses by heart.

**Who drives into somebody crashes, who is hit goes on.** Drivers only see forwards and to the side. If both crashed, the one in front would be punished for something it could not see.

**As many heats as drivers.** The front of the grid is an advantage, so everybody starts once from every place, and the average place decides. A crash costs time instead of ending the race, and a car that stands still for 3 seconds counts as crashed, because it would block the others.

**Traffic is the same driver four times.** On level 7, each driver trains among copies of itself. PPO, three seeds, 200 updates: at the end 42 to 67 % of the test drives finished, with “Looks back” at 1 it was 67 to 75 %. The instructor ignores other cars, so imitators learn nothing about traffic.

**Training further keeps the knowledge, not the optimizer.** The driver's shape (memory, neurons, population) is fixed. Memories of old experience start empty.

**SAC learns from less driving, PPO ends up faster and steadier.** Three seeds each. Moving obstacles: every car first finished after 0.5 to 0.9 million steps with SAC and 1.8 to 2.4 million with PPO, but SAC lost it again within a million steps. Hairpins after about 0.6 million steps: best laps of 27.1 to 28.5 s with SAC, 26.6 to 27.0 s with PPO. A learning rate of 0.002 with two lessons per step was the best mix of quick and steady among those tried.

**Memory shows changes, not old values.** "Looks back" adds how much each sensor value has changed in half a second. PPO on moving obstacles, three seeds, 300 updates: every car first finished after 220, 170 and 150 updates with one earlier moment, against 230, 220 and 290 without memory. Two moments were worse and never got there, neither as changes nor, on two of three seeds, as plain old values. It is off by default, so saved runs stay valid.

**Drivers of evolution and NEAT are compared per track.** Some of the 12 tracks of level 6 earn more than others, and each driver used to race on one track only. Now every driver's cars are on different tracks, and each car counts relative to the average on its own track.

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
