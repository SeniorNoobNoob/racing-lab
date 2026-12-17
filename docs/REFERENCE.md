# Racing Lab: reference for training and comparing learning algorithms

As of 17 December 2026

## 1. At a glance

Racing Lab is a local app in which small simulated cars learn to drive a race track, so that 12 learning algorithms can be watched, understood and compared under equal conditions. Racing is only the task. The methods, the comparison rules and the mistakes described here carry over to other model training.

| Fact | Value |
| --- | --- |
| Algorithms | 12: 1 without learning, 4 that copy a teacher, 7 that learn by trial and error |
| Courses | 8 levels, from an oval to all courses mixed, with 8 tracks that training never sees |
| Technology | Python 3.14, PyTorch and NumPy; web page in plain JavaScript |
| Runs on | A normal computer’s CPU, offline. No GPU needed |
| Size | About 11,200 lines including tests; 212 automated tests |
| State | Version of 17 December 2026 |

### Main findings

1. **No algorithm wins everywhere.** PPO was the steadiest and fastest learner in these tests. SAC needed about a quarter to half of the driving on the hardest course, but lost the skill again.
2. **One seed proves nothing.** Results with the same settings differ clearly between random starts, so every claim here rests on three seeds unless it says otherwise.
3. **What the model sees matters as much as the algorithm.** Showing how sensor values *changed* helped. Showing the raw old values, or two earlier moments, did not.
4. **The reward is the specification.** Rewarding the square of speed made laps faster on one course and changed nothing on another.
5. **Keep the best version, not the last.** Trial-and-error learners can get worse again while training continues.
6. **When learning fails, check the data first.** A sign error in the sensors once looked like a hard problem. Tuning only hid it.

### Find it fast

| Question | Section |
| --- | --- |
| What do loss, reward, policy or seed mean? | 2 Background, 11 Glossary |
| How is the software built? | 3 System |
| What do the cars see, and what earns points? | 4 The simulated world |
| Which algorithm does what, and when does it fit? | 5 The 12 approaches |
| How do we compare algorithms fairly? | 6 Comparing fairly |
| What was measured? | 7 Experiments and results |
| What went wrong, and why was it built this way? | 8 Decisions and lessons |
| How do I install and run it? | 9 How to use it |
| How could we continue at work? | 10 Taking it further |
| Which settings, files and commands exist? | 11 Reference |

### How it came about

| Date | Step |
| --- | --- |
| 16 Dec 2026 | First version: ten approaches, six levels, live view and lessons |
| 17 Dec 2026 | NEAT and SAC, memory for drivers, fair selection across tracks |
| 17 Dec 2026 | Traffic level, races between saved drivers, training saved drivers further |
| 17 Dec 2026 | Training camp, championship, lap records, all courses in one level |

The many parallel cars, the distance sensors, the first six levels and PPO come from an earlier project called Circle Dot.

## 2. Background: how the models learn

A model is a function with adjustable numbers. Training changes those numbers until the function gives useful answers. Here the function turns what a car sees into steering and throttle.

![Every learner repeats three steps: drive, judge, change](images/learning-loop.png)

### Three ways to learn

| Way | Where the signal comes from | In this project | Typical use elsewhere |
| --- | --- | --- | --- |
| Supervised learning (imitation) | Examples with the right answer, given by an instructor | Linear regression, nearest neighbours, random forest, neural network | Forecasts, classification, quality checks |
| Evolution | One score per complete attempt | Evolution, NEAT | Design search, tuning where no gradient exists |
| Reinforcement learning | A reward after every step | Q-table, DQN, REINFORCE, PPO, SAC | Control, robotics, scheduling, games |

Supervised learners are quick, but settle near their teacher’s level. Trial and error takes longer and can find solutions that the teacher does not know.

### The ideas that matter most

- **Loss and gradient:** the loss says how wrong the model is. The gradient says in which direction each number must move to reduce it.
- **Policy:** the driver’s strategy, meaning which action follows from which observation.
- **Reward and return:** the reward is the score of one step. The return adds up everything that follows, where later rewards count less (the *discount*).
- **Value and Q:** the expected return of a situation (value), or of one action in that situation (Q).
- **Exploration:** a learner has to try things it does not yet believe in. Too little, and it never finds the better line.
- **On-policy and off-policy:** PPO and REINFORCE learn only from fresh driving and throw it away. DQN and SAC also learn from old experience, which saves driving but is less stable.
- **Overfitting:** learning the training tracks by heart. Only a test on unknown tracks reveals it.

## 3. System

The software has four layers, and each one only uses the layers below it. An algorithm therefore knows nothing about the web page, and the simulator knows nothing about learning.

![Each layer only uses the layers below it](images/architecture.png)

### One update, from start to screen

1. The live session asks the trainer for one update, in its own thread.
2. The trainer calls `train_step()` of the chosen approach. The approach drives its cars and learns from the result.
3. Every few updates, `evaluate()` sends the driver on test drives without random actions.
4. The session saves the run and sends the numbers to all open browser tabs.
5. The live show receives a copy of the new knowledge. Its cars keep rolling.

### The live view is not the training

Training runs far faster than real time, with up to thousands of cars that start anywhere on the track. Nobody can follow that. The page therefore shows twelve cars of its own, driven by a copy of the current driver at a steady pace.

### Why it is fast enough on a CPU

- **No loop over cars:** every quantity is a tensor with one row per car, so one call moves all of them.
- **Small networks:** PPO, SAC, DQN and REINFORCE use two hidden layers with 64 neurons each.
- **Four threads:** 512 cars take about 2.5 ms per step with four threads and 5.5 ms with one (measured on a Ryzen 7 9800X3D).

The Neural Engine of a Mac is not used. Much of the time goes into simulating cars and sensors, so a special chip for networks would not help much. Training on a GPU is prepared in the code but has never been tested.

### Threads

| Thread | Job | Rule |
| --- | --- | --- |
| Training | Changes the learning model | The only one that may touch it. Questions wait until the current update has ended |
| Show | Drives the visible cars | Uses its own copy, guarded by a lock |
| Camp | Trains several algorithms in a row | The Lab page cannot start a training meanwhile |
| Web server | Answers the browser | Only reachable from the same computer |

## 4. The simulated world

A driver gets ten numbers and answers with two, ten times per simulated second. It never sees the map, which is why its knowledge can carry over to unknown tracks.

### What goes in and what comes out

| Direction | Content | Range |
| --- | --- | --- |
| Input 1 to 9 | Distance to the nearest wall, obstacle or car at −90°, −60°, −35°, −15°, 0°, 15°, 35°, 60° and 90° | 0 to 50 m, scaled to 0 to 1 |
| Input 10 | Own speed | 0 to 20 m/s, scaled to 0 to 1 |
| Optional | For each earlier moment: how much every input has changed since then | 10 more inputs per moment, 0.5 s apart, up to 4 |
| Output 1 | Steering | −1 (right) to 1 (left) |
| Output 2 | Throttle | −1 (brake) to 1 (gas) |

The Q-table and DQN cannot choose in-between values. They pick one of nine combinations: left, straight or right with gas, roll or brake.

### Physics

One rule dominates: the faster a car drives, the less it can turn. A good driver must therefore learn to brake before a bend.

| Quantity | Value |
| --- | --- |
| Time per step | 0.1 s |
| Top speed | 20 m/s |
| Acceleration | 6 m/s² |
| Braking | 12 m/s² |
| Sideways grip | 12 m/s² |
| Tightest turning radius | 6 m |
| Car size | Disc with 1 m radius |
| Time limit of a training attempt | 40 s |

### Rewards

The reward is the only thing that tells a trial-and-error learner what we want. Every crash costs 2 points on top of everything the car can no longer earn.

| Goal in the app | Points per step | Purpose |
| --- | --- | --- |
| Progress along the track | 0.1 per metre gained | Default, asks for quick laps without crashing |
| Fastest lap | 0.1 × metres² ÷ 1.5 | Speed counts more; equal to the default at 15 m/s |
| Speed only | 0.1 × speed × time | Flawed on purpose: direction does not matter |
| Not crashing | 0.1 for every step without a crash | Flawed on purpose: nothing asks for driving |

The last two show *reward hacking*: a learner optimises what is measured, not what was meant.

### Courses

| Level | New difficulty | Tracks |
| --- | --- | --- |
| 1 Oval | Steering at all | 1 |
| 2 Curves | Left and right bends | 1 |
| 3 Hairpins | Braking early | 1 |
| 4 Obstacles | Six discs block the best line | 1 |
| 5 Moving obstacles | Five discs slide from side to side | 1 |
| 6 Unknown tracks | Generalising | 12 for training, 8 others for the test |
| 7 Traffic | Four cars share the road and can collide | 1 |
| 8 All courses | Levels 1 to 5 and five random tracks together | 10 for training, 8 others for the test |

### Rules in traffic

- Cars appear in each other’s distance sensors.
- Whoever drives into a car in front crashes. The car that was hit goes on, because it cannot see backwards.
- On level 7 a driver trains among copies of itself, not against other models.

## 5. The 12 approaches

All algorithms are written out in the project, one file each. PyTorch only supplies gradients and optimisers, so every step can be read.

![The approaches differ in where their learning signal comes from](images/approaches.png)

| Approach | Learns from | Actions | Good at | Struggles with |
| --- | --- | --- | --- | --- |
| Hand-written rules | Nothing | Continuous | Works at once, fully explainable | Every new difficulty needs a new rule |
| Linear regression | Teacher | Continuous | Trains within a second, readable weights | Only simple, straight-line relationships |
| Nearest neighbours | Teacher | Continuous | No training, improves with every example | Gets slower the more it knows |
| Random forest | Teacher | Continuous | Strong on table-like data, little tuning | Answers jump, so steering is not smooth |
| Neural network by hand | Teacher | Continuous | Copies the teacher very closely | Never aims to be better than the teacher |
| Evolution | Score per attempt | Continuous | Simple, needs no gradient | Wasteful: one number per whole drive |
| NEAT | Score per attempt | Continuous | Finds its own small network | Searches for wiring and weights at once |
| Q-learning with a table | Reward per step | 9 fixed | Knowledge is a readable table | Rounding merges different situations |
| DQN | Reward, old experience | 9 fixed | Uses each experience several times | Steers in jerks, can suddenly get worse |
| REINFORCE | Reward, fresh experience | Continuous | Short, basis of many modern methods | Noisy, needs many more steps than PPO |
| PPO | Reward, fresh experience | Continuous | Reliable and fast | Optimises exactly the reward, even a bad one |
| SAC | Reward, old experience | Continuous | Learns a lot from little driving | Slow per step, can forget on hard courses |

### Baseline

**Hand-written rules.** Steer towards the open road and drive only as fast as the free distance allows for braking. If a trained driver cannot beat these two rules, the training was not worth it.

### Learning from a teacher

The instructor is a hand-written driver that may look at the map. It aims at a point ahead and brakes in time for the next bend. All four imitators collect its answers, keep a quarter of the cars aside as validation data, and then let the student drive while the instructor corrects it (*DAgger*). Without those corrections, a student only knows situations in which the teacher already drove well.

- **Linear regression:** a weighted sum of the inputs, fitted with gradient descent written by hand.
- **Nearest neighbours:** finds the five most similar remembered situations and averages the instructor’s answers.
- **Random forest:** 30 decision trees, each trained on other random examples and sensors, vote together.
- **Neural network by hand:** two hidden layers with 32 neurons. Backpropagation is written in plain NumPy, and a test compares it with PyTorch.

### Evolution

- **Evolution:** 96 drivers with a fixed network race. The best 12 stay unchanged, and mutated copies of them replace the rest.
- **NEAT:** starts with the inputs wired straight to the outputs. Mutations add connections and neurons. Similar networks form up to eight *species* and compete mostly among themselves, so a new idea has time to become useful.

### Reinforcement learning by value

These methods estimate what each action is worth and take the best one.

- **Q-learning with a table:** sensor values are rounded into 525 situations with nine actions each. Every cell holds the expected return.
- **DQN:** a network replaces the table. A memory of 100,000 experiences and a slowly following copy of the network keep learning stable.

### Reinforcement learning by policy

These methods improve the actions directly.

- **REINFORCE:** actions followed by above-average returns become more likely, others less likely.
- **PPO:** adds a *critic* that predicts the return, judges each action against that prediction, and clips updates that are too large.
- **SAC:** combines both worlds. Two critics judge actions from memory, the lower opinion counts, and staying random earns a small bonus that adjusts itself.

### Which one to try first

| Situation | Suggestion | Reason |
| --- | --- | --- |
| Good examples exist | Random forest or a small network | Quick, stable, easy to validate |
| A simulator exists and is cheap | PPO | Steady, little tuning in these tests |
| Every trial is slow or expensive | SAC, keeping the best version | Needs the least driving |
| Only a final score is available | Evolution | Needs neither gradients nor step rewards |
| Decisions must be explainable | Rules, linear regression, Q-table | Their knowledge can be read directly |

These suggestions follow from the racing task and general properties of the methods. They are a starting point, not a result for other domains.

## 6. Comparing fairly

Algorithms are only compared after the same training and in the same test, never by their training rewards. Learners try out strange things while training, so training numbers mislead.

![A fair comparison gives everyone the same chances, more than once](images/fair-comparison.png)

### The test drive

- At least 12 drives from a standing start, always with the same starting positions.
- No random actions: the driver does its best.
- With several tracks, every track gets the same number of drives.
- Recorded are the share that finishes, the share of the lap driven, the best lap and the average lap.

### The training camp

The camp trains several algorithms one after the other with the same course, goal and seed. The budget is the important choice:

| Budget | Measures | Use it when |
| --- | --- | --- |
| Same time (minutes each) | What you get for the computing time | Computing is the bottleneck |
| Same driving (steps each) | How much the algorithm learns from its experience | Experience is the bottleneck, for example with real machines |

The two can rank algorithms differently. SAC does well per step but computes much longer for each one.

### Best version

Each run keeps the version with the best test drive: first the share of cars that finish, then the average lap, then the distance. This version races and is trained further.

### Race and championship

- **Heats:** there are as many heats as drivers, so everybody starts once from every place on the grid.
- **Crashes:** a crashed car waits 2 s and loses 8 m. Standing still for 3 s counts as a crash, so a parked car cannot block the others.
- **Ranking:** the average place over all heats decides.
- **Championship:** seven courses, levels 1 to 5 plus two tracks that no training uses. Up to 12 drivers can take part.
- **Collisions off:** the cars neither see nor touch each other. This compares pure speed.

### One model per course

Training a saved driver further on its own course continues the same run. On another course a new run branches off, and the old one stays as it was. The knowledge is kept, but the optimiser and the memory of old experience start fresh.

### What a fair claim still needs

The camp always uses seed 1, so a single championship is one sample. For a claim that others should rely on, train with at least three seeds and report the spread. Other seeds currently need the command line, one algorithm at a time, for example `uv run racing-lab train ppo --level 8 --minutes 10 --seed 2`. Those drivers then appear on the Race page.

## 7. Experiments and results

Unless noted, every experiment used three seeds, and “average lap” means the best test drive in which every car finished. Test drives took place every 10 updates, for NEAT and Evolution every 2, so the first success is accurate to that interval.

### 7.1 All approaches on six levels

Average lap in seconds after 40 seconds of training, or 200 updates for the imitators. One seed only, measured on 16 December 2026 on another computer. “–” means that the 12 cars never all finished.

| Approach | Oval | Curves | Hairpins | Obstacles | Moving obstacles | Unknown tracks |
| --- | --- | --- | --- | --- | --- | --- |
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

Imitators settle near their instructor, who needs 14.4 s on the oval and 21.4 s on the curves. Trial and error finds faster lines. NEAT and SAC are newer than this table, and Evolution has since been given a fairer selection on unknown tracks.

### 7.2 Does a memory help with moving obstacles?

![One earlier moment, shown as a change, speeds up learning on all three seeds](images/memory.png)

A single observation does not show which way an obstacle is moving. The change over half a second does. More inputs also mean more to learn, which probably explains why two moments were worse.

### 7.3 SAC or PPO?

![SAC needs a quarter to half of the driving that PPO needs](images/sac-ppo.png)

After its first success, SAC got worse again on all three seeds within one million steps. On Hairpins, with about 0.6 million steps each, PPO also drove faster: average laps of 26.6 to 27.0 s, against 27.1 to 28.5 s for SAC.

### 7.4 Tuning SAC

Hairpins, 0.61 million steps, best average lap per seed. The chosen default is in bold.

| Learning rate | Lessons per step | Updates until every car finished | Average lap (s) | Stable at the end |
| --- | --- | --- | --- | --- |
| 0.0005 | 1 | 160 / 140 / 220 | 39.4 / 45.0 / 33.3 | No |
| 0.002 | 1 | 70 / 70 / 60 | 28.2 / 28.6 / 28.6 | Yes |
| **0.002** | **2** | **30 / 30 / 40** | **27.5 / 28.5 / 27.1** | **Yes** |
| 0.004 | 1 | 40 / 50 / 40 | 27.6 / 27.8 / 27.7 | On 2 of 3 seeds |
| 0.004 | 2 | 20 / 10 / 10 | 27.5 / 27.1 / 26.8 | On 2 of 3 seeds |

The higher rate learned faster, but one of three seeds ended with cars crashing. The default favours stability.

### 7.5 Does the “Fastest lap” goal work?

![The fastest-lap goal saves up to half a second on Hairpins and nothing on Curves](images/fastest-lap.png)

The goal pays off where there are long straights. Removing the crash penalty or raising it made almost no difference on Hairpins (26.07 to 26.29 s). The effect on the mixed level has not been measured.

### 7.6 Does NEAT need to grow its network?

Hairpins, best average lap per seed. NEAT ran for 60 generations, Evolution for 80.

| Setup | Average lap (s) | Network of the best driver |
| --- | --- | --- |
| Evolution, fixed network | 26.4 / 26.6 / 26.7 | 16 hidden neurons |
| NEAT | 27.0 / 27.3 / 26.8 | 3 to 7 added neurons, 29 to 37 connections |
| NEAT with one species | 27.1 / 27.0 / 27.3 | 2 to 8 added neurons, 20 to 38 connections |
| NEAT without growth (2 seeds) | 26.9 / 27.0 | No added neurons, 22 connections |

On this course 22 direct connections are enough, so growth brings no advantage. Species made no clear difference either.

### 7.7 Learning to drive in traffic

PPO on level 7, 200 updates, share of test drives that finish at the end:

| Setup | Seed 1 | Seed 2 | Seed 3 |
| --- | --- | --- | --- |
| No memory | 67% | 42% | 58% |
| One earlier moment | 75% | 67% | 75% |

### 7.8 First championship

A trial of the complete process with only 18 seconds of training per algorithm, one seed. It shows that the process works, not which algorithm is best.

| Driver | Average place | Wins | Heats finished | Crashes per heat |
| --- | --- | --- | --- | --- |
| PPO | 2.11 | 12 | 28 of 28 | 1.6 |
| SAC | 2.18 | 6 | 28 of 28 | 1.8 |
| Evolution | 2.71 | 4 | 21 of 28 | 4.2 |
| NEAT | 3.00 | 6 | 18 of 28 | 6.2 |

## 8. Decisions and lessons

The most useful lessons come from what did not work at first. The table lists the mistakes, the rest explains why the system is built the way it is.

### What went wrong, and what we learned

| What happened | Cause | Lesson |
| --- | --- | --- |
| Hairpins looked almost impossible to learn | A wrong sign in the sensors mirrored every piece of wall. Readings were only slightly off | Check the data before tuning. After the fix, PPO needed 20 updates instead of 70 to 190 |
| Memory made PPO worse | Old sensor values were shown directly, and the movement in them was too faint | Present information in the form that matters, here the change |
| NEAT formed over 60 species instead of 8 | Differences between networks were counted, not measured as a share | Watch internal numbers, not only the result. The laps had looked fine |
| Evolution judged drivers unfairly on many tracks | Every driver raced on one track only, and some tracks are easier | Compare like with like: spread the tests and correct for difficulty |
| A parked car blocked the whole race | Nobody crashed, so nothing happened | Define what counts as failure, including doing nothing |
| SAC and DQN lost what they had learned | Their own driving decides what data they see next | Keep the best version, not the last |
| Long trainings stood still for minutes | Probably the computer going to sleep | Keep it awake, for example with `caffeinate` on a Mac |
| The app could not start from a synced folder | Files of the Python environment were marked as hidden, most likely by cloud sync | Keep environments outside synced folders |

### Design decisions

| Decision | Reason |
| --- | --- |
| Two dependencies, algorithms written out | Every step can be read and checked |
| One simulator for training and testing | Two copies drift apart |
| Test drives separate from training | Training rewards include random experiments |
| Training has no finish line | If a lap ended the attempt, finishing would cut off all further reward |
| Reaching the time limit is not a crash | Otherwise the learner is punished for something it did not cause |
| Inputs are centred and spread out | PPO on Hairpins: 26.1 to 26.3 s per lap with it, 26.6 to 26.8 s without |
| Old runs stay loadable | New settings are off by default, and saved models contain only numbers, never code |

### How we worked

1. State the question and what would count as an answer.
2. Change one thing.
3. Run at least three seeds with the same budget.
4. Write down the result, including the disappointing ones.
5. Only then change a default or a text in the app.

Two expectations were wrong and would have gone unnoticed without step 3: that raw memory helps, and that the “Fastest lap” goal helps on every course.

## 9. How to use it

The only thing to install by hand is [uv](https://docs.astral.sh/uv/). It fetches the right Python version and all libraries on the first start.

### Start the app

```bash
uv run racing-lab
```

It opens on `http://127.0.0.1:8765` and is only reachable from the same computer. For long trainings on a Mac, this keeps the computer awake:

```bash
caffeinate -i uv run racing-lab
```

### Train one driver

1. On the **Lab** page, complete the sentence: *Teach PPO to drive Hairpins with a new driver*.
2. Open **Options** for the goal, the settings and the seed.
3. Press **Start**. Choose **Full** speed if you do not want to watch.
4. Open **Brain**, **Numbers**, **Tests**, **Lesson** or **Code** for details, or press **Explain one update**.

### Find the best algorithm

1. On the **Race** page, tick the algorithms under *Prepare drivers*.
2. Keep **All courses**, choose a goal and a budget, and press **Train them all**. Four algorithms at 10 minutes each take 40 minutes.
3. The new drivers are selected when training ends. Choose **Championship on all courses** and start the race.
4. Read the average place first, then the places per course, then the crashes.

### Train a saved driver further

Click the last part of the sentence on the Lab page and pick a saved driver. On the same course it stays the same model. On another course a new one branches off.

### Work without the browser

| Purpose | Command |
| --- | --- |
| Train for 5 minutes on level 8 | `uv run racing-lab train ppo --level 8 --minutes 5` |
| Use another goal and seed | `uv run racing-lab train ppo --level 3 --reward record --seed 2` |
| Change a setting | `uv run racing-lab train sac --set looks_back=1` |
| Train a saved driver further | `uv run racing-lab train ppo --level 3 --from RUN_ID` |
| Test a saved driver on all levels | `uv run racing-lab exam RUN_ID` |
| Check code, style and tests | `scripts/check.sh` |

The camp and the championship exist only in the app so far.

### Common problems

| Message or symptom | What to do |
| --- | --- |
| “Address already in use” | The app is already running, or start it with `--port 8766` |
| “The numbers exploded” | Lower the learning rate |
| The driver suddenly gets worse | Normal for trial and error. The best version is saved |
| “A training camp is running” | Wait for it or stop it on the Race page |
| `No module named racing_lab` | Check whether a sync service has hidden files in `.venv` |

## 10. Taking it further

The racing task can be replaced. What carries over is the setup around it: a simulator, a reward, a fixed test, equal budgets and several seeds.

### What a new task at work would need

| Building block | Here | Question for a new task |
| --- | --- | --- |
| Observation | Nine distances and speed | What does the decision maker know at that moment? |
| Action | Steering and throttle | What can it change, and within which limits? |
| Simulator | Simple car physics | Is there a simulation, a history, or only the real system? |
| Reward | Metres gained, crash penalty | What do we want, and how could it be gamed? |
| Test | Fixed starts, unknown tracks | Which cases must it never have seen in training? |
| Baseline | Two hand-written rules | How good is today’s solution? |

Tasks with this shape include controlling a process, scheduling, routing, tuning parameters and testing in simulation. If good examples exist but no simulator, start with supervised learning instead.

### A sensible first step

1. Write down the six building blocks for one small, harmless problem.
2. Build the baseline and the test before any learning.
3. Try one supervised learner and PPO, with three seeds each.
4. Stop if neither beats the baseline clearly.

### How to extend the code

| Goal | Where | What to do |
| --- | --- | --- |
| New algorithm | `approaches/`, `registry.py`, `lessons/` | Subclass `Approach`, fill in its five methods, add it to the list, write a lesson file. App and shared tests pick it up |
| New course | `world/levels.py` | Add a `Level` with tracks, obstacles or rivals |
| New reward | `world/rewards.py` | Add a formula with a plain explanation |
| New input | `world/sensors.py`, `world/race.py` | Extend what `observe()` returns. Old saved drivers will not fit any more |
| Other championship | `training/grand_prix.py` | Change the list `CHAMPIONSHIP` |

### Ideas, most useful first

1. **Camp with several seeds**, so that rankings come with a spread.
2. **Several trainings at once** on different cores. This stays fair with a driving budget, not with a time budget.
3. **Training against other models** instead of copies of itself.
4. **Traffic on all courses**, so that the championship tests what was trained.
5. **Own tracks and adjustable rewards** in the app.

### Limits and open questions

- The physics are simple. Nothing here shows that a driver would work on a real vehicle.
- The networks are tiny. Findings may differ for large models.
- Most experiments used PPO and one or two courses. “Looks back” was measured only with PPO on levels 5 and 7.
- “Fastest lap” has not been measured on the mixed level or with other algorithms.
- Training on a GPU and real jobs on AWS have never been tested.
- The imitators’ instructor ignores other cars, so they cannot learn traffic.
- Safari and real phones have not been tested.
- The project has no licence file. Clarify the rights, including the parts that come from Circle Dot, before reusing code at work.

## 11. Reference

### Default settings

Every learner except the Q-table also has “Looks back” (default 0, up to 4).

| Approach | Defaults |
| --- | --- |
| All imitators | 64 cars, corrections on, a lesson every 5 updates |
| Linear regression | Learning rate 0.2 |
| Nearest neighbours | 5 neighbours |
| Random forest | 30 trees, depth 10 |
| Neural network by hand | Learning rate 0.05, momentum 0.9, batch 64, 32 neurons per layer |
| Evolution | Population 96, elite 12, mutation 0.2, 4 cars per driver, 250 steps per generation |
| NEAT | Population 96, up to 8 species, mutation 0.2, new connection 20%, new neuron 10%, 4 cars per driver, 250 steps |
| Q-table | 128 cars, learning rate 0.1, discount 0.97, exploration down to 5% within 120 updates |
| DQN | 64 cars, learning rate 0.0015, discount 0.98, memory 100,000, exploration down to 5% within 80 updates |
| REINFORCE | 192 cars, 128 steps per update, learning rate 0.003, discount 0.97 |
| PPO | 256 cars, 32 steps per update, learning rate 0.002, discount 0.98, lambda 0.95, clip 0.2, 6 passes |
| SAC | 64 cars, learning rate 0.002, discount 0.98, memory 100,000, 2 lessons per step, wanted randomness −2 |

### Where to find what in the code

All paths are inside `src/racing_lab/` unless they start with another folder.

| Path | Content |
| --- | --- |
| `world/race.py` | Simulator: seeing, moving, crashing, traffic |
| `world/car.py`, `sensors.py`, `rewards.py` | Physics, inputs, goals |
| `world/levels.py`, `track.py` | Courses and track shapes |
| `approaches/` | Rules, Evolution, NEAT, Q-table, DQN, REINFORCE, PPO, SAC |
| `imitation/` | The four imitators and their shared lessons |
| `training/trainer.py`, `evaluate.py` | Training loop and test drive |
| `training/runs.py` | Saving, loading, best version, records |
| `training/camp.py`, `grand_prix.py` | Equal training, races, championship |
| `training/live.py`, `show.py`, `story.py` | Live session, visible cars, explanation of one update |
| `lessons/` | All teaching texts of the app |
| `server/`, `static/` | Web server and page |
| `cloud/` (project folder) | Optional AWS training, a separate project that costs money per job |
| `docs/` (project folder) | Architecture, decisions with measurements, testing |

### A saved run

Every training gets a folder `runs/<time>-<approach>-level<number>/`:

| File | Content |
| --- | --- |
| `run.json` | Settings, learning curve, test results, best test |
| `replay-<update>.json` | Recorded test drives after that update |
| `model.pt` | The model at the last test drive |
| `best.pt` | The model at its best test drive |

Model files contain only numbers and are loaded without running any code. The folder `runs/` is not part of the Git repository, so back it up separately.

### Glossary

| Term | Meaning |
| --- | --- |
| Actor and critic | One network decides, the other judges how good a situation or action is |
| Baseline | A simple solution that a trained model must beat |
| Batch | The examples used for one learning step |
| DAgger | The teacher corrects the student while the student acts |
| Discount | How much less a later reward counts |
| Entropy | Measure of how random the actions are |
| Episode | One attempt, from the start to a crash or the time limit |
| Generation | One round of evolution: drive, select, multiply |
| Hyperparameter | A number chosen before training, such as the learning rate |
| Policy | The strategy: which action follows from which observation |
| Replay memory | Store of old experience that is used again |
| Return | All rewards from now on, later ones counting less |
| Seed | Start value for all random numbers. The same seed repeats the same training |
| Simulated step | One decision of one car. The fair measure of experience, because it does not depend on the computer |
| Species | In NEAT, a group of similar networks that compete mostly among themselves |
| Update | One round of learning: gather experience, judge it, change the model |

### Sources

The measurements come from this project: section 7.1 from its README, sections 7.2 to 7.8 from test runs on 17 December 2026, and the others from its log of decisions ([DECISIONS.md](DECISIONS.md)). The code names these publications for two of its algorithms:

- **NEAT:** Stanley and Miikkulainen, “Evolving Neural Networks through Augmenting Topologies” (2002)
- **SAC:** Haarnoja et al., “Soft Actor-Critic” and “Soft Actor-Critic Algorithms and Applications” (2018)

The lessons in the app link to chapters of the video [Machine Learning Explained in 27 Minutes](https://www.youtube.com/watch?v=w073xC1JBos) by Codist.
