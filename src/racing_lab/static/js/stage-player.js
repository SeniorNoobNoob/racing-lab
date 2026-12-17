/* Decides what is seen on the track: the live show, a test drive from the past, or the story of one update. */

import { amount, palette, twoSided } from "./track-view.js";

const LIVE_SPEED = 20; // steps per second, the speed at which the server sends them
const BUFFER = 8; // steps kept in reserve, so that a short delay on the way does not stop the picture
const MAX_BUFFER = 60; // beyond this the tab was asleep; skip ahead
const PAST_SPEED = 20;
const TRAIL = 45; // steps
const CRASH_MEMORY = 60; // crash marks kept on the track
const STORY_LENGTH = 7; // seconds one round of driving may take in the story
const JUMP = 4; // metres; a larger distance between two steps is a restart, not driving
const [, DRIVING, CRASHED, STOPPED] = [0, 1, 2, 3]; // phases of a car in the show, see show.py

function between(a, b, share) {
  if (!b || Math.hypot(b[0] - a[0], b[1] - a[1]) > JUMP) return a;
  const turn = Math.atan2(Math.sin(b[2] - a[2]), Math.cos(b[2] - a[2]));
  return [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + turn * share];
}

export class StagePlayer {
  /** onSight(observation) is called regularly with what the followed car sees. */
  constructor(view, sensors, onSight) {
    Object.assign(this, { view, sensors, onSight });
    this.showsBeams = false;
    this.clear();
    view.canvas.addEventListener("click", (event) => this.#follow(event));
    let last = performance.now();
    const tick = (now) => {
      const seconds = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (view.box.offsetParent && view.track) this.#play(seconds);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /** Forget everything, for a new training or a new track. */
  clear() {
    Object.assign(this, { mode: "live", steps: [], position: 0, crashes: [], laps: [], trail: [] });
    Object.assign(this, { followed: null, chosen: null, releasedAt: new Map(), count: 0 });
    Object.assign(this, { replays: [], time: 0, story: null, storyPart: "drive" });
  }

  live() {
    this.mode = "live";
    this.steps = this.steps.slice(-BUFFER);
    this.position = 0;
  }

  past(replays) {
    this.mode = "past";
    this.replays = replays;
    this.time = 0;
  }

  tell(story, part) {
    Object.assign(this, { mode: "story", story, storyPart: part, time: 0 });
  }

  /** New steps of the live show. */
  add({ frames, steps }) {
    frames.forEach((frame, i) => this.steps.push({ ...frame, clock: (steps - frames.length + i + 1) / 10 }));
    if (this.steps.length > MAX_BUFFER) {
      this.steps = this.steps.slice(-BUFFER);
      this.position = 0;
    }
  }

  #play(seconds) {
    if (this.mode === "live") this.#playLive(seconds);
    else if (this.mode === "past") this.#playPast(seconds);
    else this.#playStory(seconds);
  }

  // ---- Live ----

  #playLive(seconds) {
    // Play a little faster when much is waiting and slower when little is. This evens out any hiccup.
    const waiting = this.steps.length - 1 - this.position;
    const tempo = Math.min(1.5, Math.max(0.3, waiting / BUFFER));
    this.position = Math.min(this.steps.length - 1, this.position + seconds * LIVE_SPEED * tempo);
    while (this.position >= 1 && this.steps.length > 1) {
      this.steps.shift();
      this.position -= 1;
      this.#arrive(this.steps[0]);
    }
    const now = this.steps[0];
    if (!now) {
      this.view.begin();
      return;
    }
    this.#drawLive(now, this.steps[1], Math.max(0, this.position), seconds);
  }

  /** Note what happened in this step. */
  #arrive(step) {
    this.count += 1;
    for (const { car } of step.ends) {
      const [x, y, , phase] = step.cars[car];
      if (phase === CRASHED) this.crashes.push([x, y]);
    }
    this.crashes = this.crashes.slice(-CRASH_MEMORY);
    for (const { car, time } of step.laps) this.laps.push({ car, time, age: 0 });

    step.cars.forEach(([, , , phase], car) => {
      if (phase !== DRIVING) this.releasedAt.delete(car);
      else if (!this.releasedAt.has(car)) this.releasedAt.set(car, this.count);
    });
    if (!this.releasedAt.has(this.followed)) {
      // Follow the newest car: that way you see a whole attempt from the start line on.
      const newest = [...this.releasedAt].sort((a, b) => b[1] - a[1])[0];
      this.followed = this.releasedAt.has(this.chosen) ? this.chosen : (newest?.[0] ?? null);
      this.trail = [];
    }
    if (this.followed !== null) {
      this.trail = [...this.trail, step.cars[this.followed]].slice(-TRAIL);
      this.onSight(step.seen[this.followed]);
    }
  }

  #drawLive(now, next, share, seconds) {
    const { view } = this;
    if (!view.begin(now.clock + share / 10)) return;
    this.crashes.forEach(([x, y], i) => view.cross(x, y, 0.8, 0.15 + (0.6 * (i + 1)) / this.crashes.length));
    const place = (car) => between(now.cars[car], next?.cars[car], share);
    if (this.followed !== null) {
      view.line([...this.trail, place(this.followed)], palette["car-followed"], { width: 0.6, opacity: 0.8 });
      if (this.showsBeams) {
        const range = this.sensors.range;
        const distances = now.seen[this.followed].slice(0, this.sensors.angles.length).map((v) => v * range);
        view.beams(now.cars[this.followed], this.sensors.angles, distances, range);
      }
    }
    now.cars.forEach((car, i) => {
      const phase = car[3];
      if (i === this.followed || phase === 0) return;
      view.car(place(i), palette.car, { opacity: phase === DRIVING ? 1 : 0.45 });
      if (phase === CRASHED) view.cross(car[0], car[1], 1.6, 1);
    });
    if (this.followed !== null) view.car(place(this.followed), palette["car-followed"]);
    for (const lap of this.laps) {
      lap.age += seconds;
      const [x, y] = place(lap.car);
      view.note(`${lap.time.toFixed(1)} s`, x, y, Math.min(1, 2.5 - lap.age));
    }
    this.laps = this.laps.filter((lap) => lap.age < 2.5);
  }

  #follow(event) {
    const now = this.steps[0];
    if (this.mode !== "live" || !now) return;
    const [x, y] = this.view.locate(event);
    const away = now.cars.map((car, i) => [car[3] === DRIVING ? Math.hypot(car[0] - x, car[1] - y) : Infinity, i]);
    const [distance, car] = away.sort((a, b) => a[0] - b[0])[0];
    if (distance > 8) return;
    this.followed = this.chosen = car;
    this.trail = [];
  }

  // ---- A test drive from the past ----

  #playPast(seconds) {
    const { view } = this;
    this.time += seconds * PAST_SPEED;
    const longest = Math.max(0, ...this.replays.map((r) => r.points.length));
    if (this.time > longest + PAST_SPEED) this.time = 0;
    if (!view.begin(this.time / 10)) return;
    const whole = Math.floor(this.time);
    [...this.replays].reverse().forEach((replay, i) => {
      const isFirst = i === this.replays.length - 1;
      const step = Math.min(whole, replay.points.length - 1);
      const isOver = step === replay.points.length - 1;
      const now = between(replay.points[step], replay.points[step + 1], this.time - whole);
      if (isFirst) view.line([...replay.points.slice(0, step + 1), now], palette["car-followed"], { opacity: 0.8 });
      view.car(now, palette[isFirst ? "car-followed" : "car"]);
      if (isOver && replay.crashed) view.cross(now[0], now[1], 1.6, 1);
      if (isOver && replay.lap_time) view.note(`${replay.lap_time.toFixed(1)} s`, now[0], now[1]);
    });
  }

  // ---- The story of one update ----

  #playStory(seconds) {
    const { view, story } = this;
    const { frames, judgement } = story;
    const speed = Math.max(10, frames.length / STORY_LENGTH);
    this.time += seconds * speed;
    const isDrive = this.storyPart === "drive";
    if (isDrive && this.time > frames.length + speed) this.time = 0;
    if (!view.begin(frames[0][0][4])) return;
    if (this.storyPart === "change") return; // the road itself shows the change
    const step = Math.min(Math.floor(this.time), frames.length - 1);
    frames[0].forEach((_, car) => this.#drawAttempt(car, step, isDrive ? null : judgement));
  }

  /** The path of one car up to `step`. With a judgement, every piece is coloured by how good it was. */
  #drawAttempt(car, step, judgement) {
    const { view, story } = this;
    let path = story.frames.slice(0, step + 1).map((frame) => frame[car]);
    // In some approaches a crashed car gets no new attempt and just rolls on. Its story ends with the crash.
    const end = path.findIndex((now, i) => now[3] && path[i + 1]?.[3]);
    if (end >= 0) path = path.slice(0, end + 1);
    for (let i = 1; i < path.length; i++) {
      const [from, to] = [path[i - 1], path[i]];
      if (from[3] || Math.hypot(to[0] - from[0], to[1] - from[1]) > JUMP) continue;
      const stroke = judgement ? twoSided(judgement[i][car]) : palette.car;
      view.line([from, to], stroke, { width: judgement ? 1 : 0.35, opacity: judgement ? 1 : 0.5 });
    }
    const now = path.at(-1);
    if (now[3]) view.cross(now[0], now[1], 1.2, 1);
    else if (!judgement) view.car(now, palette.car);
  }
}

/** Paint for the road map: values around zero, or amounts between the given limits. */
export function roadPaint(values, isAmount) {
  // Skip the most extreme 5 % at both ends, or a few odd spots would leave all others in one colour.
  const sorted = [...values].sort((a, b) => a - b);
  const [low, high] = [0.05, 0.95].map((share) => sorted[Math.floor(share * (sorted.length - 1))]);
  return isAmount ? (value) => amount((value - low) / (high - low || 1)) : (value) => twoSided(value);
}
