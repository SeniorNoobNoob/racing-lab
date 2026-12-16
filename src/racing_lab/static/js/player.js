/* Plays what is seen on the track: films of the training cars, or recorded test drives. */

import { colour } from "./dom.js";
import { diverging, sequential } from "./track-view.js";

const STEPS_PER_SECOND = 10; // the simulation makes ten decisions per second
const FILM_SPEED = 3; // training films run faster than reality, there is a new one every second
const TEST_SPEED = 1.5;
const END_PAUSE = 1.2; // seconds before a test drive starts again
const JUMP = 4; // metres; a larger distance between two frames is a restart, not driving

function between(a, b, share) {
  if (!b || Math.hypot(b[0] - a[0], b[1] - a[1]) > JUMP) return a;
  const turn = Math.atan2(Math.sin(b[2] - a[2]), Math.cos(b[2] - a[2]));
  return [a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + turn * share, ...a.slice(3)];
}

export class Player {
  /** onMoment(replay, step) is called while a test drive plays, so others can comment on it. */
  constructor(view, sensors, onMoment) {
    this.view = view;
    this.sensors = sensors;
    this.onMoment = onMoment;
    this.mode = "film";
    this.level = null;
    this.trackIndex = 0;
    this.unseen = false;
    this.film = null;
    this.nextFilm = null;
    this.replays = [];
    this.map = null;
    this.time = 0;
    this.last = performance.now();
    const tick = (now) => {
      // A hidden tab pauses this loop. The limit keeps it from jumping ahead afterwards.
      this.#play(Math.min(0.1, (now - this.last) / 1000));
      this.last = now;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  showTrack(level, index = 0, unseen = false) {
    Object.assign(this, { level, trackIndex: index, unseen, time: 0 });
    this.view.show((unseen ? level.unseen_tracks : level.tracks)[index], level.obstacles);
  }

  /** A fresh film waits until the current one is over, so the cars do not jump around. */
  addFilm(frames) {
    if (this.film) this.nextFilm = frames;
    else this.#startFilm(frames);
  }

  #startFilm(frames) {
    this.film = frames;
    this.nextFilm = null;
    if (this.mode === "film") this.time = 0;
  }

  setReplays(replays) {
    this.replays = replays;
    if (this.mode === "test") this.time = 0;
  }

  setMode(mode) {
    this.mode = mode;
    this.time = 0;
  }

  clear() {
    Object.assign(this, { film: null, nextFilm: null, replays: [], map: null, time: 0 });
  }

  #play(seconds) {
    if (!this.level) return;
    if (this.mode === "film") this.#playFilm(seconds);
    else this.#playTest(seconds);
  }

  #drawMap() {
    if (!this.map || this.trackIndex !== 0 || this.unseen) return; // the map is made for the first track
    const { positions, shown, kind } = this.map;
    if (kind === "values") {
      // Skip the most extreme 5 % at both ends, or a few odd spots would leave all others in one colour.
      const sorted = [...shown].sort((a, b) => a - b);
      const [low, high] = [0.05, 0.95].map((share) => sorted[Math.floor(share * (sorted.length - 1))]);
      this.view.drawSpots(positions, (i) => sequential((shown[i] - low) / (high - low || 1)));
    } else {
      this.view.drawSpots(positions, (i) => diverging(shown[i]));
    }
  }

  #playFilm(seconds) {
    this.time += seconds * STEPS_PER_SECOND * FILM_SPEED;
    if (this.film && this.time >= this.film.length - 1 && this.nextFilm) this.#startFilm(this.nextFilm);
    const step = this.film ? Math.min(Math.floor(this.time), this.film.length - 1) : 0;
    // With several tracks, car 0 drives on track 0, car 1 on track 1 and so on, starting over at the end.
    const tracks = this.level.tracks.length;
    const mine = (_, car) => !this.unseen && car % tracks === this.trackIndex;
    const cars = this.film ? this.film[step].filter(mine) : [];
    const next = this.film?.[step + 1]?.filter(mine) ?? [];

    this.view.begin(cars[0]?.[4] ?? 0);
    this.#drawMap();
    this.view.drawObstacles();
    cars.forEach((car, i) => {
      // Every car has its own clock, so moving obstacles are only right for the highlighted first car.
      const highlighted = i === 0;
      const fill = colour(highlighted ? "--series-2" : "--series-1");
      const place = between(car, next[i], this.time - step);
      this.view.drawCar(place, { fill, faint: !highlighted, crashed: car[3] > 0 });
    });
  }

  #playTest(seconds) {
    this.time += seconds * STEPS_PER_SECOND * TEST_SPEED;
    const mine = this.replays.filter((r) => r.track === this.trackIndex && r.unseen === this.unseen);
    const longest = Math.max(0, ...mine.map((r) => r.points.length));
    if (this.time > longest + END_PAUSE * STEPS_PER_SECOND * TEST_SPEED) this.time = 0;

    this.view.begin(this.time / STEPS_PER_SECOND);
    this.#drawMap();
    this.view.drawObstacles();
    const whole = Math.floor(this.time);
    [...mine].reverse().forEach((replay, i) => {
      const highlighted = i === mine.length - 1;
      const step = Math.min(whole, replay.points.length - 1);
      const place = between(replay.points[step], replay.points[step + 1], this.time - whole);
      const fill = colour(highlighted ? "--series-2" : "--series-1");
      if (highlighted) {
        this.view.drawTrail(replay.points.slice(0, step + 1), fill);
        const seen = replay.observations[step];
        if (seen) {
          const distances = seen.slice(0, -1).map((share) => share * this.sensors.range);
          this.view.drawRays(replay.points[step], this.sensors.angles, distances);
          this.onMoment(replay, step);
        }
      }
      const isOver = step === replay.points.length - 1;
      this.view.drawCar(place, { fill, faint: !highlighted, crashed: replay.crashed && isOver });
    });
  }
}
