/* The race page: saved drivers on one track at the same time, as a film and as a ranking over all heats. */

import { get, post } from "./api.js";
import { el, lap, percent, press } from "./dom.js";
import { TrackView, palette } from "./track-view.js";

const MOST_DRIVERS = 8;
const PACES = { 1: 10, 2: 20, 4: 40 }; // film steps per second; one step is 0.1 s
const [CRASHED, FINISHED] = [1, 2];

/** "20261217-114319-ppo-level2" -> "17 Dec, 11:43" */
export function runTime(id) {
  const [, year, month, day, hour, minute] = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/.exec(id) ?? [];
  if (!year) return id;
  const name = new Date(year, month - 1, day).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
  return `${name}, ${hour}:${minute}`;
}

export class RacePage {
  constructor(page, catalog) {
    Object.assign(this, { page, catalog, runs: [], chosen: [], race: null, pace: PACES[2] });
    this.table = el("div", { class: "table-wrap" });
    this.message = el("p", { class: "soft", role: "status" });
    this.track = el("select", { id: "race-track" }, ...this.#tracks());
    this.laps = el("select", { id: "race-laps" }, ...[1, 2, 3, 4, 5].map((n) => el("option", { value: n, selected: n === 2 }, String(n))));
    this.contact = el("input", { type: "checkbox", id: "race-contact", checked: true });
    this.button = el("button", { type: "button", class: "strong", onclick: () => this.#start() }, "Start the race");
    this.stage = el("div", { class: "ghosts" });
    this.standing = el("ol", { class: "standing", "aria-label": "Order right now" });
    this.clock = el("p", { class: "soft" });
    this.ranking = el("div", { class: "table-wrap" });
    this.summary = el("p");
    const paces = el(
      "div",
      { class: "race-options", role: "group", "aria-label": "Film speed" },
      el("button", { type: "button", onclick: () => (this.startedAt = performance.now()) }, "From the start"),
      ...Object.keys(PACES).map((p) => el("button", { type: "button", "data-film": p, "aria-pressed": String(p === "2") }, `${p}×`)),
    );
    paces.addEventListener("click", ({ target }) => target.dataset.film && this.#setPace(paces, target.dataset.film));
    this.result = el(
      "section",
      { class: "stack", hidden: true },
      el("h2", {}, "Who is best?"),
      this.summary,
      this.ranking,
      el("h2", {}, "The first heat"),
      el("div", { class: "race-result" }, this.stage, el("div", { class: "stack" }, this.clock, this.standing, paces)),
    );
    page.replaceChildren(
      el(
        "div",
        {},
        el(
          "section",
          { class: "stack" },
          el(
            "div",
            {},
            el("h2", {}, "Let your drivers race each other"),
            el("p", { class: "soft" }, `Pick 2 to ${MOST_DRIVERS} saved drivers. They may come from different approaches and levels.`),
          ),
          this.table,
          el(
            "div",
            { class: "race-options" },
            el("label", {}, "Track ", this.track),
            el("label", {}, "Laps ", this.laps),
            el("label", {}, this.contact, " Cars see each other and can collide"),
            this.button,
          ),
          this.message,
        ),
        this.result,
      ),
    );
    this.view = new TrackView(this.stage, { carRadius: catalog.car.radius, obstacleRadius: catalog.obstacle_radius });
    const tick = () => {
      if (!this.page.hidden && this.race) this.#draw();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /** One entry per track. Level 7 is left out: its track is that of level 2, and traffic is a choice here. */
  #tracks() {
    return this.catalog.levels
      .filter((l) => !l.rivals)
      .flatMap((l) => [
        ...l.tracks.map((_, i) => [`${l.number}-known-${i}`, l.tracks.length > 1 ? `${l.name}, training ${i + 1}` : l.name]),
        ...l.unseen_tracks.map((_, i) => [`${l.number}-unseen-${i}`, `${l.name}, unseen ${i + 1}`]),
      ])
      .map(([value, name]) => el("option", { value }, name));
  }

  #name(run) {
    return this.catalog.approaches.find((a) => a.id === run.config.approach).name;
  }

  #level(run) {
    return this.catalog.levels.find((l) => l.number === run.config.level).name;
  }

  async open() {
    try {
      this.runs = await get("/api/runs");
      this.message.textContent = this.runs.length < 2 ? "You need at least two saved trainings. Start them on the Lab page." : "";
    } catch (error) {
      this.runs = [];
      this.message.textContent = error.message;
    }
    this.chosen = this.chosen.filter((id) => this.runs.some((run) => run.id === id));
    const heads = ["", "Driver", "Trained on", "Saved", "Test drives", "Average lap"];
    this.table.replaceChildren(
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, ...heads.map((h, i) => el("th", { class: i < 4 ? "text" : "", scope: "col" }, h)))),
        el("tbody", {}, ...this.runs.map((run) => this.#row(run))),
      ),
    );
  }

  #row(run) {
    const box = el("input", {
      type: "checkbox",
      checked: this.chosen.includes(run.id),
      "aria-label": `${this.#name(run)}, trained on ${this.#level(run)}, ${runTime(run.id)}`,
      onchange: () => {
        this.message.textContent = "";
        if (!box.checked) this.chosen = this.chosen.filter((id) => id !== run.id);
        else if (this.chosen.length < MOST_DRIVERS) this.chosen.push(run.id);
        else {
          box.checked = false;
          this.message.textContent = `${MOST_DRIVERS} drivers are the maximum. Remove one first.`;
        }
      },
    });
    return el(
      "tr",
      { title: run.id },
      el("td", { class: "text" }, box),
      el("td", { class: "text" }, this.#name(run)),
      el("td", { class: "text" }, this.#level(run) + (run.config.start_from ? " (trained further)" : "")),
      el("td", { class: "text" }, runTime(run.id)),
      el("td", {}, `${percent(run.last.known.finished)} finish`),
      el("td", {}, lap(run.last.known.mean_lap)),
    );
  }

  async #start() {
    const [level, group, track] = this.track.value.split("-");
    const order = {
      runs: [...this.chosen],
      level: Number(level),
      track: Number(track),
      unseen: group === "unseen",
      laps: Number(this.laps.value),
      contact: this.contact.checked,
    };
    this.button.disabled = true;
    this.message.textContent = "Driving all heats…";
    try {
      const race = await post("/api/race", order);
      const chosen = this.catalog.levels.find((l) => l.number === order.level);
      this.race = { ...race, names: order.runs.map((id) => this.#driver(id)) };
      this.result.hidden = false;
      this.view.show((order.unseen ? chosen.unseen_tracks : chosen.tracks)[order.track], chosen.obstacles);
      this.#showRanking(order.contact);
      this.startedAt = performance.now();
      this.message.textContent = "";
      this.result.scrollIntoView({ behavior: "smooth" });
    } catch (error) {
      this.message.textContent = error.message;
    }
    this.button.disabled = false;
  }

  #driver(id) {
    const run = this.runs.find((r) => r.id === id);
    return { name: this.#name(run), from: `${this.#level(run)}, ${runTime(id)}` };
  }

  #showRanking(hasContact) {
    const { results, heats, laps, names } = this.race;
    const best = names[results[0].driver];
    this.summary.textContent =
      `${best.name} (${best.from}) comes first with an average place of ${results[0].place} in ${heats} heats over ${laps} ` +
      `${laps === 1 ? "lap" : "laps"}. ` +
      (hasContact ? "Everybody started once from every place on the grid." : "The cars did not see each other.");
    const heads = ["", "Driver", "Trained on", "Average place", "Wins", "Finished", "Average time", "Best lap", "Crashes per heat"];
    this.ranking.replaceChildren(
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, ...heads.map((h, i) => el("th", { class: i < 3 ? "text" : "", scope: "col" }, h)))),
        el(
          "tbody",
          {},
          ...results.map((r) =>
            el(
              "tr",
              {},
              el("td", { class: "text" }, this.#key(r.driver), ` ${r.driver + 1}`),
              el("td", { class: "text" }, names[r.driver].name),
              el("td", { class: "text" }, names[r.driver].from),
              el("td", {}, String(r.place)),
              el("td", {}, String(r.wins)),
              el("td", {}, `${r.finished} of ${heats}`),
              el("td", {}, lap(r.time)),
              el("td", {}, lap(r.best_lap)),
              el("td", {}, String(r.crashes)),
            ),
          ),
        ),
      ),
    );
  }

  #key(driver) {
    return el("i", { class: "key", "--key": `var(--series-${driver + 1})` });
  }

  #setPace(group, pace) {
    press(group, "film", pace);
    const step = this.#step();
    this.pace = PACES[pace];
    this.startedAt = performance.now() - (step / this.pace) * 1000;
  }

  /** How far the film is, in steps. It stays on the last picture. */
  #step() {
    return Math.min(((performance.now() - this.startedAt) / 1000) * this.pace, this.race.frames.length - 1);
  }

  #draw() {
    const { frames, names, laps } = this.race;
    const step = this.#step();
    const [now, next] = [frames[Math.floor(step)], frames[Math.min(Math.floor(step) + 1, frames.length - 1)]];
    const share = step % 1;
    if (!this.view.begin(step / 10)) return;
    now.forEach(([x, y, heading, phase], i) => {
      const then = next[i];
      const isJump = Math.hypot(then[0] - x, then[1] - y) > 3; // put back after a crash
      const turn = Math.atan2(Math.sin(then[2] - heading), Math.cos(then[2] - heading));
      const place = isJump
        ? [x, y, heading]
        : [x + (then[0] - x) * share, y + (then[1] - y) * share, heading + turn * share];
      if (phase === FINISHED) return;
      this.view.car(place, palette[`series-${i + 1}`], { label: String(i + 1), opacity: phase === CRASHED ? 0.5 : 1 });
      if (phase === CRASHED) this.view.cross(x, y, 1.6, 1);
    });
    this.#showStanding(now, Math.floor(step), names, laps);
  }

  #showStanding(cars, step, names, laps) {
    if (step === this.shownStep) return;
    this.shownStep = step;
    // Who has finished keeps the place: a finished car does not move any more, so look up when it arrived.
    const arrival = (i) => this.race.frames.findIndex((frame) => frame[i][3] === FINISHED);
    const order = cars
      .map(([, , , phase, done], i) => ({ i, phase, done, at: phase === FINISHED ? arrival(i) : Infinity }))
      .sort((a, b) => (a.at === b.at ? b.done - a.done : a.at - b.at));
    this.clock.textContent = `${(step / 10).toFixed(1)} s`;
    this.standing.replaceChildren(
      ...order.map(({ i, phase, done }, rank) =>
        el(
          "li",
          {},
          el("strong", {}, String(rank + 1)),
          this.#key(i),
          el("span", {}, `${i + 1} ${names[i].name}`),
          el("span", { class: "soft" }, phase === FINISHED ? "finished" : phase === CRASHED ? "crashed" : `lap ${Math.min(laps, Math.max(1, Math.floor(done) + 1))}`),
        ),
      ),
    );
  }
}
