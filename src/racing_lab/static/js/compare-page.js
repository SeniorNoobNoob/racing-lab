/* The comparison page: saved runs in a table, learning curves and ghosts racing each other. */

import { get } from "./api.js";
import { LineChart } from "./charts.js";
import { el, lap, number, percent } from "./dom.js";
import { TrackView, palette } from "./track-view.js";

const COLOURS = ["--series-1", "--series-2", "--series-3"]; // more could not be told apart by everyone
const SPEED = 20; // replay steps per second, twice reality

export class ComparePage {
  constructor(page, catalog) {
    this.catalog = catalog;
    this.page = page;
    this.chosen = new Map(); // run id -> { run, colour, replay }
    this.table = el("div", { class: "table-wrap" });
    this.message = el("p", { class: "soft", role: "status" });
    this.ghosts = el("div", { class: "ghosts" });
    this.legend = el("div", { class: "legend" });
    const curve = el("div", { class: "chart-card" });
    this.chart = new LineChart(curve, {
      title: "Learning curves",
      explanation: "Share of the lap in test drives, by simulated steps. Further left means it needed less experience.",
      xName: "simulated steps",
      format: percent,
      range: [0, 1],
      height: 220,
    });
    this.race = el("section", { class: "stack" }, el("h2", {}, "Ghost race"), this.legend, this.ghosts);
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
            el("h2", {}, "Compare how your drivers learned"),
            el("p", { class: "soft" }, "Pick up to three runs of the same level. To let drivers of any level race each other for real, open Race."),
          ),
          this.message,
          this.table,
        ),
        this.race,
        curve,
      ),
    );
    this.view = new TrackView(this.ghosts, { carRadius: catalog.car.radius, obstacleRadius: catalog.obstacle_radius });
    this.start = performance.now();
    const tick = () => {
      // The first run may still be loading, then there is no track yet.
      if (!this.page.hidden && this.chosen.size && this.view.track) this.#draw();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  #approach(config) {
    return this.catalog.approaches.find((a) => a.id === config.approach);
  }

  #name(config) {
    return this.#approach(config).name;
  }

  async open() {
    try {
      this.runs = await get("/api/runs");
      this.message.textContent = this.runs.length ? "" : "No runs yet. Start a training first.";
    } catch (error) {
      this.message.textContent = error.message;
      this.runs = [];
    }
    this.#showTable();
    this.#show();
  }

  #showTable() {
    const heads = ["", "Approach", "Level", "Reward", "Steps", "Time", "Lap driven", "Finish", "Average lap", "Unseen tracks"];
    this.table.replaceChildren(
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, ...heads.map((h, i) => el("th", { class: i < 4 ? "text" : "", scope: "col" }, h)))),
        el("tbody", {}, ...this.runs.map((run) => this.#row(run))),
      ),
    );
  }

  #row({ id, config, steps, seconds, last }) {
    const box = el("input", {
      type: "checkbox",
      checked: this.chosen.has(id),
      "aria-label": `Compare ${this.#name(config)}, ${id}`,
      onchange: (event) => this.#toggle(id, config, event.target),
    });
    return el(
      "tr",
      { title: id },
      el("td", { class: "text" }, box),
      el("td", { class: "text" }, this.#name(config)),
      el("td", { class: "text" }, String(config.level)),
      el("td", { class: "text" }, this.#approach(config).uses_reward ? config.reward : "–"),
      el("td", {}, number(steps)),
      el("td", {}, `${number(Math.round(seconds))} s`),
      el("td", {}, percent(last.known.progress)),
      el("td", {}, percent(last.known.finished)),
      el("td", {}, lap(last.known.mean_lap)),
      el("td", {}, last.unseen ? percent(last.unseen.progress) : "–"),
    );
  }

  async #toggle(id, config, box) {
    this.message.textContent = "";
    if (!box.checked) {
      this.chosen.delete(id);
      this.#show();
      return;
    }
    const others = [...this.chosen.values()];
    const problem =
      others.length >= COLOURS.length
        ? "Three runs are the maximum. Remove one first."
        : others.some((c) => c.run.config.level !== config.level)
          ? "Only runs of the same level can race each other."
          : "";
    if (problem) {
      box.checked = false;
      this.message.textContent = problem;
      return;
    }
    // Reserve the colour before loading, so two quick clicks never get the same one.
    const taken = others.map((c) => c.colour);
    const entry = { run: { config, evaluations: [] }, colour: COLOURS.find((c) => !taken.includes(c)), replay: null };
    this.chosen.set(id, entry);
    try {
      entry.run = await get(`/api/runs/${id}`);
      const replays = await get(`/api/runs/${id}/replays/${entry.run.evaluations.at(-1).update}`);
      entry.replay = replays[0];
    } catch (error) {
      this.chosen.delete(id);
      box.checked = false;
      this.message.textContent = error.message;
    }
    this.#show();
  }

  #show() {
    const entries = [...this.chosen.values()];
    this.race.hidden = entries.length === 0;
    this.chart.card.hidden = entries.length === 0;
    if (!entries.length) return;
    const level = this.catalog.levels.find((l) => l.number === entries[0].run.config.level);
    this.view.show(level.tracks[0], level.obstacles);
    this.start = performance.now();
    this.legend.replaceChildren(
      ...entries.map((c, i) =>
        el(
          "span",
          {},
          el("i", { class: "key", "--key": `var(${c.colour})` }),
          `${i + 1}: ${this.#name(c.run.config)}, ${c.replay?.lap_time ? lap(c.replay.lap_time) : "no full lap"}`,
        ),
      ),
    );
    this.chart.draw(
      entries.map((c) => ({
        name: this.#name(c.run.config),
        colour: c.colour,
        points: c.run.evaluations.map((e) => [e.steps, e.known.progress]),
      })),
    );
  }

  #draw() {
    const entries = [...this.chosen.values()].filter((c) => c.replay);
    const longest = Math.max(0, ...entries.map((c) => c.replay.points.length));
    const step = Math.floor(((performance.now() - this.start) / 1000) * SPEED);
    if (step > longest + SPEED) this.start = performance.now();
    if (!this.view.begin(step / 10)) return;
    entries.forEach(({ replay, colour: role }, i) => {
      const now = Math.min(step, replay.points.length - 1);
      const place = replay.points[now];
      const paint = palette[role.slice(2)];
      this.view.line(replay.points.slice(0, now + 1), paint, { width: 0.6 });
      this.view.car(place, paint, { label: String(i + 1) });
      if (now === replay.points.length - 1 && replay.crashed) this.view.cross(place[0], place[1], 1.6, 1);
    });
  }
}
