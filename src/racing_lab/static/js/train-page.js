/* The training page: connects the live stream with the form, the track, the charts and the side panel. */

import { get, post } from "./api.js";
import { LineChart } from "./charts.js";
import { byId, el, lap, number, percent, press, svg } from "./dom.js";
import { Player } from "./player.js";
import { SetupForm } from "./setup-form.js";
import { DecisionView, codeView, lessonView } from "./side-panel.js";
import { situationsView } from "./situations-view.js";
import { TrackView } from "./track-view.js";

const QUESTION_PAUSE = 200; // ms between two questions about the current decision
const HINT_ICONS = {
  good: ["--good", "M4 8.5l3 3 5-6"],
  warning: ["--critical", "M8 4v5M8 11.5v.5"],
  info: ["--series-1", "M8 7.5V12M8 4.5V5"],
};

export class TrainPage {
  constructor(catalog) {
    this.catalog = catalog;
    this.run = null;
    this.config = null;
    this.history = [];
    this.evaluations = [];
    this.status = { state: "idle" };
    this.askedAt = 0;
    this.isAsking = false;
    this.replayRequest = 0;

    const view = new TrackView(byId("track-canvas"), {
      carRadius: catalog.car.radius,
      obstacleRadius: catalog.obstacle_radius,
    });
    this.player = new Player(view, catalog.sensors, (replay, step) => this.#askAbout(replay.observations[step]));
    this.decision = new DecisionView(byId("side-decision"), catalog.sensors.names);
    this.progress = new LineChart(byId("progress-chart"), {
      title: "Test drives: how much of the lap does it manage?",
      explanation: "The learning curve. Click a point to watch that test drive.",
      xName: "simulated steps",
      format: percent,
      range: [0, 1],
      height: 190,
      onPick: ([steps]) => this.#watch(this.evaluations.findIndex((e) => e.steps === steps)),
    });
    this.form = new SetupForm(byId("setup"), catalog, {
      onStart: (config) => post("/api/start", config),
      onChoose: (approach, level) => this.#chosen(approach, level),
    });
    this.#wire();
  }

  // ---- Buttons and sliders ----

  #wire() {
    byId("view-choice").addEventListener("click", ({ target }) => target.dataset.view && this.#setView(target.dataset.view));
    byId("side-choice").addEventListener("click", ({ target }) => target.dataset.side && this.#setSide(target.dataset.side));
    byId("track").addEventListener("change", () => this.#showTrack());
    byId("map").addEventListener("change", () => this.#refreshMap());
    byId("map-speed").addEventListener("input", (event) => {
      byId("map-speed-value").textContent = `${event.target.value} m/s`;
    });
    byId("map-speed").addEventListener("change", () => this.#refreshMap());
    byId("pause").addEventListener("click", () =>
      this.#try(() => post("/api/control", { action: this.status.state === "running" ? "pause" : "resume" })),
    );
    byId("step").addEventListener("click", () => this.#try(() => post("/api/control", { action: "step" })));
    byId("delay").addEventListener("change", (event) =>
      this.#try(() => post("/api/delay", { seconds: Number(event.target.value) })),
    );
    byId("checkpoint").addEventListener("input", (event) => this.#watch(Number(event.target.value)));
    byId("all-levels").addEventListener("click", (event) => this.#experiment(event.target, "all-levels", levelTable));
    byId("situations").addEventListener("click", (event) =>
      this.#experiment(event.target, "situations", (data) => situationsView(data, this.#level())),
    );
  }

  async #try(work) {
    try {
      return await work();
    } catch (error) {
      byId("status").textContent = error.message;
      return null;
    }
  }

  async #experiment(button, name, draw) {
    const box = byId(`${name}-result`);
    button.disabled = true;
    box.replaceChildren(el("p", { class: "soft" }, "Driving…"));
    try {
      box.replaceChildren(draw(await post(`/api/${name}`)));
    } catch (error) {
      box.replaceChildren(el("p", { class: "error" }, error.message));
    } finally {
      button.disabled = false;
    }
  }

  #setView(view) {
    press(byId("view-choice"), "view", view);
    this.player.setMode(view);
    byId("checkpoint-label").hidden = view !== "test" || this.evaluations.length === 0;
    this.#caption();
  }

  #setSide(side) {
    press(byId("side-choice"), "side", side);
    for (const name of ["lesson", "decision", "code"]) byId(`side-${name}`).hidden = name !== side;
    // Decisions are explained along a test drive, so show one.
    if (side === "decision") this.#setView("test");
  }

  // ---- Choosing ----

  #level() {
    return this.catalog.levels.find((l) => l.number === this.config?.level) ?? this.form.level;
  }

  #chosen(approach, level) {
    byId("side-lesson").replaceChildren(lessonView(approach));
    this.#try(async () => byId("side-code").replaceChildren(...(await codeView(approach))));
    if (!this.config) this.#showLevel(level);
  }

  #showLevel(level) {
    const unseen = level.unseen_tracks.slice(0, 3).map((t, i) => [`unseen-${i}`, `Unseen ${i + 1}`]);
    const known = level.tracks.slice(0, 3).map((t, i) => [`known-${i}`, `Training ${i + 1}`]);
    byId("track").replaceChildren(...[...known, ...unseen].map(([value, name]) => el("option", { value }, name)));
    byId("track-label").hidden = known.length + unseen.length === 1;
    this.#showTrack(level);
  }

  #showTrack(level = this.#level()) {
    const [group, index] = byId("track").value.split("-");
    this.player.showTrack(level, Number(index), group === "unseen");
    this.#caption();
  }

  #caption() {
    const texts = {
      film: "Cars while learning, at three times the speed. They try things out, so mistakes are expected. × is a crash.",
      test: "Test drive without random actions. Blue lines are the distance sensors of the orange car.",
    };
    const unseenFilm = this.player.mode === "film" && this.player.unseen;
    byId("caption").textContent = unseenFilm
      ? "Nobody trains on this track. Switch to Test drive."
      : this.config
        ? texts[this.player.mode]
        : "Choose an approach and a level, then start the training.";
  }

  // ---- Messages from the server ----

  receive(message) {
    const handlers = {
      snapshot: () => this.#snapshot(message),
      status: () => this.#showStatus(message.status),
      update: () => this.#update(message.row),
      film: () => this.player.addFilm(message.frames),
      evaluation: () => this.#evaluation(message),
    };
    handlers[message.kind]?.();
  }

  #snapshot({ status, run, config, history, evaluations, replays, hints }) {
    const isNewRun = run !== this.run;
    Object.assign(this, { run, config, history, evaluations });
    if (config && isNewRun) {
      this.player.clear();
      this.form.choose(config.approach, config.level, config);
      this.#showLevel(this.#level());
      this.#prepareCharts();
      byId("all-levels-result").replaceChildren();
      byId("situations-result").replaceChildren();
    }
    if (replays) this.player.setReplays(replays.replays);
    this.#showStatus(status);
    this.#showHints(hints);
    this.#showCheckpoints();
    this.#drawCharts();
    this.#caption();
    this.#refreshMap();
  }

  #approach() {
    return this.catalog.approaches.find((a) => a.id === this.config?.approach);
  }

  #showStatus(status) {
    this.status = status;
    const words = { idle: "Ready", running: "Training…", paused: "Paused", failed: "Stopped" };
    byId("status").textContent = status.message || words[status.state];
    const isActive = status.state === "running" || status.state === "paused";
    byId("pause").disabled = !isActive;
    byId("step").disabled = !isActive;
    byId("pause").textContent = status.state === "paused" ? "Resume" : "Pause";
    byId("delay").value = status.delay ?? 0;
  }

  #update(row) {
    this.history.push(row);
    this.#drawCharts();
  }

  #evaluation({ evaluation, replays, hints }) {
    // Keep showing an older test drive if somebody picked one, otherwise follow the newest.
    const slider = byId("checkpoint");
    const isFollowing = Number(slider.value) >= this.evaluations.length - 1;
    this.evaluations.push(evaluation);
    this.#showCheckpoints(isFollowing);
    if (isFollowing) this.player.setReplays(replays.replays);
    this.#showHints(hints);
    this.#drawCharts();
    this.#refreshMap();
  }

  // ---- Test drives of the past ----

  #showCheckpoints(isFollowing = true) {
    const slider = byId("checkpoint");
    slider.max = Math.max(0, this.evaluations.length - 1);
    if (isFollowing) slider.value = slider.max;
    byId("checkpoint-label").hidden = this.player.mode !== "test" || this.evaluations.length === 0;
    const shown = this.evaluations[Number(slider.value)];
    byId("checkpoint-value").textContent = shown ? `update ${shown.update}` : "";
  }

  async #watch(index) {
    const evaluation = this.evaluations[index];
    if (!evaluation) return;
    byId("checkpoint").value = index;
    this.#setView("test");
    this.#showCheckpoints(false);
    const request = ++this.replayRequest;
    const replays = await this.#try(() => get(`/api/runs/${this.run}/replays/${evaluation.update}`));
    // While dragging the slider, answers can arrive late. Only the newest one counts.
    if (replays && request === this.replayRequest) this.player.setReplays(replays);
  }

  // ---- Numbers ----

  #prepareCharts() {
    this.charts = this.#approach().metrics.map((metric) => {
      const card = el("div", { class: "chart-card" });
      const chart = new LineChart(card, { title: metric.label, explanation: metric.explanation, xName: "updates" });
      return { key: metric.key, card, chart };
    });
    byId("metric-charts").replaceChildren(...this.charts.map((c) => c.card));
  }

  #drawCharts() {
    const line = (group) => this.evaluations.filter((e) => e[group]).map((e) => [e.steps, e[group].progress]);
    const hasUnseen = this.evaluations.some((e) => e.unseen);
    this.progress.draw([
      { name: hasUnseen ? "Training tracks" : "Lap", colour: "--series-1", points: line("known") },
      { name: "Unseen tracks", colour: "--series-2", points: line("unseen") },
    ]);
    for (const { key, chart } of this.charts ?? []) {
      const points = this.history.filter((row) => key in row).map((row) => [row.update, row[key]]);
      chart.draw([{ name: key, colour: "--series-1", points }]);
    }
    this.#showTiles();
  }

  #showTiles() {
    const row = this.history.at(-1);
    const newest = this.evaluations.at(-1)?.known;
    const best = Math.min(...this.evaluations.map((e) => e.known.best_lap ?? Infinity));
    const tiles = [
      ["Updates", number(row?.update ?? 0)],
      ["Simulated steps", number(row?.steps ?? 0)],
      ["Training time", `${number(Math.round(row?.seconds ?? 0))} s`],
      ["Finish the lap", newest ? percent(newest.finished) : "–"],
      ["Newest lap", lap(newest?.best_lap)],
      ["Best lap", lap(Number.isFinite(best) ? best : null)],
    ];
    byId("tiles").replaceChildren(...tiles.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value))));
  }

  #showHints(hints) {
    byId("hints").replaceChildren(
      ...hints.map(({ tone, title, text }) => {
        const [role, path] = HINT_ICONS[tone];
        const icon = svg(
          "svg",
          { width: 16, height: 16, viewBox: "0 0 16 16", "aria-hidden": "true" },
          svg("circle", { cx: 8, cy: 8, r: 8, fill: `var(${role})` }),
          svg("path", { d: path, stroke: "white", "stroke-width": 2, "stroke-linecap": "round", fill: "none" }),
        );
        return el("div", { class: "hint" }, icon, el("p", {}, el("strong", {}, `${title}. `), text));
      }),
    );
  }

  // ---- Questions to the driver ----

  async #askAbout(observation) {
    const isOpen = !byId("side-decision").hidden && !byId("page-train").hidden;
    const isReady = this.status.state === "running" || this.status.state === "paused";
    if (!isOpen || !isReady || this.isAsking || performance.now() - this.askedAt < QUESTION_PAUSE) return;
    this.isAsking = true;
    this.askedAt = performance.now();
    const inspection = await this.#try(() => post("/api/inspect", { observation }));
    this.isAsking = false;
    if (inspection) this.decision.show(inspection);
  }

  async #refreshMap() {
    const kind = byId("map").value;
    byId("map-speed-label").hidden = !kind;
    const legend = byId("map-legend");
    const isReady = this.status.state === "running" || this.status.state === "paused";
    if (!kind || !isReady) {
      this.player.map = null;
      legend.hidden = true;
      return;
    }
    const map = await this.#try(() => post("/api/policy-map", { speed: Number(byId("map-speed").value) }));
    if (!map || byId("map").value !== kind) return;
    const ends = { steering: ["right", "left"], throttle: ["brake", "gas"], values: ["little", "much reward"] }[kind];
    legend.hidden = false;
    if (!map[kind]) {
      this.player.map = null;
      legend.replaceChildren("This approach does not estimate future rewards.");
      return;
    }
    this.player.map = { positions: map.positions, shown: map[kind], kind };
    const ramp = el("span", { class: kind === "values" ? "ramp sequential" : "ramp diverging" });
    legend.replaceChildren(ends[0], ramp, ends[1]);
  }
}

function levelTable(results) {
  const head = ["Level", "Lap driven", "Finish", "Best lap"];
  const rows = results.flatMap((r) => [
    [`${r.level}. ${r.name}`, r.known],
    ...(r.unseen ? [["    on its unseen tracks", r.unseen]] : []),
  ]);
  return el(
    "div",
    { class: "table-wrap" },
    el(
      "table",
      {},
      el("thead", {}, el("tr", {}, ...head.map((h, i) => el("th", { class: i ? "" : "text", scope: "col" }, h)))),
      el(
        "tbody",
        {},
        ...rows.map(([name, score]) =>
          el(
            "tr",
            {},
            el("td", { class: "text" }, name),
            el("td", {}, percent(score.progress)),
            el("td", {}, percent(score.finished)),
            el("td", {}, lap(score.best_lap)),
          ),
        ),
      ),
    ),
  );
}
