/* The main page: connects the live stream with the track, the timeline, the story and the side panel. */

import { get, post } from "./api.js";
import { LineChart } from "./charts.js";
import { byId, el, lap, number, percent, press, svg } from "./dom.js";
import { SetupForm } from "./setup-form.js";
import { BrainView, codeView, lessonView } from "./side-panel.js";
import { situationsView } from "./situations-view.js";
import { StagePlayer, roadPaint } from "./stage-player.js";
import { StoryView } from "./story-view.js";
import { Timeline } from "./timeline.js";
import { TrackView } from "./track-view.js";

const QUESTION_PAUSE = 150; // ms between two questions about the current decision
const SPACE = [104, 40, 92, 40]; // pixels kept free around the track for the texts and buttons on it
const HINT_ICONS = {
  good: ["--good", "M4 8.5l3 3 5-6"],
  warning: ["--critical", "M8 4v5M8 11.5v.5"],
  info: ["--series-1", "M8 7.5V12M8 4.5V5"],
};

/** The state of the driver in one sentence. */
function describe({ known }) {
  if (known.finished === 1) return `Every car finishes. Best lap ${lap(known.best_lap)}`;
  if (known.finished > 0) return `${percent(known.finished)} of the test drives finish the lap`;
  if (known.progress < 0.03) return known.crashed > 0.5 ? "The cars crash right away" : "They have not found the gas pedal yet";
  return `The cars get ${percent(known.progress)} of the way round`;
}

export class LabPage {
  constructor(catalog) {
    this.catalog = catalog;
    Object.assign(this, { run: null, config: null, history: [], evaluations: [], hints: [] });
    this.status = { state: "idle" };
    this.askedAt = 0;
    this.isAsking = false;
    this.pastRequest = 0;

    const sizes = { carRadius: catalog.car.radius, obstacleRadius: catalog.obstacle_radius };
    this.view = new TrackView(byId("track"), sizes, SPACE);
    this.player = new StagePlayer(this.view, catalog.sensors, (observation) => this.#askAbout(observation));
    this.brain = new BrainView(byId("tab-brain"), catalog.sensors.names, () => this.#colourRoad());
    this.timeline = new Timeline(byId("timeline"), (index) => this.#lookBack(index));
    this.story = new StoryView(byId("story"), this.view, this.player, {
      onNext: () => this.#explain(),
      onClose: () => this.#closeStory(),
    });
    this.numbers = {
      hints: el("div", { class: "stack" }),
      tiles: el("dl", { class: "tiles" }),
      charts: el("div", { class: "stack" }),
    };
    byId("tab-numbers").replaceChildren(
      el("h2", {}, "How the learning is going"),
      this.numbers.hints,
      this.numbers.tiles,
      this.numbers.charts,
    );
    this.#buildTests();
    this.form = new SetupForm(byId("setup"), catalog, {
      onStart: (config) => post("/api/start", config),
      onChoose: (approach, level) => this.#chosen(approach, level),
    });
    this.#wire();
  }

  #wire() {
    byId("tabs").addEventListener("click", ({ target }) => target.dataset.tab && this.#toggleTab(target.dataset.tab));
    byId("pause").addEventListener("click", () =>
      this.#try(() => post("/api/control", { action: this.status.state === "running" ? "pause" : "resume" })),
    );
    byId("pace").addEventListener("click", ({ target }) => {
      if (target.dataset.pace) this.#try(() => post("/api/pace", { pace: target.dataset.pace }));
    });
    byId("explain").addEventListener("click", () => this.#explain());
    byId("back-to-live").addEventListener("click", () => this.#goLive());
    byId("track-select").addEventListener("change", () => this.#changeTrack());
  }

  async #try(work) {
    try {
      return await work();
    } catch (error) {
      byId("subline").textContent = error.message;
      return null;
    }
  }

  // ---- What is chosen ----

  #level() {
    return this.catalog.levels.find((l) => l.number === this.config?.level) ?? this.form.level;
  }

  #approach() {
    return this.catalog.approaches.find((a) => a.id === this.config?.approach) ?? this.form.approach;
  }

  #chosen(approach, level) {
    byId("tab-lesson").replaceChildren(lessonView(approach));
    this.#try(async () => byId("tab-code").replaceChildren(...(await codeView(approach))));
    if (!this.config) this.view.show(level.tracks[0]);
  }

  #showLevel() {
    const level = this.#level();
    const unseen = level.unseen_tracks.slice(0, 3).map((_, i) => [`unseen-${i}`, `unseen ${i + 1}`]);
    const known = level.tracks
      .slice(0, 5)
      .map((t, i) => [`known-${i}`, t.name.startsWith("Random") ? `training ${i + 1}` : t.name]);
    byId("track-select").replaceChildren(
      ...[...known, ...unseen].map(([value, name]) => el("option", { value }, name)),
    );
    byId("track-choice").hidden = known.length + unseen.length === 1;
    this.view.show(level.tracks[0]);
  }

  #track() {
    const [group, index] = byId("track-select").value.split("-");
    return { track: Number(index), unseen: group === "unseen" };
  }

  #changeTrack() {
    const { track, unseen } = this.#track();
    const level = this.#level();
    this.player.clear();
    this.timeline.live();
    byId("past").hidden = true;
    this.view.show((unseen ? level.unseen_tracks : level.tracks)[track]);
    this.#try(() => post("/api/track", { track, unseen }));
    this.#showTransport();
    this.#colourRoad();
  }

  #firstTrack() {
    if (byId("track-select").selectedIndex > 0) {
      byId("track-select").selectedIndex = 0;
      this.#changeTrack();
    }
  }

  // ---- Side panel ----

  #toggleTab(tab) {
    const isClosing = this.tab === tab;
    this.tab = isClosing ? null : tab;
    press(byId("tabs"), "tab", this.tab);
    byId("panel").hidden = isClosing;
    for (const name of ["lesson", "brain", "numbers", "tests", "code"]) byId(`tab-${name}`).hidden = name !== this.tab;
    this.player.showsBeams = this.tab === "brain";
    if (this.tab === "numbers") this.#drawNumbers();
    this.#colourRoad();
  }

  #buildTests() {
    const experiment = (name, title, text, button, draw) => {
      const result = el("div");
      const start = el("button", { type: "button", class: "strong" }, button);
      start.addEventListener("click", async () => {
        start.disabled = true;
        result.replaceChildren(el("p", { class: "soft" }, "Driving…"));
        try {
          result.replaceChildren(draw(await post(`/api/${name}`)));
        } catch (error) {
          result.replaceChildren(el("p", { class: "error" }, error.message));
        }
        start.disabled = false;
      });
      return { box: el("section", { class: "stack" }, el("h2", {}, title), el("p", {}, text), start, result), result };
    };
    this.tests = [
      experiment(
        "all-levels",
        "Can it drive elsewhere?",
        "Sends the current driver to every level, even those it has never trained on.",
        "Test on all levels",
        levelTable,
      ),
      experiment(
        "situations",
        "Which situations does it meet?",
        "Nobody labelled these moments. K-means groups similar ones, and PCA squashes ten numbers to two so that they can be drawn.",
        "Find situations",
        (data) => situationsView(data, this.#level()),
      ),
    ];
    byId("tab-tests").replaceChildren(...this.tests.map((t) => t.box));
  }

  // ---- Messages from the server ----

  receive(message) {
    const handlers = {
      snapshot: () => this.#snapshot(message),
      status: () => this.#showStatus(message.status),
      show: () => this.player.add(message),
      update: () => {
        this.history.push(message.row);
        this.#showTexts();
        this.#drawNumbers();
      },
      evaluation: () => {
        this.evaluations.push(message.evaluation);
        this.hints = message.hints;
        this.records = message.records;
        this.timeline.set(this.evaluations);
        this.#showTexts();
        this.#drawNumbers();
        this.#colourRoad();
      },
    };
    handlers[message.kind]?.();
  }

  #snapshot({ status, run, config, history, evaluations, hints, records, started }) {
    const isNewRun = started !== this.started; // the same run counts again when it is trained further
    Object.assign(this, { run, config, history, evaluations, hints, records, started });
    if (config && isNewRun) {
      this.story.close();
      this.player.clear();
      this.timeline.live();
      byId("past").hidden = true;
      this.form.choose(config.approach, config.level, config, run);
      this.#showLevel();
      this.#prepareCharts();
      for (const { result } of this.tests) result.replaceChildren();
    }
    this.timeline.set(evaluations);
    this.#showStatus(status);
    this.#drawNumbers();
    this.#colourRoad();
  }

  #isReady() {
    return this.status.state === "running" || this.status.state === "paused";
  }

  #showStatus(status) {
    this.status = status;
    byId("pause").textContent = status.state === "paused" ? "Resume learning" : "Pause learning";
    press(byId("pace"), "pace", status.pace);
    this.#showTransport();
    this.#showTexts();
  }

  #showTransport() {
    const isFree = byId("story").hidden && byId("past").hidden;
    byId("transport").hidden = !this.#isReady() || !isFree;
    byId("explain").hidden = !this.#approach().learns;
  }

  // ---- Texts on the track ----

  #showTexts() {
    const newest = this.evaluations.at(-1);
    const past = byId("past").hidden ? null : this.evaluations[Number(this.timeline.slider.value)];
    const { state, message } = this.status;
    if (!this.config) {
      byId("headline").textContent = "Nobody can drive here yet";
      byId("subline").textContent = "Press Start and watch twelve cars get better.";
      return;
    }
    const updates = this.history.at(-1)?.update ?? 0;
    const explanations = {
      running: `Update ${updates}. Practice runs in the background, these cars show the result.`,
      paused: message || `Paused after update ${updates}. The cars go on with what they know.`,
      failed: message,
    };
    if (past) {
      byId("headline").textContent = describe(past);
      byId("subline").textContent = "This is how it drove back then.";
      byId("advice").hidden = true;
      return;
    }
    byId("headline").textContent = state === "failed" ? "The learning stopped" : newest ? describe(newest) : "Off we go";
    byId("subline").textContent = explanations[state] + this.#recordText();
    // While everybody finishes, warnings about the learning itself are details for the Numbers panel.
    const isFine = newest?.known.finished === 1 && !newest.unseen;
    const warning = !isFine && this.hints.find((h) => h.tone === "warning" && h.title !== "Overfitting");
    byId("advice").hidden = !warning || state === "failed";
    if (warning) byId("advice").replaceChildren(el("strong", {}, `${warning.title}. `), warning.text);
  }

  /** The fastest lap anybody has ever driven on this course. Courses made of many tracks have none. */
  #recordText() {
    const record = this.records?.[this.config.level];
    if (!record) return "";
    const holder = this.catalog.approaches.find((a) => a.id === record.approach).name;
    const time = `${record.lap.toFixed(2)} s`;
    return record.run === this.run ? ` This driver holds the course record: ${time}.` : ` Course record: ${time} by ${holder}.`;
  }

  // ---- Looking back ----

  async #lookBack(index) {
    if (index === null) {
      this.#goLive();
      return;
    }
    this.story.close();
    const evaluation = this.evaluations[index];
    byId("past").hidden = false;
    byId("past-text").textContent = `Test drive after update ${evaluation.update}`;
    this.#showTransport();
    this.#showTexts();
    const request = ++this.pastRequest;
    const replays = await this.#try(() => get(`/api/runs/${this.run}/replays/${evaluation.update}`));
    // While dragging, answers can arrive late. Only the newest one counts, and only if nobody went back to live.
    if (!replays || request !== this.pastRequest) return;
    const { track, unseen } = this.#track();
    this.player.past(replays.filter((r) => r.track === track && r.unseen === unseen));
  }

  #goLive() {
    this.pastRequest += 1;
    this.timeline.live();
    this.player.live();
    byId("past").hidden = true;
    this.#showTransport();
    this.#showTexts();
    this.#colourRoad();
  }

  // ---- The story of one update ----

  async #explain() {
    for (const button of document.querySelectorAll("#explain, #story button")) button.disabled = true;
    const story = await this.#try(() => post("/api/explain"));
    for (const button of document.querySelectorAll("#explain, #story button")) button.disabled = false;
    if (!story) return;
    this.#firstTrack();
    this.story.open(story, this.#approach(), this.catalog.lanes);
    this.#showTransport();
  }

  #closeStory() {
    this.story.close();
    this.#goLive();
  }

  // ---- Numbers ----

  #prepareCharts() {
    const card = () => el("div", { class: "chart-card" });
    this.lapChart = new LineChart(card(), {
      title: "Average lap",
      explanation: "In test drives, only cars that finished.",
      xName: "updates",
      format: (seconds) => `${seconds.toFixed(1)} s`,
    });
    this.charts = this.#approach().metrics.map(({ key, label, explanation }) => ({
      key,
      chart: new LineChart(card(), { title: label, explanation, xName: "updates" }),
    }));
    this.numbers.charts.replaceChildren(this.lapChart.card, ...this.charts.map((c) => c.chart.card));
  }

  #drawNumbers() {
    if (this.tab !== "numbers" || !this.config) return;
    const row = this.history.at(-1);
    const best = Math.min(...this.evaluations.map((e) => e.known.best_lap ?? Infinity));
    const tiles = [
      ["Best lap", lap(Number.isFinite(best) ? best : null)],
      ["Practice steps", number(row?.steps ?? 0)],
      ["Training time", `${Math.round(row?.seconds ?? 0)} s`],
    ];
    this.numbers.tiles.replaceChildren(
      ...tiles.map(([name, value]) => el("div", {}, el("dt", {}, name), el("dd", {}, value))),
    );
    this.numbers.hints.replaceChildren(...this.hints.map(hintView));
    const line = (points) => [{ name: "", colour: "--series-1", points }];
    const laps = this.evaluations.filter((e) => e.known.mean_lap).map((e) => [e.update, e.known.mean_lap]);
    this.lapChart.card.hidden = laps.length < 2;
    this.lapChart.draw(line(laps));
    for (const { key, chart } of this.charts) {
      chart.draw(line(this.history.filter((r) => key in r).map((r) => [r.update, r[key]])));
    }
  }

  // ---- The driver's head ----

  async #askAbout(observation) {
    const isOpen = this.tab === "brain" && !byId("page-train").hidden;
    if (!isOpen || !this.#isReady() || this.isAsking || performance.now() - this.askedAt < QUESTION_PAUSE) return;
    this.isAsking = true;
    this.askedAt = performance.now();
    const inspection = await this.#try(() => post("/api/inspect", { observation }));
    this.isAsking = false;
    if (inspection) this.brain.show(inspection);
  }

  async #colourRoad() {
    if (!byId("story").hidden) return; // the story colours the road itself
    const kind = this.tab === "brain" ? this.brain.map.value : "";
    const { track, unseen } = this.config ? this.#track() : { track: 0, unseen: false };
    if (!kind || !this.#isReady() || track > 0 || unseen) {
      this.view.colourRoad(null);
      this.brain.showScale(...(kind ? ["Only available on the first track."] : []));
      return;
    }
    const map = await this.#try(() => post("/api/policy-map", { speed: 10 }));
    if (!map || !byId("story").hidden || this.tab !== "brain" || this.brain.map.value !== kind) return;
    if (!map[kind]) {
      this.view.colourRoad(null);
      this.brain.showScale("This approach does not estimate future rewards.");
      return;
    }
    const isAmount = kind === "values";
    this.view.colourRoad(map[kind], map.lanes, roadPaint(map[kind], isAmount));
    const ends = { steering: ["right", "left"], throttle: ["brake", "gas"], values: ["little", "much"] }[kind];
    this.brain.showScale(ends[0], el("i", { class: isAmount ? "amount" : "" }), ends[1]);
  }
}

function hintView({ tone, title, text }) {
  const [role, path] = HINT_ICONS[tone];
  const icon = svg(
    "svg",
    { width: 18, height: 18, viewBox: "0 0 16 16", "aria-hidden": "true" },
    svg("circle", { cx: 8, cy: 8, r: 8, fill: `var(${role})` }),
    svg("path", { d: path, stroke: "white", "stroke-width": 2, "stroke-linecap": "round", fill: "none" }),
  );
  return el("div", { class: "hint" }, icon, el("p", {}, el("strong", {}, `${title}. `), text));
}

function levelTable(results) {
  const rows = results.flatMap((r) => [
    [`${r.level}. ${r.name}`, r.known],
    ...(r.unseen ? [["Its unseen tracks", r.unseen]] : []),
  ]);
  const head = ["Level", "Driven", "Finish", "Best lap"];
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
