/* The training camp: choose several approaches and give all of them the same training, one after the other. */

import { get, post } from "./api.js";
import { el, lap, percent } from "./dom.js";

const FAVOURITES = ["evolution", "neat", "ppo", "sac"];
const ALL_COURSES = 8;
const PAUSE = 1000; // ms between two questions about the progress
const BUDGETS = [
  ["Same time", "minutes", [1, 2, 5, 10, 30], (n) => `${n} ${n === 1 ? "minute" : "minutes"} each`],
  ["Same driving", "steps", [500_000, 1_000_000, 3_000_000, 10_000_000], (n) => `${n / 1e6} million steps each`],
];
const STATES = { waiting: "waiting", training: "training", done: "done", stopped: "stopped", failed: "failed: the numbers exploded" };

export class CampView {
  /** onDone(runs) is called with the names of the new runs when a camp has ended. */
  constructor(catalog, onDone) {
    Object.assign(this, { catalog, onDone });
    this.pupils = catalog.approaches.map((a) =>
      el("input", { type: "checkbox", value: a.id, checked: FAVOURITES.includes(a.id) }),
    );
    const option = (value, name, selected = false) => el("option", { value, selected }, name);
    this.level = el("select", {}, ...catalog.levels.map((l) => option(l.number, l.name, l.number === ALL_COURSES)));
    this.reward = el("select", {}, ...catalog.rewards.map((r) => option(r.id, r.label)));
    this.budget = el(
      "select",
      {},
      ...BUDGETS.map(([label, kind, sizes, name]) =>
        el("optgroup", { label }, ...sizes.map((n) => option(`${kind}-${n}`, name(n), kind === "minutes" && n === 2))),
      ),
    );
    this.memory = el("input", { type: "checkbox" });
    this.start = el("button", { type: "button", class: "strong", onclick: () => this.#start() }, "Train them all");
    this.stop = el("button", { type: "button", hidden: true, onclick: () => this.#stop() }, "Stop");
    this.message = el("p", { class: "soft", role: "status" });
    this.list = el("ul", { class: "pupils" });
    this.box = el(
      "section",
      { class: "stack" },
      el(
        "div",
        {},
        el("h2", {}, "1. Prepare drivers with the same training"),
        el("p", { class: "soft" }, "Same course, same goal, same budget. They train one after the other, so nobody slows down somebody else."),
      ),
      el(
        "div",
        { class: "race-options" },
        ...catalog.approaches.map((a, i) => el("label", {}, this.pupils[i], ` ${a.name}`)),
      ),
      el(
        "div",
        { class: "race-options" },
        el("label", {}, "Course ", this.level),
        el("label", {}, "Goal ", this.reward),
        el("label", {}, "Budget ", this.budget),
        el("label", {}, this.memory, " Looks back half a second, where possible"),
        this.start,
        this.stop,
      ),
      this.message,
      this.list,
    );
    this.#follow(); // a camp may be running already, for example after reloading the page
  }

  async #start() {
    const [kind, size] = this.budget.value.split("-");
    this.message.textContent = "";
    try {
      await post("/api/camp", {
        approaches: this.pupils.filter((box) => box.checked).map((box) => box.value),
        level: Number(this.level.value),
        reward: this.reward.value,
        looks_back: this.memory.checked ? 1 : 0,
        [kind]: Number(size),
      });
      this.#follow();
    } catch (error) {
      this.message.textContent = error.message;
    }
  }

  async #stop() {
    this.stop.disabled = true;
    await post("/api/camp/stop").catch((error) => (this.message.textContent = error.message));
    this.stop.disabled = false;
  }

  async #follow() {
    const { running, pupils } = await get("/api/camp").catch(() => ({ running: false, pupils: [] }));
    this.start.disabled = running;
    this.stop.hidden = !running;
    this.list.replaceChildren(...pupils.map((pupil) => this.#line(pupil)));
    if (running) {
      this.wasRunning = true;
      setTimeout(() => this.#follow(), PAUSE);
    } else if (this.wasRunning) {
      this.wasRunning = false;
      this.onDone(pupils.filter((p) => p.best).map((p) => p.run));
    }
  }

  #line({ approach, state, share, best }) {
    const { name } = this.catalog.approaches.find((a) => a.id === approach);
    const result = best ? `${percent(best.known.finished)} finish, ${lap(best.known.mean_lap)} per lap` : "";
    return el(
      "li",
      {},
      el("strong", {}, name),
      el("progress", { max: 1, value: share, "aria-label": `Training of ${name}` }),
      el("span", {}, state === "training" ? percent(share) : STATES[state]),
      el("span", { class: "soft" }, result),
    );
  }
}
