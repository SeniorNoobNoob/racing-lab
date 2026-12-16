/* The sentence at the top: "Teach … to drive …". The choices open below the words. */

import { el, svg } from "./dom.js";

const GOAL = {
  "No learning": "No learning",
  "Learning from a teacher": "Copy a teacher",
  "Trial and error": "Trial and error",
};

/** A button that opens a floating box right below itself. */
function opener(id, text, width, ...content) {
  const button = el("button", { type: "button", class: "choice", popovertarget: id }, text);
  const box = el("div", { id, popover: "auto", "--width": `${width}px` }, ...content);
  box.addEventListener("beforetoggle", (event) => {
    if (event.newState !== "open") return;
    const place = button.getBoundingClientRect();
    const left = Math.max(16, Math.min(place.left, window.innerWidth - width - 16));
    box.style.setProperty("--left", `${left}px`);
    box.style.setProperty("--top", `${place.bottom + 8}px`);
  });
  return [button, box];
}

/** A small drawing of a level's track. */
function thumbnail({ tracks, obstacles }) {
  const points = tracks[0].centre;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => -p[1]);
  const [left, top] = [Math.min(...xs) - 8, Math.min(...ys) - 8];
  const size = [Math.max(...xs) + 8 - left, Math.max(...ys) + 8 - top];
  return svg(
    "svg",
    { viewBox: `${left} ${top} ${size.join(" ")}`, "aria-hidden": "true" },
    svg("path", { d: `M${points.map(([x, y]) => `${x} ${-y}`).join("L")}Z` }),
    ...obstacles.map(({ base, normal, side }) =>
      svg("circle", { cx: base[0] + side * normal[0], cy: -(base[1] + side * normal[1]), r: 2.6 }),
    ),
  );
}

export class SetupForm {
  constructor(form, catalog, { onStart, onChoose }) {
    this.form = form;
    this.catalog = catalog;
    this.onChoose = onChoose;
    this.reward = el("fieldset");
    this.settings = el("fieldset");
    this.seed = el("input", { type: "number", id: "seed", min: 0, max: 2147483647, step: 1, value: 1 });
    this.error = el("p", { class: "error", role: "alert" });
    this.startButton = el("button", { class: "go" }, "Start");

    const [approachButton, approachBox] = opener("choose-approach", "", 780, this.#approaches());
    const [levelButton, levelBox] = opener("choose-level", "", 660, this.#levels());
    const [optionsButton, optionsBox] = opener(
      "choose-options",
      "Options",
      440,
      el(
        "div",
        { class: "options" },
        this.reward,
        this.settings,
        el(
          "div",
          { class: "setting" },
          el("label", { for: "seed" }, "Seed"),
          this.seed,
          el("small", {}, "Start value for all random numbers. The same seed repeats the same training."),
        ),
      ),
    );
    optionsButton.classList.remove("choice");
    Object.assign(this, { approachButton, levelButton, boxes: [approachBox, levelBox, optionsBox] });
    form.replaceChildren(
      el("span", {}, "Teach"),
      approachButton,
      el("span", {}, "to drive"),
      levelButton,
      this.startButton,
      optionsButton,
      this.error,
      ...this.boxes,
    );
    form.noValidate = true; // the server checks and explains in full sentences
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      this.boxes.forEach((box) => box.hidePopover());
      this.error.textContent = "";
      try {
        await onStart(this.config());
      } catch (error) {
        this.error.textContent = error.message;
      }
    });
    this.choose("ppo", 2);
  }

  #pick(group, value, title, text, picture = null) {
    const input = el("input", { type: "radio", name: group, value });
    const pick = el("label", { class: "pick" }, input, picture, el("strong", {}, title), el("small", {}, text));
    input.addEventListener("change", () => this.#changed(group));
    // A click is a decision, so the box closes. Arrow keys only browse, so it stays open.
    pick.addEventListener("click", (event) => {
      if (event.detail > 0 && group !== "reward") input.closest("[popover]").hidePopover();
    });
    return pick;
  }

  #approaches() {
    const families = Object.entries(GOAL).map(([family, title]) =>
      el(
        "fieldset",
        {},
        el("h3", {}, title),
        ...this.catalog.approaches
          .filter((a) => a.family === family)
          .map((a) => this.#pick("approach", a.id, a.name, a.tagline)),
      ),
    );
    return el("div", { class: "families" }, ...families);
  }

  #levels() {
    const picks = this.catalog.levels.map((l) =>
      this.#pick("level", l.number, `${l.number}. ${l.name}`, l.lesson, thumbnail(l)),
    );
    return el("div", { class: "levels" }, ...picks);
  }

  get approach() {
    return this.catalog.approaches.find((a) => a.id === this.form.elements.approach.value);
  }

  get level() {
    return this.catalog.levels.find((l) => l.number === Number(this.form.elements.level.value));
  }

  /** Select an approach and a level and show their default settings, or the given ones. */
  choose(approach, level, given = null) {
    this.form.elements.approach.value = approach;
    this.form.elements.level.value = String(level);
    if (given) this.seed.value = given.seed;
    this.#showApproach(given);
    this.#showChoice();
  }

  #changed(group) {
    if (group === "approach") this.#showApproach();
    if (group !== "reward") this.#showChoice();
  }

  #showChoice() {
    this.approachButton.textContent = this.approach.name;
    this.levelButton.textContent = this.level.name;
    this.onChoose(this.approach, this.level);
  }

  #showApproach(given = null) {
    const { settings, uses_reward: usesReward } = this.approach;
    const chosen = given?.reward ?? this.form.elements.reward?.value ?? "progress";
    this.reward.hidden = !usesReward;
    this.reward.replaceChildren(
      el("legend", {}, "What earns points"),
      ...(usesReward ? this.catalog.rewards.map((r) => this.#pick("reward", r.id, r.label, r.explanation)) : []),
    );
    if (usesReward) this.form.elements.reward.value = chosen;

    this.settings.hidden = settings.length === 0;
    this.settings.replaceChildren(
      el("legend", {}, "Settings (hyperparameters)"),
      ...settings.map((s) =>
        el(
          "div",
          { class: "setting" },
          el("label", { for: `set-${s.key}` }, s.label),
          el("input", {
            type: "number",
            id: `set-${s.key}`,
            min: s.minimum,
            max: s.maximum,
            step: s.whole ? 1 : "any",
            value: given?.settings[s.key] ?? s.default,
          }),
          el("small", {}, `${s.explanation} (${s.minimum} to ${s.maximum})`),
        ),
      ),
    );
  }

  config() {
    const settings = {};
    for (const { key, label } of this.approach.settings) {
      const value = this.form.querySelector(`#set-${key}`).valueAsNumber;
      if (Number.isNaN(value)) throw new Error(`${label} needs a number.`);
      settings[key] = value;
    }
    return {
      approach: this.approach.id,
      level: this.level.number,
      reward: this.approach.uses_reward ? this.form.elements.reward.value : "progress",
      seed: this.seed.valueAsNumber,
      settings,
    };
  }
}
