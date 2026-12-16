/* The form on the left: which approach, which level, which reward, which settings. */

import { el } from "./dom.js";

export class SetupForm {
  constructor(form, catalog, { onStart, onChoose }) {
    this.form = form;
    this.catalog = catalog;
    this.onChoose = onChoose;
    this.settings = el("details", {});
    this.reward = el("fieldset", {});
    this.seed = el("input", { type: "number", id: "seed", min: 0, max: 2147483647, step: 1, value: 1 });
    this.error = el("p", { class: "error", role: "alert" });
    form.replaceChildren(
      el("button", { class: "primary" }, "Start training"),
      this.error,
      this.#approaches(),
      this.#levels(),
      this.reward,
      this.settings,
      el(
        "div",
        { class: "setting" },
        el("label", { for: "seed" }, "Seed"),
        this.seed,
        el("small", {}, "Start value for all random numbers. The same seed repeats the same training."),
      ),
    );
    form.noValidate = true; // the server checks and explains in full sentences
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      this.error.textContent = "";
      try {
        await onStart(this.config());
      } catch (error) {
        this.error.textContent = error.message;
      }
    });
    this.choose("ppo", 1);
  }

  #pick(group, value, title, text, onlyChecked = false) {
    return el(
      "label",
      { class: "pick" },
      el("input", { type: "radio", name: group, value, onchange: () => this.#changed(group) }),
      title,
      el("small", onlyChecked ? { class: "only-checked" } : {}, text),
    );
  }

  #approaches() {
    const box = el("fieldset", {}, el("legend", {}, "Approach"));
    let family = "";
    for (const approach of this.catalog.approaches) {
      if (approach.family !== family) {
        family = approach.family;
        box.append(el("p", { class: "family" }, family));
      }
      box.append(this.#pick("approach", approach.id, approach.name, approach.tagline, true));
    }
    return box;
  }

  #levels() {
    const picks = this.catalog.levels.map((l) =>
      this.#pick("level", l.number, `${l.number}. ${l.name}`, l.lesson, true),
    );
    return el("fieldset", {}, el("legend", {}, "Level"), ...picks);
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
    this.#showApproach(given);
    this.onChoose(this.approach, this.level);
  }

  #changed(group) {
    if (group === "approach") this.#showApproach();
    this.onChoose(this.approach, this.level);
  }

  #showApproach(given = null) {
    const { settings, uses_reward: usesReward } = this.approach;
    const chosen = given?.reward ?? this.form.elements.reward?.value ?? "progress";
    this.reward.replaceChildren(
      el("legend", {}, "Reward"),
      ...(usesReward
        ? this.catalog.rewards.map((r) => this.#pick("reward", r.id, r.label, r.explanation, true))
        : [el("p", { class: "soft" }, "Not used. This approach does not learn from rewards.")]),
    );
    if (usesReward) this.form.elements.reward.value = chosen;

    this.settings.hidden = settings.length === 0;
    this.settings.replaceChildren(
      el("summary", {}, "Settings (hyperparameters)"),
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
