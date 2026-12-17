/* Content of the side panel: lesson, code, and a look into the driver's head. */

import { get } from "./api.js";
import { el, number, percent } from "./dom.js";
import { drawNetwork } from "./network-view.js";

export function lessonView(approach, hasTitle = true) {
  const list = (tag, items) => el(tag, {}, ...items.map((item) => el("li", {}, item)));
  return el(
    "article",
    { class: "lesson" },
    hasTitle ? el("h2", {}, approach.name) : null,
    el("p", {}, approach.idea),
    el("div", {}, el("h3", {}, "Step by step"), list("ol", approach.steps)),
    el("div", {}, el("h3", {}, "Good at"), el("p", {}, approach.good_at)),
    el("div", {}, el("h3", {}, "Struggles with"), el("p", {}, approach.struggles_with)),
    el("div", {}, el("h3", {}, "Try this"), list("ul", approach.experiments)),
    el(
      "div",
      {},
      el("h3", {}, "Watch in the video"),
      el(
        "ul",
        {},
        ...approach.chapters.map((c) =>
          el("li", {}, el("a", { href: c.url, target: "_blank", rel: "noreferrer" }, `${c.number}. ${c.title}`)),
        ),
      ),
    ),
  );
}

/** The real file that is running, with line numbers. Comments and docstrings are a bit quieter. */
export async function codeView(approach) {
  const { path, code } = await get(`/api/source/${approach.id}`);
  let insideText = false;
  const rows = code.split("\n").map((line, i) => {
    const quotes = line.split('"""').length - 1;
    const quiet = insideText || quotes > 0 || line.trimStart().startsWith("#");
    if (quotes === 1) insideText = !insideText;
    return el(
      "div",
      { class: "row" },
      el("span", { class: "number" }, String(i + 1)),
      el("span", { class: quiet ? "comment" : "" }, line),
    );
  });
  return [el("p", { class: "soft" }, path), el("div", { class: "code", tabindex: "0" }, ...rows)];
}

/** A bar between `low` and `high` that starts at zero. */
function gauge(label, value, low, high, chosen = false) {
  const place = (v) => Math.min(1, Math.max(0, (v - low) / (high - low || 1)));
  const [zero, end] = [place(0), place(value)];
  return el(
    "div",
    { class: chosen ? "gauge chosen" : "gauge" },
    el("span", {}, label),
    el(
      "span",
      { class: "rail" },
      el("span", {
        class: "fill",
        "--from": percent(Math.min(zero, end)),
        "--size": `${Math.abs(end - zero) * 100}%`,
        "--fill": value < 0 ? "var(--diverging-low)" : "var(--diverging-high)",
      }),
    ),
    el("output", {}, number(value)),
  );
}

export class BrainView {
  /** onMap(kind) is called when somebody wants the road coloured: "", "steering", "throttle" or "values". */
  constructor(box, sensorNames, onMap) {
    this.sensorNames = sensorNames;
    this.canvas = el("canvas", { class: "network", role: "img", "aria-label": "Neural network of the driver" });
    this.text = el("div", { class: "stack" });
    this.map = el(
      "select",
      { id: "map", onchange: () => onMap(this.map.value) },
      ...[
        ["", "nothing"],
        ["steering", "steering"],
        ["throttle", "gas and brake"],
        ["values", "expected reward"],
      ].map(([value, name]) => el("option", { value }, name)),
    );
    this.scale = el("div", { class: "scale", hidden: true });
    this.networkNote = el(
      "p",
      { class: "soft" },
      "Each line carries a signal from one neuron to the next. Blue pushes up, red pushes down.",
    );
    box.replaceChildren(
      el(
        "div",
        {},
        el("h2", {}, "What the orange car is thinking"),
        el("p", { class: "soft" }, "Its beams are the nine distances it sees. Click another car to follow it."),
      ),
      this.text,
      this.networkNote,
      this.canvas,
      el(
        "div",
        { class: "stack" },
        el("label", {}, "Colour the road by ", this.map),
        el("p", { class: "soft" }, "Shows what the driver would do at every spot, at 10 m/s along the road."),
        this.scale,
      ),
    );
    this.#showNetwork(false);
  }

  #showNetwork(isVisible) {
    this.canvas.hidden = this.networkNote.hidden = !isVisible;
  }

  showScale(...content) {
    this.scale.hidden = content.length === 0;
    this.scale.replaceChildren(...content);
  }

  show(inspection) {
    const { action, explanation, options, options_title: title, layers, weights, links } = inspection;
    const values = options.map((o) => o.value);
    const [low, high] = [Math.min(0, ...values), Math.max(0, ...values)];
    this.text.replaceChildren(
      el("div", { class: "gauges" }, gauge("Right / left", action[0], -1, 1), gauge("Brake / gas", action[1], -1, 1)),
      el("div", {}, ...explanation.map((line) => el("p", {}, line))),
      ...(options.length
        ? [
            el("h3", {}, title),
            el("div", { class: "gauges" }, ...options.map((o) => gauge(o.label, o.value, low, high, o.chosen))),
          ]
        : []),
    );
    this.#showNetwork(layers.length > 0);
    if (layers.length) drawNetwork(this.canvas, layers, weights, links, this.sensorNames);
  }
}
