/* The right side: lesson, code, and a look at the current decision. */

import { get } from "./api.js";
import { el, number, percent } from "./dom.js";
import { drawNetwork } from "./network-view.js";

export function lessonView(approach) {
  const list = (tag, items) => el(tag, {}, ...items.map((item) => el("li", {}, item)));
  return el(
    "article",
    { class: "lesson" },
    el("div", {}, el("p", { class: "soft" }, approach.family), el("h2", {}, approach.name)),
    el("p", {}, approach.idea),
    el("div", {}, el("h3", {}, "Step by step"), list("ol", approach.steps)),
    el("p", {}, el("strong", {}, "Good at: "), approach.good_at),
    el("p", {}, el("strong", {}, "Struggles with: "), approach.struggles_with),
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

/** A bar between `low` and `high` that starts at zero (or at `low` if zero is outside). */
function gauge(label, value, low, high, chosen = false) {
  const place = (v) => Math.min(1, Math.max(0, (v - low) / (high - low || 1)));
  const [zero, end] = [place(Math.max(low, Math.min(high, 0))), place(value)];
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

export class DecisionView {
  constructor(box, sensorNames) {
    this.sensorNames = sensorNames;
    this.canvas = el("canvas", { height: 330, role: "img", "aria-label": "Neural network of the driver" });
    this.canvas.style.height = "330px";
    this.text = el("div", { class: "lesson" });
    this.note = el("p", { class: "soft" }, "Start a training. Then this shows what the driver is thinking.");
    box.replaceChildren(this.note, this.text, this.canvas);
    this.canvas.hidden = true;
  }

  show(inspection) {
    const { action, explanation, options, options_title: title, layers, weights } = inspection;
    this.note.textContent =
      "The newest version of the driver, asked about the test drive's current moment. Blue is positive, red is negative.";
    const values = options.map((o) => o.value);
    const [low, high] = [Math.min(0, ...values), Math.max(0, ...values)];
    this.text.replaceChildren(
      el("div", { class: "options" }, gauge("Right / left", action[0], -1, 1), gauge("Brake / gas", action[1], -1, 1)),
      ...explanation.map((line) => el("p", {}, line)),
      ...(options.length
        ? [
            el("h3", {}, title),
            el("div", { class: "options" }, ...options.map((o) => gauge(o.label, o.value, low, high, o.chosen))),
          ]
        : []),
    );
    this.canvas.hidden = layers.length === 0;
    if (layers.length) drawNetwork(this.canvas, layers, weights, this.sensorNames);
  }
}
