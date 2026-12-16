/* The learning curve at the bottom. It is also a slider: drag it to see how the driver drove earlier. */

import { el, percent, svg } from "./dom.js";

const HEIGHT = 50;

export class Timeline {
  /** onPick(index) gets the chosen test drive, or null for "live". */
  constructor(box, onPick) {
    this.box = box;
    this.evaluations = [];
    this.isLive = true;
    this.label = el("span", {}, "How much of the lap the driver manages. Drag to look back.");
    this.value = el("span");
    this.slider = el("input", { type: "range", min: 0, step: 1, "aria-label": "Look back at an earlier test drive" });
    this.picture = svg("svg", { preserveAspectRatio: "none", "aria-hidden": "true" });
    box.replaceChildren(
      el("header", {}, this.label, this.value),
      el("div", { class: "plot" }, this.picture, this.slider),
    );
    this.slider.addEventListener("input", () => {
      this.isLive = Number(this.slider.value) === this.evaluations.length - 1;
      this.#draw();
      onPick(this.isLive ? null : Number(this.slider.value));
    });
    new ResizeObserver(() => this.#draw()).observe(box);
  }

  set(evaluations) {
    this.evaluations = evaluations;
    this.box.hidden = evaluations.length < 2;
    this.slider.max = Math.max(0, evaluations.length - 1);
    if (this.isLive) this.slider.value = this.slider.max;
    this.#draw();
  }

  live() {
    this.isLive = true;
    this.slider.value = this.slider.max;
    this.#draw();
  }

  #draw() {
    const count = this.evaluations.length;
    const width = this.picture.clientWidth;
    if (count < 2 || !width) return;
    const x = (i) => (i / (count - 1)) * width;
    const y = (share) => HEIGHT - 3 - share * (HEIGHT - 8);
    const line = (group) => this.evaluations.map((e, i) => `${x(i).toFixed(1)},${y(e[group].progress).toFixed(1)}`);
    const known = line("known").join(" ");
    const at = Number(this.slider.value);
    const chosen = this.evaluations[at];
    this.picture.setAttribute("viewBox", `0 0 ${width} ${HEIGHT}`);
    this.picture.replaceChildren(
      svg("line", { class: "base", x1: 0, x2: width, y1: y(0), y2: y(0) }),
      svg("polygon", { class: "area", points: `0,${y(0)} ${known} ${width},${y(0)}` }),
      ...(chosen.unseen ? [svg("polyline", { class: "curve unseen", points: line("unseen").join(" ") })] : []),
      svg("polyline", { class: "curve", points: known }),
      svg("line", { class: "marker", x1: x(at), x2: x(at), y1: 0, y2: HEIGHT }),
      svg("circle", { cx: x(at), cy: y(chosen.known.progress), r: 5 }),
    );
    const unseen = chosen.unseen ? `, unseen tracks (orange) ${percent(chosen.unseen.progress)}` : "";
    this.value.textContent = `Update ${chosen.update}: ${percent(chosen.known.progress)} of the lap${unseen}`;
  }
}
