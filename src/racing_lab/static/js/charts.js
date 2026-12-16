/* Line chart as SVG with axes, a crosshair and a tooltip. One y-axis, always. */

import { el, number, svg } from "./dom.js";

const HEIGHT = 150;
const SPACE = { left: 46, right: 12, top: 8, bottom: 22 };
const MAX_POINTS = 400; // more points than pixels only cost time

function thin(points) {
  if (points.length <= MAX_POINTS) return points;
  const every = points.length / MAX_POINTS;
  return Array.from({ length: MAX_POINTS }, (_, i) => points[Math.floor((i + 1) * every) - 1]);
}

function limits(values) {
  let [low, high] = [Infinity, -Infinity];
  for (const value of values) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  if (low === high) return [low - 0.5, high + 0.5];
  return [low, high];
}

/**
 * A card with title, newest value, explanation and chart.
 * draw(series): [{ name, colour, points: [[x, y], ...] }], colour as a role such as "--series-1".
 */
export class LineChart {
  constructor(card, { title, explanation, xName, format = number, range = null, onPick = null, height = HEIGHT }) {
    Object.assign(this, { card, title, xName, format, range, onPick, height });
    this.newest = el("output");
    this.legend = el("div", { class: "legend" });
    this.picture = svg("svg", { class: onPick ? "chart pickable" : "chart", height, role: "img", "aria-label": title });
    this.tip = el("div", { class: "tip", hidden: true });
    card.replaceChildren(
      el("div", { class: "chart-head" }, el("h3", {}, title), this.newest),
      el("p", {}, explanation),
      this.legend,
      this.picture,
      this.tip,
    );
    this.series = [];
    this.waiting = false;
    this.picture.addEventListener("pointermove", (event) => this.#hover(event));
    this.picture.addEventListener("pointerleave", () => this.#leave());
    this.picture.addEventListener("click", (event) => this.#pick(event));
    new ResizeObserver(() => this.#later()).observe(card);
  }

  draw(series) {
    this.series = series.filter((s) => s.points.length).map((s) => ({ ...s, points: thin(s.points) }));
    this.#later();
  }

  /** Training can send many updates per second; draw at most once per screen refresh. */
  #later() {
    if (this.waiting) return;
    this.waiting = true;
    requestAnimationFrame(() => {
      this.waiting = false;
      this.#paint();
    });
  }

  #paint() {
    const width = this.picture.clientWidth;
    if (!width) return;
    const all = this.series.flatMap((s) => s.points);
    this.picture.replaceChildren();
    this.newest.textContent = this.series.length === 1 ? this.format(this.series[0].points.at(-1)[1]) : "";
    this.legend.replaceChildren(
      ...(this.series.length > 1
        ? this.series.map((s) =>
            el(
              "span",
              {},
              el("i", { class: "key", "--key": `var(${s.colour})` }),
              `${s.name}: ${this.format(s.points.at(-1)[1])}`,
            ),
          )
        : []),
    );
    if (!all.length) return;

    const [left, right] = limits(all.map((p) => p[0]));
    const [low, high] = this.range ?? limits(all.map((p) => p[1]));
    this.x = (value) => SPACE.left + ((value - left) / (right - left)) * (width - SPACE.left - SPACE.right);
    this.y = (value) => this.height - SPACE.bottom - ((value - low) / (high - low)) * (this.height - SPACE.top - SPACE.bottom);

    for (const share of [0, 0.5, 1]) {
      const value = low + share * (high - low);
      this.picture.append(
        svg("line", { class: "grid", x1: SPACE.left, x2: width - SPACE.right, y1: this.y(value), y2: this.y(value) }),
        svg("text", { x: SPACE.left - 6, y: this.y(value) + 4, "text-anchor": "end" }, this.format(value)),
      );
    }
    this.picture.append(
      svg("text", { x: SPACE.left, y: this.height - 5 }, number(left)),
      svg("text", { x: width - SPACE.right, y: this.height - 5, "text-anchor": "end" }, `${number(right)} ${this.xName}`),
    );
    for (const s of this.series) {
      const points = s.points.map(([x, y]) => `${this.x(x).toFixed(1)},${this.y(y).toFixed(1)}`).join(" ");
      this.picture.append(svg("polyline", { class: "series", points, stroke: `var(${s.colour})` }));
    }
    this.cross = svg("g", { visibility: "hidden" });
    this.picture.append(this.cross);
  }

  #nearest(event, points) {
    const x = event.clientX - this.picture.getBoundingClientRect().left;
    return points.reduce((best, p) => (Math.abs(this.x(p[0]) - x) < Math.abs(this.x(best[0]) - x) ? p : best));
  }

  #hover(event) {
    if (!this.series.length || !this.cross) return;
    const hits = this.series.map((s) => ({ ...s, hit: this.#nearest(event, s.points) }));
    const x = this.x(hits[0].hit[0]);
    this.cross.replaceChildren(
      svg("line", { class: "cross", x1: x, x2: x, y1: SPACE.top, y2: this.height - SPACE.bottom }),
      ...hits.map((s) => svg("circle", { cx: this.x(s.hit[0]), cy: this.y(s.hit[1]), r: 4, fill: `var(${s.colour})` })),
    );
    this.cross.setAttribute("visibility", "visible");
    this.tip.replaceChildren(
      el("div", {}, `${number(hits[0].hit[0])} ${this.xName}`),
      ...hits.map((s) => el("div", {}, `${hits.length > 1 ? `${s.name}: ` : ""}${this.format(s.hit[1])}`)),
    );
    this.tip.hidden = false;
    const free = this.card.clientWidth - this.tip.offsetWidth - 14;
    this.tip.style.setProperty("--x", `${Math.max(6, Math.min(free, x + 24))}px`);
  }

  #leave() {
    this.tip.hidden = true;
    this.cross?.setAttribute("visibility", "hidden");
  }

  #pick(event) {
    if (this.onPick && this.series.length) this.onPick(this.#nearest(event, this.series[0].points));
  }
}
