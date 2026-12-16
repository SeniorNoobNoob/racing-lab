/* The result of k-means and PCA: the same points once in "PCA space" and once on the track. */

import { colour, el, percent } from "./dom.js";

const GROUP_COLOURS = ["--series-1", "--series-2", "--series-3"];

function scatter(points, group, outlines = []) {
  const canvas = el("canvas", { role: "img" });
  canvas.style.height = "230px";
  // The canvas has no size before it is on the page.
  requestAnimationFrame(() => {
    const ratio = window.devicePixelRatio || 1;
    const [width, height] = [canvas.clientWidth, canvas.clientHeight];
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const pen = canvas.getContext("2d");
    pen.scale(ratio, ratio);
    const all = [...points, ...outlines.flat()];
    const [xs, ys] = [all.map((p) => p[0]), all.map((p) => p[1])];
    const [left, right, low, high] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const scale = Math.min((width - 16) / (right - left || 1), (height - 16) / (high - low || 1));
    const x = (v) => width / 2 + (v - (left + right) / 2) * scale;
    const y = (v) => height / 2 - (v - (low + high) / 2) * scale;
    pen.strokeStyle = colour("--road-edge");
    for (const outline of outlines) {
      pen.beginPath();
      outline.forEach((p) => pen.lineTo(x(p[0]), y(p[1])));
      pen.closePath();
      pen.stroke();
    }
    points.forEach((p, i) => {
      pen.beginPath();
      pen.arc(x(p[0]), y(p[1]), 3, 0, 2 * Math.PI);
      pen.fillStyle = colour(GROUP_COLOURS[group[i]]);
      pen.globalAlpha = 0.75;
      pen.fill();
    });
  });
  return canvas;
}

export function situationsView(data, level) {
  const track = level.tracks[0];
  const kept = percent(data.explained[0] + data.explained[1]);
  return el(
    "div",
    { class: "two" },
    el("div", {}, el("h3", {}, "Similar moments lie close together"), scatter(data.points, data.group)),
    el("div", {}, el("h3", {}, "The same moments on the track"), scatter(data.positions, data.group, [track.left, track.right])),
    el(
      "div",
      { class: "table-wrap whole-row" },
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, ...["Group", "Share", "Speed", "Ahead", "Left", "Right"].map((h) => el("th", { scope: "col" }, h)))),
        el(
          "tbody",
          {},
          ...data.groups.map((g, i) =>
            el(
              "tr",
              {},
              el("td", {}, el("i", { class: "key", "--key": `var(${GROUP_COLOURS[i]})` }), String(i + 1)),
              el("td", {}, percent(g.share)),
              el("td", {}, `${g.speed} m/s`),
              el("td", {}, `${g.ahead} m`),
              el("td", {}, `${g.left} m`),
              el("td", {}, `${g.right} m`),
            ),
          ),
        ),
      ),
    ),
    el("p", { class: "soft" }, `The flat picture keeps ${kept} of the differences between the moments. Can you name the groups?`),
  );
}
