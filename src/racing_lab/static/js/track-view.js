/* Draws a track from above into a container. Two layers: the road is painted rarely, the cars on every frame. */

import { el } from "./dom.js";

const ROLES = [
  "road", "road-edge", "kerb", "car", "car-followed", "on-road", "wreck", "ink", "ink-soft",
  "map-low", "map-middle", "map-high", "map-faint", "map-strong", "series-1", "series-2", "series-3", "series-4", "series-5", "series-6", "series-7", "series-8", "series-9", "series-10", "series-11", "series-12",
];
const KERB_RADIUS = 20; // metres; tighter bends get a red and white kerb

/* Reading CSS variables is slow, so the colours are read once and again when the colour scheme changes. */
export const palette = {};
const readPalette = () => {
  const style = getComputedStyle(document.documentElement);
  for (const role of ROLES) palette[role] = style.getPropertyValue(`--${role}`).trim();
};
readPalette();
const darkMode = matchMedia("(prefers-color-scheme: dark)");
darkMode.addEventListener("change", readPalette);

/** Mix two "#rrggbb" colours. share 0 gives the first one, 1 the second one. */
function mix(from, to, share) {
  const part = (hex, i) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  const mixed = [0, 1, 2].map((i) => Math.round(part(from, i) + (part(to, i) - part(from, i)) * share));
  return `rgb(${mixed.join(" ")})`;
}

/** Colour on asphalt for a value from -1 to 1: one hue per direction, neutral in the middle. */
export function twoSided(value) {
  return mix(palette["map-middle"], palette[value < 0 ? "map-low" : "map-high"], Math.min(1, Math.abs(value)));
}

/** Colour on asphalt for a value from 0 to 1: one hue, faint to strong. */
export function amount(value) {
  return mix(palette["map-faint"], palette["map-strong"], Math.min(1, Math.max(0, value)));
}

/** A round closed line through all points: curves from middle to middle, with the points as handles. */
function smooth(points) {
  const path = new Path2D();
  const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  path.moveTo(...middle(points.at(-1), points[0]));
  points.forEach((point, i) => path.quadraticCurveTo(...point, ...middle(point, points[(i + 1) % points.length])));
  path.closePath();
  return path;
}

export class TrackView {
  /** `space` is the free room in pixels around the track: [top, right, bottom, left]. */
  constructor(box, { carRadius, obstacleRadius }, space = [24, 24, 24, 24]) {
    this.box = box;
    this.space = space;
    this.carRadius = carRadius;
    this.obstacleRadius = obstacleRadius;
    this.track = null;
    this.map = null;
    this.ground = el("canvas", { "aria-hidden": "true" });
    this.canvas = el("canvas", { role: "img", "aria-label": "Cars on the track" });
    this.pen = this.canvas.getContext("2d");
    box.replaceChildren(this.ground, this.canvas);
    new ResizeObserver(() => this.#resize()).observe(box);
    darkMode.addEventListener("change", () => this.#paintGround());
  }

  show(track) {
    this.track = track;
    this.map = null;
    this.outline = { left: smooth(track.left), right: smooth(track.right) };
    this.#resize();
  }

  /** Paint values onto the road, or remove them with null. `lanes` values per station, from right to left. */
  colourRoad(values, lanes = 0, paint = null) {
    this.map = values && { values, lanes, paint };
    this.#paintGround();
  }

  /** Change the free room around the track, for example when a box opens below it. */
  setSpace(space) {
    this.space = space;
    this.#resize();
  }

  #resize() {
    const ratio = window.devicePixelRatio || 1;
    const [width, height] = [this.box.clientWidth, this.box.clientHeight];
    for (const canvas of [this.ground, this.canvas]) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    if (!this.track || !width) return;
    const points = [...this.track.left, ...this.track.right];
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    const [left, right, bottom, top] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const [above, beside, below, before] = this.space;
    const scale = Math.max(
      1,
      Math.min((width - before - beside) / (right - left), (height - above - below) / (top - bottom)),
    );
    this.zoom = scale * ratio;
    const x = (before + (width - before - beside) / 2) * ratio - ((left + right) / 2) * this.zoom;
    const y = (above + (height - above - below) / 2) * ratio + ((bottom + top) / 2) * this.zoom;
    // After this, everything is drawn in metres with y pointing up.
    this.transform = [this.zoom, 0, 0, -this.zoom, x, y];
    this.#paintGround();
  }

  /** Which spot of the world, in metres, is under the mouse? */
  locate(event) {
    const ratio = window.devicePixelRatio || 1;
    const box = this.canvas.getBoundingClientRect();
    const [, , , , x, y] = this.transform;
    return [((event.clientX - box.left) * ratio - x) / this.zoom, -((event.clientY - box.top) * ratio - y) / this.zoom];
  }

  #paintGround() {
    if (!this.transform) return;
    const pen = this.ground.getContext("2d");
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, this.ground.width, this.ground.height);
    pen.setTransform(...this.transform);
    const { left, right } = this.outline;
    const road = new Path2D(left);
    road.addPath(right);
    pen.fillStyle = palette.road;
    pen.fill(road, "evenodd");
    if (this.map) this.#paintMap(pen);
    pen.strokeStyle = palette["road-edge"];
    pen.lineWidth = 0.35;
    pen.stroke(left);
    pen.stroke(right);
    this.#paintKerbs(pen);
    this.#paintStartLine(pen);
  }

  #paintMap(pen) {
    const { values, lanes, paint } = this.map;
    const { left, right } = this.track;
    const spot = (station, share) => {
      const [l, r] = [left[station % left.length], right[station % right.length]];
      return [r[0] + (l[0] - r[0]) * share, r[1] + (l[1] - r[1]) * share];
    };
    // Fields between the measured spots get values in between, so the colours flow instead of forming blocks.
    const at = (station, lane) => {
      const row = Math.floor(lane);
      const share = lane - row;
      const value = (r) => values[(station % left.length) * lanes + Math.min(lanes - 1, r)];
      return value(row) * (1 - share) + value(row + 1) * share;
    };
    const fields = lanes * 4;
    for (let station = 0; station < left.length; station++) {
      for (let field = 0; field < fields; field++) {
        const [low, high] = [field / fields, (field + 1) / fields];
        const lane = ((field + 0.5) / fields) * (lanes - 1);
        const next = (station + 1) % left.length;
        const ends = [at(station, lane), at(next, lane)].map(paint);
        const [from, to] = [spot(station, (low + high) / 2), spot(next, (low + high) / 2)];
        const flow = pen.createLinearGradient(...from, ...to);
        flow.addColorStop(0, ends[0]);
        flow.addColorStop(1, ends[1]);
        pen.beginPath();
        pen.moveTo(...spot(station, low));
        pen.lineTo(...spot(station + 1, low));
        pen.lineTo(...spot(station + 1, high));
        pen.lineTo(...spot(station, high));
        pen.closePath();
        pen.fillStyle = pen.strokeStyle = flow;
        pen.lineWidth = 0.08; // closes the hairline gaps between the fields
        pen.fill();
        pen.stroke();
      }
    }
  }

  /** Red and white stones on the inside of tight bends. */
  #paintKerbs(pen) {
    const { centre, left, right } = this.track;
    const count = centre.length;
    const direction = (i) => {
      const [a, b] = [centre[i % count], centre[(i + 1) % count]];
      return [Math.atan2(b[1] - a[1], b[0] - a[0]), Math.hypot(b[0] - a[0], b[1] - a[1])];
    };
    pen.lineWidth = 0.9;
    for (let i = 0; i < count; i++) {
      const [before] = direction(i + count - 1);
      const [after, length] = direction(i);
      const turn = Math.atan2(Math.sin(after - before), Math.cos(after - before));
      if (Math.abs(turn) < length / KERB_RADIUS) continue;
      const side = turn > 0 ? left : right;
      const [from, to] = [side[i], side[(i + 1) % count]];
      const half = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
      for (const [a, b, role] of [[from, half, "kerb"], [half, to, "on-road"]]) {
        pen.beginPath();
        pen.moveTo(...a);
        pen.lineTo(...b);
        pen.strokeStyle = palette[role];
        pen.stroke();
      }
    }
  }

  #paintStartLine(pen) {
    const [a, b] = [this.track.left[0], this.track.right[0]];
    pen.beginPath();
    pen.moveTo(...a);
    pen.lineTo(...b);
    pen.strokeStyle = palette["on-road"];
    pen.lineWidth = 1;
    pen.stroke();
  }

  /** Clear the car layer. `seconds` is the race clock that moves the obstacles. Returns false if not ready. */
  begin(seconds = 0) {
    if (!this.transform) return false;
    const { pen, canvas } = this;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, canvas.width, canvas.height);
    pen.setTransform(...this.transform);
    for (const { base, normal, side, sway, period } of this.track.obstacles) {
      const offset = side + sway * Math.sin((seconds * 2 * Math.PI) / period);
      this.dot(base[0] + offset * normal[0], base[1] + offset * normal[1], this.obstacleRadius, palette.kerb);
      this.dot(base[0] + offset * normal[0], base[1] + offset * normal[1], this.obstacleRadius * 0.5, palette["on-road"]);
    }
    return true;
  }

  dot(x, y, radius, fill) {
    this.pen.beginPath();
    this.pen.arc(x, y, radius, 0, 2 * Math.PI);
    this.pen.fillStyle = fill;
    this.pen.fill();
  }

  /** A small racing car seen from above. */
  car([x, y, heading], fill, { opacity = 1, label = "" } = {}) {
    const { pen } = this;
    const r = this.carRadius;
    pen.save();
    pen.globalAlpha = opacity;
    pen.translate(x, y);
    pen.save();
    pen.rotate(heading);
    pen.fillStyle = "#16191c";
    for (const wheel of [-1.15, 0.65]) {
      pen.fillRect(wheel * r, -r, 0.65 * r, 0.4 * r);
      pen.fillRect(wheel * r, 0.6 * r, 0.65 * r, 0.4 * r);
    }
    pen.beginPath();
    pen.roundRect(-1.5 * r, -0.62 * r, 3.2 * r, 1.24 * r, [0.3 * r, 0.6 * r, 0.6 * r, 0.3 * r]);
    pen.fillStyle = fill;
    pen.fill();
    pen.beginPath();
    pen.ellipse(-0.1 * r, 0, 0.5 * r, 0.34 * r, 0, 0, 2 * Math.PI);
    pen.fillStyle = "#16191c";
    pen.fill();
    pen.restore();
    if (label) this.#write(label, 1.8 * r, 1.4 * r);
    pen.restore();
  }

  #write(text, x, y) {
    const { pen } = this;
    pen.scale(1, -1); // y points up here, so text would be upside down
    pen.font = "700 3px system-ui";
    pen.lineWidth = 0.7;
    pen.lineJoin = "round";
    pen.strokeStyle = palette.road;
    pen.strokeText(text, x, -y);
    pen.fillStyle = palette["on-road"];
    pen.fillText(text, x, -y);
  }

  /** A short text next to a spot on the track. */
  note(text, x, y, opacity = 1) {
    this.pen.save();
    this.pen.globalAlpha = opacity;
    this.pen.translate(x, y);
    this.#write(text, 2, 2);
    this.pen.restore();
  }

  cross(x, y, size, opacity) {
    const { pen } = this;
    pen.save();
    pen.globalAlpha = opacity;
    pen.strokeStyle = palette.wreck;
    pen.lineWidth = size / 3;
    pen.lineCap = "round";
    pen.beginPath();
    pen.moveTo(x - size, y - size);
    pen.lineTo(x + size, y + size);
    pen.moveTo(x - size, y + size);
    pen.lineTo(x + size, y - size);
    pen.stroke();
    pen.restore();
  }

  line(points, stroke, { width = 0.5, opacity = 1 } = {}) {
    if (points.length < 2) return;
    const { pen } = this;
    pen.save();
    pen.globalAlpha = opacity;
    pen.beginPath();
    points.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
    pen.strokeStyle = stroke;
    pen.lineWidth = width;
    pen.lineCap = "round";
    pen.stroke();
    pen.restore();
  }

  /** The distance sensors of one car: thin beams that end in a dot where they hit something. */
  beams([x, y, heading], angles, distances, range) {
    angles.forEach((angle, i) => {
      const direction = heading + (angle * Math.PI) / 180;
      const end = [x + distances[i] * Math.cos(direction), y + distances[i] * Math.sin(direction)];
      this.line([[x, y], end], palette["car-followed"], { width: 0.14, opacity: 0.6 });
      if (distances[i] < range) this.dot(...end, 0.4, palette["car-followed"]);
    });
  }
}
