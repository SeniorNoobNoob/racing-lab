/* Draws a track from above: road, obstacles, decision map, cars, sensor rays. Knows nothing about training. */

import { colour } from "./dom.js";

const MARGIN = 3; // metres around the track

/** Mix two "#rrggbb" colours. share 0 gives the first one, 1 the second one. */
function mix(from, to, share) {
  const part = (hex, i) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  const mixed = [0, 1, 2].map((i) => Math.round(part(from, i) + (part(to, i) - part(from, i)) * share));
  return `rgb(${mixed.join(" ")})`;
}

/** Colour for a value from -1 to 1: one hue per direction, neutral in the middle. */
export function diverging(value) {
  const end = colour(value < 0 ? "--diverging-low" : "--diverging-high");
  return mix(colour("--diverging-middle"), end, Math.min(1, Math.abs(value)));
}

/** Colour for a value from 0 to 1: one hue, faint to strong. */
export function sequential(value) {
  return mix(colour("--sequential-low"), colour("--sequential-high"), Math.min(1, Math.max(0, value)));
}

export class TrackView {
  constructor(canvas, { carRadius, obstacleRadius }) {
    this.canvas = canvas;
    this.pen = canvas.getContext("2d");
    this.carRadius = carRadius;
    this.obstacleRadius = obstacleRadius;
    this.track = null;
    new ResizeObserver(() => this.#resize()).observe(canvas);
  }

  show(track, obstacles) {
    this.track = track;
    this.obstacles = obstacles;
    this.#resize();
  }

  #resize() {
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(this.canvas.clientWidth * ratio);
    this.canvas.height = Math.round(this.canvas.clientHeight * ratio);
    if (!this.track) return;
    const points = [...this.track.left, ...this.track.right];
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    const [left, right] = [Math.min(...xs) - MARGIN, Math.max(...xs) + MARGIN];
    const [bottom, top] = [Math.min(...ys) - MARGIN, Math.max(...ys) + MARGIN];
    this.scale = Math.min(this.canvas.width / (right - left), this.canvas.height / (top - bottom));
    this.middle = [(left + right) / 2, (bottom + top) / 2];
  }

  /** Clear the picture and draw the road. `seconds` is the race clock that moves the obstacles. */
  begin(seconds = 0) {
    const { pen, canvas, scale } = this;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, canvas.width, canvas.height);
    // From here on everything is in metres, with y pointing up.
    const [x, y] = this.middle;
    pen.setTransform(scale, 0, 0, -scale, canvas.width / 2 - x * scale, canvas.height / 2 + y * scale);
    this.#road();
    this.seconds = seconds;
  }

  #path(points) {
    points.forEach(([x, y], i) => (i ? this.pen.lineTo(x, y) : this.pen.moveTo(x, y)));
    this.pen.closePath();
  }

  #road() {
    const { pen, track } = this;
    pen.beginPath();
    this.#path(track.left);
    this.#path(track.right);
    pen.fillStyle = colour("--road");
    pen.fill("evenodd");
    pen.strokeStyle = colour("--road-edge");
    pen.lineWidth = 0.35;
    pen.stroke();
    pen.beginPath();
    pen.moveTo(...track.left[0]);
    pen.lineTo(...track.right[0]);
    pen.strokeStyle = colour("--ink");
    pen.lineWidth = 0.8;
    pen.stroke();
  }

  obstaclesNow() {
    return this.obstacles.map(({ base, normal, side, sway, period }) => {
      const offset = side + sway * Math.sin((this.seconds * 2 * Math.PI) / period);
      return [base[0] + offset * normal[0], base[1] + offset * normal[1]];
    });
  }

  drawObstacles() {
    for (const [x, y] of this.obstaclesNow()) this.dot(x, y, this.obstacleRadius, colour("--ink-soft"));
  }

  /** One coloured spot per position. */
  drawSpots(positions, paint, radius = 0.75) {
    positions.forEach(([x, y], i) => this.dot(x, y, radius, paint(i)));
  }

  dot(x, y, radius, fill) {
    this.pen.beginPath();
    this.pen.arc(x, y, radius, 0, 2 * Math.PI);
    this.pen.fillStyle = fill;
    this.pen.fill();
  }

  drawCar([x, y, heading], { fill, faint = false, crashed = false, label = "" }) {
    const { pen } = this;
    const size = this.carRadius * 1.5;
    pen.save();
    pen.globalAlpha = faint ? 0.45 : 1;
    pen.translate(x, y);
    if (crashed) {
      pen.strokeStyle = colour("--critical");
      pen.lineWidth = 0.7;
      pen.beginPath();
      for (const s of [-1, 1]) {
        pen.moveTo(-size * 0.7, -s * size * 0.7);
        pen.lineTo(size * 0.7, s * size * 0.7);
      }
      pen.stroke();
    } else {
      pen.save();
      pen.rotate(heading);
      pen.beginPath();
      pen.moveTo(size * 1.25, 0);
      pen.lineTo(-size * 0.85, size * 0.75);
      pen.lineTo(-size * 0.5, 0);
      pen.lineTo(-size * 0.85, -size * 0.75);
      pen.closePath();
      pen.fillStyle = fill;
      pen.fill();
      pen.strokeStyle = colour("--surface");
      pen.lineWidth = 0.3;
      pen.stroke();
      pen.restore();
    }
    if (label) {
      pen.scale(1, -1); // text would be upside down otherwise
      pen.fillStyle = colour("--ink");
      pen.font = "600 3.4px system-ui";
      pen.fillText(label, size * 1.4, -size);
    }
    pen.restore();
  }

  /** The line a car has driven so far. */
  drawTrail(points, stroke) {
    if (points.length < 2) return;
    this.pen.beginPath();
    points.forEach(([x, y], i) => (i ? this.pen.lineTo(x, y) : this.pen.moveTo(x, y)));
    this.pen.strokeStyle = stroke;
    this.pen.lineWidth = 0.5;
    this.pen.stroke();
  }

  /** Sensor rays with their measured length in metres. */
  drawRays([x, y, heading], angles, distances) {
    this.pen.strokeStyle = colour("--series-1");
    this.pen.lineWidth = 0.22;
    this.pen.beginPath();
    angles.forEach((angle, i) => {
      const direction = heading + (angle * Math.PI) / 180;
      this.pen.moveTo(x, y);
      this.pen.lineTo(x + distances[i] * Math.cos(direction), y + distances[i] * Math.sin(direction));
    });
    this.pen.stroke();
  }
}
