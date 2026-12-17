/* Draws a neural network: neurons as dots coloured by their value, weights as lines. */

import { colour } from "./dom.js";

const SHOWN_NEURONS = 20; // per layer; hidden layers have up to 128, which nobody could tell apart
const SHOWN_LINES = 90; // strongest connections between two layers

/** Colour for a neuron from -1 to 1. */
function diverging(value) {
  const share = Math.round(Math.min(1, Math.abs(value)) * 100);
  return `color-mix(in srgb, ${colour(value < 0 ? "--diverging-low" : "--diverging-high")} ${share}%, ${colour("--diverging-middle")})`;
}

/** Pick evenly spread neurons, always the same ones. */
function pick(count) {
  if (count <= SHOWN_NEURONS) return Array.from({ length: count }, (_, i) => i);
  return Array.from({ length: SHOWN_NEURONS }, (_, i) => Math.floor((i * count) / SHOWN_NEURONS));
}

/** Draw the strongest lines. `flow` is what runs through a line right now, not just how strong the line is. */
function drawLines(pen, lines) {
  lines.sort((a, b) => Math.abs(b.flow) - Math.abs(a.flow));
  const strongest = Math.abs(lines[0]?.flow) || 1;
  for (const { start, end, flow } of lines.slice(0, SHOWN_LINES)) {
    pen.beginPath();
    pen.moveTo(...start);
    pen.lineTo(...end);
    pen.strokeStyle = colour(flow < 0 ? "--diverging-low" : "--diverging-high");
    pen.globalAlpha = 0.08 + (0.6 * Math.abs(flow)) / strongest;
    pen.lineWidth = 0.5 + (1.5 * Math.abs(flow)) / strongest;
    pen.stroke();
  }
}

/** layers: neuron values per layer. weights[i][to][from] connects layer i with layer i + 1.
 *  links: [from, to, weight] for connections that may skip layers, neurons counted through all layers. */
export function drawNetwork(canvas, layers, weights, links, inputNames) {
  const ratio = window.devicePixelRatio || 1;
  const [width, height] = [canvas.clientWidth, canvas.clientHeight];
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const pen = canvas.getContext("2d");
  pen.scale(ratio, ratio);
  const hasMemory = layers[0].length > 11; // ten inputs now, NEAT adds one; the names of changes are longer
  const [left, right] = [hasMemory ? 144 : 78, width - 62];

  const spots = layers.map((layer, l) => {
    const chosen = pick(layer.length);
    const x = left + ((right - left) * l) / (layers.length - 1);
    const gap = Math.min(24, (height - 16) / chosen.length);
    const top = (height - gap * (chosen.length - 1)) / 2;
    return new Map(chosen.map((neuron, i) => [neuron, [x, top + i * gap]]));
  });

  weights.forEach((matrix, l) => {
    const lines = [];
    for (const [to, end] of spots[l + 1]) {
      for (const [from, start] of spots[l]) {
        lines.push({ start, end, flow: matrix[to][from] * layers[l][from] });
      }
    }
    drawLines(pen, lines);
  });

  const neurons = layers.flatMap((layer, l) => layer.map((value, i) => ({ value, spot: spots[l].get(i) })));
  drawLines(
    pen,
    links
      .map(([from, to, weight]) => ({
        start: neurons[from].spot,
        end: neurons[to].spot,
        flow: weight * neurons[from].value,
      }))
      .filter(({ start, end }) => start && end), // crowded layers do not show every neuron
  );

  pen.globalAlpha = 1;
  pen.font = "11px system-ui";
  pen.textBaseline = "middle";
  spots.forEach((neurons, l) => {
    const isOutput = l === spots.length - 1;
    const largest = Math.max(1, ...layers[l].map(Math.abs));
    for (const [neuron, [x, y]] of neurons) {
      pen.beginPath();
      pen.arc(x, y, 5, 0, 2 * Math.PI);
      pen.fillStyle = diverging(layers[l][neuron] / largest);
      pen.fill();
      pen.strokeStyle = colour("--ink-soft");
      pen.lineWidth = 1;
      pen.stroke();
      pen.fillStyle = colour("--ink");
      if (l === 0) {
        pen.textAlign = "right";
        pen.fillText(layers[0].length % 10 === 1 && neuron === layers[0].length - 1 ? "always 1" : inputNames[neuron], x - 10, y);
      } else if (isOutput && layers[l].length === 2) {
        pen.textAlign = "left";
        pen.fillText(["steering", "throttle"][neuron], x + 10, y);
      }
    }
  });
}
