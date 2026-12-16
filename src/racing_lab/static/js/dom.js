/* Small helpers for building the page. Text always goes in as text, never as HTML. */

const SVG = "http://www.w3.org/2000/svg";

export const byId = (id) => document.getElementById(id);

/** Create an element: el("p", { class: "soft" }, "Hello", otherElement). */
export function el(tag, attributes = {}, ...children) {
  return fill(document.createElement(tag), attributes, children);
}

/** The same for SVG elements. */
export function svg(tag, attributes = {}, ...children) {
  return fill(document.createElementNS(SVG, tag), attributes, children);
}

function fill(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name.startsWith("--")) node.style.setProperty(name, value);
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value != null) node.setAttribute(name, value);
  }
  node.append(...children.filter((child) => child != null));
  return node;
}

/** The current value of a colour role such as "--road". Follows light and dark mode. */
export function colour(role) {
  return getComputedStyle(document.documentElement).getPropertyValue(role).trim();
}

/** Mark one button of a group as pressed. */
export function press(group, key, value) {
  for (const button of group.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset[key] === value));
  }
}

/** Readable numbers: 1,234,567 or 0.0123, never 0.012345678. */
export function number(value) {
  const size = Math.abs(value);
  if (size >= 1e7) return value.toExponential(1);
  if (size > 0 && size < 0.001) return value.toExponential(0);
  if (size >= 100 || Number.isInteger(value)) return Math.round(value).toLocaleString("en-US");
  return value.toPrecision(size < 1 ? 2 : 3).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}

export const percent = (value) => `${Math.round(value * 100)}%`;

export const lap = (seconds) => (seconds == null ? "–" : `${seconds.toFixed(1)} s`);
