/* "Explain one update": three steps that show, with real data, how the driver learns. */

import { el, number } from "./dom.js";
import { roadPaint } from "./stage-player.js";

const ROOM = [90, 40, 244, 40]; // pixels around the track, so that the box below does not cover it

const PARTS = [
  ["drive", "1. Drive"],
  ["judge", "2. Judge"],
  ["change", "3. Change"],
];

/** Which of the two controls changed more, and by how much at the most affected spots? */
function biggestChange(change) {
  const size = (values) => [...values].map(Math.abs).sort((a, b) => a - b)[Math.floor(values.length * 0.95)];
  const [steering, throttle] = [size(change.steering), size(change.throttle)];
  return steering > throttle
    ? { values: change.steering, size: steering, ends: ["more to the right", "more to the left"], what: "steering" }
    : { values: change.throttle, size: throttle, ends: ["brakes more", "more gas"], what: "gas and brake" };
}

export class StoryView {
  constructor(box, view, player, { onNext, onClose }) {
    Object.assign(this, { box, view, player, onNext, onClose, normalRoom: view.space });
  }

  open(story, approach, lanes) {
    Object.assign(this, { story, approach, lanes });
    this.box.hidden = false;
    this.view.setSpace(ROOM);
    this.#show("drive");
    this.box.querySelector("footer .strong").focus();
  }

  close() {
    if (this.box.hidden) return;
    this.box.hidden = true;
    this.view.setSpace(this.normalRoom);
    this.view.colourRoad(null);
  }

  #show(part) {
    const index = PARTS.findIndex(([id]) => id === part);
    const isLast = index === PARTS.length - 1;
    this.player.tell(this.story, part);
    this.view.colourRoad(null);
    const text = el("p", {}, this.approach.story[part]);
    let scale = null;
    if (part === "judge") scale = this.#scale("worse", "better");
    if (part === "change") {
      const { values, size, ends, what } = biggestChange(this.story.change);
      if (size < 0.005) {
        text.append(" This time hardly anything changed.");
      } else {
        this.view.colourRoad(values.map((v) => v / size), this.lanes, roadPaint(values, false));
        text.append(` Here ${what} changed most, by up to ${number(size)} on a scale from -1 to 1.`);
        scale = this.#scale(...ends);
      }
    }
    const go = (next) => () => this.#show(PARTS[next][0]);
    this.box.replaceChildren(
      el(
        "ol",
        {},
        ...PARTS.map(([id, name], i) =>
          el("li", {}, el("button", { type: "button", "aria-current": id === part ? "step" : null, onclick: go(i) }, name)),
        ),
      ),
      text,
      ...(scale ? [scale] : []),
      el(
        "footer",
        {},
        el("button", { type: "button", onclick: () => this.onClose() }, "Back to live"),
        ...(index > 0 ? [el("button", { type: "button", onclick: go(index - 1) }, "Back")] : []),
        isLast
          ? el("button", { type: "button", class: "strong", onclick: () => this.onNext() }, "Explain the next update")
          : el("button", { type: "button", class: "strong", onclick: go(index + 1) }, "Next"),
      ),
    );
    this.box.querySelector("footer .strong").focus();
  }

  #scale(left, right) {
    return el("div", { class: "scale" }, left, el("i"), right);
  }
}
