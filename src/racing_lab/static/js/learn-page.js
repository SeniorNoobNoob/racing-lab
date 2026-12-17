/* The learning page: a suggested order, all lessons, and the terms. */

import { el } from "./dom.js";
import { lessonView } from "./side-panel.js";

const PATH = [
  ["Hand-written rules, level 1 and 4", "See how far you get without learning, and where rules stop working."],
  ["Linear regression, level 1", "Loss, gradient and learning rate in the smallest possible model."],
  ["Neural network by hand, level 3", "Backpropagation, overfitting, and why a student rarely beats its teacher."],
  ["Q-learning with a table, level 1", "Learning without a teacher. Read the table in the Brain panel."],
  ["DQN and REINFORCE, level 3", "The two roads to modern methods: estimate values, or improve actions directly."],
  ["PPO, level 3 to 5", "Both ideas together. Compare its lap with the neural network's."],
  ["SAC, level 3", "Old experience used again. Compare it with PPO by simulated steps, then by time."],
  ["PPO on level 7, then Race", "Does training in traffic pay off against drivers that always had the road to themselves?"],
  ["PPO with the reward “Not crashing”", "The learner does what you reward, not what you mean."],
  ["PPO on level 6", "Does it drive as well on tracks it has never seen?"],
];

export function buildLearnPage(page, catalog) {
  page.replaceChildren(
    el(
      "div",
      {},
      el(
        "section",
        { class: "stack" },
        el("h2", {}, "A good order to try things"),
        el("ol", { class: "order" }, ...PATH.map(([title, text]) => el("li", {}, el("strong", {}, `${title}. `), text))),
      ),
      el(
        "section",
        { class: "lessons" },
        el("h2", {}, "The twelve approaches"),
        ...catalog.approaches.map((a) =>
          el(
            "details",
            {},
            el("summary", {}, el("strong", {}, a.name), ` ${a.tagline}`),
            lessonView(a, false),
          ),
        ),
      ),
      el(
        "section",
        { class: "stack" },
        el("h2", {}, "Terms"),
        el("dl", { class: "columns" }, ...catalog.glossary.map((t) => el("div", {}, el("dt", {}, el("strong", {}, t.name)), el("dd", {}, t.text)))),
      ),
    ),
  );
}
