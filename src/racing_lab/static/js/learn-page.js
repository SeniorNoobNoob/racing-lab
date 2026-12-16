/* The learning page: a suggested order, all lessons, and the terms. */

import { el } from "./dom.js";
import { lessonView } from "./side-panel.js";

const PATH = [
  ["Hand-written rules, level 1 and 4", "See how far you get without learning, and where rules stop working."],
  ["Linear regression, level 1", "Loss, gradient and learning rate in the smallest possible model."],
  ["Neural network by hand, level 3", "Backpropagation, overfitting, and why a student rarely beats its teacher."],
  ["Q-learning with a table, level 1", "Learning without a teacher. Read the table in the decision panel."],
  ["DQN and REINFORCE, level 3", "The two roads to modern methods: estimate values, or improve actions directly."],
  ["PPO, level 3 to 5", "Both ideas together. Compare its lap with the neural network's."],
  ["PPO with the reward “Not crashing”", "The learner does what you reward, not what you mean."],
  ["PPO on level 6", "Does it drive as well on tracks it has never seen?"],
];

export function buildLearnPage(page, catalog) {
  page.replaceChildren(
    el(
      "section",
      { class: "card" },
      el("h2", {}, "A good order"),
      el("ol", {}, ...PATH.map(([title, text]) => el("li", {}, el("strong", {}, `${title}. `), text))),
    ),
    el(
      "section",
      { class: "card" },
      el("h2", {}, "Terms"),
      el("dl", { class: "terms two" }, ...catalog.glossary.map((t) => el("div", {}, el("dt", {}, t.name), el("dd", {}, t.text)))),
    ),
    el("section", { class: "two" }, ...catalog.approaches.map((a) => el("div", { class: "card" }, lessonView(a)))),
  );
}
