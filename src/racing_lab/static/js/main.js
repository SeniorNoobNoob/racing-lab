/* Entry point: loads the catalog, builds the three pages and connects the live stream. */

import { get, listen } from "./api.js";
import { ComparePage } from "./compare-page.js";
import { byId, press } from "./dom.js";
import { buildLearnPage } from "./learn-page.js";
import { TrainPage } from "./train-page.js";

async function start() {
  const catalog = await get("/api/catalog");
  const train = new TrainPage(catalog);
  const compare = new ComparePage(byId("page-compare"), catalog);
  buildLearnPage(byId("page-learn"), catalog);

  const navigation = document.querySelector(".top nav");
  navigation.addEventListener("click", ({ target }) => {
    const { page } = target.dataset;
    if (!page) return;
    press(navigation, "page", page);
    for (const name of ["train", "compare", "learn"]) byId(`page-${name}`).hidden = name !== page;
    if (page === "compare") compare.open();
  });

  listen(
    (message) => train.receive(message),
    (isConnected) => {
      if (!isConnected) byId("status").textContent = "Connection lost. Is racing-lab still running?";
    },
  );
}

start().catch((error) => {
  byId("status").textContent = error.message;
});
