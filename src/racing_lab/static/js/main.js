/* Entry point: loads the catalog, builds the pages and connects the live stream. */

import { get, listen } from "./api.js";
import { ComparePage } from "./compare-page.js";
import { byId, press } from "./dom.js";
import { LabPage } from "./lab-page.js";
import { buildLearnPage } from "./learn-page.js";
import { RacePage } from "./race-page.js";

async function start() {
  const catalog = await get("/api/catalog");
  const train = new LabPage(catalog);
  const compare = new ComparePage(byId("page-compare"), catalog);
  const race = new RacePage(byId("page-race"), catalog);
  buildLearnPage(byId("page-learn"), catalog);

  const navigation = document.querySelector(".top nav");
  navigation.addEventListener("click", ({ target }) => {
    const { page } = target.dataset;
    if (!page) return;
    press(navigation, "page", page);
    byId("setup").hidden = page !== "train";
    for (const name of ["train", "race", "compare", "learn"]) byId(`page-${name}`).hidden = name !== page;
    if (page === "compare") compare.open();
    if (page === "race") race.open();
  });

  listen(
    (message) => train.receive(message),
    (isConnected) => {
      if (!isConnected) byId("headline").textContent = "Connection lost. Is racing-lab still running?";
    },
  );
}

start().catch((error) => {
  byId("headline").textContent = error.message;
});
