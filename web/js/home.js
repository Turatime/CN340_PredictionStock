import { resultsView } from "./common.js";

const rows = await (await fetch("data/history.json")).json();
resultsView(() => rows)();
