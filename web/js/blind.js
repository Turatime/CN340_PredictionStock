import { resultsView } from "./common.js";

const rows = await (await fetch("data/blind.json")).json();
resultsView(() => rows, true)();
