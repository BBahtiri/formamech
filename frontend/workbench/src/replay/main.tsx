import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import saved from "../../../../docs/assets/validation/part_answers_replay.json?raw";
import { Replay } from "./Replay";
import type { ReplayData } from "./data";
import "../theme/linear.css";
import "../theme/base.css";
import "../theme/kit.css";
import "../theme/app.css";
import "./replay.css";

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <Replay data={JSON.parse(saved) as ReplayData} />
  </StrictMode>,
);
