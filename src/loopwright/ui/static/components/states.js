// Job-state vocabulary shared by the chips, the job list and the button logic.
// Mirrors loopwright.pipeline.states (ARCHITECTURE §11.1) — keep the sets in step.

export const MAIN_LINE = [
  "CREATED",
  "SPEC",
  "DEDUP",
  "AUTHOR",
  "CHECK",
  "CRITIQUE",
  "AUDIO",
  "AUDIO_QC",
  "METADATA",
  "AWAITING_APPROVAL",
  "RENDERING",
  "PACKAGED",
  "UPLOADING",
  "SCHEDULED",
];

export const TERMINAL = new Set(["SCHEDULED", "REJECTED", "FAILED"]);
export const RESUMABLE = new Set(["CANCELLED", "FAILED", "WAITING_QUOTA"]);
/** A stage is executing (or about to): Stop is meaningful, the viewport shows progress. */
export const WORKING = new Set(
  MAIN_LINE.filter((s) => !TERMINAL.has(s) && s !== "AWAITING_APPROVAL" && s !== "PACKAGED"),
);

export const isWorking = (state) => WORKING.has(state);
export const isTerminal = (state) => TERMINAL.has(state);
export const isResumable = (state) => RESUMABLE.has(state);

/** Colour class for a state chip. */
export function stateKind(state) {
  if (!state) return "";
  if (state === "FAILED" || state === "REJECTED") return "bad";
  if (state === "CANCELLED" || state === "WAITING_QUOTA") return "waiting";
  if (state === "AWAITING_APPROVAL" || state === "PACKAGED" || state === "SCHEDULED") return "done";
  return isWorking(state) ? "working" : "";
}

/** Short human line for the stage chip when the server has not supplied `stage_detail`. */
export function stageLabel(job) {
  if (!job) return "";
  if (job.stage_detail) return job.stage_detail;
  if (job.queued) return "QUEUED";
  return job.state || "";
}
