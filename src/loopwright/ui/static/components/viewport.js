// The stage: a 16:9 pixel-art viewport that fills the window (§21.2).
//
//   working, no preview yet → latest keyframe + stage chip + thin progress bar
//   preview/preview.mp4     → looped, muted by default, with a mute toggle
//   nothing                 → one line of hint text

import { fileUrl } from "../api.js";
import { $, fmtEta, show } from "./dom.js";
import { isWorking, stageLabel } from "./states.js";

const PREVIEW_VIDEO = "preview/preview.mp4";
/** Order of preference when no preview video exists yet. */
const STILL_FALLBACKS = ["preview/seam.png", "preview/contact.png"];

function bestStill(artifacts) {
  const keys = artifacts
    .filter((p) => /^preview\/key_\d+\.png$/.test(p))
    .sort((a, b) => Number(a.match(/\d+/)[0]) - Number(b.match(/\d+/)[0]));
  if (keys.length) return keys[keys.length - 1];
  return STILL_FALLBACKS.find((p) => artifacts.includes(p)) || null;
}

export class Viewport {
  constructor() {
    this.root = $("viewport");
    this.img = $("viewport-frame");
    this.video = $("viewport-video");
    this.empty = $("viewport-empty");
    this.chip = $("stage-chip");
    this.label = $("progress-label");
    this.track = $("progress-track");
    this.fill = $("progress-fill");
    this.muteBtn = $("btn-mute");

    this.jobId = null;
    this.artifacts = [];
    this.muted = true;
    this.currentSrc = null;
    this.bust = 0;

    this.videoFailed = false;

    this.muteBtn.addEventListener("click", () => this.toggleMute());
    this.img.addEventListener("error", () => {
      // A keyframe can be replaced mid-write; fall back to the hint rather than a broken icon.
      if (this.root.dataset.mode === "frame") this._showEmpty();
    });
    this.video.addEventListener("error", () => {
      // Half-written or unplayable preview.mp4: show the keyframes rather than a black box.
      this.videoFailed = true;
      this._render();
    });
  }

  // ── media ───────────────────────────────────────────────────────────────

  /** Point the viewport at a job. `artifacts` are paths relative to the job dir. */
  setJob(job, artifacts = []) {
    const changed = job?.id !== this.jobId;
    this.jobId = job?.id ?? null;
    this.artifacts = Array.isArray(artifacts) ? [...artifacts] : [];
    if (changed) {
      this.bust += 1;
      this.videoFailed = false;
    }
    if (!this.jobId) {
      this.artifacts = [];
      this._showEmpty();
      this.setWorking(false);
      return;
    }
    this._render();
    this.setWorking(isWorking(job.state) && !job.queued, stageLabel(job));
  }

  /** An `artifact` SSE event arrived. Returns true when the viewport changed. */
  addArtifact(relPath) {
    if (!relPath) return false;
    const path = String(relPath).replace(/^\.?\//, "");
    if (!this.artifacts.includes(path)) this.artifacts.push(path);
    // Same path, new bytes (keyframes are rewritten every critique round).
    this.bust += 1;
    if (path === PREVIEW_VIDEO) this.videoFailed = false; // a fresh mux deserves a fresh try
    const before = this.currentSrc;
    this._render();
    return this.currentSrc !== before;
  }

  _render() {
    if (!this.jobId) return this._showEmpty();
    if (this.artifacts.includes(PREVIEW_VIDEO) && !this.videoFailed) return this._showVideo();
    const still = bestStill(this.artifacts);
    if (still) return this._showFrame(still);
    return this._showEmpty();
  }

  _showVideo() {
    const src = fileUrl(this.jobId, PREVIEW_VIDEO, { bust: this.bust });
    if (this.video.getAttribute("src") !== src) {
      this.video.src = src;
      this.video.load();
    }
    this.currentSrc = src;
    this.video.muted = this.muted;
    show(this.video, true);
    show(this.img, false);
    show(this.muteBtn, true);
    this.root.dataset.mode = "video";
    const p = this.video.play();
    if (p && typeof p.catch === "function") p.catch(() => {});
  }

  _showFrame(relPath) {
    const src = fileUrl(this.jobId, relPath, { bust: this.bust });
    this.img.src = src;
    this.img.alt = `Keyframe ${relPath} of the current scene`;
    this.currentSrc = src;
    show(this.img, true);
    show(this.video, false);
    show(this.muteBtn, false);
    this.video.pause();
    this.root.dataset.mode = "frame";
  }

  _showEmpty() {
    show(this.img, false);
    show(this.video, false);
    show(this.muteBtn, false);
    this.video.pause();
    this.video.removeAttribute("src");
    this.currentSrc = null;
    this.root.dataset.mode = "empty";
  }

  setHint(text) {
    const line = this.empty.querySelector(".vp-empty-line");
    if (line) line.textContent = text;
  }

  toggleMute() {
    this.muted = !this.muted;
    this.video.muted = this.muted;
    this.muteBtn.setAttribute("aria-pressed", String(this.muted));
    this.muteBtn.setAttribute("aria-label", this.muted ? "Unmute preview" : "Mute preview");
    this.muteBtn.querySelector(".glyph").textContent = this.muted ? "🔇" : "🔊";
    if (!this.muted) {
      const p = this.video.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    }
  }

  // ── stage chip & progress ───────────────────────────────────────────────

  setWorking(working, chipText = "") {
    this.root.dataset.working = working ? "1" : "0";
    show(this.chip, working && Boolean(chipText));
    if (chipText) this.chip.textContent = chipText;
    show(this.track, working);
    if (!working) {
      this.label.textContent = "";
      this.fill.classList.remove("indeterminate");
      this.fill.style.width = "0%";
    } else if (!this.fill.style.width || this.fill.style.width === "0%") {
      this.fill.classList.add("indeterminate");
    }
  }

  setStage(text) {
    if (!text) return;
    this.chip.textContent = text;
    show(this.chip, this.root.dataset.working === "1");
  }

  /** `progress` SSE event: {stage, current, total, label, eta_s}. */
  setProgress({ stage, current, total, label, eta_s } = {}) {
    if (stage) this.setStage(stage);
    const c = Number(current);
    const t = Number(total);
    if (Number.isFinite(c) && Number.isFinite(t) && t > 0) {
      this.fill.classList.remove("indeterminate");
      const pct = Math.max(0, Math.min(100, (c / t) * 100));
      this.fill.style.width = `${pct.toFixed(1)}%`;
      this.fill.setAttribute("aria-valuenow", String(Math.round(pct)));
    } else {
      this.fill.classList.add("indeterminate");
      this.fill.removeAttribute("aria-valuenow");
    }
    const eta = fmtEta(eta_s);
    const bits = [label, Number.isFinite(c) && Number.isFinite(t) && t > 0 ? `${c}/${t}` : null, eta ? `~${eta} left` : null];
    this.label.textContent = bits.filter(Boolean).join("  ·  ");
    show(this.track, true);
  }
}
