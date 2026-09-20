// Loopwright local UI — orchestration (ARCHITECTURE §21.2).
//
// One selected job at a time. Its state arrives exclusively over the SSE stream; the job *list*
// is the only thing refreshed by an explicit fetch, and only after an action the user took.

import * as api from "./api.js";
import { $, clear, el, fmtEta, fmtTime, show } from "./components/dom.js";
import { renderDetails } from "./components/details.js";
import { renderJobList } from "./components/joblist.js";
import { Popover } from "./components/popover.js";
import { isResumable, isTerminal, isWorking, stageLabel, stateKind } from "./components/states.js";
import { toast, toastError, toastOk } from "./components/toasts.js";
import { Viewport } from "./components/viewport.js";
import { JobStream } from "./sse.js";

const HOURS = [1, 3, 8, 10];
const LS = { left: "lw.leftCollapsed", right: "lw.rightOpen", selected: "lw.selectedJob" };

const state = {
  jobs: [],
  selectedId: null,
  job: null, // the selected job's summary row
  detail: null, // JobDetail
  caps: { youtube: false, freesound: false },
  stream: null,
  renderHours: null,
  renderPhase: null,
  lastError: null,
  serverDown: false,
};

let vp = null;
let popSave = null;
let popUpload = null;
let detailTimer = null;

// ─────────────────────────────── helpers ───────────────────────────────

const store = {
  get(k, dflt) {
    try {
      const v = localStorage.getItem(k);
      return v == null ? dflt : v;
    } catch {
      return dflt;
    }
  },
  set(k, v) {
    try {
      localStorage.setItem(k, String(v));
    } catch {
      /* private mode: preferences simply do not persist */
    }
  },
};

function reportError(err, title = "Request failed") {
  if (err instanceof api.NetworkError) {
    setServerDown(true);
    return;
  }
  const msg = err instanceof api.ApiError ? `${err.status} · ${err.detail}` : String(err?.message || err);
  toastError(title, msg);
  console.error(title, err);
}

function setServerDown(down) {
  state.serverDown = down;
  show($("error-banner"), down);
  if (down) setConn("down");
}

function setConn(status) {
  const node = $("conn");
  node.dataset.conn = status;
  $("conn-text").textContent = { live: "live", retry: "reconnecting", down: "offline", idle: "idle" }[status] || status;
}

async function withBusy(btn, fn) {
  if (!btn) return fn();
  const wasDisabled = btn.disabled;
  btn.disabled = true;
  btn.classList.add("busy");
  try {
    return await fn();
  } finally {
    btn.classList.remove("busy");
    btn.disabled = wasDisabled;
    updateControls();
  }
}

/** Absolute job directory, derived from an absolute artifact path in the review summary. */
function jobDir() {
  const s = state.detail?.review_summary || state.detail?.review || {};
  const p = s.preview || s.contact_sheet;
  if (!p) return null;
  const parts = String(p).split("/");
  parts.pop(); // file
  parts.pop(); // preview/
  return parts.join("/");
}

function isoToLocalInput(iso) {
  if (!iso) return "";
  const d = new Date(/[Z+]|\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

// ─────────────────────────────── data ───────────────────────────────

async function refreshJobs() {
  try {
    const jobs = await api.listJobs();
    setServerDown(false);
    state.jobs = Array.isArray(jobs) ? jobs : [];
    const mine = state.jobs.find((j) => j.id === state.selectedId);
    if (mine) state.job = mine;
    renderJobList(state.jobs, state.selectedId, selectJob);
    updateControls();
  } catch (err) {
    reportError(err, "Could not load jobs");
  }
}

function scheduleDetail(delay = 250) {
  clearTimeout(detailTimer);
  detailTimer = setTimeout(refreshDetail, delay);
}

async function refreshDetail() {
  if (!state.selectedId) return;
  const id = state.selectedId;
  try {
    const detail = await api.getJob(id);
    setServerDown(false);
    if (id !== state.selectedId) return; // selection changed while in flight
    state.detail = detail;
    const job = detail.job && typeof detail.job === "object" ? detail.job : detail;
    state.job = { ...state.job, ...job };
    vp.setJob(state.job, detail.artifacts || []);
    renderDetails(detail, {
      onApproveAsset: approveAsset,
      freesound: state.caps.freesound,
      error: state.lastError,
    });
    updateControls();
    syncRenderPopover();
  } catch (err) {
    reportError(err, "Could not load job details");
  }
}

async function selectJob(id) {
  if (state.stream) {
    state.stream.close();
    state.stream = null;
  }
  state.selectedId = id;
  state.job = state.jobs.find((j) => j.id === id) || null;
  state.detail = null;
  state.lastError = null;
  state.renderHours = null;
  state.renderPhase = null;
  popSave?.close();
  popUpload?.close();
  resetSavePopover();
  store.set(LS.selected, id || "");
  // Deep link: the selected job lives in the URL fragment, so a reload (or a bookmark) comes
  // back to the same scene.
  const wanted = id ? `#${encodeURIComponent(id)}` : "";
  if (location.hash !== wanted) history.replaceState(null, "", `${location.pathname}${wanted}`);
  document.body.classList.toggle("has-job", Boolean(id));
  renderJobList(state.jobs, id, selectJob);
  vp.setJob(state.job, []);
  renderDetails(null, { onApproveAsset: approveAsset });
  updateControls();
  if (!id) {
    setConn("idle");
    show($("quota-banner"), false);
    return;
  }
  await refreshDetail();
  attachStream(id);
}

function attachStream(id) {
  state.stream = new JobStream(id, {
    onEvent: onSseEvent,
    onStatus: (status) => {
      setConn(status);
      // A stream that will not open is not the same as a dead server (that is what a failed
      // fetch tells us). If the job is not running anything, there is nothing to stream:
      // stop retrying instead of blinking "reconnecting" forever.
      if (status === "down" && state.job && !isWorking(state.job.state)) {
        state.stream?.close();
        setConn("idle");
      }
      if (status === "live") setServerDown(false);
    },
  });
}

// ─────────────────────────────── SSE ───────────────────────────────

function onSseEvent(kind, data) {
  switch (kind) {
    case "state": {
      const to = data.to || data.state;
      if (to) {
        state.job = {
          ...(state.job || {}),
          state: to,
          stage_detail: data.detail?.stage_detail ?? data.stage_detail ?? to,
        };
        paintStateChip();
        vp.setWorking(isWorking(to) && !state.job.queued, stageLabel(state.job));
        paintQuotaBanner();
      }
      scheduleDetail();
      refreshJobs();
      if (isTerminal(to) || to === "AWAITING_APPROVAL" || to === "PACKAGED" || to === "CANCELLED") {
        // Nothing more will stream for now; let the connection idle instead of retrying.
        setTimeout(() => {
          if (state.stream && state.selectedId) {
            state.stream.close();
            setConn("idle");
          }
        }, 1500);
      }
      break;
    }
    case "progress":
      vp.setWorking(true, data.stage || stageLabel(state.job));
      vp.setProgress(data);
      break;
    case "artifact": {
      const changed = vp.addArtifact(data.path);
      if (changed) scheduleDetail(600);
      if (String(data.path || "").endsWith("render/final.mp4")) onRenderDone();
      break;
    }
    case "render_progress":
      state.renderPhase = data.phase || null;
      paintRenderProgress(data);
      vp.setWorking(true, `RENDER ${String(data.phase || "").toUpperCase()}`);
      vp.setProgress({ ...data, label: data.phase });
      break;
    case "llm":
      scheduleDetail(800);
      break;
    case "error":
      state.lastError = data.message || "unknown error";
      toastError(data.stage ? `Failed in ${data.stage}` : "Pipeline error", state.lastError);
      scheduleDetail();
      break;
    case "quota": {
      const at = data.retry_at || data.until;
      $("quota-text").textContent = at
        ? `Claude quota exhausted — the job resumes automatically at ${fmtTime(at)}.`
        : "Claude quota exhausted — waiting for the reset.";
      show($("quota-banner"), true);
      break;
    }
    default:
      break;
  }
}

// ─────────────────────────────── painting ───────────────────────────────

function paintStateChip() {
  const job = state.job;
  const chip = $("job-state");
  chip.textContent = job?.state || "—";
  chip.dataset.state = job?.state || "";
  chip.dataset.kind = stateKind(job?.state);
  $("job-title").textContent = job ? job.title || job.slug || job.id : "No job selected";
  show($("queued-chip"), Boolean(job?.queued));
}

/** §21.2: WAITING_QUOTA is a clear banner with the retry time — also when the job was already
 *  waiting when it got selected (no `quota` event arrives in that case, only the row). */
function paintQuotaBanner() {
  const job = state.job;
  const waiting = job?.state === "WAITING_QUOTA";
  if (waiting) {
    const at = (job.flags || {}).quota?.retry_at;
    $("quota-text").textContent = at
      ? `Claude quota exhausted — the job resumes automatically at ${fmtTime(at)}.`
      : "Claude quota exhausted — waiting for the reset.";
  }
  show($("quota-banner"), waiting);
}

function updateControls() {
  const job = state.job;
  const prompt = $("prompt").value.trim();
  const primary = $("btn-primary");
  const secondary = $("btn-secondary");
  const stop = $("btn-stop");
  const save = $("btn-save");
  const upload = $("btn-upload");

  paintStateChip();
  paintQuotaBanner();

  const working = Boolean(job) && isWorking(job.state) && !job.queued;
  const queued = Boolean(job?.queued);
  const resumable = Boolean(job) && isResumable(job.state);
  const hasPreview = Boolean(job?.has_preview);
  const hasFinal = Boolean(job?.has_final);

  let mode = "start";
  let label = "Start";
  let enabled = prompt.length > 0;
  let title = "Create a new job from the prompt";

  if (queued) {
    mode = "none";
    label = "Queued";
    enabled = false;
    title = "Waiting for the active job to finish";
  } else if (working) {
    mode = "none";
    label = "Running…";
    enabled = false;
    title = "A stage is running — press Stop to cancel it";
  } else if (resumable) {
    mode = "resume";
    label = "Resume";
    enabled = true;
    title = "Re-run the stage this job stopped in";
  } else if (hasPreview) {
    mode = "revise";
    label = "Revise";
    enabled = prompt.length > 0;
    title = "Send the prompt text as a revision note";
  }

  primary.textContent = label;
  primary.disabled = !enabled;
  primary.dataset.mode = mode;
  primary.title = title;

  const showSecondary = mode === "resume" && hasPreview;
  show(secondary, showSecondary);
  secondary.disabled = !showSecondary || prompt.length === 0;
  secondary.title = "Send the prompt text as a revision note instead of resuming";

  stop.disabled = !(working || queued || job?.state === "WAITING_QUOTA");

  save.disabled = !hasPreview || working || queued;
  save.title = save.disabled
    ? hasPreview
      ? "Wait for the current stage to finish"
      : "Available once a preview exists"
    : "Approve and render the full video";

  show(upload, state.caps.youtube === true);
  upload.disabled = !hasFinal || working;
  upload.title = hasFinal ? "Upload to YouTube" : "Available once the final video is rendered";

  vp.setHint(
    job
      ? "No preview yet — keyframes appear as soon as the scene renders."
      : "Describe an ambience. A quiet scene, hours long, that loops without a seam.",
  );
}

// ─────────────────────────────── actions ───────────────────────────────

async function doPrimary() {
  const btn = $("btn-primary");
  const mode = btn.dataset.mode;
  if (mode === "resume") return doResume(btn);
  if (mode === "revise") return doRevise(btn);
  return doStart(btn);
}

async function doStart(btn) {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  await withBusy(btn, async () => {
    try {
      const job = await api.createJob({ prompt, purpose: $("purpose").value });
      setServerDown(false);
      $("prompt").value = "";
      autoGrow();
      await refreshJobs();
      await selectJob(job.id);
      if (job.queued) toast({ title: "Queued", message: "Another job is running; this one starts next." });
    } catch (err) {
      reportError(err, "Could not start the job");
    }
  });
}

async function doRevise(btn) {
  const note = $("prompt").value.trim();
  if (!note || !state.selectedId) return;
  await withBusy(btn, async () => {
    try {
      await api.reviseJob(state.selectedId, note);
      setServerDown(false);
      $("prompt").value = "";
      autoGrow();
      toastOk("Revision sent", "The author stage re-runs with your note.");
      await refreshJobs();
      if (!state.stream || state.stream.closed) attachStream(state.selectedId);
      scheduleDetail(100);
    } catch (err) {
      reportError(err, "Could not revise the job");
    }
  });
}

async function doResume(btn) {
  if (!state.selectedId) return;
  await withBusy(btn, async () => {
    try {
      await api.resumeJob(state.selectedId);
      setServerDown(false);
      await refreshJobs();
      if (!state.stream || state.stream.closed) attachStream(state.selectedId);
      scheduleDetail(100);
    } catch (err) {
      reportError(err, "Could not resume the job");
    }
  });
}

async function doStop() {
  if (!state.selectedId) return;
  await withBusy($("btn-stop"), async () => {
    try {
      await api.stopJob(state.selectedId);
      setServerDown(false);
      toast({ title: "Stopping", message: "The running stage is being cancelled; the workspace is kept." });
      await refreshJobs();
      scheduleDetail(100);
    } catch (err) {
      reportError(err, "Could not stop the job");
    }
  });
}

async function approveAsset(assetId, btn) {
  try {
    await api.approveAsset(assetId);
    toastOk("Asset approved", assetId);
    scheduleDetail(0);
  } catch (err) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Approve";
    }
    reportError(err, "Could not approve the asset");
  }
}

// ── save video ───────────────────────────────────────────────────────────

function specHours() {
  const s = state.detail?.review_summary || state.detail?.review || {};
  const h = Number(state.job?.flags?.render_hours || s.duration_hours);
  return HOURS.includes(h) ? h : 3;
}

function setHours(h) {
  state.renderHours = h;
  for (const seg of $("hours-group").querySelectorAll(".seg")) {
    seg.setAttribute("aria-checked", String(Number(seg.dataset.hours) === h));
  }
}

function resetSavePopover() {
  show($("save-idle"), true);
  show($("save-progress"), false);
  show($("save-done"), false);
  show($("file-path"), false);
}

function openSave() {
  if (!state.selectedId) return;
  setHours(state.renderHours || specHours());
  $("save-note").textContent = `Approves the job, then renders the loop and the full soundscape. Default from the spec: ${specHours()} h.`;
  syncRenderPopover();
  popSave.show();
}

/** Show whichever of the three save views matches the job's state. */
function syncRenderPopover() {
  if (!popSave?.isOpen) return;
  const job = state.job;
  if (job?.has_final || job?.state === "PACKAGED" || job?.state === "SCHEDULED") {
    showSaveDone();
  } else if (job?.state === "RENDERING") {
    show($("save-idle"), false);
    show($("save-progress"), true);
    show($("save-done"), false);
  }
}

function paintRenderProgress(data) {
  show($("save-idle"), false);
  show($("save-progress"), true);
  show($("save-done"), false);
  $("save-phase").textContent = data.phase || "rendering";
  const eta = fmtEta(data.eta_s);
  $("save-eta").textContent = eta ? `~${eta} left` : "";
  const c = Number(data.current);
  const t = Number(data.total);
  const fill = $("save-fill");
  if (Number.isFinite(c) && Number.isFinite(t) && t > 0) {
    const pct = Math.max(0, Math.min(100, (c / t) * 100));
    fill.classList.remove("indeterminate");
    fill.style.width = `${pct.toFixed(1)}%`;
    fill.setAttribute("aria-valuenow", String(Math.round(pct)));
    $("save-counts").textContent = `${c} / ${t}`;
  } else {
    fill.classList.add("indeterminate");
    $("save-counts").textContent = "";
  }
}

function showSaveDone() {
  show($("save-idle"), false);
  show($("save-progress"), false);
  show($("save-done"), true);
  const link = $("link-download");
  link.href = api.fileUrl(state.selectedId, "render/final.mp4", { download: true });
  link.setAttribute("download", `${state.job?.slug || state.selectedId}.mp4`);
}

function onRenderDone() {
  state.renderPhase = null;
  if (popSave?.isOpen) showSaveDone();
  toastOk("Render complete", "final.mp4 is ready to download.");
  refreshJobs();
  scheduleDetail(200);
}

async function doRender() {
  const hours = state.renderHours || specHours();
  await withBusy($("btn-save-go"), async () => {
    try {
      const res = await api.renderJob(state.selectedId, hours);
      setServerDown(false);
      if (res && res.not_implemented) {
        toast({
          title: "Final render not available yet",
          message: "The render stage lands in M6; the job was approved and queued.",
        });
        popSave.close();
      } else {
        paintRenderProgress({ phase: "starting" });
      }
      await refreshJobs();
      if (!state.stream || state.stream.closed) attachStream(state.selectedId);
      scheduleDetail(100);
    } catch (err) {
      reportError(err, "Could not start the render");
    }
  });
}

function showFilePath() {
  const dir = jobDir();
  const node = $("file-path");
  node.textContent = dir ? `${dir}/render/final.mp4` : "render/final.mp4 (inside the job directory)";
  show(node, true);
  node.onclick = () => {
    navigator.clipboard?.writeText(node.textContent).then(
      () => toastOk("Copied", "Path copied to the clipboard."),
      () => {},
    );
  };
}

// ── upload ───────────────────────────────────────────────────────────────

function openUpload() {
  if (!state.selectedId) return;
  const s = state.detail?.review_summary || state.detail?.review || {};
  $("publish-at").value = isoToLocalInput(s.suggested_publish_at);
  $("upload-note").textContent = s.suggested_publish_at
    ? "Defaults to the next free slot in the publishing schedule."
    : "Pick a publish time.";
  show($("upload-result"), false);
  popUpload.show();
}

async function doUpload() {
  const raw = $("publish-at").value;
  if (!raw) {
    toastError("Pick a time", "A publish datetime is required.");
    return;
  }
  const iso = new Date(raw).toISOString();
  await withBusy($("btn-upload-go"), async () => {
    try {
      const res = await api.uploadJob(state.selectedId, iso);
      setServerDown(false);
      if (res && res.not_implemented) {
        toast({ title: "Upload not available yet", message: "YouTube publishing lands in M6." });
      } else {
        toastOk("Upload queued", `Scheduled for ${new Date(iso).toLocaleString()}`);
      }
      popUpload.close();
      await refreshJobs();
      scheduleDetail(100);
    } catch (err) {
      if (err instanceof api.ApiError && err.status === 409) {
        toastError("No YouTube credentials", "Authorise the account first (see docs §14).");
      } else {
        reportError(err, "Could not upload");
      }
    }
  });
}

// ─────────────────────────────── wiring ───────────────────────────────

function autoGrow() {
  const ta = $("prompt");
  ta.style.height = "auto";
  ta.style.height = `${Math.min(ta.scrollHeight, 148)}px`;
}

function toggleDrawer(which) {
  if (which === "left") {
    const collapsed = document.body.classList.toggle("left-collapsed");
    $("btn-toggle-left").setAttribute("aria-expanded", String(!collapsed));
    store.set(LS.left, collapsed ? "1" : "0");
  } else {
    const open = document.body.classList.toggle("right-open");
    $("btn-toggle-right").setAttribute("aria-expanded", String(open));
    store.set(LS.right, open ? "1" : "0");
  }
}

function wire() {
  $("btn-toggle-left").addEventListener("click", () => toggleDrawer("left"));
  $("btn-toggle-right").addEventListener("click", () => toggleDrawer("right"));
  $("btn-new").addEventListener("click", () => {
    selectJob(null);
    $("prompt").focus();
  });

  const ta = $("prompt");
  ta.addEventListener("input", () => {
    autoGrow();
    updateControls();
  });
  ta.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      if (!$("btn-primary").disabled) doPrimary();
    }
  });

  $("btn-primary").addEventListener("click", doPrimary);
  $("btn-secondary").addEventListener("click", () => doRevise($("btn-secondary")));
  $("btn-stop").addEventListener("click", doStop);
  $("purpose").addEventListener("change", updateControls);

  $("btn-save").addEventListener("click", () => (popSave.isOpen ? popSave.close() : openSave()));
  $("btn-save-cancel").addEventListener("click", () => popSave.close());
  $("btn-save-go").addEventListener("click", doRender);
  $("btn-show-path").addEventListener("click", showFilePath);
  for (const seg of $("hours-group").querySelectorAll(".seg")) {
    seg.addEventListener("click", () => setHours(Number(seg.dataset.hours)));
  }

  $("btn-upload").addEventListener("click", () => (popUpload.isOpen ? popUpload.close() : openUpload()));
  $("btn-upload-cancel").addEventListener("click", () => popUpload.close());
  $("btn-upload-go").addEventListener("click", doUpload);

  $("btn-quota-resume").addEventListener("click", () => doResume($("btn-quota-resume")));
  $("btn-retry").addEventListener("click", async () => {
    await refreshJobs();
    if (state.selectedId) {
      state.stream ? state.stream.retryNow() : attachStream(state.selectedId);
      scheduleDetail(0);
    }
  });

  document.addEventListener("keydown", (ev) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || "");
    if (ev.ctrlKey && ev.key.toLowerCase() === "b") {
      ev.preventDefault();
      toggleDrawer("left");
    } else if (ev.ctrlKey && ev.key.toLowerCase() === "d") {
      ev.preventDefault();
      toggleDrawer("right");
    } else if (ev.key === "m" && !typing && !ev.ctrlKey && !ev.metaKey) {
      if (!$("btn-mute").hidden) vp.toggleMute();
    }
  });

  window.addEventListener("beforeunload", () => state.stream?.close());
}

async function boot() {
  vp = new Viewport();
  popSave = new Popover("pop-save", "btn-save");
  popUpload = new Popover("pop-upload", "btn-upload");
  wire();

  if (store.get(LS.left, "0") === "1") {
    document.body.classList.add("left-collapsed");
    $("btn-toggle-left").setAttribute("aria-expanded", "false");
  }
  if (store.get(LS.right, "0") === "1") {
    document.body.classList.add("right-open");
    $("btn-toggle-right").setAttribute("aria-expanded", "true");
  }

  try {
    state.caps = (await api.getCapabilities()) || state.caps;
    setServerDown(false);
  } catch (err) {
    reportError(err, "Could not read server capabilities");
  }

  await refreshJobs();
  document.body.classList.remove("booting");

  const fromHash = decodeURIComponent(location.hash.replace(/^#/, ""));
  const remembered = fromHash || store.get(LS.selected, "");
  if (remembered && state.jobs.some((j) => j.id === remembered)) await selectJob(remembered);
  else updateControls();

  window.addEventListener("hashchange", () => {
    const id = decodeURIComponent(location.hash.replace(/^#/, ""));
    if (id !== (state.selectedId || "")) selectJob(id || null);
  });

  $("prompt").focus();
}

// Surface anything that escapes an async handler instead of dying silently.
window.addEventListener("unhandledrejection", (ev) => {
  if (ev.reason instanceof api.NetworkError) setServerDown(true);
  else console.error("[lw] unhandled", ev.reason);
});

boot();

// Exposed for debugging from the console (and nothing else depends on it).
window.lw = { state, refreshJobs, selectJob, api, el, clear, toast };
