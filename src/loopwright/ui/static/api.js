// Thin JSON client for the Loopwright local API (ARCHITECTURE §21.3).
// Every request in the UI goes through here, so the endpoint surface is one readable list.

export class ApiError extends Error {
  constructor(status, detail, url) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.url = url;
  }
}

/** True when the request never reached the server (backend down / reload in flight). */
export class NetworkError extends Error {
  constructor(cause, url) {
    super("The Loopwright server is not responding");
    this.name = "NetworkError";
    this.cause = cause;
    this.url = url;
  }
}

async function request(method, path, body) {
  const init = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    throw new NetworkError(err, path);
  }
  const text = await res.text();
  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { detail: text.slice(0, 400) };
    }
  }
  if (!res.ok) {
    const detail =
      (payload && (payload.detail ?? payload.error ?? payload.message)) || `HTTP ${res.status}`;
    throw new ApiError(res.status, typeof detail === "string" ? detail : JSON.stringify(detail), path);
  }
  return payload;
}

// ── jobs ──────────────────────────────────────────────────────────────────

export const listJobs = () => request("GET", "/api/jobs");
export const getJob = (id) => request("GET", `/api/jobs/${encodeURIComponent(id)}`);

export const createJob = ({ prompt, purpose = "auto", hours } = {}) =>
  request("POST", "/api/jobs", hours ? { prompt, purpose, hours } : { prompt, purpose });

export const stopJob = (id) => request("POST", `/api/jobs/${encodeURIComponent(id)}/stop`);
export const resumeJob = (id) => request("POST", `/api/jobs/${encodeURIComponent(id)}/resume`);
export const reviseJob = (id, note) =>
  request("POST", `/api/jobs/${encodeURIComponent(id)}/revise`, { note });
export const renderJob = (id, hours) =>
  request("POST", `/api/jobs/${encodeURIComponent(id)}/render`, { hours });
export const uploadJob = (id, publishAt) =>
  request("POST", `/api/jobs/${encodeURIComponent(id)}/upload`, { publish_at: publishAt });

// ── assets & capabilities ─────────────────────────────────────────────────

export const approveAsset = (assetId) =>
  request("POST", `/api/assets/${encodeURIComponent(assetId)}/approve`);

export const getCapabilities = () => request("GET", "/api/capabilities");

// ── files ─────────────────────────────────────────────────────────────────

/** URL of a job artifact served read-only by `GET /files/jobs/{id}/{path}`. */
export function fileUrl(jobId, relPath, { download = false, bust = null } = {}) {
  const clean = String(relPath).replace(/^\/+/, "");
  const parts = clean.split("/").map(encodeURIComponent).join("/");
  const q = new URLSearchParams();
  if (download) q.set("download", "1");
  if (bust) q.set("v", String(bust));
  const tail = q.toString();
  return `/files/jobs/${encodeURIComponent(jobId)}/${parts}${tail ? `?${tail}` : ""}`;
}

/** URL of the SSE stream for a job, optionally resuming after a known event seq. */
export function eventsUrl(jobId, lastEventId = null) {
  const base = `/api/jobs/${encodeURIComponent(jobId)}/events`;
  return lastEventId == null ? base : `${base}?last_event_id=${encodeURIComponent(lastEventId)}`;
}
