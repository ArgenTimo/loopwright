// Server-Sent Events client for one job's pipeline stream (ARCHITECTURE §21.3).
//
// The UI never polls for progress: every state / progress / artifact update arrives here.
// EventSource reconnects on its own, but its retry reuses the original URL, so on any error we
// close the socket and reconnect ourselves with `?last_event_id=<last seq we actually saw>`.
// The backend replays from that seq, so no event is lost across a dropped connection.

import { eventsUrl } from "./api.js";

/** Event kinds the pipeline emits (§21.3). Anything else is ignored. */
export const EVENT_KINDS = [
  "state",
  "progress",
  "artifact",
  "render_progress",
  "llm",
  "error",
  "quota",
];

const BACKOFF_MS = [400, 800, 1600, 3200, 6000, 10000];

export class JobStream {
  /**
   * @param {string} jobId
   * @param {{onEvent?: (kind: string, data: object, seq: number|null) => void,
   *          onStatus?: (status: "live"|"retry"|"down"|"idle") => void}} handlers
   */
  constructor(jobId, { onEvent = () => {}, onStatus = () => {} } = {}) {
    this.jobId = jobId;
    this.onEvent = onEvent;
    this.onStatus = onStatus;
    this.lastSeq = null;
    this.closed = false;
    this.attempt = 0;
    this.es = null;
    this.timer = null;
    this.status = "idle";
    this._connect();
  }

  get lastEventId() {
    return this.lastSeq;
  }

  _setStatus(status) {
    if (this.status === status) return;
    this.status = status;
    this.onStatus(status);
  }

  _connect() {
    if (this.closed) return;
    const es = new EventSource(eventsUrl(this.jobId, this.lastSeq));
    this.es = es;

    es.onopen = () => {
      this.attempt = 0;
      this._setStatus("live");
    };

    const handle = (kind) => (ev) => {
      if (this.closed) return;
      // `error` is both a pipeline event name (§21.3) and EventSource's own connection-failure
      // event. Only the former is a MessageEvent; the latter is handled by `onerror` below.
      if (!(ev instanceof MessageEvent)) return;
      // The first successful message also proves the connection is live.
      this.attempt = 0;
      this._setStatus("live");
      const seq = ev.lastEventId ? Number(ev.lastEventId) : null;
      if (seq != null && Number.isFinite(seq)) this.lastSeq = seq;
      let data = {};
      if (ev.data) {
        try {
          data = JSON.parse(ev.data);
        } catch {
          data = { raw: ev.data };
        }
      }
      try {
        this.onEvent(kind, data, seq);
      } catch (err) {
        console.error(`[sse] handler for "${kind}" threw`, err);
      }
    };

    for (const kind of EVENT_KINDS) es.addEventListener(kind, handle(kind));
    // Unnamed events (`data:` with no `event:`) arrive as "message".
    es.addEventListener("message", handle("message"));

    es.onerror = () => {
      if (this.closed) return;
      es.close();
      this.es = null;
      const delay = BACKOFF_MS[Math.min(this.attempt, BACKOFF_MS.length - 1)];
      this.attempt += 1;
      this._setStatus(this.attempt > 2 ? "down" : "retry");
      this.timer = setTimeout(() => this._connect(), delay);
    };
  }

  /** Reconnect right now (used by the "Retry" button in the error banner). */
  retryNow() {
    if (this.closed) return;
    clearTimeout(this.timer);
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    this.attempt = 0;
    this._connect();
  }

  close() {
    this.closed = true;
    clearTimeout(this.timer);
    if (this.es) {
      this.es.close();
      this.es = null;
    }
    this._setStatus("idle");
  }
}
