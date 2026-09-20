// Left drawer: job history — thumbnail, title/slug, purpose, state, date (§21.2).

import { fileUrl } from "../api.js";
import { $, clear, el, fmtDate, show } from "./dom.js";
import { stateKind } from "./states.js";

function thumb(job) {
  // The list row does not say which stills exist, so ask for the first keyframe optimistically
  // (it is there from CHECK onwards) and swap in the placeholder if it 404s.
  const rel = job.has_final ? "render/thumbnail.jpg" : "preview/key_0.png";
  const img = el("img", {
    class: "job-thumb",
    src: fileUrl(job.id, rel),
    alt: "",
    loading: "lazy",
    decoding: "async",
  });
  img.addEventListener("error", () => {
    img.replaceWith(el("div", { class: "job-thumb placeholder", "aria-hidden": "true" }));
  });
  return img;
}

function item(job, selectedId, onSelect) {
  const selected = job.id === selectedId;
  const name = job.title || job.slug || job.id;
  const node = el(
    "li",
    { role: "presentation" },
    el(
      "button",
      {
        class: "job-item",
        type: "button",
        role: "option",
        "aria-selected": String(selected),
        title: `${name}\n${job.id}`,
        onclick: () => onSelect(job.id),
      },
      thumb(job),
      el(
        "div",
        { class: "job-meta" },
        el("span", { class: "job-name", text: name }),
        el(
          "span",
          { class: "job-sub" },
          el("span", { class: "state-chip", dataset: { kind: stateKind(job.state) }, text: job.state }),
          job.queued ? el("span", { class: "badge badge-queued", text: "queued" }) : null,
          el("span", { text: `${job.purpose || "auto"} · ${fmtDate(job.created_at)}` }),
        ),
      ),
    ),
  );
  return node;
}

/** Re-render the whole list; it is short (tens of jobs) and this keeps state handling trivial. */
export function renderJobList(jobs, selectedId, onSelect) {
  const list = $("job-list");
  const empty = $("job-list-empty");
  clear(list);
  for (const job of jobs) list.append(item(job, selectedId, onSelect));
  show(empty, jobs.length === 0);
  show(list, jobs.length > 0);
}
