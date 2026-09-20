// Transient notifications (§21.2 "Toasts for errors"). Errors stay until dismissed.

import { $, el } from "./dom.js";

const DEFAULT_MS = { ok: 3500, info: 4500, error: 0 };

/**
 * @param {{title?: string, message?: string, kind?: "error"|"ok"|"info", timeout?: number}} opts
 */
export function toast({ title = "", message = "", kind = "info", timeout = null } = {}) {
  const host = $("toasts");
  if (!host) return null;
  const node = el(
    "div",
    { class: "toast", dataset: { kind }, role: kind === "error" ? "alert" : "status" },
    el(
      "div",
      { class: "toast-body" },
      title ? el("strong", { class: "toast-title", text: title }) : null,
      el("span", { class: "toast-msg", text: message }),
    ),
    el("button", {
      class: "icon-btn",
      type: "button",
      "aria-label": "Dismiss notification",
      text: "×",
      onclick: () => node.remove(),
    }),
  );
  host.append(node);
  const ms = timeout ?? DEFAULT_MS[kind] ?? 4000;
  if (ms > 0) setTimeout(() => node.remove(), ms);
  // Keep the stack short so it never covers the scene.
  while (host.children.length > 4) host.firstChild.remove();
  return node;
}

export const toastError = (title, message) => toast({ title, message, kind: "error" });
export const toastOk = (title, message) => toast({ title, message, kind: "ok" });
