// Minimal anchored popover: one open at a time, Escape closes, click outside closes,
// focus moves into the panel and back to the trigger. No <dialog> so the scene stays visible
// and un-dimmed behind it.

import { $ } from "./dom.js";

const open = new Set();

function onDocPointerDown(ev) {
  for (const p of [...open]) {
    if (!p.panel.contains(ev.target) && !p.anchor.contains(ev.target)) p.close();
  }
}

function onDocKeyDown(ev) {
  if (ev.key !== "Escape") return;
  for (const p of [...open]) p.close();
}

document.addEventListener("pointerdown", onDocPointerDown, true);
document.addEventListener("keydown", onDocKeyDown);

export class Popover {
  constructor(panelId, anchorId) {
    this.panel = $(panelId);
    this.anchor = $(anchorId);
    this.onClose = null;
  }

  get isOpen() {
    return !this.panel.hidden;
  }

  show() {
    for (const p of [...open]) if (p !== this) p.close();
    this.panel.hidden = false;
    this.anchor.setAttribute("aria-expanded", "true");
    open.add(this);
    // Land on the current choice when there is one, otherwise the first control.
    const target =
      this.panel.querySelector('[aria-checked="true"]') ||
      this.panel.querySelector(
        'button:not([disabled]), [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
      );
    if (target) target.focus();
  }

  close() {
    if (!this.isOpen) return;
    this.panel.hidden = true;
    this.anchor.setAttribute("aria-expanded", "false");
    open.delete(this);
    if (document.activeElement && this.panel.contains(document.activeElement)) this.anchor.focus();
    if (this.onClose) this.onClose();
  }

  toggle() {
    this.isOpen ? this.close() : this.show();
  }
}
