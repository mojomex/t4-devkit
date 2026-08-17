"""Wrap the report into a standalone HTML file that opens straight from disk.

`report.html` is written for a host that supplies the document shell and a CSS reset, so on
its own it has no doctype, head or body. This adds those, plus a theme switch -- a hosted
viewer gets one from the page around it, but someone opening the file from an email has only
their OS setting to go on.

Nothing is fetched at runtime either way: the styles, the data and the chart code are already
inline, and the only URL in the file is the SVG namespace, which is an identifier rather than
a request.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="color-scheme" content="light dark" />
<meta name="description"
      content="Single-frame lossless compression benchmark of the t4pack LiDAR codec against 81 HDF5 and Zarr configurations." />
<style>
  /* Stands in for the reset the hosted page supplies. */
  *, *::before, *::after { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; }
  img, svg { max-width: 100%; }
</style>
"""

TOGGLE_STYLE = """<style>
  .theme-switch {
    position: fixed;
    top: 1rem;
    right: 1rem;
    z-index: 30;
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-soft);
    background: var(--panel);
    border: 1px solid var(--rule);
    border-radius: 2px;
    padding: 0.45rem 0.7rem;
    cursor: pointer;
    box-shadow: var(--shadow);
  }
  .theme-switch:hover { color: var(--ink); }
  @media print { .theme-switch { display: none; } }
</style>
"""

TOGGLE_BODY = """<button class="theme-switch" id="themeSwitch" type="button">
  <span id="themeSwitchLabel">Dark mode</span>
</button>
<script>
  (() => {
    const root = document.documentElement;
    const button = document.getElementById("themeSwitch");
    const label = document.getElementById("themeSwitchLabel");
    const system = matchMedia("(prefers-color-scheme: dark)");
    const KEY = "t4pack-report-theme";

    let stored = null;
    try { stored = localStorage.getItem(KEY); } catch { /* file:// with storage blocked */ }
    if (stored === "light" || stored === "dark") root.setAttribute("data-theme", stored);

    const active = () => root.getAttribute("data-theme") || (system.matches ? "dark" : "light");
    const sync = () => { label.textContent = active() === "dark" ? "Light mode" : "Dark mode"; };

    button.addEventListener("click", () => {
      const next = active() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem(KEY, next); } catch { /* ignore */ }
      sync();
    });
    system.addEventListener("change", sync);
    sync();
  })();
</script>
"""


def main() -> None:
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=here / "report.html")
    parser.add_argument("--out", type=Path, default=here / "t4pack-benchmark.html")
    args = parser.parse_args()

    source = args.report.read_text()

    # Everything up to and including the stylesheet belongs in <head>; the rest is the page.
    match = re.search(r"</style>", source)
    if match is None:
        raise SystemExit(f"{args.report}: no </style> found, cannot split head from body")
    head_content = source[: match.end()]
    body_content = source[match.end() :].lstrip("\n")

    document = (
        HEAD
        + head_content
        + "\n"
        + TOGGLE_STYLE
        + "</head>\n<body>\n"
        + body_content.rstrip()
        + "\n"
        + TOGGLE_BODY
        + "</body>\n</html>\n"
    )
    args.out.write_text(document)

    if "http://" in document.replace("http://www.w3.org/2000/svg", ""):
        raise SystemExit("refusing to write: an external http reference crept in")
    if "https://" in document:
        raise SystemExit("refusing to write: an external https reference crept in")

    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB, no external references)")


if __name__ == "__main__":
    main()
