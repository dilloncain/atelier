"""Browser smoke test: every page renders without console errors, and a generation completes.

Run:  python -m tests.ui.smoke   (needs playwright + chromium)
"""
from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from tests.helpers import Env

OUT = Path("/tmp/atelier-shots")
OUT.mkdir(exist_ok=True)


def main() -> int:
    env = Env(step_delay=0.05)
    env.wait_online()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 950}, bypass_csp=True)
        page.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        try:
            run(page, env)
        except Exception:
            page.screenshot(path=str(OUT / "failure.png"))
            for e in errors:
                print(e)
            raise
        browser.close()
    env.app.shutdown()
    real = [e for e in errors if "favicon" not in e and "Failed to load resource" not in e]
    for e in errors:
        print(e)
    print("UI smoke:", "OK" if not real else f"{len(real)} problems")
    return 1 if real else 0


def run(page, env) -> None:
    if True:
        page.goto(env.base + "/#/create")
        page.wait_for_selector(".controls .picker-btn", timeout=10000)
        page.wait_for_function("document.querySelector('#status-text').textContent.includes('ready')", timeout=10000)
        page.fill(".prompt-wrap textarea:not(.neg)", "1girl, solo, smile, {red|blue} dress, outdoors")
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT / "create.png"))
        page.click(".generate-row .btn.primary")
        page.wait_for_selector(".frame", timeout=10000)
        page.wait_for_timeout(250)
        page.screenshot(path=str(OUT / "create-running.png"))
        page.wait_for_selector(".frame.done .frame-img:not(.hidden)", timeout=20000)
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "create-done.png"))
        assert page.locator(".strip button img").count() >= 1, "session strip empty"
        # tags view + popovers
        page.click(".prompt-toolbar .seg button:nth-child(2)")
        page.wait_for_selector(".chip-editor .chip")
        for label in ("Styles", "Snippets", "Wildcards", "Prompt history", "Recipes (saved setups)",
                      "Favourite tags", "Preview the final prompt"):
            page.click(f".prompt-toolbar [aria-label='{label}']")
            page.wait_for_selector(".popover", timeout=5000)
            page.wait_for_timeout(150)
            if label == "Styles":
                page.screenshot(path=str(OUT / "create-styles.png"))
            page.keyboard.press("Escape")
        page.click(".prompt-toolbar .seg button:nth-child(1)")
        # compare grid
        page.locator("details.block summary", has_text="Compare grid").click()
        page.locator("details.block", has_text="Compare grid").locator("input[type=checkbox]").check()
        page.wait_for_timeout(200)
        page.click(".generate-row .btn.primary")
        page.wait_for_selector(".compare-grid", timeout=10000)
        page.wait_for_function("document.querySelectorAll('.compare-grid .cell img').length >= 3", timeout=30000)
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "create-compare.png"))
        page.locator("details.block", has_text="Compare grid").locator("input[type=checkbox]").first.uncheck()

        for route, sel in (("library", ".model-row"), ("library/loras", ".model-row"), ("library/_downloads", "h2"),
                           ("library/_duplicates", "h2"), ("gallery", ".tile"), ("model3d", ".dropzone"), ("krita", ".check-row"),
                           ("system", ".check-row"), ("settings", ".settings-section")):
            page.goto(env.base + "/#/" + route)
            page.wait_for_selector(sel, timeout=10000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT / f"{route.replace('/', '-')}.png"))
        page.goto(env.base + "/#/gallery")
        page.wait_for_selector(".tile")
        page.click(".tile")
        page.wait_for_selector(".lightbox .lb-side .meta-grid", timeout=5000)
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT / "gallery-lightbox.png"))
        page.click(".lightbox .lb-actions .btn.primary")  # reuse settings
        page.wait_for_selector(".controls .picker-btn", timeout=5000)
        page.wait_for_timeout(500)
        val = page.input_value(".prompt-wrap textarea:not(.neg)")
        assert "1girl" in val, f"reuse settings failed: {val!r}"
        page.set_viewport_size({"width": 900, "height": 900})
        page.goto(env.base + "/#/create")
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "create-narrow.png"), full_page=True)


if __name__ == "__main__":
    sys.exit(main())
