"""Render overview.html to ../../figures/overview.png and .pdf with Playwright + headless Chromium.
Needs: playwright (pip) and a Chromium; set CHROME to its path (e.g. chrome-headless-shell)."""
import os, pathlib
from playwright.sync_api import sync_playwright
HERE = pathlib.Path(__file__).parent.resolve(); OUT = HERE.parent.parent / "figures"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
    pg = b.new_page(viewport={"width": 2400, "height": 1000}, device_scale_factor=1)
    pg.goto((HERE / "overview.html").as_uri()); pg.wait_for_timeout(500)
    h = pg.evaluate("document.body.scrollHeight")
    pg.set_viewport_size({"width": 2400, "height": h})
    pg.screenshot(path=str(OUT / "overview.png"), full_page=True)
    pg.pdf(path=str(OUT / "overview.pdf"), width="2400px", height=f"{h + 2}px", print_background=True, page_ranges="1")
    print("height", h)
    pg2 = b.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=2)
    pg2.goto((HERE / "crops.html").as_uri()); pg2.wait_for_timeout(500)
    for el in pg2.query_selector_all("body > div"):
        el.screenshot(path=str(OUT / f"{el.get_attribute('id')}.png"))
    b.close()
