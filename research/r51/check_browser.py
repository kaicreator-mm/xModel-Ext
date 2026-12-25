"""Run with the loopback demo started. Uses synthetic configuration only."""
import json
import os
import shutil

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM") or shutil.which("chromium"))
    for width in (1280, 390):
        page = browser.new_page(viewport={"width": width, "height": 900})
        page.goto("http://127.0.0.1:8751/")
        loc = page.locator
        submit = loc("button").click
        submit()
        expect(loc("#result")).to_be_visible()
        initial = loc("#identity").inner_text()
        loc("#rank").fill("12")
        expect(loc("#result")).to_be_hidden()
        submit()
        expect(loc("#trace")).to_contain_text("手动")
        assert json.loads(loc("#config").inner_text())["alpha"] == 24
        assert initial != loc("#identity").inner_text()
        loc("#example").select_option("hf7")
        loc("#preset").select_option("双向试配")
        submit()
        expect(loc("#config")).to_contain_text("7b")
        assert json.loads(loc("#config").inner_text())["alpha"] == 32
        loc("#example").select_option("trl")
        submit()
        expect(loc("#config")).to_contain_text("SFTConfig")
        loc("#device").select_option("V100")
        submit()
        expect(loc("#status")).to_contain_text("CPU")
        expect(loc("#identity")).to_be_empty()
        loc("#device").select_option("CPU")
        loc("#data").select_option("DEV_SELECTION")
        submit()
        expect(loc("#status")).to_contain_text("FIT")
        expect(loc("#result")).to_be_hidden()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.close()
        print(width, "OK")
    browser.close()
