from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(Path("docs/index.html").resolve().as_uri())
    assert page.locator("[data-date]").count() == 23
    page.click("#play")
    assert page.locator("tbody tr").count() == 22
    assert "Status" not in page.inner_text("main")
    page.locator("#mix").press("ArrowLeft")
    page.click("#reveal")
    assert "Your MAE" in page.inner_text("main")
    page.set_viewport_size({"width":390,"height":840})
    page.select_option("#season","all")
    page.click("#overview")
    assert page.locator("[data-date]").count() == 71
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.goto(Path("docs/seasons.html").resolve().as_uri())
    assert page.locator("#bars button").count() == 76
    page.select_option("#mode","lap_gain")
    page.select_option("#year","1951")
    assert "Training ended in 1950" in page.inner_text("#scores")
    assert not errors, errors
    browser.close()
