"""Drive the running app in a real Chromium: the parts ``AppTest`` cannot reach.

    pip install playwright && playwright install chromium
    python -m tests.browser_check [--shots DIR] [--embedder minilm]

Starts its own Streamlit server. Firecrawl and NVIDIA are ALWAYS the local stand-in, so this
uses no keys or credits and proves nothing about the live services.
Not collected by pytest. Exit code 0 only if every check passes.
"""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from tests.standin import start_server

ROOT = Path(__file__).resolve().parent.parent
RESULTS: list[tuple[bool, str]] = []


def check(name, fn):
    try:
        fn()
        RESULTS.append((True, name))
    except Exception as exc:  # noqa: BLE001 - report all checks
        RESULTS.append((False, name))
        print("   ", str(exc).strip().split("\n")[0][:300])
    print("PASS" if RESULTS[-1][0] else "FAIL", name)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--embedder", default="hashing")
    args = ap.parse_args()
    server, base = start_server()
    tmp = tempfile.TemporaryDirectory()
    work = Path(tmp.name)
    port = free_port()
    env = {**os.environ, "RAGCHAT_EMBEDDER": args.embedder, "RAGCHAT_DATA_DIR": str(work / "data"),
           "RAGCHAT_PERSIST": "true", "RAGCHAT_LLM_BASE_URL": base + "/v1", "RAGCHAT_FIRECRAWL_BASE_URL": base,
           "NVIDIA_API_KEY": "", "FIRECRAWL_API_KEY": ""}
    log = open(work / "server.log", "w")
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", f"--server.port={port}",
                            "--server.address=127.0.0.1"], cwd=ROOT, env=env, stdout=log, stderr=log)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "/_stcore/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            run_checks(browser, url, work, args.shots)
            browser.close()
    finally:
        app.terminate()
        app.wait(10)
        server.shutdown()
        server.server_close()
        log.close()
        errors = [ln for ln in (work / "server.log").read_text().splitlines() if "Traceback" in ln]
        check("Server log has no tracebacks", lambda: expect_equal(errors, []))
        tmp.cleanup()
    print(f"\n{sum(ok for ok, _ in RESULTS)}/{len(RESULTS)} browser checks passed")
    return 0 if all(ok for ok, _ in RESULTS) else 1


def expect_equal(a, b):
    assert a == b, f"{a!r} != {b!r}"


def run_checks(browser, url, work, shots):
    page = browser.new_page(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    page.set_default_timeout(15000)
    side = page.locator('[data-testid="stSidebar"]')
    cards = side.locator(".file-list-item")
    messages = page.locator('[data-testid="stChatMessage"]')

    def shot(name, target=None):
        if shots:
            shots.mkdir(parents=True, exist_ok=True)
            (target or page).screenshot(path=str(shots / f"{name}.png"))

    def button(name):
        return side.get_by_role("button", name=name)

    def upload(*files):
        side.locator('input[type="file"]').set_input_files([str(f) for f in files])

    def ask(text):
        before = messages.count()
        box = page.locator('[data-testid="stChatInput"] textarea')
        box.fill(text)
        box.press("Enter")
        expect(messages).to_have_count(before + 2)
        expect(messages.last.locator(".badge")).to_be_visible()

    def startup():
        page.goto(url)
        expect(page.get_by_text("No documents loaded yet")).to_be_visible(timeout=60000)
        expect(button("Crawl and index")).to_be_visible()
        assert "kb=" in page.url
        shot("1-start")

    check("Startup: page, sidebar controls, empty state, workspace link", startup)

    def uploads():
        upload(*sorted((ROOT / "samples").iterdir()))
        expect(cards).to_have_count(4, timeout=60000)

    check("File upload: PDF, DOCX, CSV and Markdown are indexed and listed", uploads)

    def bad_upload():
        bad = work / "broken.pdf"
        bad.write_bytes(b"this is not a pdf")
        upload(bad)
        expect(side.locator('[data-testid="stAlert"]')).to_contain_text("broken.pdf")
        expect(cards).to_have_count(4)
        button("Dismiss messages").click()
        expect(side.locator('[data-testid="stAlert"]')).to_have_count(0)

    check("Invalid file shows an error that can be dismissed", bad_upload)

    def website():
        side.get_by_text("Crawl options").click()
        side.get_by_label("Firecrawl API key").fill("fc-test")
        side.get_by_label("Firecrawl API key").press("Enter")
        side.get_by_label("Website URL").fill("93.184.215.14")
        side.get_by_label("Website URL").press("Enter")
        button("Crawl and index").click()
        expect(side.get_by_text("Indexed 2 page(s)")).to_be_visible()
        expect(cards).to_have_count(5)

    check("Website: URL input, crawl options, progress status, listed source", website)

    def bad_url():
        side.get_by_label("Website URL").fill("http://localhost")
        side.get_by_label("Website URL").press("Enter")
        button("Crawl and index").click()
        expect(side.get_by_text("Local and internal addresses are not allowed")).to_be_visible()

    check("Website: internal address is rejected with a message", bad_url)

    def chat():
        side.get_by_text("NVIDIA API key (optional)").click()
        side.get_by_label("NVIDIA API key").fill("nv-test")
        side.get_by_label("NVIDIA API key").press("Enter")
        expect(side.get_by_text("Retrieval-only mode: add")).to_have_count(0)
        ask("Within how many days are returns accepted?")
        expect(messages.last).to_contain_text("45 days")
        expect(button("Export chat")).to_be_visible()

    check("Chat: question, streamed answer, Export button appears at once", chat)

    def citations():
        messages.last.get_by_text("Sources (").click()
        link = messages.last.locator('a[href="https://shop.example.com/returns"]')
        expect(link).to_be_visible()
        expect_equal(link.get_attribute("target"), "_blank")
        expect(messages.last.locator(".source-snippet").first).to_be_visible()
        page.wait_for_timeout(800)  # let the expander animation finish before the screenshot
        shot("2-answer-with-sources")

    check("Citations: sources expand with a clickable web link", citations)

    def history_and_filter():
        side.locator('[data-testid="stMultiSelect"]').click()
        page.get_by_role("option", name="release_notes.md").click()
        page.keyboard.press("Escape")
        ask("When will API v1 be removed?")
        expect(messages).to_have_count(4)
        messages.last.get_by_text("Sources (").click()
        expect(messages.last.locator(".source-doc").first).to_contain_text("release_notes.md")
        names = set(messages.last.locator(".source-doc").all_inner_texts())
        expect_equal(names, {"📄 release_notes.md"})

    check("History is kept and the source filter limits citations", history_and_filter)

    def export():
        with page.expect_download() as info:
            button("Export chat").click()
        text = Path(info.value.path()).read_text(encoding="utf-8")
        assert "When will API v1 be removed?" in text and "release_notes.md" in text

    check("Export downloads the transcript with sources", export)

    def clear_and_reload():
        button("Clear chat").click()
        expect(messages).to_have_count(0)
        page.reload()
        expect(cards).to_have_count(5, timeout=60000)

    check("Clear chat; a page reload restores the saved knowledge base", clear_and_reload)

    def remove():
        button("✕").first.click()
        expect(cards).to_have_count(4)

    check("Removing one source updates the list", remove)

    def collapse():
        side.hover()
        page.locator('[data-testid="stSidebarCollapseButton"] button').click()
        expect(side).to_have_attribute("aria-expanded", "false")
        opener = page.locator('[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]')
        expect(opener).to_be_visible()
        opener.click()
        expect(side).to_have_attribute("aria-expanded", "true")

    check("Sidebar can be collapsed and reopened", collapse)

    def reset():
        button("Remove all sources").click()
        expect(cards).to_have_count(0)
        expect(page.get_by_text("No documents loaded yet")).to_be_visible()

    check("Remove all sources returns to the empty state", reset)

    def mobile():
        phone = browser.new_page(viewport={"width": 390, "height": 844})
        phone.goto(url)
        expect(phone.get_by_text("AI Document Assistant").first).to_be_visible(timeout=60000)
        phone.wait_for_timeout(1000)
        shot("3-phone", phone)
        width = phone.evaluate("document.documentElement.scrollWidth")
        assert width <= 390, f"page is {width}px wide"
        bar = phone.locator('[data-testid="stSidebar"]')
        if bar.get_attribute("aria-expanded") != "true":
            phone.locator('[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]').click()
        expect(bar).to_have_attribute("aria-expanded", "true")
        phone.close()

    check("Phone width: no sideways scroll and the sidebar is reachable", mobile)


if __name__ == "__main__":
    raise SystemExit(main())
