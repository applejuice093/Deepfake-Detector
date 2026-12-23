"""Static checks on the browser UI. There is no JS test runner in this repo,
so these guard a few behaviours that earlier fixes depend on."""
import os
import re

FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")


def _read(name):
    with open(os.path.join(FRONTEND, name), encoding="utf-8") as fh:
        return fh.read()


def test_stale_indicators_are_cleared_on_reset_and_new_upload():
    js = _read("index.js")
    assert "function clearIndicators(" in js
    reset = js[js.index("function resetUpload("):]
    reset = reset[:reset.index("\n}\n")]
    assert "clearIndicators(type)" in reset
    handle = js[js.index("function handleFile("):]
    handle = handle[:handle.index("\n}\n")]
    assert "clearIndicators(type)" in handle


def test_api_errors_are_rendered_as_text_not_objects():
    js = _read("index.js")
    assert "describeApiDetail(" in js
    # Passing a detail list straight into Error() produced "[object Object]".
    assert "detail = body.detail" not in js


def test_results_are_built_without_innerhtml_of_api_data():
    js = _read("index.js")
    # innerHTML is only used for fixed button labels, never for API values.
    for value in re.findall(r"innerHTML\s*=\s*(.+);", js):
        assert "data" not in value and "detail" not in value, value


def test_drop_zones_are_keyboard_accessible():
    html = _read("index.html")
    zones = re.findall(r'<div class="drop-zone"[^>]*>', html)
    assert len(zones) == 3
    for zone in zones:
        assert 'role="button"' in zone and 'tabindex="0"' in zone, zone


def test_toast_is_announced_to_screen_readers():
    html = _read("index.html")
    toast = re.search(r'<div id="toast"[^>]*>', html).group(0)
    assert 'role="status"' in toast and 'aria-live="polite"' in toast


def test_page_declares_language_and_viewport():
    html = _read("index.html")
    assert '<html lang="en">' in html
    assert 'name="viewport"' in html


def test_stylesheet_keeps_crlf_line_endings():
    with open(os.path.join(FRONTEND, "index.css"), "rb") as fh:
        css = fh.read()
    assert css.count(b"\r\n") == css.count(b"\n")
