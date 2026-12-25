"""Both published pages open with the ImpactMojo bar and share one stylesheet.

The files in docs/site-chrome are copies. A missing file, a second theme key or a
page without the bar all render without an error.
"""
import re

import pytest

from conftest import ROOT

DOCS = ROOT / "docs"
BAR = DOCS / "site-chrome"
PAGES = {name: (DOCS / name).read_text(encoding="utf-8") for name in ("index.html", "charts.html")}


@pytest.mark.parametrize("name", PAGES)
def test_the_page_opens_with_the_bar(name):
    html = PAGES[name]
    assert re.search(r"<body>\s*<div class=\"im-bar-slot\" data-im-bar", html)
    key = re.search(r'data-theme-key="([^"]+)"', html)[1]
    assert f"localStorage.getItem('{key}')" in html.split("</head>")[0]


@pytest.mark.parametrize("name", PAGES)
def test_every_local_file_the_page_names_is_there(name):
    refs = re.findall(r'(?:href|src)="(?!https?:|mailto:|#|data:)([^"#]+)', PAGES[name])
    assert {"site-chrome/favicon.png", "site-chrome/site-chrome.js", "site.css"} <= set(refs)
    for ref in refs:
        assert (DOCS / ref).is_file(), ref


@pytest.mark.parametrize("sheet", [BAR / "site-chrome.css", DOCS / "site.css"])
def test_every_font_the_stylesheets_name_is_there(sheet):
    for ref in re.findall(r"url\('([^']+)'\)", sheet.read_text(encoding="utf-8")):
        assert (sheet.parent / ref).is_file(), ref


@pytest.mark.parametrize("name", PAGES)
def test_the_address_is_the_one_in_cname(name):
    host = (DOCS / "CNAME").read_text(encoding="utf-8").strip()
    assert re.search(r'rel="canonical" href="https://([^/"]+)', PAGES[name])[1] == host
