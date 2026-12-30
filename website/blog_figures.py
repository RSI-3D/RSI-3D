"""Embed the existing Bench and Agentic GS figures in the launch article.

Templates are built once per site. Only the selected article activates the
frames. Their scripts, fonts, source data and images work from file://.
"""
import base64
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
INTRO = "2026-12-30-why-rsi-3d"
PANELS = {"fast": "pair", "light": "pair", "cost": "cost", "garden": "garden"}
MOBILE = {"fastgs": "fastgs-training", "leaderboard": "leaderboard", "findings": "findings"}


def data_uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def styles(root, files, asset_url):
    css = "\n".join((root / "assets" / file).read_text() for file in files)
    for font in sorted((root / "assets/fonts").iterdir()):
        css = css.replace("fonts/" + font.name, asset_url(font, "font/" + font.suffix[1:]))
    return css


def section(text, start, stop):
    """Take a delimited snippet. A change to the source markers fails the build."""
    i = text.index(start)
    return text[i:text.index(stop, i + len(start))]


def element(html, opening, tag):
    close = f"</{tag}>"
    return section(html, opening, close) + close


def with_icons(html, body):
    symbols = "".join(re.findall(r"<symbol .*?</symbol>", html))
    return '<svg style="position:absolute;width:0;height:0" aria-hidden="true">' + symbols + "</svg>" + body


def document(css, body, script):
    return (
        '<!doctype html><html lang="LANGUAGE" data-which="WHICH"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<style>html,body{min-height:0!important;margin:0!important;background:white;'
        'overflow:hidden!important;min-width:0!important;padding:0!important}'
        + css + '\n[hidden]{display:none!important}</style><body>' + body +
        '<script>\n' + script + '\n</script></body></html>'
    )


LOCALE = """
const zh = document.documentElement.lang === 'zh-CN';
const t = (en, cn) => zh ? cn : en;
if (zh) {
  document.querySelectorAll('[data-z]').forEach(a => a.textContent = a.dataset.z);
  document.querySelectorAll('[data-label]').forEach(a => a.setAttribute('aria-label', a.dataset.label));
}
"""


def comparison(root, asset_url=data_uri):
    # The Fast and Light controllers share a dataset and quality selector.
    # Keep both in the frame and show the one named by its article figure.
    html = (root / "index.html").read_text()
    body = element(html, '<section class="wrap comparison"', "section")

    def csv_link(match):
        path = root / match[1]
        return f'href="{asset_url(path, "text/csv;charset=utf-8")}" download="{path.name}"'

    body = re.sub(r'href="(data/[\w-]+[.]csv)" download', csv_link, body)
    css = styles(root, ["design.css"], asset_url) + """
.wrap.comparison,figure#performance,figure#compression{display:block;width:100%!important;max-width:none!important;margin:0!important;border:0!important;padding:0!important}
.wrap.comparison{padding:7px 3px 10px!important}
html[data-which="fast"] #compression,html[data-which="light"] #performance,.performanceHead,.rdBottom,.plotCaption,#plotFinding,#rdFinding{display:none!important}
"""
    files = ("measurements.js", "compression.js", "figure.js", "rate.js")
    scripts = "\n".join((root / "assets" / file).read_text() for file in files)
    body = '<div id="top" hidden></div>' + with_icons(html, body)
    return document(css, body, LOCALE + scripts + "\nfigureLanguage();")


def solution_links(db):
    # A point opens the same per-task submission as the corresponding leaderboard cell.
    history = Path("bench/history/gaussian-splatting")
    with (ROOT / history / "results/index.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = list(csv.DictReader(stream))
    agents = db["names"]
    if [row["model"] for row in index] != agents * len(db["tasks"]):
        raise ValueError("Submission index and leaderboard have different orders")
    links = []
    for row in index:
        path = history / "solutions" / row["task"] / row["agent"] / "README.md"
        if not (ROOT / path).is_file():
            raise ValueError(f"Missing submission {path}")
        links.append(path.as_posix())
    return json.dumps(links)


def frontier(root, asset_url=data_uri):
    html = (root / "index.html").read_text()
    body = element(html, '<section id="frontier"', "section")
    for name in ("frontier.csv", "costs.csv"):
        body = body.replace(f'href="{name}"', 'href="' + asset_url(root / name, "text/csv;charset=utf-8") + '"')
    body = '<main class="wrap"><div id="bench">' + body + "</div></main>"
    css = styles(root, re.findall(r'href="assets/([\w-]+[.]css)"', html), asset_url) + """
main.wrap,#bench,#frontier{display:block!important;width:100%!important;max-width:none!important;padding:0!important;margin:0!important;border:0!important}
main.wrap{padding:6px 5px 8px!important}
#frontier h2#costTitle{font:625 1.48rem/1.35 Inter,"Noto Sans CJK SC",sans-serif;letter-spacing:-.025em}
#costMethod,#scatter figcaption{display:none!important}
@media(max-width:640px){#frontier h2#costTitle{font-size:21px}}
"""
    records = (root / "assets/records.js").read_text()
    fields = dict(re.findall(r"^const (DB|ECON|EN)=(.*);$", records, re.MULTILINE))
    names = ("DB", "ECON", "EN")
    data = "\n".join(f"const {name}={fields[name]};" for name in names)
    main = (root / "assets/bench.js").read_text()
    setup = section(main, "const $=s=>document.getElementById(s), {hours,names,cells}=DB;", "function localize(){")
    setup = setup.replace("let zh=false,tasks=EN.tasks;", "const zh=document.documentElement.lang==='zh-CN',tasks=zh?DB.tasks:EN.tasks;")
    setup += section(main, "const stride=names.length;", "const option=(j,s)")
    setup += "const lookup=" + solution_links(json.loads(fields["DB"])) + ";\n"
    setup += """
for (const apply of staticLabels) apply();
const reduced = true;
function openCell(i) {
  window.open('https://github.com/RSI-3D/RSI-3D/blob/main/'+lookup[i], '_blank', 'noopener,noreferrer');
}
"""
    # Only the main page has a live leaderboard listening to the cost controls.
    chart = section(main, "(function costChart(){", "\n})();") + "\n})();"
    chart = chart.replace("draw();inspect(selected);grid();details()", "draw();inspect(selected)")
    chart = chart.replace(section(chart, "$('grid').addEventListener(", "$('taskCosts').onclick="), "")
    return document(css, body, data + "\n" + setup + "\n" + chart)


def garden(root, asset_url=data_uri):
    html = (root / "index.html").read_text()
    body = with_icons(html, element(html, '<figure class="residualExample">', "figure"))
    css = styles(root, ["design.css"], asset_url) + """
.residualExample{margin:0!important;padding:0 0 5px!important}
"""
    js = (root / "assets/app.js").read_text()
    setup = section(js, "const $=", "const scenes=") + LOCALE
    setup += section(js, "const ico=", "const html=")
    names = ("residual-on.webp", "residual-off.webp")
    images = {name: asset_url(root / "assets/media" / name, "image/webp") for name in names}
    setup += "const sources=" + json.dumps(images) + ";const asset=k=>sources[k];\n"
    setup += section(js, "let expanded=null;", "let controlCase='allocation'")
    setup += next(line for line in js.splitlines() if "residualDemo.mark(" in line)
    return document(css, body, setup)


def templates(site, posts, asset_url=data_uri):
    """Only this article uses the first Gaussian Splatting release."""
    if not any(post["id"] == INTRO for post in posts):
        return {}
    study = site / "agentic-gs"
    media = {
        "article": INTRO, "panels": PANELS, "pair": comparison(study, asset_url),
        "cost": frontier(site, asset_url), "garden": garden(study, asset_url),
    }
    for lang in ("en", "zh"):
        for key, stem in MOBILE.items():
            folder = ROOT / "website/readme"
            if key == "fastgs":
                asset = asset_url(folder / f"{stem}-{lang}-mobile.svg", "image/svg+xml")
            else:
                asset = asset_url(folder / f"{stem}-{lang}-mobile.png", "image/png")
            media[key + "-" + lang] = asset
    return media
