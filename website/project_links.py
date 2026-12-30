"""Shared project links for the website and its standalone HTML edition."""
import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/RSI-3D/RSI-3D"
COMMUNITY = (
    ("discord", "Discord", "https://discord.gg/C3SHp3W97"),
    ("reddit", "Reddit · r/RSI_3D", "https://www.reddit.com/r/RSI_3D/"),
)
PAGES = ("index.html", "blog.html", "cases.html", "agentic-gs/index.html")

# Mark source: https://github.com/primer/octicons
MARK = """<!-- Mark GitHub, Octicons
MIT License

Copyright (c) 2026 GitHub Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
-->
<svg viewBox="0 0 24 24" width="21" height="21" fill="currentColor" aria-hidden="true">
<path d="M10.226 17.284c-2.965-.36-5.054-2.493-5.054-5.256 0-1.123.404-2.336 1.078-3.144-.292-.741-.247-2.314.09-2.965.898-.112 2.111.36 2.83 1.01.853-.269 1.752-.404 2.853-.404 1.1 0 1.999.135 2.807.382.696-.629 1.932-1.1 2.83-.988.315.606.36 2.179.067 2.942.72.854 1.101 2 1.101 3.167 0 2.763-2.089 4.852-5.098 5.234.763.494 1.28 1.572 1.28 2.807v2.336c0 .674.561 1.056 1.235.786 4.066-1.55 7.255-5.615 7.255-10.646C23.5 6.188 18.334 1 11.978 1 5.62 1 .5 6.188.5 12.545c0 4.986 3.167 9.12 7.435 10.669.606.225 1.19-.18 1.19-.786V20.63a2.9 2.9 0 0 1-1.078.224c-1.483 0-2.359-.808-2.987-2.313-.247-.607-.517-.966-1.034-1.033-.27-.023-.359-.135-.359-.27 0-.27.45-.471.898-.471.652 0 1.213.404 1.797 1.235.45.651.921.943 1.483.943.561 0 .92-.202 1.437-.719.382-.381.674-.718.944-.943"/>
</svg>"""

STYLE = """
header a.repoLink{display:inline-flex;align-items:center;justify-content:center;gap:7px;
 flex:none;min-height:36px;font:500 15px/1.25 Inter,Arial,sans-serif;letter-spacing:-.015em;
 text-decoration:none;color:#d9e5fa;white-space:nowrap}
header a.repoLink svg{width:21px;height:21px;fill:currentColor;stroke:none}
header a.repoLink:hover{color:white}
#top.onPaper .repoLink{color:#314560}
#top.onPaper .repoLink:hover{color:#2454d3}
#top .headrow .actions{gap:20px}
.navbar .repoTools{display:flex;align-items:center;gap:20px}
#contribute .communityLinks{display:flex;align-items:center;gap:8px}
#contribute a.chatLink{display:inline-flex;align-items:center;border-radius:8px}
#contribute .chatLink img{display:block;width:108px;height:auto}
#contribute .chatLink:hover{box-shadow:0 0 0 2px #5865f253}
@media(max-width:1199px){header a.repoLink span{display:none}}
@media(max-width:1019px){
 #top .headrow .actions,.navbar .repoTools{gap:13px}
 .navbar .repoTools #lang{padding-left:12px}
}
@media(max-width:925px){
 #top .head>.repoLink{margin-left:auto}
 #top .head #language{margin-left:0}
}
@media(max-width:820px){.navbar .repoTools #lang{padding-left:0}}
@media(max-width:750px){
 #contribute .inviteLinks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 #contribute .inviteLinks button{justify-content:center}
 #contribute .communityLinks{grid-column:1/-1;grid-row:2}
 #contribute .inviteLinks .guide{grid-column:2;grid-row:2;justify-self:end;width:max-content;margin:0}
}
@media(max-width:399px){
 #contribute .chatLink img{width:86px}
 #contribute .communityLinks{gap:5px}
}
@media(max-width:460px){
 #top .headrow .actions,.navbar .repoTools{gap:10px}
 #top .headrow,.navbar{column-gap:7px}
 header a.repoLink svg{width:19px;height:19px}
 #top .head #language svg{display:none}
}
@media(max-width:370px){
 #top .headrow #language svg,.navbar .repoTools #lang svg{display:none}
 #top .headrow .brand-link,.navbar .brand{font-size:15px;gap:5px}
 .navbar .brand svg{width:25px;height:25px}
 #top .head .brand{font-size:14px;gap:5px}
 #top .head #parentProject{gap:5px}
}
"""


def with_links(name, html, repository=""):
    """Insert the shared navigation after the individual pages are assembled."""
    if name not in PAGES or '<style id="projectLinks">' in html:
        return html
    html = html.replace("</head>", '<style id="projectLinks">' + STYLE + "</style>\n</head>", 1)
    if 'class="repoLink"' in html:  # Blog rebuilt from an already linked header.
        return html
    url = repository or REPO
    link = (f'<a class="repoLink" href="{url}" aria-label="GitHub" title="RSI-3D on GitHub" '
            f'target="_blank" rel="noopener noreferrer">{MARK}<span>GitHub</span></a>')
    # The directory uses a two-column grid with the language switch on the right.
    button_id = "lang" if name == "cases.html" else "language"
    position = html.index(f'id="{button_id}"')
    start = html.rindex("<button", 0, position)
    end = html.index("</button>", position) + len("</button>")
    tools = link + "\n" + html[start:end]
    if name == "cases.html":
        tools = '<div class="repoTools">' + tools + "</div>"
    html = html[:start] + tools + html[end:]
    if name == "index.html":
        items = []
        for key, label, href in COMMUNITY:
            badge = ROOT / f".github/community/{key}.svg"
            src = base64.b64encode(badge.read_bytes()).decode("ascii")
            items.append(
                f'<a class="chatLink" href="{href}" target="_blank" rel="noopener noreferrer" '
                f'title="{label}"><img alt="{label}" width="104" height="32" '
                f'src="data:image/svg+xml;base64,{src}"></a>'
            )
        chat = '<div class="communityLinks">' + "".join(items) + "</div>"
        pos = html.index('<a class="guide" data-guide')
        html = html[:pos] + chat + "\n        " + html[pos:]
    return html


def add_links(site, repository=""):
    for name in PAGES:
        page = site / name
        page.write_text(with_links(name, page.read_text(), repository))
