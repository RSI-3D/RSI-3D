"""Build the standalone Blog page and its portable copy with the standard library."""
from datetime import date
from html import escape
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit

from blog_figures import data_uri, templates

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "blog"
POSTS = HERE.parent / "blog/posts"


def inline(text):
    """Escape author HTML and support emphasis, inline code and HTTPS links."""
    def token(m):
        if m[1] is not None:
            return "<strong>" + escape(m[1]) + "</strong>"
        if m[2] is not None:
            return "<code>" + escape(m[2]) + "</code>"
        link = urlsplit(m[4])
        if link.scheme != "https" or not link.hostname or link.username or link.password:
            raise ValueError("Blog links must be public HTTPS URLs")
        return f'<a href="{escape(m[4])}" target="_blank" rel="noopener noreferrer">{escape(m[3])}</a>'

    out, pos = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*|\x60([^\x60]+)\x60|\[([^\]]+)\]\(([^)\s]+)\)", text):
        out.extend([escape(text[pos:m.start()]), token(m)])
        pos = m.end()
    return "".join(out) + escape(text[pos:])


def page_assets(site, posts):
    """Reuse published media in srcdoc frames and copy only blog illustrations."""
    def url(path, _mime):
        if path.is_relative_to(site):
            return path.relative_to(site).as_posix()
        # Article filenames and slugs are checked by article() and read_posts().
        folder = path.parent.name if path.is_relative_to(posts) else "mobile"
        target = site / "assets" / "blog" / folder / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return target.relative_to(site).as_posix()
    return url


def article(path, asset_url=data_uri):
    lines = path.read_text(encoding="utf-8-sig").strip().splitlines()
    if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
        raise ValueError(f"{path} must start with a level-one heading")
    title = lines.pop(0)[2:].strip()
    author = "RSI-3D Team"
    if lines and lines[0].startswith("By "):
        author = lines.pop(0)[3:].strip()
    blocks = []
    summary = ""
    cursor = 0
    while cursor < len(lines):
        line = lines[cursor].strip()
        cursor += 1
        if not line:
            continue
        if line.startswith(("\x60\x60\x60", "~~~")):
            fence = line[:3]
            code = []
            while cursor < len(lines) and lines[cursor].strip() != fence:
                code.append(lines[cursor])
                cursor += 1
            if cursor == len(lines):
                raise ValueError(f"Unclosed code block in {path}")
            cursor += 1
            blocks.append("<pre><code>" + escape("\n".join(code)) + "</code></pre>")
        elif line.startswith(("## ", "### ")):
            h, text = line.split(" ", 1)
            blocks.append(f"<h{len(h)}>{inline(text)}</h{len(h)}>")
        elif line.startswith("- "):
            items = [line[2:]]
            while cursor < len(lines) and lines[cursor].strip().startswith("- "):
                items.append(lines[cursor].strip()[2:])
                cursor += 1
            blocks.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")
        elif image := re.fullmatch(r"!\[([^]]+)\]\(([A-Za-z0-9_-]+[.](?:jpe?g|png|webp))\)", line):
            photo = path.parent / image[2]
            if photo.is_symlink() or not photo.is_file():
                raise ValueError(f"Missing blog illustration {photo}")
            kind = "image/" + photo.suffix[1:].replace("jpg", "jpeg")
            key = re.sub(r"-(en|zh)$", "", photo.stem)
            src = asset_url(photo, kind)
            lazy = '' if src.startswith('data:') else ' loading="lazy" decoding="async"'
            blocks.append(f'<figure data-id="{key}"><img{lazy} src="{src}" alt="{escape(image[1])}"></figure>')
        else:
            while cursor < len(lines) and lines[cursor].strip() and not lines[cursor].startswith(("#", "- ", "![", "~~~", "\x60\x60\x60")):
                line += " " + lines[cursor].strip()
                cursor += 1
            if not summary:
                summary = inline(line)
            blocks.append(f"<p>{inline(line)}</p>")
    if not (author and summary):
        raise ValueError(f"Missing byline or opening paragraph in {path}")
    return dict(title=title, author=author, summary=summary, body="\n".join(blocks))


def read_posts(posts=POSTS, asset_url=data_uri):
    items = []
    for folder in sorted(posts.iterdir(), reverse=True):
        if folder.name.startswith((".", "_")) or not folder.is_dir():
            continue
        if folder.is_symlink() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*", folder.name):
            raise ValueError(f"Use YYYY-MM-DD-slug for {folder}")
        entry = dict(id=folder.name, date=date.fromisoformat(folder.name[:10]).isoformat())
        for lang in ("en", "zh"):
            path = folder / (lang + ".md")
            if path.is_symlink():
                raise ValueError(f"Expected regular file {path}")
            if path.is_file():
                entry[lang] = article(path, asset_url)
        if not ("en" in entry or "zh" in entry):
            raise ValueError(f"Add en.md or zh.md in {folder}")
        items.append(entry)
    return items


def render_blog(site, posts=POSTS, *, pages=False):
    asset_url = page_assets(site, posts) if pages else data_uri
    # Use the same navigation, logo and bundled fonts on the site and in the offline file.
    index = (site / "index.html").read_text()
    header = index[index.index('<header id="top">'):index.index("</header>") + 9]
    assets = site / "assets"
    icon = asset_url(assets / "mark.svg", "image/svg+xml")
    header = header.replace("assets/mark.svg", icon)
    header = re.sub(r'href="#([\w-]+)"', r'href="index.html#\1" data-home="\1"', header)
    entries = read_posts(posts, asset_url)

    def embedded(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")

    figures = templates(site, entries, asset_url)
    if pages and figures:
        # Keep the index light. Only the launch article needs the chart data.
        payload = json.dumps(figures, ensure_ascii=False, separators=(",", ":")).encode()
        name = "figures-" + hashlib.sha256(payload).hexdigest()[:16] + ".json"
        dest = assets / "blog" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        figures = {"article": figures["article"], "url": dest.relative_to(site).as_posix()}

    values = {
        "icon": icon,
        "header": header,
        "style": (SOURCE / "style.css").read_text(),
        "script": (SOURCE / "figures.js").read_text() + "\n" + (SOURCE / "app.js").read_text(),
        "posts": embedded(entries),
        "figures": embedded(figures),
    }
    for face in ("inter", "news-roman", "news"):
        values["style"] = values["style"].replace(
            f"fonts/{face}.woff2", asset_url(assets / "fonts" / (face + ".woff2"), "font/woff2")
        )
    html = re.sub(r"{{([\w-]+)}}", lambda m: values[m[1]], (SOURCE / "page.html").read_text())
    return html


def write_blog(site, posts=POSTS, *, pages=False):
    (site / "blog.html").write_text(render_blog(site, posts, pages=pages), encoding="utf-8")
