"""Render the bilingual directory and the examples on the project homepage."""

import base64
from html import escape
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent


def build(site, registry):
    data = dict(registry)
    page = (SOURCE / "page.html").read_text()
    css = (SOURCE / "style.css").read_text()
    for face in ("inter.woff2", "news-roman.woff2", "titles-sc.woff"):
        path = site / "assets/fonts" / face
        css = css.replace(
            "fonts/" + face,
            "data:font/"
            + path.suffix[1:]
            + ";base64,"
            + base64.b64encode(path.read_bytes()).decode(),
        )
    data["study"] = "agentic-gs/index.html"
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    mark = (site / "assets/mark.svg").read_bytes()
    page = (
        page.replace("{{style}}", css)
        .replace("{{mark}}", mark.decode().strip())
        .replace("{{icon}}", base64.b64encode(mark).decode())
        .replace("{{script}}", (SOURCE / "app.js").read_text())
        .replace("{{data}}", raw)
    )
    (site / "cases.html").write_text(page)
    return {
        item["id"]: item
        for area in data["areas"]
        for group in area["groups"]
        for item in group["cases"]
        if item["stage"] == "open"
    }


def homepage_examples(site, template, topics):
    # The homepage states the task and goal. Drafts use the full protocol and baseline.
    tabs, prompts = [], []
    for key, item in topics.items():
        if "example" not in item:
            continue
        ex = item["example"]
        for ext in ["webp", "webm"]:
            source = site / "assets" / "media" / (ex["scene"] + "." + ext)
            if not source.is_file():
                raise FileNotFoundError(source)
        pressed = "false" if tabs else "true"
        tabs.append(
            f'<button type="button" data-scene="{ex["scene"]}" data-example-id="{key}" '
            f'data-name="{escape(ex["label"])}" aria-pressed="{pressed}" '
            f'data-zh="{escape(ex["tab"][1])}">{escape(ex["tab"][0])}</button>'
        )
        title, cn_title = map(escape, ex["title"])
        goal, cn_goal = map(escape, ex["goal"])
        hidden = " hidden" if prompts else ""
        prompts.append(
            f'<div{hidden}><h4 data-zh="{cn_title}">{title}</h4>'
            f'<p data-zh="{cn_goal}">{goal}</p></div>'
        )
    if not tabs:
        raise ValueError("No homepage examples")
    return template.replace("{{example_tabs}}", "\n        ".join(tabs)).replace(
        "{{example_prompts}}", "\n        ".join(prompts)
    )
