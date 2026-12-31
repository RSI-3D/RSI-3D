"""Generate the Open Research indexes and contributor list from the site registry."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "open-research/tools"))
import catalog


def study_link(project, zh):
    if project.startswith("https://"):
        return project
    path, _, section = project.partition("#")
    guide = "README.zh-CN.md" if zh else "README.md"
    anchor = {
        "final": "#agentic-gs-fast",
        "compression": "#agentic-gs-light",
        "pose-free": "#agentic-gs-pose-free",
        "compact": "#agentic-gs-compact",
        "": "",
    }
    return f"{path}/{guide}{anchor[section]}"


def line(text):
    return text.replace("|", r"\|").replace("\n", " ")


def index(data, lang):
    def tr(en, cn):
        return cn if lang else en

    title = tr("Open Research", "开放研究")
    guide = tr("README.md", "README.zh-CN.md")
    links = tr(
        "[中文](README.zh-CN.md) · [Contributors](CONTRIBUTORS.md) · [Contribute](../CONTRIBUTING.md)",
        "[English](README.md) · [贡献者](CONTRIBUTORS.md) · [参与研究](../CONTRIBUTING.zh-CN.md)",
    )
    rows = [
        f"# {title}",
        "",
        f"[RSI-3D](../{guide}) · {links}",
        "",
        tr(
            "Each project defines its own experiment. Only official tasks contribute to the [benchmark leaderboard](../bench/README.md#leaderboard).",
            "每个项目独立设计实验。只有正式评测任务的结果计入[基准排行榜](../bench/README.zh-CN.md#排行榜)。",
        ),
        "",
        tr('<a id="results"></a>', '<a id="已有结果"></a>'),
        "",
        tr("## Research Projects", "## 研究项目"),
        "",
        tr("[Community projects](community/README.md) · [Share a project](submissions/README.md)",
           "[社区项目](community/README.zh-CN.md) · [分享研究项目](submissions/README.zh-CN.md)"),
        "",
    ]
    names = {p["id"]: p["name"] for p in data["contributors"]}
    for area, group, case in catalog.entries(data):
        if case["stage"] != "results":
            continue
        title = case["title"][lang]
        href = case.get("project", area.get("project", ""))
        if href:
            title = f"[{title}]({study_link(href, lang)})"
        if case.get("community"):
            title = "[{}](community/{}/README.md)".format(case["title"][lang], case["id"])
        authors = ", ".join(names[c["id"]] for c in case["credits"])
        rows.extend([f"### {title} · {authors}", "", case["detail"][lang], ""])
    rows.extend(
        [
            tr(
                "[How Agentic GS developed](agentic-gs/study/README.md) · [Reproduce the results](agentic-gs/README.md#quickstart)",
                "[Agentic GS 研究过程](agentic-gs/study/README.zh-CN.md) · [复现实验](agentic-gs/README.zh-CN.md#快速开始)",
            ),
            "",
            tr('<a id="open-questions"></a>', '<a id="开放选题"></a>'),
            "",
            tr("## Open Problems", "## 开放问题"),
            "",
            tr(
                "These are proposals for future study. Follow a reference link to inspect a possible starting point.",
                "以下问题供进一步研究。参考实现链接指向可选的代码起点。",
            ),
            "",
        ]
    )
    for area in data["areas"]:
        tasks = [
            case
            for group in area["groups"]
            for case in group["cases"]
            if case["stage"] == "open"
        ]
        if not tasks:
            continue
        rows.extend(
            [
                "### " + area["title"][lang],
                "",
                tr(
                    "| Topic | Research question | Reference |",
                    "| 选题 | 研究问题 | 参考实现 |",
                ),
                "| --- | --- | --- |",
            ]
        )
        for case in tasks:
            link = "—"
            if "baseline" in case:
                b = case["baseline"]
                link = f"[{b['name']}]({b['url']})"
            rows.append(
                f"| {line(case['title'][lang])} | {line(case['summary'][lang])} | {link} |"
            )
        rows.append("")
    rows.append(
        tr(
            "[Full proposals and evaluation ideas](catalog.json) · [Propose a task](submissions/task-proposal.md) · [Share a project](submissions/case-study.md)",
            "[完整选题与评测建议](catalog.json) · [提出任务](submissions/task-proposal.md) · [分享研究项目](submissions/case-study.md)",
        )
    )
    rows.extend(["", tr("## Contributors", "## 贡献者"), ""])
    for person in data["contributors"]:
        roles = [
            f"{item['title'][lang]} · {credit['role'][lang]}"
            for _, _, item in catalog.entries(data)
            for credit in item.get("credits", [])
            if credit["id"] == person["id"]
        ]
        if roles:
            rows.extend([f"**{person['name']}**", "", *(f"- {role}" for role in roles), ""])
    rows.append(tr(
        "[All credits](CONTRIBUTORS.md) · [How to contribute](../CONTRIBUTING.md)",
        "[完整署名](CONTRIBUTORS.md) · [参与指南](../CONTRIBUTING.zh-CN.md)",
    ))
    return "\n".join(rows) + "\n"


def credits(data):
    rows = [
        "# Contributors · 贡献者",
        "",
        "[Open Research](README.md) · [开放研究](README.zh-CN.md)",
        "",
    ]
    for person in data["contributors"]:
        title = person["name"]
        if person.get("url"):
            title = f"[{title}]({person['url']})"
        rows.extend([f"## {title}", ""])
        if person.get("affiliation"):
            rows.extend([" · ".join(person["affiliation"]), ""])
        for area, group, item in catalog.entries(data):
            for credit in item.get("credits", []):
                if credit["id"] != person["id"]:
                    continue
                label = " · ".join(dict.fromkeys(item["title"]))
                role = " · ".join(credit["role"])
                href = item.get("project", area.get("project", ""))
                if href:
                    url = study_link(href, False)
                    if not url.startswith("https://"):
                        url = "./" + url
                    label = f"[{label}]({url})"
                rows.append(f"- **{label}**<br>\n  {role}")
        rows.append("")
    return "\n".join(rows)


def community_index(data, lang):
    def tr(en, cn):
        return cn if lang else en

    rows = [
        tr("# Community Projects", "# 社区项目"),
        "",
        tr("[Open Research](../README.md) · [中文](README.zh-CN.md) · [Share a project](../submissions/README.md)",
           "[开放研究](../README.zh-CN.md) · [English](README.md) · [分享研究项目](../submissions/README.zh-CN.md)"),
        "",
        tr("This directory collects projects accepted by the RSI-3D team after review. Each project documents its evidence, contributors and license. Official benchmark scores require a separate hidden evaluation.",
           "这里收录经 RSI-3D 团队审核通过的社区研究项目。每个项目保留实验依据、贡献者署名和许可说明。官方榜单成绩需另行通过隐藏集评测。"),
        "",
    ]
    projects = [c for _, _, c in catalog.entries(data) if c.get("community")]
    for item in projects:
        rows.extend(["### [{}]({}/README.md)".format(item["title"][lang], item["id"]),
                     "", item["summary"][lang], ""])
    if not projects:
        rows.extend([tr("No community projects have been added yet.", "暂未收录社区项目。"), ""])
    rows.append(tr("[Submission guide](../submissions/README.md) · [Project template](../submissions/template/README.md)",
                   "[投稿指南](../submissions/README.zh-CN.md) · [项目模板](../submissions/template/README.md)"))
    return "\n".join(rows) + "\n"


def outputs():
    data = catalog.load()
    for lang, name in enumerate(["README.md", "README.zh-CN.md"]):
        yield ROOT / "open-research" / name, index(data, lang)
        yield ROOT / "open-research/community" / name, community_index(data, lang)
    yield ROOT / "open-research/CONTRIBUTORS.md", credits(data)


if __name__ == "__main__":
    for path, text in outputs():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
