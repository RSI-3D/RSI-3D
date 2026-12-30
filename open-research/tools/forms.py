"""Keep the site drafts and GitHub issue forms in sync."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
FORMS = {
    "task-proposal": {
        "name": ["Propose a Task", "提出研究任务"],
        "prefix": "Task",
        "description": "Suggest a 3D vision problem that agents could explore. 提出三维视觉研究问题。",
        "fields": [
            (
                "problem",
                True,
                "Research question",
                "研究问题",
                "What should an agent improve, and who would benefit?",
                "希望 Agent 改进什么？谁会从中受益？",
            ),
            (
                "goal",
                True,
                "Goal and constraints",
                "目标与约束",
                "Describe a useful gain and what must be preserved, such as accuracy or a memory limit.",
                "怎样的提升才有用？哪些指标必须保持，例如精度或显存上限？",
            ),
            (
                "evaluation",
                True,
                "Independent test",
                "独立验证",
                "How could someone check the gain on new scenes, sequences or objects?",
                "如何在新的场景、序列或物体上检验改进？",
            ),
            (
                "baseline",
                False,
                "Starting point",
                "起点",
                "Link a public baseline, paper or dataset. Mention any access restrictions.",
                "可附基线代码、论文或数据集链接，并说明访问限制。",
            ),
            (
                "resources",
                False,
                "Compute and support",
                "算力与协作",
                "Estimate GPU memory and runtime if known. Can you help reproduce the baseline?",
                "如有估计，请写明显存和运行时间。能否协助复现基线？",
            ),
        ],
    },
    "case-study": {
        "name": ["Share a Project", "分享研究项目"],
        "prefix": "Project",
        "description": "Share a 3D vision experiment and the evidence behind it. 分享研究项目与实验依据。",
        "fields": [
            (
                "question",
                True,
                "Question and finding",
                "问题与发现",
                "What did you test? What changed, or what failed to improve?",
                "检验了什么假设？有哪些改进或未见收益的尝试？",
            ),
            (
                "code",
                True,
                "Code and versions",
                "代码与版本",
                "Link your project, baseline and evaluated revision. Give a commit or immutable archive for each.",
                "附项目、基线与实测版本的链接，标明提交号或固定归档。",
            ),
            (
                "agency",
                True,
                "Agent and human roles",
                "Agent 与人的分工",
                "List the model, framework, tools, budget, prior materials and decisions made by people.",
                "写明模型、框架、工具、预算、历史资料与人工决策。",
            ),
            (
                "protocol",
                True,
                "Evaluation setup",
                "实验设置",
                "Give data splits, seeds, hardware, timing boundaries, quality checks and any protocol changes.",
                "说明数据划分、种子、硬件、计时范围、质量约束及协议变更。",
            ),
            (
                "measurements",
                True,
                "Results and limitations",
                "结果与局限",
                "Compare baseline and candidate with units, variation and failures. Separate local, held-out and end-to-end measurements.",
                "列出基线与候选的数值、单位、波动和失败情况。区分开发、独立复测和端到端数据。",
            ),
            (
                "reproduce",
                True,
                "Reproduction and evidence",
                "复现与证据",
                "Provide setup and run commands, evaluation records and a redacted experiment history including reversions.",
                "提供环境准备与复现命令、原始评测记录和脱敏实验过程，保留回退记录。",
            ),
            (
                "credit",
                True,
                "Credit and permissions",
                "署名与授权",
                "List contributors, upstream work, licenses and what may be displayed publicly.",
                "写明贡献者、上游项目、许可和允许公开展示的素材。",
            ),
        ],
    },
}


def fields(form, language):
    for ident, required, en, zh, body, detail in form["fields"]:
        heading = (en, zh)[language]
        if not required:
            heading += (" (optional)", "（可选）")[language]
        yield heading, (body, detail)[language]


def markdown(form, language):
    text = "# " + form["name"][language] + "\n"
    for heading, prompt in fields(form, language):
        text += f"\n## {heading}\n\n{prompt}\n"
    return text


def issue(form):
    quote = lambda text: json.dumps(text, ensure_ascii=False)
    lines = [
        "name: " + quote(" / ".join(form["name"])),
        "description: " + quote(form["description"]),
        "title: " + quote("[" + form["prefix"] + "] "),
        "body:",
        "  - type: markdown",
        "    attributes:",
        "      value: "
        + quote(
            "English or Chinese is welcome. Use public links and remove secrets and private data. 可用中英文填写。仅附公开链接，请移除密钥和隐私信息。"
        ),
    ]
    for ident, required, en, zh, body, detail in form["fields"]:
        lines += [
            "  - type: textarea",
            "    id: " + ident,
            "    attributes:",
            "      label: " + quote(en + " / " + zh),
            "      description: " + quote(body + " " + detail),
            "    validations:",
            "      required: " + str(required).lower(),
        ]
    return "\n".join(lines) + "\n"


def drafts(repository=""):
    return {
        name: dict(
            title=form["name"],
            draft=[markdown(form, i) for i in (0, 1)],
            issue=f"{repository}/issues/new?template={name}.yml" if repository else "",
        )
        for name, form in FORMS.items()
    }


def outputs():
    for name, form in FORMS.items():
        yield ROOT / ".github/ISSUE_TEMPLATE" / (name + ".yml"), issue(form)
        yield (
            ROOT / "open-research/submissions" / (name + ".md"),
            "\n---\n\n".join(drafts()[name]["draft"]),
        )


if __name__ == "__main__":
    for path, text in outputs():
        path.write_text(text, encoding="utf-8")
        print(path.relative_to(ROOT))
