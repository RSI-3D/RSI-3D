"""Validate the Open Research directory and list projects and open problems."""

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

SOURCE = Path(__file__).resolve().parents[1] / "catalog.json"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def bilingual(pair, label):
    check(
        isinstance(pair, list)
        and len(pair) == 2
        and all(isinstance(s, str) and s.strip() for s in pair),
        f"{label} needs English and Chinese",
    )


def link(value, allow_study=False):
    if allow_study and re.fullmatch(r"agentic-gs(?:#[\w-]+)?", value):
        return
    parts = urlsplit(value)
    check(
        parts.scheme == "https"
        and parts.hostname
        and not parts.username
        and not parts.password
        and not any(c.isspace() for c in value),
        "Expected a public HTTPS URL",
    )


def validate(data):
    ids = set()

    def register(record, allowed):
        key = record["id"]
        check(
            re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) and key not in ids,
            f"Duplicate or invalid identifier {key}",
        )
        check(
            not set(record).difference(allowed.split() + ["id"]),
            f"Unrecognized fields in {key}",
        )
        ids.add(key)
        if "project" in record:
            link(record["project"], True)

    check(
        set(data) == {"contributors", "areas"} and data["areas"],
        "Expected contributors and areas",
    )
    for p in data["contributors"]:
        register(p, "name affiliation url")
        check(p["name"].strip(), "Missing public credit name")
        if "affiliation" in p:
            bilingual(p["affiliation"], p["id"])
        if "url" in p:
            link(p["url"])
    people = ids.copy()
    credited = set()
    for area in data["areas"]:
        register(area, "title short groups project")
        if "short" in area:
            bilingual(area["short"], area["id"])
        bilingual(area["title"], area["id"])
        check(area["groups"], "Add a topic to " + area["id"])
        for group in area["groups"]:
            register(group, "title cases")
            bilingual(group["title"], group["id"])
            check(group["cases"], "Empty topic " + group["id"])
            for item in group["cases"]:
                register(
                    item, "title stage summary detail credits project baseline example community"
                )
                key = item["id"]
                if "community" in item:
                    check(item["community"] is True and item["stage"] == "results",
                          "Only reviewed results can appear as community projects")
                for field in ("title", "summary", "detail"):
                    bilingual(item[field], key + " " + field)
                check(item["stage"] in ("results", "open"), f"Unknown stage for {key}")
                if item["stage"] == "open":
                    check(
                        "credits" not in item and "project" not in item,
                        f"Open question with results in {key}",
                    )
                    if "baseline" in item:
                        base = item["baseline"]
                        check(
                            set(base) == {"name", "url"} and base["name"].strip(),
                            f"Check baseline for {key}",
                        )
                        link(base["url"])
                    if "example" in item:
                        ex = item["example"]
                        check(
                            set(ex) == {"scene", "label", "tab", "title", "goal"}
                            and "baseline" in item,
                            f"Check homepage example for {key}",
                        )
                        check(
                            re.fullmatch(r"[a-z0-9_-]+", ex["scene"])
                            and ex["label"].strip(),
                            key,
                        )
                        for field in ["tab", "title", "goal"]:
                            bilingual(ex[field], key)
                    continue
                check(
                    "baseline" not in item and "example" not in item,
                    f"Keep open examples separate from results in {key}",
                )
                check(item.get("credits"), f"No credit for {key}")
                seen = set()
                for credit in item["credits"]:
                    person = credit["id"]
                    check(
                        set(credit) == {"id", "role"}
                        and person in people
                        and person not in seen,
                        f"Check attribution in {key}",
                    )
                    bilingual(credit["role"], key + " role")
                    credited.add(person)
                    seen.add(person)
    check(credited == people, "Contributors without a project")


def load(source=SOURCE):
    """Combine the core catalog and only records in the reviewed project tree."""
    data = json.loads(source.read_text(encoding="utf-8"))
    validate(data)
    check(not any("community" in c for _, _, c in entries(data)),
          "Community records belong in open-research/community")
    groups = {g["id"]: g for area in data["areas"] for g in area["groups"]}
    people = {person["id"]: person for person in data["contributors"]}
    directory = source.parent / "community"
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        slug = folder.name
        check(not folder.is_symlink(), f"Expected a directory for {slug}")
        for name in ("README.md", "project.json"):
            path = folder / name
            check(path.is_file() and not path.is_symlink(), f"Missing {slug}/{name}")
        check((folder / "README.md").read_text(encoding="utf-8").strip(), f"Empty project README in {slug}")
        entry = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        check(entry.get("project") != "https://example.org/project", f"Replace the template URL in {slug}")
        group = entry.pop("group")
        check(group in groups, f"Unknown topic {group} for {slug}")
        check(set(entry) == {"title", "summary", "detail", "project", "contributors"},
              f"Check the fields in {slug}/project.json")
        link(entry["project"])
        credits = []
        for person in entry.pop("contributors"):
            key = person["id"]
            credits.append({"id": key, "role": person.pop("role")})
            if key in people:
                check(people[key] == person, f"Conflicting contributor profile {key}")
            else:
                people[key] = person
                data["contributors"].append(person)
        groups[group]["cases"].append(dict(entry, id=slug, stage="results", credits=credits, community=True))
    validate(data)
    return data


def entries(data):
    for area in data["areas"]:
        for group in area["groups"]:
            for item in group["cases"]:
                yield area, group, item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    parser.add_argument("--stage", choices=("results", "open"))
    parser.add_argument("--community", action="store_true", help="only reviewed community projects")
    args = parser.parse_args()
    lang = int(args.lang == "zh")
    prev = None
    for area, group, item in entries(load()):
        if args.community and not item.get("community"):
            continue
        if args.stage and args.stage != item["stage"]:
            continue
        if prev != area["id"]:
            print(area["title"][lang])
            prev = area["id"]
        label = {"open": ("Open", "选题"), "results": ("Project", "项目")}[item["stage"]][
            lang
        ]
        print(f"  {label:<6} {item['id']:<25} {item['title'][lang]}")
