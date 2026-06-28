"""Parse the chinese-independent-developer README into structured projects.

The source file groups projects like this:

    ### 2026 年 6 月 27 号添加              <- date heading
    #### Lessur(广州) - [Github](...)      <- developer heading
    * :white_check_mark: [Name](url)：description   <- a project

This module scans the file line by line, remembering the most recent date
and developer headings, and emits one record per project line.
"""

import re

PROJECT_RE = re.compile(
    r"^[*\-]\s*:(white_check_mark|clock8|x):\s*\[([^\]]+)\]\(([^)]+)\)[：:](.+)$"
)
DATE_RE = re.compile(r"^###\s+(.*添加.*)$")
DEV_RE = re.compile(r"^####\s+(.+?)(?:\s*-\s*\[Github\].*)?$")

STATUS_MAP = {
    "white_check_mark": "live",
    "clock8": "in-progress",
    "x": "closed",
}


def parse(md_text: str) -> list[dict]:
    """Return a list of project dicts parsed from the markdown text."""
    date, dev = "", ""
    projects: list[dict] = []

    for line in md_text.splitlines():
        date_match = DATE_RE.match(line)
        if date_match:
            date = date_match.group(1).strip()
            continue

        dev_match = DEV_RE.match(line)
        if dev_match:
            dev = dev_match.group(1).strip()
            continue

        proj_match = PROJECT_RE.match(line)
        if proj_match:
            status, name, url, desc = proj_match.groups()
            desc = desc.strip()
            projects.append(
                {
                    "name": name.strip(),
                    "url": url.strip(),
                    "desc": desc,
                    "status": STATUS_MAP.get(status, status),
                    "date": date,
                    "dev": dev,
                    # Embed name + description together; the name often carries
                    # signal the description repeats or omits.
                    "text": f"{name.strip()}: {desc}",
                }
            )

    return projects


if __name__ == "__main__":
    # Quick manual check: parse a local readme.md and print a summary.
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "readme.md"
    with open(path, encoding="utf-8") as f:
        items = parse(f.read())
    print(f"Parsed {len(items)} projects")
    for p in items[:3]:
        print(f"  {p['name']} -> {p['url']} ({p['status']})")
