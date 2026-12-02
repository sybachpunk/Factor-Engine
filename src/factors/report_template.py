"""Refresh the generated numbers inside README.md, leaving the prose untouched.

README.md is edited by hand like any README. Every computed value sits between
hidden markers, which GitHub does not display:

    inline:  Sharpe <!--{{opt_sharpe}}-->0.79<!--/-->
    block:   <!--{{risk_note}}-->
             Out of sample over 176 months ...
             <!--/-->

``fill_readme`` replaces only what is between each pair of markers with the
value from reports/summary.json. Block values keep their markers on lines of
their own: a line that starts with "<!--" is raw HTML in Markdown, so text on
that line would not be rendered as Markdown.
"""
import re

MARKER = re.compile(r"<!--\{\{([a-z0-9_]+)\}\}-->(\s*)(.*?)(\s*)<!--/-->", re.DOTALL)


def fill_readme(readme: str, summary: dict) -> str:
    """Return ``readme`` with every marked value replaced from ``summary``.

    Raises KeyError listing every marker the summary does not provide, so the
    README can never keep a stale or hand-typed number for a missing result.
    """
    missing = sorted({key for key, *_ in MARKER.findall(readme) if key not in summary})
    if missing:
        raise KeyError(f"summary.json is missing: {', '.join(missing)}")

    def replace(match: re.Match) -> str:
        key, before, _, after = match.groups()
        return f"<!--{{{{{key}}}}}-->{before}{summary[key]}{after}<!--/-->"

    return MARKER.sub(replace, readme)


def marked_keys(readme: str) -> list[str]:
    return [key for key, *_ in MARKER.findall(readme)]
