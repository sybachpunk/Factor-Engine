import re

PLACEHOLDER = re.compile(r"\{\{\s*([a-z0-9_]+)\s*\}\}")


def render_readme(template: str, summary: dict) -> str:
    """Replace each {{key}} with summary[key]; other braces are left alone.

    Raises KeyError listing every placeholder the summary does not provide, so
    a README can never ship with a hand-typed or missing number.
    """
    missing = sorted({key for key in PLACEHOLDER.findall(template) if key not in summary})
    if missing:
        raise KeyError(f"summary.json is missing: {', '.join(missing)}")
    return PLACEHOLDER.sub(lambda match: str(summary[match.group(1)]), template)
