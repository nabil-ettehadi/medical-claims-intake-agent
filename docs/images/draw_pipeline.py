"""Draw the pipeline diagram of the README, in a dark and a light version, from one layout.

Run from the repository root:  python docs/images/draw_pipeline.py
It writes pipeline-dark.svg and pipeline-light.svg next to this file. GitHub shows the one that fits the reader's theme.
"""
from pathlib import Path

WIDTH, HEIGHT = 1100, 500
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# "<name>" is the fill of a shape and "<name>_edge" its border
THEMES = {
    "dark": {
        "page": "#0D1117", "text": "#F0F6FC", "sub": "#B6C2CF", "label": "#C9D1D9", "line": "#8B949E",
        "code": "#1C2430", "code_edge": "#4B5869",
        "llm": "#4C1D95", "llm_edge": "#A78BFA", "llm_sub": "#DDD6FE", "badge": "#A78BFA", "badge_text": "#1E1038",
        "loop": "#1A1A2B", "loop_edge": "#A78BFA",
        "ok": "#12381F", "ok_edge": "#3FB950", "person": "#4A2508", "person_edge": "#F0883E",
    },
    "light": {
        "page": "#FFFFFF", "text": "#1F2328", "sub": "#57606A", "label": "#424A53", "line": "#6E7781",
        "code": "#F6F8FA", "code_edge": "#AFB8C1",
        "llm": "#EDE9FE", "llm_edge": "#7C3AED", "llm_sub": "#4C1D95", "badge": "#6D28D9", "badge_text": "#FFFFFF",
        "loop": "#F8F5FF", "loop_edge": "#7C3AED",
        "ok": "#DAFBE1", "ok_edge": "#1A7F37", "person": "#FFF1E5", "person_edge": "#BC4C00",
    },
}


def draw(color: dict[str, str]) -> str:
    """The whole diagram as SVG text, in the colors of one theme."""
    parts = []

    def text(x, y, content, size, fill="text", weight=400, anchor="middle"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color[fill]}" '
                     f'text-anchor="{anchor}">{content}</text>')

    def rect(x, y, w, h, radius, kind, dash=""):
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color[kind]}" '
                     f'stroke="{color[kind + "_edge"]}" stroke-width="2"{dashes}/>')

    def arrow(path):
        parts.append(f'<path d="{path}" fill="none" stroke="{color["line"]}" stroke-width="2" marker-end="url(#tip)"/>')

    def numbered(number, title):
        return f'<tspan opacity="0.65" font-weight="600">{number}</tspan>  {title}'

    def box(cx, cy, w, h, title, sub, kind="code", badge="", dash="", radius=12):
        """A shape centered on (cx, cy) with a title, a line below it and, for an LLM call, a badge on its top edge."""
        rect(cx - w / 2, cy - h / 2, w, h, radius, kind, dash)
        text(cx, cy - 3, title, 19, weight=700)
        text(cx, cy + 20, sub, 14.5, "llm_sub" if kind == "llm" else "sub")
        if badge:
            badge_width = round(7.6 * len(badge) + 20, 1)
            parts.append(f'<rect x="{cx - badge_width / 2:.1f}" y="{cy - h / 2 - 12}" width="{badge_width}" height="23" '
                         f'rx="11.5" fill="{color["badge"]}"/>')
            text(cx, cy - h / 2 + 4, badge, 12.5, "badge_text", 700)

    # Paper claims: one row, with the self-check loop hanging below step 3
    rect(460, 66, 214, 304, 16, "loop", "8 6")
    text(567, 92, 'Self-check loop <tspan font-weight="400">· one round</tspan>', 15, weight=700)
    for start, end in ((140, 172), (298, 324), (432, 476), (654, 700), (856, 905)):
        arrow(f"M{start} 150 H{end}")
    box(75, 150, 130, 74, "Paper claim", "PDF, scan, fax", radius=37)
    box(237, 150, 122, 74, numbered(1, "Sort"), "which form?")
    box(381, 150, 102, 74, numbered(2, "Read"), "every value", "llm", "LLM CALL")
    box(567, 150, 170, 74, numbered(3, "Check"), "against the rules")
    box(567, 312, 170, 74, numbered(4, "Re-read"), "those boxes, close up", "llm", "LLM CALL")
    box(780, 150, 148, 74, numbered(5, "Verify"), "a second reading", "llm", "LLM FOR SCANS", dash="7 5")
    arrow("M547 189 C527 214 527 238 545 260")
    arrow("M587 260 C607 238 607 214 589 191")
    for x, anchor, first, second in ((522, "end", "looks", "wrong"), (612, "start", "check", "again")):
        text(x, 229, first, 14, "label", anchor=anchor)
        text(x, 245, second, 14, "label", anchor=anchor)

    # Electronic claims: their own row, joining at step 6
    arrow("M188 425 H476")
    arrow("M654 425 H856 Q868 425 868 413 V198 Q868 186 880 186 H948")
    box(98, 425, 176, 70, "Electronic claim", "X12 837 file", radius=35)
    box(567, 425, 174, 70, "Read and check", "plain code, no LLM")

    # Step 6, and the two places a claim can end
    parts.append(f'<path d="M985 88 L1066 150 L985 212 L906 150 Z" fill="{color["code"]}" '
                 f'stroke="{color["code_edge"]}" stroke-width="2" stroke-linejoin="round"/>')
    text(986, 149, numbered(6, "Decide"), 18, weight=700)
    text(986, 169, "any doubt?", 14, "sub")
    arrow("M985 87 V64")
    text(996, 80, "no", 14, "label", 600, "start")
    arrow("M985 213 V266")
    text(996, 242, "yes", 14, "label", 600, "start")
    rect(910, 16, 150, 46, 23, "ok")
    parts.append(f'<path d="M931 39 l6 6 l11 -12" fill="none" stroke="{color["ok_edge"]}" stroke-width="3" '
                 f'stroke-linecap="round" stroke-linejoin="round"/>')
    text(996, 45, "Accepted", 18, weight=700)
    rect(884, 268, 202, 78, 39, "person")
    parts.append(f'<circle cx="918" cy="298" r="8" fill="{color["person_edge"]}"/>')
    parts.append(f'<path d="M903 324 a15 14 0 0 1 30 0 Z" fill="{color["person_edge"]}"/>')
    text(1004, 303, "A person", 18, weight=700)
    text(1004, 325, "reviews the claim", 14, "sub")

    # The color key
    for x, kind, name in ((768, "llm", "LLM call"), (886, "code", "Plain code"), (1004, "person", "Person")):
        rect(x, 472, 16, 16, 4, kind)
        text(x + 24, 485, name, 14, "sub", anchor="start")

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        f'font-family="{FONT}">',
        '<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">'
        f'<path d="M0 0 L10 5 L0 10 Z" fill="{color["line"]}"/></marker></defs>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="12" fill="{color["page"]}"/>',
        *parts, "</svg>", ""])


if __name__ == "__main__":
    for theme, colors in THEMES.items():
        path = Path(__file__).with_name(f"pipeline-{theme}.svg")
        path.write_text(draw(colors), encoding="utf-8", newline="\n")
        print(f"wrote {path.name}")
