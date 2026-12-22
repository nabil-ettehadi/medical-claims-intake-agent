"""Draw the terminal image of the README: the screen of a real run of the command on two claims.

Run from the repository root:  python docs/images/draw_terminal.py
It writes terminal.svg next to this file. The lines are the ones the command printed in that run (a digital
CMS-1500 and a 2-page scanned UB-04 of the dev split, read by the LLM for $0.439 in all), as they appear
when the command is typed in a terminal and writes to its default output folder. When the command's
wording changes, these lines follow it; the costs, times and decisions stay those of that run.
"""
from html import escape
from pathlib import Path

COMMAND = "claim-intake incoming --max-cost 1.00"
SCREEN = """\
Looking at 2 files (by code, nothing is sent)
2 of 2 files will be sent to the LLM over the Claude API. Estimated cost: about $0.47. Limit: $1.00.
Continue? [y/N] y

[1/2] claim_0005.pdf
  Format     digital PDF, 1 page
  Route      the LLM reads it, code checks it
  1 Sort     code  CMS-1500 (professional claim)
  2 Read     LLM   every box read (15.2 s)
  3 Check    code  no problem found
  4 Re-read  -     not needed
  5 Verify   code  every value confirmed by the PDF's text layer
  6 Decide   code  ACCEPTED: every value has high confidence
  Cost       $0.061, 1 LLM call, 16 s
  Saved      outputs/claims/claim_0005

[2/2] claim_0201.pdf
  Format     scanned or faxed PDF, 2 pages
  Route      the LLM reads it, code checks it
  1 Sort     code  UB-04 (institutional claim)
  2 Read     LLM   every box read (18.6 s)
  3 Check    code  no problem found
  4 Re-read  -     not needed
  5 Verify   LLM   every value confirmed by a second reading (57.1 s)
  6 Decide   code  ACCEPTED: every value has high confidence
  Cost       $0.378, 6 LLM calls, 76 s
  Saved      outputs/claims/claim_0201

Done: 2 claims, 2 accepted, 0 for a person. LLM cost: $0.439.
Summary: outputs/claims/summary.csv
"""

FONT = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
SIZE, LINE = 14, 20            # font size and line height, in pixels
PAD, BAR = 22, 34              # the margin around the text, and the height of the title bar
CHAR = 0.62 * SIZE             # the width of a character, in the widest of the usual monospace fonts
COLOR = {"window": "#0D1117", "bar": "#161B22", "edge": "#30363D", "text": "#E6EDF3", "prompt": "#7EE787",
         "dots": ("#FF5F56", "#FFBD2E", "#27C93F")}


def draw() -> str:
    lines = SCREEN.splitlines()
    width = round(2 * PAD + CHAR * max(len(line) for line in [f"$ {COMMAND}", *lines]))
    height = BAR + 2 * PAD + LINE * len(lines) + SIZE
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="{FONT}" font-size="{SIZE}">',
           "<title>The command on two claims: each step, whether code or the LLM did it, "
           "and the decision</title>",
           f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" fill="{COLOR["window"]}" '
           f'stroke="{COLOR["edge"]}"/>',
           f'<path d="M0.5 {BAR} V8.5 a8 8 0 0 1 8 -8 H{width - 8.5} a8 8 0 0 1 8 8 V{BAR} Z" fill="{COLOR["bar"]}"/>',
           f'<line x1="0.5" y1="{BAR}" x2="{width - 0.5}" y2="{BAR}" stroke="{COLOR["edge"]}"/>']
    out += [f'<circle cx="{20 + 20 * i}" cy="{BAR / 2}" r="6" fill="{dot}"/>' for i, dot in enumerate(COLOR["dots"])]
    y = BAR + PAD + SIZE
    out.append(f'<text x="{PAD}" y="{y}" xml:space="preserve" fill="{COLOR["text"]}">'
               f'<tspan fill="{COLOR["prompt"]}">$</tspan> {escape(COMMAND)}</text>')
    for line in lines:
        y += LINE
        if line:
            out.append(f'<text x="{PAD}" y="{y}" xml:space="preserve" fill="{COLOR["text"]}">{escape(line)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    path = Path(__file__).with_name("terminal.svg")
    path.write_text(draw(), encoding="utf-8", newline="\n")
    print(f"Saved {path}")
