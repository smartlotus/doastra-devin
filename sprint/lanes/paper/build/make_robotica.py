#!/usr/bin/env python3
"""Generate the Robotica (Cambridge) manuscript from the elsarticle source."""
import argparse
import re
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parents[1]
SOURCE = LANE / "manuscript" / "main.tex"
DEFAULT_OUT = LANE / "robotica" / "main.tex"

EXPECTED_SECTIONS = [
    "Introduction",
    "Related Work",
    "Problem Setup",
    "Diagnosis",
    "Effect of the Success Criterion",
    "Remedies: Label-Consistent Goal Coverage",
    "Discussion",
    "Limitations",
    "Conclusion",
]
EXPECTED_APPENDICES = [
    "Implementation details",
    "Earlier exploratory runs on the arm platform",
]

AUTHOR_BLOCK = r"""\author[1]{[AUTHORS]\hyperlink{corr}{*}}
\address[1]{[AFFILIATION], [ADDRESSLINE], [CITY], [POSTCODE], [STATE], [COUNTRY]}
\address{\hypertarget{corr}{*}Corresponding author. \email{[CORRESPONDING-EMAIL]}}"""


def fail(message):
    raise SystemExit(f"make_robotica.py: {message}")


def require(condition, message):
    if not condition:
        fail(message)


def braced_argument(text, command):
    """Return (argument, end_index) for the first occurrence of command{...}."""
    start = text.find(command + "{")
    require(start >= 0, f"missing required anchor {command}{{")
    i = start + len(command)
    require(text[i] == "{", f"malformed anchor {command}")
    depth = 0
    escaped = False
    for j in range(i, len(text)):
        ch = text[j]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
    fail(f"unclosed braces after {command}")


def braced_argument_at(text, open_brace):
    """Return (argument, end_index) for a brace group starting at open_brace."""
    require(text[open_brace] == "{", "internal error: brace parser not at an opening brace")
    depth = 0
    escaped = False
    for j in range(open_brace, len(text)):
        ch = text[j]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1 : j], j + 1
    fail("unclosed caption braces")


def strip_caption_periods(body):
    """Strip exactly one final period from every caption argument."""
    caption_count = body.count("\\caption{")
    out = []
    pos = 0
    found = 0
    changed = 0
    while True:
        idx = body.find("\\caption{", pos)
        if idx < 0:
            break
        open_brace = idx + len("\\caption")
        argument, end = braced_argument_at(body, open_brace)
        found += 1
        trimmed = argument.rstrip()
        trailing = argument[len(trimmed):]
        new_argument = argument
        if trimmed.endswith("."):
            new_argument = trimmed[:-1] + trailing
            changed += 1
        out.append(body[pos:idx])
        out.append("\\caption{" + new_argument + "}")
        pos = end
    require(found == caption_count,
            f"caption parser found {found} captions but source has {caption_count} occurrences")
    out.append(body[pos:])
    return "".join(out), changed


def generate(source_text, author_block):
    require(
        source_text.startswith("\\documentclass[preprint,review]{elsarticle}\n"),
        "source no longer starts with the expected elsarticle documentclass",
    )
    for anchor in (
        "\\journal{Robotics and Autonomous Systems}",
        "\\input{tables/numbers}",
        "\\begin{document}",
        "\\begin{frontmatter}",
        "\\begin{abstract}",
        "\\end{abstract}",
        "\\begin{keyword}",
        "\\end{keyword}",
        "\\end{frontmatter}",
        "\\section{Introduction}",
        "\\section*{Declarations}",
        "\\appendix",
        "\\bibliographystyle{elsarticle-num}",
        "\\bibliography{refs}",
        "\\end{document}",
    ):
        require(anchor in source_text, f"missing required anchor: {anchor}")

    title, _ = braced_argument(source_text, "\\title")
    require("Do Visuomotor Imitation Policies Follow a Moved Goal?" in title,
            "title anchor not found")

    abs_start = source_text.index("\\begin{abstract}") + len("\\begin{abstract}")
    abs_end = source_text.index("\\end{abstract}")
    abstract = source_text[abs_start:abs_end].strip("\n")
    require(abstract and "\n\n" not in abstract, "abstract is empty or not a single paragraph")
    require("[DECLARED AT SUBMISSION]" not in abstract, "unexpected declaration placeholder in abstract")

    elsevier_author = source_text[source_text.index("\\author{[AUTHORS]}"):source_text.index("\\begin{abstract}")]
    for placeholder in ("[AUTHORS]", "[CORRESPONDING-EMAIL]", "[AFFILIATION]", "[ADDRESSLINE]", "[CITY]", "[POSTCODE]", "[STATE]", "[COUNTRY]"):
        require(placeholder in elsevier_author, f"missing author placeholder {placeholder}")

    intro_at = source_text.index("\\section{Introduction}")
    declarations_at = source_text.index("\\section*{Declarations}")
    appendix_at = source_text.index("\\appendix", declarations_at)
    bibstyle_at = source_text.index("\\bibliographystyle{elsarticle-num}", appendix_at)
    end_at = source_text.index("\\end{document}", bibstyle_at)

    main_body = source_text[intro_at:declarations_at]
    appendices = source_text[appendix_at:bibstyle_at]
    declarations_source = source_text[declarations_at:appendix_at]
    require(declarations_source.count("[DECLARED AT SUBMISSION]") == 4,
            "elsevier declarations block no longer has four placeholders")

    found_sections = re.findall(r"^\\section\{([^\n{}]+)\}", main_body, flags=re.M)
    require(found_sections == EXPECTED_SECTIONS,
            f"main section sequence changed: {found_sections!r}")
    found_appendices = re.findall(r"^\\section\{([^\n{}]+)\}", appendices, flags=re.M)
    require(found_appendices == EXPECTED_APPENDICES,
            f"appendix sequence changed: {found_appendices!r}")

    body = main_body.rstrip() + "\n\n" + appendices.strip() + "\n"
    table_inputs = len(re.findall(r"\\input\{tables/", body))
    figure_inputs = len(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figs/", body))
    require(table_inputs >= 10, f"expected at least 10 generated table inputs, found {table_inputs}")
    require(figure_inputs >= 10, f"expected at least 10 figure inclusions, found {figure_inputs}")
    body, rewritten_tables = re.subn(r"\\input\{tables/", r"\\input{../manuscript/tables/", body)
    body, rewritten_figures = re.subn(
        r"(\\includegraphics(?:\[[^\]]*\])?\{)figs/",
        r"\1../manuscript/figs/",
        body,
    )
    require(rewritten_tables == table_inputs,
            f"rewrote {rewritten_tables} table paths but found {table_inputs}")
    require(rewritten_figures == figure_inputs,
            f"rewrote {rewritten_figures} figure paths but found {figure_inputs}")
    require(not re.search(r"\\input\{tables/", body), "unrewritten table input remains")
    require(not re.search(r"\\includegraphics(?:\[[^\]]*\])?\{figs/", body),
            "unrewritten figure path remains")
    body, captions_changed = strip_caption_periods(body)
    print(f"stripped trailing periods from {captions_changed} captions")

    declarations = """\\begin{con}
\\ctitle{Author contributions}
[DECLARED AT SUBMISSION]

\\ctitle{Financial support}
[DECLARED AT SUBMISSION]

\\ctitle{Competing interests}
[DECLARED AT SUBMISSION]

\\ctitle{Data availability statement}
[DECLARED AT SUBMISSION]

\\ctitle{Use of generative AI}
[DECLARED AT SUBMISSION]
\\end{con}
"""

    output = f"""% AUTO-GENERATED by build/make_robotica.py from manuscript/main.tex.
% Do not edit this file; edit the Elsevier source or the generator.
\\documentclass[DTMColor]{{ROB-New}}
\\usepackage{{booktabs}}
\\usepackage[section]{{placeins}}
\\usepackage{{rotating}}

% Scale a table down to the line width only when it is wider than the line.
\\newcommand{{\\fittable}}[1]{{\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{#1}}}}

% The publisher class otherwise prints template metadata (dummy received date,
% journal year/volume/page/DOI data, and a copyright line). Cambridge replaces
% these after acceptance, so they are suppressed in this author submission.
\\makeatletter
\\def\\printhistory{{}}%
\\def\\@opjournalheader{{}}%
\\makeatother
\\copytext{{}}

\\input{{../manuscript/tables/numbers}}

\\begin{{document}}
\\authormark{{[AUTHORS]}}
\\articletype{{RESEARCH ARTICLE}}

\\title{{{title}}}

{author_block}

\\abstract{{{abstract}}}

\\maketitle

{body}
{declarations}
\\bibliographystyle{{roblike-robotica}}
\\bibliography{{../manuscript/refs}}

\\end{{document}}
"""
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-block", help="LaTeX file containing the Robotica author/address block")
    parser.add_argument("--out", help="output .tex path (default: robotica/main.tex)")
    args = parser.parse_args()

    source_text = SOURCE.read_text(encoding="utf-8")
    author_block = AUTHOR_BLOCK
    if args.author_block:
        author_block = Path(args.author_block).read_text(encoding="utf-8").strip()
        require("[AUTHORS]" not in author_block, "author-block file still contains a placeholder")
    out = Path(args.out) if args.out else DEFAULT_OUT
    rendered = generate(source_text, author_block)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
