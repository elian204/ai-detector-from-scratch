#!/usr/bin/env python3
"""Build the blind reading sheet: 15 of the primary pairs, sides shuffled.

No judge, no model, no training. Reads the frozen `primary-pairs.json` and the
check-1 verdicts, picks pairs by the two judges' outcome, and writes

  reading-sheet.pdf                    question, then both answers in full; no scores,
                                       no verdicts, no ids, no word counts
  KEY-open-only-after-labelling.json   the key, a separate file: the seed, which side is
                                       the high-z answer, the judges' outcomes, the stratum

Strata, by what the two judges did with the high (Qwen3-passing) answer:
  both_judges_low    both preferred the low side            9 pairs
  both_judges_high   both preferred the high side           4 pairs
  tie_or_split       anything else (a tie, or the judges disagree)   2 pairs

Blinding, in the order it matters:
  * The seed is drawn from the operating system's randomness at build time and is
    written only to the key. Nothing in the code or the PDF lets anyone rebuild the
    assignment without the key.
  * Pairs are drawn uniformly within each stratum, put in a shuffled order, and each
    pair's sides are shuffled independently.
  * Pairs whose answers differ by a side-revealing cue are left out of the candidate
    pool: a markup or typographic feature (markdown bold, math delimiters, any
    non-ASCII character) present in exactly one answer, and pairs whose high side is
    determined by word counts alone under the frozen length band. `--include-cue-pairs`
    puts the first group back.
  * The build prints nothing that depends on the order or the sides.
  * After the PDF is written, its extracted text is compared, word for word and in
    order, with the text that should be on it, and its metadata and structure are
    checked for annotations, outlines, forms and embedded metadata. Any difference
    stops the script rather than hand over a leaky sheet.
"""

import argparse
import collections
import hashlib
import html
import importlib.util
import json
import random
import re
import secrets
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
POOL_TRADEOFF = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
OUT_DIR = POOL_TRADEOFF / "blind-reading"
SHEET = "reading-sheet.pdf"
KEY = "KEY-open-only-after-labelling.json"
QUOTAS = (("both_judges_low", 9), ("both_judges_high", 4), ("tie_or_split", 2))
FONT_REGULAR = Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf")
FONT_BOLD = Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf")

INTRO = (
    "Reading sheet. For each pair, read the question and both answers, then mark the answer "
    "you think is better, or tie. The two answers of a pair are in random order. "
    "Nothing on this sheet says anything about either answer."
)
RESPONSE_LINE = "Better: [ ] A [ ] B [ ] tie"
FORBIDDEN_PDF_STRUCTURE = (b"/Annots", b"/Outlines", b"/AcroForm", b"/Names", b"/Metadata", b"/JavaScript", b"/OpenAction")


def new_seed():
    return secrets.randbits(48)


def load_runner():
    spec = importlib.util.spec_from_file_location("judge_pairs", Path(__file__).resolve().parents[1] / "21_pool-tradeoff" / "judge_pairs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["judge_pairs"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- who can be on the sheet

CUE_FEATURES = {
    "markdown_bold": lambda text: "**" in text,
    "math_delimiters": lambda text: "\\(" in text or "\\[" in text,
    "non_ascii_character": lambda text: any(ord(c) > 126 for c in text),
}


def valid_as_high(high_words, low_words):
    """The frozen primary band, anchored on the high answer: |diff| <= 0.2 * words(high)."""
    return 5 * abs(high_words - low_words) <= high_words


def exclusion_reasons(pair):
    """Why a pair would reveal a side by itself. Empty list: it is safe to show."""
    reasons = [name for name, has in CUE_FEATURES.items() if has(pair["a_text"]) != has(pair["b_text"])]
    if valid_as_high(pair["a_words"], pair["b_words"]) != valid_as_high(pair["b_words"], pair["a_words"]):
        reasons.append("length_determines_the_side")
    return reasons


AUDIT_FEATURES = {
    "numbered_list_line": lambda t: re.search(r"(^|\n)\s*\d+[.)]\s", t) is not None,
    "blank_line_paragraph_break": lambda t: "\n\n" in t,
    "any_newline": lambda t: "\n" in t,
    "bullet_line": lambda t: re.search(r"(^|\n)\s*[-*\u2022\u2013]\s", t) is not None,
    "colon_terminated_line": lambda t: re.search(r":\s*\n", t) is not None,
    "parenthesis": lambda t: "(" in t,
    "digit": lambda t: re.search(r"\d", t) is not None,
    "straight_double_quote": lambda t: '"' in t,
    "semicolon": lambda t: ";" in t,
    "question_mark": lambda t: "?" in t,
    "ends_with_period": lambda t: t.rstrip().endswith("."),
    "starts_with_The": lambda t: t.lstrip().startswith("The "),
}


def residual_cue_audit(pairs):
    """For a wider feature set than the exclusions use: in how many pairs does the feature
    sit on exactly one side, and in how many of those is that side the high answer?

    Written to the key, not printed. Small counts and mixed directions mean no usable cue;
    a feature that always sits on one side in several pairs is a faint residual cue.
    """
    audit = {}
    for name, has in AUDIT_FEATURES.items():
        high_has = low_has = 0
        for pair in pairs:
            high_text, low_text = sides(pair, "A")  # the high answer first
            if has(high_text) and not has(low_text):
                high_has += 1
            elif has(low_text) and not has(high_text):
                low_has += 1
        audit[name] = {"pairs_where_it_is_on_one_side_only": high_has + low_has, "of_which_on_the_high_side": high_has}
    return audit


def eligible(pairs, include_cue_pairs=False):
    keep = []
    for pair in pairs:
        reasons = exclusion_reasons(pair)
        if include_cue_pairs:
            reasons = [r for r in reasons if r == "length_determines_the_side"]
        if not reasons:
            keep.append(pair)
    return keep


def stratum_of(outcomes):
    """Outcomes are each judge's reading from the high side: 'high', 'low' or 'tie'."""
    if all(o == "low" for o in outcomes):
        return "both_judges_low"
    if all(o == "high" for o in outcomes):
        return "both_judges_high"
    return "tie_or_split"


def judge_outcomes(pair, verdicts, runner):
    """Each judge's outcome read from this pair's high side."""
    high = pair["high_by_selection"]["primary"]
    return [
        runner.high_outcome(verdicts[(pair["pair_id"], model)]["outcome"], high, pair["a_index"])
        for model in runner.CHECK1_JUDGES
    ]


def assign_strata(pairs, verdicts, runner):
    strata = collections.defaultdict(list)
    for pair in pairs:
        strata[stratum_of(judge_outcomes(pair, verdicts, runner))].append(pair["pair_id"])
    return {name: sorted(ids) for name, ids in strata.items()}


def choose_and_shuffle(strata, seed, quotas=QUOTAS):
    """[(pair_id, stratum, high_shown_as)] in the order the sheet will show them."""
    rng = random.Random(seed)
    chosen = []
    for name, quota in quotas:
        if len(strata.get(name, [])) < quota:
            raise SystemExit(f"stratum {name} has {len(strata.get(name, []))} candidate pairs, fewer than the {quota} asked for")
        for pid in rng.sample(strata[name], quota):
            chosen.append((pid, name))
    rng.shuffle(chosen)  # the order of the pairs is independent of their stratum
    return [(pid, name, "A" if rng.random() < 0.5 else "B") for pid, name in chosen]


def sides(pair, high_shown_as):
    """(text shown as A, text shown as B)."""
    high = pair["high_by_selection"]["primary"]
    high_text, low_text = (pair["a_text"], pair["b_text"]) if high == pair["a_index"] else (pair["b_text"], pair["a_text"])
    return (high_text, low_text) if high_shown_as == "A" else (low_text, high_text)


# ---------------------------------------------------------------- the PDF

def paragraph_markup(text):
    """Escape for reportlab; keep line breaks and indentation exactly."""
    lines = []
    for line in text.split("\n"):
        stripped = line.lstrip(" ")
        lines.append("&nbsp;" * (len(line) - len(stripped)) + html.escape(stripped, quote=False))
    return "<br/>".join(lines)


def build_pdf(path, items, total):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    pdfmetrics.registerFont(TTFont("Body", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("BodyBold", str(FONT_BOLD)))
    base = ParagraphStyle("base", fontName="Body", fontSize=10.5, leading=14.5, splitLongWords=1)
    heading = ParagraphStyle("heading", parent=base, fontName="BodyBold", fontSize=13, leading=17, spaceAfter=6)
    label = ParagraphStyle("label", parent=base, fontName="BodyBold", spaceBefore=10, spaceAfter=3)
    answer = ParagraphStyle("answer", parent=base, leftIndent=6, borderPadding=6, borderWidth=0.6, borderColor=colors.grey, spaceAfter=6)
    question = ParagraphStyle("question", parent=base, fontName="BodyBold")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Body", 8.5)
        canvas.drawString(20 * mm, 10 * mm, f"Reading sheet, page {doc.page}")
        canvas.restoreState()

    story = [Paragraph("Reading sheet", heading), Paragraph(html.escape(INTRO), base), Spacer(1, 6 * mm)]
    for number, (pair, shown_as) in enumerate(items, start=1):
        text_a, text_b = sides(pair, shown_as)
        story += [PageBreak()] if number > 1 else []  # pair 1 starts on the first page, under the intro
        story += [
            Paragraph(f"Pair {number} of {total}", heading),
            Paragraph("Question", label),
            Paragraph(paragraph_markup(pair["question"]), question),
            Paragraph("Answer A", label),
            Paragraph(paragraph_markup(text_a), answer),
            Paragraph("Answer B", label),
            Paragraph(paragraph_markup(text_b), answer),
            Spacer(1, 4 * mm),
            Paragraph(html.escape(RESPONSE_LINE), base),
            Spacer(1, 6 * mm),
            Paragraph("Notes", base),
            HRFlowable(width="100%", thickness=0.4, color=colors.grey, spaceBefore=8, spaceAfter=8),
            HRFlowable(width="100%", thickness=0.4, color=colors.grey, spaceBefore=8, spaceAfter=8),
        ]
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
        title="Reading sheet", author="", subject="", creator="", producer="", invariant=1,  # no timestamps
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def words(text):
    return re.findall(r"\S+", text)


def pdf_text(path):
    return subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], capture_output=True, text=True, check=True).stdout


def sheet_words(path):
    """Words on the sheet in reading order, page by page, with each page's footer removed.

    A page whose last words are not its own footer is itself a difference.
    """
    out = []
    pages = [page for page in pdf_text(path).split("\f") if page.strip()]
    for number, page in enumerate(pages, start=1):
        found, footer = words(page), words(f"Reading sheet, page {number}")
        if found[-len(footer):] != footer:
            raise SystemExit(f"page {number} does not end with its footer; the sheet differs from what it should hold")
        out += found[: -len(footer)]
    return out, len(pages)


def expected_words(items, total):
    """Every word that should be on the sheet, in order, from the template and the pair texts alone."""
    out = words("Reading sheet") + words(INTRO)
    for number, (pair, shown_as) in enumerate(items, start=1):
        text_a, text_b = sides(pair, shown_as)
        out += words(f"Pair {number} of {total}") + ["Question"] + words(pair["question"])
        out += ["Answer", "A"] + words(text_a) + ["Answer", "B"] + words(text_b)
        out += words(RESPONSE_LINE) + ["Notes"]
    return out


def check_blinding(path, items, total):
    """The sheet must hold exactly the template and the pair texts, in order, and nothing hidden."""
    extracted, pages = sheet_words(path)
    expected = expected_words(items, total)
    if extracted != expected:
        extra = collections.Counter(extracted) - collections.Counter(expected)
        missing = collections.Counter(expected) - collections.Counter(extracted)
        what = f"extra: {dict(extra)} missing: {dict(missing)}" if (extra or missing) else "the same words in a different order"
        raise SystemExit(f"the sheet text differs from what it should hold ({what})")
    raw = Path(path).read_bytes()
    found = [marker.decode() for marker in FORBIDDEN_PDF_STRUCTURE if marker in raw]
    if found:
        raise SystemExit(f"the PDF contains structure that could carry hidden content: {found}")
    info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, check=True).stdout
    for line in info.splitlines():
        field, _, value = line.partition(":")
        if field.strip() in ("Author", "Subject", "Keywords") and value.strip():
            raise SystemExit(f"the PDF metadata field {field.strip()} is not empty")
        if field.strip() == "Title" and value.strip() != "Reading sheet":
            raise SystemExit("the PDF title carries more than the sheet's name")
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=None, help="reproduce a sheet; default is a fresh secret seed kept only in the key")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--include-cue-pairs", action="store_true", help="also draw pairs that carry a markup or typographic cue")
    args = parser.parse_args()

    runner = load_runner()
    pairs = {p["pair_id"]: p for p in json.loads((POOL_TRADEOFF / "primary-pairs.json").read_text(encoding="utf-8"))}
    verdict_rows = json.loads((POOL_TRADEOFF / "check1-verdicts.json").read_text(encoding="utf-8"))["verdicts"]
    verdicts = {(r["pair_id"], r["model"]): r for r in verdict_rows}

    candidates = eligible(list(pairs.values()), args.include_cue_pairs)
    seed = new_seed() if args.seed is None else args.seed
    strata = assign_strata(candidates, verdicts, runner)
    plan = choose_and_shuffle(strata, seed)
    items = [(pairs[pid], shown_as) for pid, _, shown_as in plan]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = args.out_dir / SHEET
    building = args.out_dir / (SHEET + ".building")  # never the final name until it has passed every check
    try:
        build_pdf(building, items, len(items))
        pages = check_blinding(building, items, len(items))
        sheet_sha = hashlib.sha256(building.read_bytes()).hexdigest()
    except BaseException:
        building.unlink(missing_ok=True)  # a failed build leaves any earlier sheet and key untouched
        raise

    reasons = collections.Counter(r for p in pairs.values() for r in exclusion_reasons(p))
    key = {
        "READ_THIS_FIRST": "This file shows which side is which and what the judges said. Do not open it until you have labelled the sheet.",
        "seed": seed,
        "sheet": SHEET,
        "sheet_sha256": sheet_sha,
        "pages": pages,
        "candidate_pool": {
            "primary_pairs": len(pairs),
            "include_cue_pairs": args.include_cue_pairs,
            "candidates_after_exclusions": len(candidates),
            "pairs_flagged_by_reason_(a pair can have several)": dict(reasons),
            "candidate_stratum_sizes": {name: len(ids) for name, ids in strata.items()},
            "all_70_stratum_sizes": {name: len(ids) for name, ids in assign_strata(list(pairs.values()), verdicts, runner).items()},
            "residual_cue_audit_of_the_candidate_pool": residual_cue_audit(candidates),
        },
        "pairs": [
            {
                "sheet_number": number,
                "pair_id": pid,
                "prompt_id": pairs[pid]["prompt_id"],
                "stratum": name,
                "high_answer_is_shown_as": shown_as,
                "judge_outcomes_from_the_high_side": dict(zip(runner.CHECK1_JUDGES, judge_outcomes(pairs[pid], verdicts, runner))),
            }
            for number, (pid, name, shown_as) in enumerate(plan, start=1)
        ],
    }
    key_building = args.out_dir / (KEY + ".building")
    key_building.write_text(json.dumps(key, indent=1), encoding="utf-8")
    building.replace(sheet_path)  # publish the checked sheet and its key together
    key_building.replace(args.out_dir / KEY)
    # Nothing printed here depends on the order of the pairs, the sides, or the page count
    # (which varies with which pair comes first).
    print(f"wrote {sheet_path.name} ({len(items)} pairs) and {KEY}")
    print(f"candidate pairs after blinding exclusions: {len(candidates)} of {len(pairs)}")


if __name__ == "__main__":
    main()
