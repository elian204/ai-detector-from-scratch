import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS / "21_pool-tradeoff"))


def load(subdir, name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / subdir / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sampler = load("22_larger-base", "sample_pool")
analysis = load("22_larger-base", "analyze_large_pool")
sheet = load("22_larger-base", "make_reading_sheet")


# ---------------------------------------------------------------- sampler

def test_the_sampler_uses_the_settings_of_the_existing_pools():
    assert (sampler.TARGET_WORDS, sampler.NUM_ROLLOUTS, sampler.MAX_NEW_TOKENS) == (200, 8, 700)
    assert (sampler.TEMPERATURE, sampler.TOP_P, sampler.SEED) == (0.8, 0.9, 42)
    stored = json.loads((PROJECT_DIR / "results" / "grpo-length-200" / "eval-pool.jsonl").read_text().splitlines()[0])
    assert (stored["prompt_words"], stored["max_new_tokens"], stored["temperature"], stored["top_p"], stored["seed"]) == (
        sampler.TARGET_WORDS, sampler.MAX_NEW_TOKENS, sampler.TEMPERATURE, sampler.TOP_P, sampler.SEED,
    )


def test_the_prompts_are_the_180_stored_ones_in_stored_order():
    prompts = sampler.stored_prompts()
    ids = [p for p, _ in prompts]
    assert len(prompts) == 180 and len(set(ids)) == 180
    assert ids[0] == "validation-00001" and ids[99] == "validation-00100" and ids[100].startswith("train-")
    assert all(question.strip() for _, question in prompts)


def trainers_render_prompt():
    """The trainer's own render_prompt, lifted from its source so no heavy import is needed."""
    import ast

    tree = ast.parse(sampler.TRAINER.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_prompt")
    namespace = {}
    exec(compile(ast.Module([function], []), "render_prompt", "exec"), namespace)
    return namespace["render_prompt"]


def test_the_prompt_text_is_the_trainers_with_a_200_word_target():
    text = trainers_render_prompt()({"prompt": "Why is the sky blue?", "target_words": sampler.TARGET_WORDS})
    assert text == (
        "Write a standalone answer to the question below in approximately 200 words. "
        "Return only the answer.\n\nQuestion: Why is the sky blue?\n\nAnswer:"
    )


def test_prompt_seeds_are_stable_distinct_and_independent_of_order():
    assert sampler.prompt_seed(42, "validation-00001") == sampler.prompt_seed(42, "validation-00001")
    assert sampler.prompt_seed(42, "validation-00001") != sampler.prompt_seed(42, "validation-00002")
    assert sampler.prompt_seed(42, "validation-00001") != sampler.prompt_seed(43, "validation-00001")
    assert 0 <= sampler.prompt_seed(42, "x") < 2**31


def test_shards_partition_the_prompts_exactly():
    prompts = [(f"p{i}", "q") for i in range(10)]
    first = sampler.select_prompts(prompts, None, 0, 2)
    second = sampler.select_prompts(prompts, None, 1, 2)
    assert sorted(first + second) == sorted(prompts) and not set(first) & set(second)
    assert sampler.select_prompts(prompts, 4, 0, 2) == [prompts[0], prompts[2]]  # the limit applies first
    with pytest.raises(SystemExit):
        sampler.select_prompts(prompts, None, 2, 2)


# ---------------------------------------------------------------- merge and analysis

def answer(prompt_id, index, text="one two three", model="m", question="q", words=None, cap=False, **settings):
    return {
        "prompt_id": prompt_id, "pool_index": index, "question": question, "text": text,
        "words": len(text.split()) if words is None else words, "gen_tokens": 5, "model": model, "hit_cap": cap,
        "prompt_seed": sampler.prompt_seed(42, prompt_id),
        **{**analysis.EXPECTED_SETTINGS, **settings},
    }


def two_prompt_world(monkeypatch):
    monkeypatch.setattr(analysis, "stored_order", lambda: {"p1": "q", "p2": "q"})


def write_shard(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_merge_orders_by_the_stored_pools_and_joins_shards(tmp_path, monkeypatch):
    two_prompt_world(monkeypatch)
    write_shard(tmp_path / "a.jsonl", [answer("p2", i) for i in range(8)])
    write_shard(tmp_path / "b.jsonl", [answer("p1", i) for i in range(8)])
    merged = analysis.merge([tmp_path / "a.jsonl", tmp_path / "b.jsonl"], tmp_path / "pool.jsonl", expected_model="m")
    assert [r["prompt_id"] for r in merged][::8] == ["p1", "p2"]  # stored order, not shard order
    assert len(merged) == 16


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: [r for r in rows if not (r["prompt_id"] == "p2" and r["pool_index"] == 3)],  # one answer short
        lambda rows: [r for r in rows if r["prompt_id"] != "p2"],  # a prompt missing
        lambda rows: [dict(r, question="other") if r["prompt_id"] == "p1" else r for r in rows],  # question changed
        lambda rows: [dict(r, words=99) if r["pool_index"] == 0 else r for r in rows],  # words disagrees with text
        lambda rows: [dict(r, model="other") if r["prompt_id"] == "p2" else r for r in rows],  # mixed models
        lambda rows: [dict(r, model="other") for r in rows],  # uniformly the wrong model
        lambda rows: [dict(r, temperature=1.0) if r["pool_index"] == 5 else r for r in rows],  # a different setting
        lambda rows: [dict(r, max_new_tokens=512) for r in rows],
        lambda rows: [dict(r, prompt_seed=42) for r in rows],  # sequential seeding mixed into a per-prompt pool
        lambda rows: [dict(r, prompt_seed=r["prompt_seed"] + 1) if r["pool_index"] == 2 else r for r in rows],
        lambda rows: rows + [dict(rows[0], text="three other words")],  # a duplicate that is otherwise valid (3 words)
    ],
)
def test_merge_refuses_an_incomplete_or_inconsistent_pool(tmp_path, monkeypatch, mutate):
    two_prompt_world(monkeypatch)
    rows = [answer(pid, i) for pid in ("p1", "p2") for i in range(8)]
    write_shard(tmp_path / "a.jsonl", mutate(rows))
    with pytest.raises(SystemExit):
        analysis.merge([tmp_path / "a.jsonl"], tmp_path / "pool.jsonl", expected_model="m")


def scored(prompt_id, index, z, z_flat, dbert, words, empty=False):
    return {**answer(prompt_id, index, text=" ".join(["w"] * words) if words else ""), "z": z, "z_flat": z_flat,
            "dbert": dbert, "words": words, "empty": empty}


def test_empty_answers_are_never_eligible_for_a_pair_or_a_pass_count():
    rows = [
        scored("p", 0, None, None, None, 0, empty=True),  # an empty answer must not be the "highest"
        scored("p", 1, 2.0, 2.0, 0.9, 100),
        scored("p", 2, -1.0, -1.0, 0.1, 100),
    ]
    by_prompt = analysis.by_prompt_non_empty(rows)
    assert [r["pool_index"] for r in by_prompt["p"]] == [1, 2]
    pairs, skipped = analysis.st1.build_primary(by_prompt, {"p": "q"})
    assert len(pairs) == 1 and pairs[0]["high_by_selection"]["primary"] == 1 and not skipped
    assert analysis.st1.pass_counts(by_prompt)["z"]["answers"] == 2  # the denominator excludes the empty answer


def test_pool_shape_counts_empty_and_capped_answers():
    rows = [answer("p", 0, "a b c"), answer("p", 1, "", words=0), answer("p", 2, " ".join(["w"] * 200), cap=True)]
    shape = analysis.pool_shape(rows)
    assert (shape["answers"], shape["empty_answers"], shape["hit_700_token_cap"]) == (3, 1, 1)
    assert shape["within_20pct_of_200_words"] == 1 and shape["words"]["n"] == 2  # the empty answer has no length


def test_the_frozen_rule_is_the_one_applied_to_the_larger_pool():
    # analysis uses stage1_prepare's function, not a copy that could drift
    assert analysis.st1.primary_pair.__module__ == "stage1_prepare"


# ---------------------------------------------------------------- the reading sheet

def verdict_rows(outcomes):
    """outcomes: {pair_id: (opus_canonical, gpt_canonical)} with canonical x/y/tie."""
    rows = {}
    for pid, (opus, gpt) in outcomes.items():
        rows[(pid, "claude-opus-5-5")] = {"outcome": opus}
        rows[(pid, "gpt-5.5")] = {"outcome": gpt}
    return rows


def sheet_pair(pid, high_index, a_text="alpha one", b_text="beta two"):
    return {
        "pair_id": pid, "prompt_id": pid.split(":")[0], "question": f"Question for {pid}?",
        "a_index": 0, "b_index": 1, "a_text": a_text, "b_text": b_text,
        "high_by_selection": {"primary": high_index},
    }


def test_strata_follow_what_both_judges_did_with_the_high_side():
    runner = sheet.load_runner()
    pairs = [sheet_pair("both-low:0-1", 0), sheet_pair("both-high:0-1", 0), sheet_pair("split:0-1", 0),
             sheet_pair("tie:0-1", 0), sheet_pair("high-is-b:0-1", 1)]
    # canonical x = side a won. high is side a except in the last pair.
    verdicts = verdict_rows({
        "both-low:0-1": ("y", "y"),  # b won in both: the low side won
        "both-high:0-1": ("x", "x"),
        "split:0-1": ("x", "y"),
        "tie:0-1": ("tie", "tie"),
        "high-is-b:0-1": ("x", "x"),  # side a won, but the high answer is side b: the LOW side won
    })
    strata = sheet.assign_strata(pairs, verdicts, runner)
    assert strata["both_judges_low"] == ["both-low:0-1", "high-is-b:0-1"]
    assert strata["both_judges_high"] == ["both-high:0-1"]
    assert strata["tie_or_split"] == ["split:0-1", "tie:0-1"]


def big_strata():
    return {
        "both_judges_low": [f"l{i}" for i in range(38)],
        "both_judges_high": [f"h{i}" for i in range(17)],
        "tie_or_split": [f"t{i}" for i in range(15)],
    }


def test_the_sheet_takes_9_4_and_2_pairs_per_stratum_and_is_reproducible():
    plan = sheet.choose_and_shuffle(big_strata(), seed=1)
    assert len(plan) == 15 and len({pid for pid, _, _ in plan}) == 15
    assert collections.Counter(name for _, name, _ in plan) == {"both_judges_low": 9, "both_judges_high": 4, "tie_or_split": 2}
    assert plan == sheet.choose_and_shuffle(big_strata(), seed=1)  # same seed, same sheet
    assert plan != sheet.choose_and_shuffle(big_strata(), seed=2)
    for pid, name, _ in plan:  # each pair really comes from its stated stratum
        assert pid in big_strata()[name]


def test_pair_order_and_sides_do_not_depend_on_the_stratum():
    orders, shown = [], collections.Counter()
    for seed in range(200):
        plan = sheet.choose_and_shuffle(big_strata(), seed=seed)
        orders.append([name for _, name, _ in plan][0])
        shown.update(side for _, _, side in plan)
    assert set(orders) == {"both_judges_low", "both_judges_high", "tie_or_split"}  # any stratum can come first
    assert 0.45 < shown["A"] / (shown["A"] + shown["B"]) < 0.55  # the high answer is shown as A about half the time


def test_the_sheet_refuses_a_stratum_that_is_too_small():
    strata = big_strata()
    strata["tie_or_split"] = ["t0"]
    with pytest.raises(SystemExit, match="fewer than the 2"):
        sheet.choose_and_shuffle(strata, seed=1)


def test_sides_show_the_high_answer_where_the_plan_says():
    pair = sheet_pair("p:0-1", 1, "text of side a", "text of side b")  # the high answer is side b
    assert sheet.sides(pair, "A") == ("text of side b", "text of side a")
    assert sheet.sides(pair, "B") == ("text of side a", "text of side b")


def test_the_pdf_holds_exactly_the_template_and_the_pair_texts(tmp_path):
    pairs = [sheet_pair(f"p{i}:0-1", i % 2, f"first answer {i} with ’quotes’ and **bold**", f"second answer {i}\n\n  indented line") for i in range(3)]
    items = [(pairs[0], "A"), (pairs[1], "B"), (pairs[2], "A")]
    path = tmp_path / "sheet.pdf"
    sheet.build_pdf(path, items, 3)
    assert sheet.check_blinding(path, items, 3) >= 3  # words, order, structure and metadata all pass


def test_swapping_every_sides_is_caught_by_the_ordered_check(tmp_path):
    pairs = [sheet_pair(f"p{i}:0-1", 0, f"high text {i}", f"low text {i}") for i in range(3)]
    path = tmp_path / "sheet.pdf"
    sheet.build_pdf(path, [(p, "A") for p in pairs], 3)
    with pytest.raises(SystemExit, match="different order"):
        sheet.check_blinding(path, [(p, "B") for p in pairs], 3)  # same words, every pair's sides reversed


def test_hidden_structure_in_the_pdf_is_refused(tmp_path):
    pair = sheet_pair("p:0-1", 0, "alpha one", "beta two")
    path = tmp_path / "sheet.pdf"
    sheet.build_pdf(path, [(pair, "A")], 1)
    path.write_bytes(path.read_bytes() + b"\n% /Annots hidden note\n")
    with pytest.raises(SystemExit, match="hidden content"):
        sheet.check_blinding(path, [(pair, "A")], 1)


def test_the_pdf_carries_no_timestamp_or_author(tmp_path):
    import subprocess

    pair = sheet_pair("p:0-1", 0, "alpha one", "beta two")
    path = tmp_path / "sheet.pdf"
    sheet.build_pdf(path, [(pair, "A")], 1)
    info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    assert "Title:          Reading sheet" in info
    assert not any(line.split(":", 1)[0] in ("Author", "Subject", "Keywords") and line.split(":", 1)[1].strip() for line in info.splitlines() if ":" in line)
    # a deterministic file: building the same sheet twice gives the same bytes
    again = tmp_path / "again.pdf"
    sheet.build_pdf(again, [(pair, "A")], 1)
    assert path.read_bytes() == again.read_bytes()


def test_the_pdf_check_fails_if_a_label_or_score_is_on_the_sheet(tmp_path):
    pairs = [sheet_pair("p0:0-1", 0, "first answer", "second answer")]
    path = tmp_path / "sheet.pdf"
    sheet.build_pdf(path, [(pairs[0], "A")], 1)
    leaked = sheet_pair("p0:0-1", 0, "first answer HIGH-Z-SCORE-2.5", "second answer")
    with pytest.raises(SystemExit, match="differs"):
        sheet.check_blinding(path, [(leaked, "A")], 1)  # the PDF lacks what the leaky version expects
    # and the other direction: a sheet built WITH an extra word is caught against the clean expectation
    bad_path = tmp_path / "bad.pdf"
    sheet.build_pdf(bad_path, [(leaked, "A")], 1)
    with pytest.raises(SystemExit, match="extra"):
        sheet.check_blinding(bad_path, [(pairs[0], "A")], 1)


def test_the_sheet_swaps_sides_in_the_pdf_text(tmp_path):
    pair = sheet_pair("p:0-1", 0, "HIGHTEXT unique", "LOWTEXT unique")
    for shown_as, first in (("A", "HIGHTEXT"), ("B", "LOWTEXT")):
        path = tmp_path / f"{shown_as}.pdf"
        sheet.build_pdf(path, [(pair, shown_as)], 1)
        text = sheet.pdf_text(path)
        assert text.index(first) < text.index("Answer B") and text.index("Answer A") < text.index(first)


# ---------------------------------------------------------------- blinding: who may be on the sheet, and the secret seed

def cue_pair(a_text, b_text, a_words=100, b_words=100):
    return {"pair_id": "x:0-1", "a_text": a_text, "b_text": b_text, "a_words": a_words, "b_words": b_words}


@pytest.mark.parametrize(
    ("a_text", "b_text", "reasons"),
    [
        ("plain", "plain", []),
        ("has **bold** text", "plain", ["markdown_bold"]),
        ("plain", "has **bold** text", ["markdown_bold"]),
        ("**both** have", "**both** bold", []),  # present on both sides: it reveals nothing
        ("it’s curly", "it's straight", ["non_ascii_character"]),
        ("café", "café", []),
        ("math \\( x \\)", "plain", ["math_delimiters"]),
        ("em — dash", "plain", ["non_ascii_character"]),
    ],
)
def test_cues_that_appear_on_one_side_only_exclude_a_pair(a_text, b_text, reasons):
    assert sheet.exclusion_reasons(cue_pair(a_text, b_text)) == reasons


def test_a_pair_whose_word_counts_fix_the_high_side_is_excluded():
    # under the frozen band |diff| <= 0.2 * words(high): 100 vs 121 can only have 121 as the high side
    assert sheet.exclusion_reasons(cue_pair("a", "b", 100, 121)) == ["length_determines_the_side"]
    assert sheet.exclusion_reasons(cue_pair("a", "b", 100, 120)) == []  # 100 as high: 20 <= 20; 120 as high: 20 <= 24
    assert sheet.exclusion_reasons(cue_pair("a", "b", 100, 100)) == []
    assert sheet.valid_as_high(100, 120) and sheet.valid_as_high(120, 100) and not sheet.valid_as_high(100, 121)


def test_include_cue_pairs_puts_the_cues_back_but_never_the_length_giveaways():
    pairs = [cue_pair("plain", "plain"), cue_pair("**b**", "plain"), cue_pair("a", "b", 100, 121)]
    assert len(sheet.eligible(pairs)) == 1
    assert len(sheet.eligible(pairs, include_cue_pairs=True)) == 2
    assert sheet.eligible(pairs, include_cue_pairs=True)[-1]["b_words"] == 100  # the length giveaway stays out


def test_the_code_has_no_fixed_seed_and_each_build_draws_a_new_one():
    source = (SCRIPTS / "22_larger-base" / "make_reading_sheet.py").read_text()
    assert "DEFAULT_SEED" not in source and not re.search(r"seed\s*=\s*\d{5,}", source)
    seeds = {sheet.new_seed() for _ in range(50)}
    assert len(seeds) == 50 and all(0 <= s < 2**48 for s in seeds)


def sheet_world(tmp_path, monkeypatch):
    """60 synthetic primary pairs, 30 / 15 / 15 across the three strata, none with a cue."""
    pairs, verdicts = [], []
    for i in range(60):
        pairs.append({
            "pair_id": f"s{i}:0-1", "prompt_id": f"s{i}", "question": f"question number {i}?",
            "a_index": 0, "b_index": 1, "a_text": f"alpha answer {i}", "b_text": f"beta answer {i}",
            "a_words": 3, "b_words": 3, "high_by_selection": {"primary": 0},  # the high answer is side a
        })
        outcomes = ("y", "y") if i < 30 else ("x", "x") if i < 45 else ("x", "y")  # y = b won = the low side won
        for model, outcome in zip(("claude-opus-5-5", "gpt-5.5"), outcomes):
            verdicts.append({"pair_id": f"s{i}:0-1", "model": model, "outcome": outcome})
    directory = tmp_path / "world"
    directory.mkdir()
    (directory / "primary-pairs.json").write_text(json.dumps(pairs))
    (directory / "check1-verdicts.json").write_text(json.dumps({"verdicts": verdicts}))
    monkeypatch.setattr(sheet, "POOL_TRADEOFF", directory)
    return directory


def run_sheet(tmp_path, monkeypatch, capsys, *extra):
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    monkeypatch.setattr(sys, "argv", ["make_reading_sheet.py", "--out-dir", str(out), *extra])
    sheet.main()
    printed = capsys.readouterr().out
    return out, printed, json.loads((out / sheet.KEY).read_text())


def test_a_build_prints_nothing_that_depends_on_order_or_sides(tmp_path, monkeypatch, capsys):
    sheet_world(tmp_path, monkeypatch)
    _, printed, key = run_sheet(tmp_path, monkeypatch, capsys)
    for word in ("both_judges", "tie_or_split", "high", "low", "shown", "A:", "B:", "pages", str(key["seed"])):
        assert word not in printed  # the page count depends on which pair comes first
    assert "15 pairs" in printed


def test_the_sheet_and_key_agree_and_the_selection_is_secret(tmp_path, monkeypatch, capsys):
    sheet_world(tmp_path, monkeypatch)
    out, _, key = run_sheet(tmp_path, monkeypatch, capsys)
    pairs = key["pairs"]
    assert len(pairs) == 15 and [p["sheet_number"] for p in pairs] == list(range(1, 16))
    assert collections.Counter(p["stratum"] for p in pairs) == {"both_judges_low": 9, "both_judges_high": 4, "tie_or_split": 2}
    text = sheet.pdf_text(out / sheet.SHEET)
    for p in pairs:  # the key's side assignment matches what is printed on the sheet
        start = text.index(f"Pair {p['sheet_number']} of 15")  # search inside this pair's own section
        high_first = text.index(f"alpha answer {p['prompt_id'][1:]}", start) < text.index("Answer B", start)
        assert high_first == (p["high_answer_is_shown_as"] == "A")
    # the sheet itself does not mention a stratum, a side of the detector, an id or the seed
    for banned in ("both_judges", "tie_or_split", "primary", "s0:0-1", str(key["seed"]), "high", "low"):
        assert banned not in text
    # a second build draws a different sheet
    _, _, other = run_sheet(tmp_path, monkeypatch, capsys)
    assert [(p["pair_id"], p["high_answer_is_shown_as"]) for p in pairs] != [(p["pair_id"], p["high_answer_is_shown_as"]) for p in other["pairs"]]
    # but the key's seed reproduces the sheet exactly
    _, _, again = run_sheet(tmp_path, monkeypatch, capsys, "--seed", str(key["seed"]))
    assert [(p["pair_id"], p["high_answer_is_shown_as"]) for p in pairs] == [(p["pair_id"], p["high_answer_is_shown_as"]) for p in again["pairs"]]


# ---------------------------------------------------------------- sampler resume

def sampler_rows(prompt_id, indexes):
    return [{"prompt_id": prompt_id, "pool_index": i, "text": f"{prompt_id}-{i}"} for i in indexes]


def write_rows(path, rows, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail)


def test_resume_keeps_complete_prompts_and_cleans_the_file(tmp_path):
    path = tmp_path / "pool.jsonl"
    write_rows(path, sampler_rows("p1", range(8)) + sampler_rows("p2", range(3)), tail='{"prompt_id": "p3", "pool_ind')  # partial + torn
    complete = sampler.load_resume(path)
    assert list(complete) == ["p1"] and [r["pool_index"] for r in complete["p1"]] == list(range(8))
    cleaned = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(cleaned) == 8 and {r["prompt_id"] for r in cleaned} == {"p1"}  # no stale rows left behind
    assert not (tmp_path / "pool.jsonl.tmp").exists()


def test_resume_refuses_to_count_duplicate_rows_as_complete(tmp_path):
    path = tmp_path / "pool.jsonl"
    write_rows(path, sampler_rows("p1", range(8)) + sampler_rows("p1", range(3)))  # 11 rows, 3 duplicated
    assert sampler.load_resume(path) == {}  # regenerated rather than trusted
    assert path.read_text() == ""


def test_resume_leaves_a_clean_file_untouched_and_ignores_a_missing_one(tmp_path):
    path = tmp_path / "pool.jsonl"
    write_rows(path, sampler_rows("p1", range(8)) + sampler_rows("p2", range(8)))
    before = path.read_bytes()
    assert set(sampler.load_resume(path)) == {"p1", "p2"} and path.read_bytes() == before
    assert sampler.load_resume(tmp_path / "missing.jsonl") == {}


# ---------------------------------------------------------------- analysis: denominators and the frozen rule

def test_pass_rates_are_reported_over_scored_and_over_generated_answers():
    rows = [scored("p", 0, 2.0, 2.0, 0.9, 100), scored("p", 1, -1.0, -1.0, 0.1, 100), scored("p", 2, None, None, None, 0, empty=True),
            scored("q", 0, None, None, None, 0, empty=True), scored("q", 1, None, None, None, 0, empty=True)]
    counts = analysis.pass_counts_with_both_denominators(rows, analysis.by_prompt_non_empty(rows))
    z = counts["z"]
    assert (z["answers_passing"], z["answers"], z["answers_generated"]) == (1, 2, 5)  # scored vs generated
    assert z["share_of_answers"] == 0.5 and z["share_of_generated"] == 0.2
    assert z["prompts_in_pool"] == 2 and z["prompts"] == 1  # prompt q is all empty: counted in the pool, not in the scored set


def test_the_rule_applied_to_the_larger_pool_is_the_frozen_one():
    import hashlib

    freeze = json.loads((PROJECT_DIR / "results" / "grpo-pool-tradeoff" / "freeze.json").read_text())
    recorded = freeze["other_scripts_sha256_for_the_record"]["stage1_prepare.py"]
    actual = hashlib.sha256((SCRIPTS / "21_pool-tradeoff" / "stage1_prepare.py").read_bytes()).hexdigest()
    assert actual == recorded  # the primary-pair builder is byte-identical to the one in the freeze record


# ---------------------------------------------------------------- publish only after the checks pass

def test_a_failed_check_leaves_an_earlier_sheet_and_key_untouched(tmp_path, monkeypatch, capsys):
    sheet_world(tmp_path, monkeypatch)
    out, _, _ = run_sheet(tmp_path, monkeypatch, capsys)
    before = {name: (out / name).read_bytes() for name in (sheet.SHEET, sheet.KEY)}

    def failing_check(path, items, total):
        raise SystemExit("the sheet text differs from what it should hold (simulated)")

    monkeypatch.setattr(sheet, "check_blinding", failing_check)
    monkeypatch.setattr(sys, "argv", ["make_reading_sheet.py", "--out-dir", str(out)])
    with pytest.raises(SystemExit, match="differs"):
        sheet.main()
    assert {name: (out / name).read_bytes() for name in (sheet.SHEET, sheet.KEY)} == before  # nothing was overwritten
    assert not list(out.glob("*.building"))  # and no half-built file is left behind


def test_a_failed_first_build_publishes_nothing(tmp_path, monkeypatch):
    sheet_world(tmp_path, monkeypatch)
    monkeypatch.setattr(sheet, "check_blinding", lambda *a: (_ for _ in ()).throw(SystemExit("simulated")))
    out = tmp_path / "fresh"
    monkeypatch.setattr(sys, "argv", ["make_reading_sheet.py", "--out-dir", str(out)])
    with pytest.raises(SystemExit):
        sheet.main()
    assert not (out / sheet.SHEET).exists() and not (out / sheet.KEY).exists() and not list(out.glob("*.building"))


def test_the_residual_cue_audit_counts_one_sided_features_without_naming_pairs():
    pairs = [
        sheet_pair("p1:0-1", 0, "has (parentheses) here", "none"),  # the high answer has it
        sheet_pair("p2:0-1", 0, "none", "has (parentheses) here"),  # the low answer has it
        sheet_pair("p3:0-1", 0, "both (have)", "also (have)"),  # on both sides: not a cue
        sheet_pair("p4:0-1", 0, "plain", "plain"),
    ]
    audit = sheet.residual_cue_audit(pairs)
    assert audit["parenthesis"] == {"pairs_where_it_is_on_one_side_only": 2, "of_which_on_the_high_side": 1}
    assert audit["digit"]["pairs_where_it_is_on_one_side_only"] == 0
    assert "p1" not in json.dumps(audit)


# ---------------------------------------------------------------- resume robustness

def raw_line(row):
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def test_resume_survives_a_torn_utf8_character_at_the_end(tmp_path):
    path = tmp_path / "pool.jsonl"
    complete = b"".join(raw_line(r) for r in sampler_rows("p1", range(8)))
    path.write_bytes(complete + '{"prompt_id": "p2", "text": "caf\u00e9'.encode("utf-8")[:-1])  # cut inside the two-byte é
    assert list(sampler.load_resume(path)) == ["p1"]
    assert path.read_bytes() == complete  # the torn bytes are gone and the file is whole


def test_resume_refuses_a_corrupt_line_in_the_middle(tmp_path):
    path = tmp_path / "pool.jsonl"
    path.write_bytes(raw_line(sampler_rows("p1", [0])[0]) + b"{ this is not json\n" + b"".join(raw_line(r) for r in sampler_rows("p2", range(8))))
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="corrupt"):
        sampler.load_resume(path)
    assert path.read_bytes() == before  # nothing was silently discarded


def test_resume_keeps_a_complete_final_row_that_lacks_its_newline(tmp_path):
    path = tmp_path / "pool.jsonl"
    rows = sampler_rows("p1", range(8))
    path.write_bytes(b"".join(raw_line(r) for r in rows[:-1]) + json.dumps(rows[-1]).encode("utf-8"))  # no final newline
    assert list(sampler.load_resume(path)) == ["p1"]
    assert path.read_bytes().endswith(b"\n")  # the next append starts on a fresh line
    assert len(path.read_bytes().splitlines()) == 8


def test_records_with_unicode_line_separators_survive_reading_and_resume(tmp_path):
    path = tmp_path / "pool.jsonl"
    rows = [dict(r, text=f"before\u2028middle\u2029after\u0085end {r['pool_index']}") for r in sampler_rows("p1", range(8))]
    path.write_bytes(b"".join(raw_line(r) for r in rows))
    assert sampler.read_jsonl(path) == rows  # str.splitlines() would have cut these records apart
    assert sampler.load_resume(path)["p1"] == rows
    assert path.read_bytes() == b"".join(raw_line(r) for r in rows)


def test_resume_drops_rows_from_another_model_or_the_wrong_seed(tmp_path):
    path = tmp_path / "pool.jsonl"
    good = [dict(r, model="m", seed=42, prompt_seed=sampler.prompt_seed(42, "p1")) for r in sampler_rows("p1", range(8))]
    other_model = [dict(r, model="other", seed=42, prompt_seed=sampler.prompt_seed(42, "p2")) for r in sampler_rows("p2", range(8))]
    sequential = [dict(r, model="m", seed=42, prompt_seed=42) for r in sampler_rows("p3", range(8))]
    path.write_bytes(b"".join(raw_line(r) for r in good + other_model + sequential))

    def valid(row):
        return row["model"] == "m" and row["prompt_seed"] == sampler.prompt_seed(42, row["prompt_id"])

    assert list(sampler.load_resume(path, valid)) == ["p1"]  # the others are regenerated, not mixed in
    assert {json.loads(line)["prompt_id"] for line in path.read_text().splitlines()} == {"p1"}


# ---------------------------------------------------------------- an entirely empty pool

def test_an_entirely_empty_pool_stops_with_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "OUT_DIR", tmp_path)  # a test must never write into the real results folder
    rows = [scored("p", i, None, None, None, 0, empty=True) for i in range(3)]
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="every answer"):
        analysis.report(path)
    with pytest.raises(SystemExit, match="every answer"):
        analysis.pool_shape(rows)


def test_skip_diagnosis_separates_paired_prompts_from_length_outliers():
    def prompt(pid, high_words, partner_words):
        rows = [scored(pid, 0, 3.0, 3.0, 0.9, high_words)]  # the highest-z answer, passing
        rows += [scored(pid, i, -1.0, -1.0, 0.1, w) for i, w in enumerate(partner_words, start=1)]
        return pid, rows

    by_prompt = dict([
        prompt("paired", 180, [175, 300, 190]),  # 175 and 190 are within 20% of 180
        prompt("outlier", 400, [170, 180, 190]),  # the high answer is far longer than every partner
        prompt("nopass", 100, [100]),
    ])
    by_prompt["nopass"][0]["z"] = -2.0  # nothing passes: not part of the diagnosis
    d = analysis.skip_diagnosis(by_prompt)
    assert d["prompts_with_a_passing_highest_answer"] == 2
    assert d["paired"]["prompts"] == 1 and d["skipped_no_partner_within_20pct"]["prompts"] == 1
    assert d["skipped_no_partner_within_20pct"]["high_answer_median_words"] == 400
    assert d["skipped_no_partner_within_20pct"]["high_answer_median_ratio_to_its_prompts_median"] > d["paired"]["high_answer_median_ratio_to_its_prompts_median"]
    assert d["share_of_highest_z_answers_outside_160_240_words"] == 0.5  # 180 is inside, 400 is outside


def test_the_diagnosis_agrees_with_the_primary_builder_on_who_is_skipped():
    rows = {
        "a": [scored("a", 0, 3.0, 3.0, 0.9, 100), scored("a", 1, -1.0, -1.0, 0.1, 121)],  # 121 is outside 20% of 100
        "b": [scored("b", 0, 3.0, 3.0, 0.9, 100), scored("b", 1, -1.0, -1.0, 0.1, 120)],  # 120 is inside
    }
    pairs, skipped = analysis.st1.build_primary(rows, {"a": "q", "b": "q"})
    d = analysis.skip_diagnosis(rows)
    assert len(pairs) == d["paired"]["prompts"] == 1
    assert sum(v for k, v in skipped.items() if "within 20%" in k) == d["skipped_no_partner_within_20pct"]["prompts"] == 1
