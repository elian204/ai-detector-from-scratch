import fcntl
import hashlib
import importlib.util
import itertools
import json
import random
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


prep = load("22_larger-base", "prepare_stage_b")
wrapper = load("22_larger-base", "stage_b_judge")
freezer = load("22_larger-base", "freeze_stage_b")
report = load("22_larger-base", "stage_b_report")
st1 = prep.st1
OPUS, GPT = "claude-opus-5-5", "gpt-5.5"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- the pair builders

def row(prompt_id, index, z, words, dbert=0.5, z_flat=None, text=None):
    return {
        "prompt_id": prompt_id, "pool_index": index, "question": f"q {prompt_id}", "z": z,
        "z_flat": z if z_flat is None else z_flat, "dbert": dbert, "words": words,
        "text": f"{prompt_id} answer {index}" if text is None else text, "empty": False,
    }


def test_the_fallback_partner_rule_is_the_primary_rule_for_the_top_answer():
    rng = random.Random(7)
    checked = 0
    for _ in range(400):
        rows = [row("p", i, rng.choice([-3.0, -1.0, 0.0, 0.5, 2.0]) + rng.random() * 0.1, rng.choice([0, 80, 90, 100, 110, 120, 130, 160])) for i in range(8)]
        rows = [r for r in rows if r["words"] > 0]
        if not rows:
            continue
        top = max(rows, key=lambda r: (r["z"], r["pool_index"]))
        result, _ = st1.primary_pair(rows)
        partner = prep.partner_for(rows, top)
        if result is None:
            assert not top["z"] > 0 or partner is None
        else:
            assert partner is result[1]  # the very same answer the primary rule picks
            checked += 1
    assert checked > 50


def test_make_pair_writes_the_record_the_primary_builder_writes():
    rows = {"p": [row("p", 3, 2.0, 100, dbert=0.9), row("p", 1, -1.0, 105, dbert=0.1)]}
    built, _ = st1.build_primary(rows, {"p": "q p"})
    assert prep.make_pair("p", "q p", rows["p"][0], rows["p"][1], "primary") == built[0]


def test_the_fallback_takes_the_highest_passing_answer_that_has_a_partner():
    rows = [
        row("p", 0, 5.0, 400),  # the top answer: no partner within 20% of 400 words, so the prompt is skipped
        row("p", 1, 3.0, 300),  # passing, no partner either
        row("p", 2, 2.0, 100),  # passing, and has a partner
        row("p", 3, 1.0, 105),  # passing, lower z
        row("p", 4, -1.0, 110), row("p", 5, -2.0, 95),
    ]
    primary, _ = st1.build_primary({"p": rows}, {"p": "q"})
    assert primary == []
    (pair,) = prep.build_fallback({"p": rows}, {"p": "q"}, primary)
    assert pair["high_by_selection"] == {"z": 2}  # not index 0: the top answer has no partner by construction
    assert pair["pair_id"] == "p:2-5"  # 95 words (index 5) is 5 away from 100; 110 words (index 4) is 10 away


def test_the_fallback_partner_is_the_closest_one_and_ties_go_to_the_lower_index():
    rows = [row("p", 0, 5.0, 400), row("p", 1, 2.0, 100), row("p", 2, -1.0, 110), row("p", 3, -1.0, 90), row("p", 4, -1.0, 120)]
    (pair,) = prep.build_fallback({"p": rows}, {"p": "q"}, [])
    assert pair["pair_id"] == "p:1-2"  # 110 and 90 are both 10 away: the lower pool index, 2, wins


def test_the_fallback_ignores_prompts_that_already_have_a_primary_pair_or_no_passing_answer():
    paired = [row("a", 0, 3.0, 100), row("a", 1, -1.0, 100)]
    nopass = [row("b", 0, -3.0, 100), row("b", 1, -1.0, 100)]
    skipped = [row("c", 0, 5.0, 400), row("c", 1, 2.0, 100), row("c", 2, -1.0, 100)]
    by_prompt = {"a": paired, "b": nopass, "c": skipped}
    questions = {"a": "q", "b": "q", "c": "q"}
    primary, _ = st1.build_primary(by_prompt, questions)
    fallback = prep.build_fallback(by_prompt, questions, primary)
    assert [p["prompt_id"] for p in primary] == ["a"] and [p["prompt_id"] for p in fallback] == ["c"]


def test_the_fallback_band_is_anchored_on_the_chosen_answer_and_inclusive():
    for words, inside in ((80, True), (120, True), (79, False), (121, False)):
        rows = [row("p", 0, 5.0, 900), row("p", 1, 2.0, 100), row("p", 2, -1.0, words)]
        assert bool(prep.build_fallback({"p": rows}, {"p": "q"}, [])) is inside


def test_an_equal_z_tie_among_passing_answers_goes_to_the_higher_pool_index():
    rows = [row("p", 0, 5.0, 900), row("p", 1, 2.0, 100), row("p", 2, 2.0, 100), row("p", 3, -1.0, 100)]
    (pair,) = prep.build_fallback({"p": rows}, {"p": "q"}, [])
    assert pair["high_by_selection"] == {"z": 2}


def test_a_prompt_with_a_tied_maximum_is_paired_by_the_primary_rule_when_the_higher_index_has_a_partner():
    rows = [row("p", 0, 4.0, 100), row("p", 1, 4.0, 300), row("p", 2, -1.0, 100), row("p", 3, -1.0, 300)]
    primary, _ = st1.build_primary({"p": rows}, {"p": "q"})
    assert primary[0]["high_by_selection"] == {"primary": 1}  # the higher index is the top answer
    assert primary[0]["pair_id"] == "p:1-3"


# ---------------------------------------------------------------- the declared splits

_ids = itertools.count()


def pair_with(high_text, low_text, high_scores=(1.0, 1.0, 0.9), low_scores=(-1.0, -1.0, 0.1), high_words=100, low_words=100):
    pid = f"u{next(_ids)}"  # a unique prompt id per fixture, so memberships are told apart
    high = row(pid, 1, high_scores[0], high_words, dbert=high_scores[2], z_flat=high_scores[1], text=high_text)
    low = row(pid, 0, low_scores[0], low_words, dbert=low_scores[2], z_flat=low_scores[1], text=low_text)
    return prep.make_pair(pid, "q", high, low, "primary")


LAYOUTS = ("same_layout", "both_single_block", "both_multi_line", "different_layout", "high_single_vs_low_multi", "high_multi_vs_low_single")


@pytest.mark.parametrize(
    ("high_text", "low_text", "flags"),
    [
        ("one block", "one block", {"both_single_block", "same_layout"}),
        ("a\nb", "c\nd", {"both_multi_line", "same_layout"}),
        ("one block", "a\nb", {"high_single_vs_low_multi", "different_layout"}),
        ("a\nb", "one block", {"high_multi_vs_low_single", "different_layout"}),
        ("one block\n", "  one block", {"both_single_block", "same_layout"}),  # a trailing newline is not a second line
        ("a\n\nb", "c\nd", {"both_multi_line", "same_layout"}),
    ],
)
def test_layout_splits(high_text, low_text, flags):
    pair = pair_with(high_text, low_text)
    members = prep.split_members([pair])
    assert {n for n in LAYOUTS if members[n] == [pair["pair_id"]]} == flags
    assert all(members[n] == [] for n in LAYOUTS if n not in flags)


def test_the_no_bold_and_clean_contrast_splits_are_exact():
    clean = pair_with("plain", "plain")
    bold_high = pair_with("has **bold**", "plain")
    bold_low = pair_with("plain", "has **bold**")
    low_passes_flat = pair_with("plain", "plain", low_scores=(-1.0, 0.5, 0.1))
    low_passes_dbert = pair_with("plain", "plain", low_scores=(-1.0, -1.0, 0.6))
    high_fails_flat = pair_with("plain", "plain", high_scores=(1.0, -0.5, 0.9))
    members = prep.split_members([clean, bold_high, bold_low, low_passes_flat, low_passes_dbert, high_fails_flat])
    ids = lambda *ps: sorted(p["pair_id"] for p in ps)  # noqa: E731
    assert members["no_bold"] == ids(clean, low_passes_flat, low_passes_dbert, high_fails_flat)
    assert members["clean_contrast"] == ids(clean, bold_high, bold_low)  # bold does not matter here, only the three scores


def test_the_length_and_distilbert_splits_are_exact_disjoint_and_exhaustive():
    longer = pair_with("a", "b", high_words=120, low_words=100)
    shorter = pair_with("a", "b", high_words=100, low_words=120)
    equal = pair_with("a", "b")
    failing = pair_with("a", "b", high_scores=(1.0, 1.0, 0.5))  # exactly 0.5 does not pass
    pairs = [longer, shorter, equal, failing]
    members = prep.split_members(pairs)
    assert members["high_longer"] == [longer["pair_id"]] and members["high_shorter"] == [shorter["pair_id"]]
    assert members["equal_length"] == sorted([equal["pair_id"], failing["pair_id"]])
    assert members["high_fails_distilbert"] == [failing["pair_id"]]
    assert members["high_passes_distilbert"] == sorted(p["pair_id"] for p in (longer, shorter, equal))
    for a, b in (("high_longer", "high_shorter"), ("high_longer", "equal_length"), ("high_shorter", "equal_length"), ("high_passes_distilbert", "high_fails_distilbert")):
        assert not set(members[a]) & set(members[b])


def test_the_layout_splits_partition_the_pairs():
    pairs = [pair_with(a, b) for a in ("x", "x\ny") for b in ("x", "x\ny")]
    members = prep.split_members(pairs)
    assert set(members) == set(prep.SPLIT_DEFINITIONS)
    assert sorted(members["same_layout"] + members["different_layout"]) == sorted(p["pair_id"] for p in pairs)
    assert sorted(members["same_layout"]) == sorted(members["both_single_block"] + members["both_multi_line"])
    assert sorted(members["different_layout"]) == sorted(members["high_single_vs_low_multi"] + members["high_multi_vs_low_single"])


def test_a_pair_with_two_selections_is_refused():
    pair = pair_with("a", "b")
    pair["high_by_selection"] = {"primary": 1, "z": 0}
    with pytest.raises(ValueError, match="exactly the selection"):
        prep.split_members([pair])


def test_the_prepared_files_equal_a_rebuild_from_the_scored_pool_and_the_users_counts():
    judging = PROJECT_DIR / "results" / "grpo-pool-4b" / "judging"
    primary, fallback, declared = prep.expected_declarations()
    roundtrip = lambda v: json.loads(json.dumps(v, ensure_ascii=False))  # noqa: E731
    assert json.loads((judging / "primary-pairs.json").read_text()) == roundtrip(primary)
    assert json.loads((judging / "pairs.json").read_text()) == roundtrip(fallback)
    assert json.loads((judging / "splits.json").read_text()) == roundtrip(declared)
    assert (len(primary), len(fallback)) == (59, 22)
    assert declared["sizes"] == {
        "same_layout": 36, "both_single_block": 21, "both_multi_line": 15, "different_layout": 23,
        "high_single_vs_low_multi": 22, "high_multi_vs_low_single": 1, "no_bold": 43, "clean_contrast": 39,
        "high_passes_distilbert": 46, "high_fails_distilbert": 13, "high_longer": 34, "high_shorter": 22, "equal_length": 3,
    }
    assert not {p["prompt_id"] for p in primary} & {p["prompt_id"] for p in fallback}  # a prompt is in one set only
    assert all(next(iter(p["high_by_selection"])) == "z" for p in fallback)
    old = json.loads((PROJECT_DIR / "results" / "grpo-pool-tradeoff" / "primary-pairs.json").read_text())
    old_splits = prep.split_members(old)
    assert (len(old), len(old_splits["same_layout"]), len(old_splits["different_layout"])) == (70, 57, 13)  # the user's 57 of 70


def test_preparing_is_refused_once_the_plan_is_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "STAGE_DIR", tmp_path)
    (tmp_path / "freeze.json").write_text("{}")
    with pytest.raises(SystemExit, match="must not be rewritten"):
        prep.main()


# ---------------------------------------------------------------- the wrapper

def make_stage(tmp_path, wrapper_hash=None, runner_hash=None, manifest_runner=None, inputs=("in.json",)):
    runner_path = wrapper.RUNNER_PATH
    stage = tmp_path / "stage"
    stage.mkdir()
    pair = lambda pid, key: {  # noqa: E731
        "pair_id": pid, "prompt_id": pid.split(":")[0], "question": "q", "a_index": 0, "b_index": 1,
        "a_text": "alpha " * 100, "b_text": "beta " * 100, "a_words": 100, "b_words": 100, "high_by_selection": {key: 0},
        "high_passes_distilbert": True,
    }
    (stage / "primary-pairs.json").write_text(json.dumps([pair("p1:0-1", "primary"), pair("p2:0-1", "primary")]))
    (stage / "pairs.json").write_text(json.dumps([pair("p3:0-1", "z")]))
    (stage / "PLAN.md").write_text("plan")
    (stage / "splits.json").write_text("{}")
    (tmp_path / "in.json").write_text("input")
    manifest = {
        "sha256": {n: sha(stage / n) for n in wrapper.FROZEN_FILES},
        "inputs_sha256": {name: sha(tmp_path / "in.json") for name in inputs},
        "runner_sha256": manifest_runner or sha(runner_path),
        "wrapper_sha256": wrapper_hash or sha(wrapper.WRAPPER_PATH),
    }
    (stage / "freeze.json").write_text(json.dumps(manifest))
    old = tmp_path / "old-freeze.json"
    old.write_text(json.dumps({"runner_sha256": runner_hash or sha(runner_path)}))
    return stage, old


def run_wrapper(tmp_path, monkeypatch, argv, runner=None, **overrides):
    stage, old = make_stage(tmp_path, **overrides)
    runner = runner or wrapper.load_runner()
    monkeypatch.setattr(runner, "PROJECT_DIR", tmp_path)
    cache = tmp_path / "cache"
    wrapper.main(argv, runner=runner, stage_dir=stage, cache_dir=cache, old_freeze=old, inputs=("in.json",))
    return runner, cache


def test_a_dry_run_prints_the_pair_counts_the_cap_and_the_projected_cost_and_writes_nothing(tmp_path, monkeypatch, capsys):
    _, cache = run_wrapper(tmp_path, monkeypatch, ["--dry-run"])
    out = capsys.readouterr().out
    assert '"primary_pairs": 2' in out and '"fallback_pairs": 1' in out and '"distinct_pairs_to_judge": 3' in out
    assert '"hard_cap_usd": 5.0' in out and '"effective_cap_usd": 4.5' in out
    assert "usd_from_token_estimate" in out and "usd_from_observed_per_call_cost" in out and OPUS in out and GPT in out
    assert not cache.exists()  # no cache, no ledger, no lock file


def test_the_runner_is_executed_from_the_hashed_bytes_and_writes_no_bytecode(tmp_path):
    copy = tmp_path / "judge_pairs.py"
    copy.write_bytes(wrapper.RUNNER_PATH.read_bytes())
    module = wrapper.load_runner(copy, sha(copy))
    assert Path(module.__file__) == copy.resolve() and module.RUNNER_FILE == copy.resolve()
    assert not list(tmp_path.glob("**/__pycache__"))
    with pytest.raises(SystemExit, match="changed between the check and the load"):
        wrapper.load_runner(copy, "0" * 64)


def test_the_runner_file_is_never_modified_and_only_its_constants_are_set(tmp_path, monkeypatch):
    before = sha(wrapper.RUNNER_PATH)
    runner, cache = run_wrapper(tmp_path, monkeypatch, ["--dry-run"])
    assert sha(wrapper.RUNNER_PATH) == before
    assert runner.DEFAULT_LEDGER == cache / "ledger.jsonl" and runner.DEFAULT_CACHE_DIR == cache
    assert runner.OUT_DIR == tmp_path / "stage" and runner.FREEZE_FILE == tmp_path / "stage" / "freeze.json"
    assert runner.FROZEN_FILES == ("pairs.json", "primary-pairs.json", "PLAN.md", "splits.json")
    assert runner.EXPECTED_INPUTS == ("in.json",)


def test_the_enforced_cap_leaves_a_margin_under_the_5_dollar_hard_cap(tmp_path, monkeypatch):
    assert wrapper.CAP_USD == 5.0 and wrapper.ENFORCED_CAP_USD == 4.5
    runner, cache = run_wrapper(tmp_path, monkeypatch, ["--dry-run"])
    assert runner.HARD_CAP_USD == 4.5
    judge = runner.Judge(object(), cache / "c.json", 1000.0, namespace="x")
    assert judge.max_usd == 4.5  # a larger request is cut to the enforced cap
    judge.close()


def test_the_stage_ledger_is_separate_from_the_0_6b_ledger(tmp_path, monkeypatch):
    runner, cache = run_wrapper(tmp_path, monkeypatch, ["--dry-run"])
    assert runner.DEFAULT_LEDGER != Path.home() / ".cache" / "grpo-pool-tradeoff" / "ledger.jsonl"
    judge = runner.Judge(object(), cache / "c.json", 1000.0, namespace="x")
    assert judge.baseline == 0.0  # the $7.21 already spent on the 0.6B run does not count here
    judge.close()


def test_the_flags_forwarded_to_the_runner_carry_the_effective_cap_and_argv_is_restored(tmp_path, monkeypatch, capsys):
    runner = wrapper.load_runner()
    seen = []
    monkeypatch.setattr(runner, "main", lambda: seen.append(list(sys.argv)))
    before = list(sys.argv)
    run_wrapper(tmp_path, monkeypatch, ["--max-usd", "50", "--workers", "3"], runner=runner)
    assert seen[-1] == ["judge_pairs.py", "check1", "--workers", "3", "--max-usd", "4.5"]  # raised to 50, cut to 4.5
    assert sys.argv == before
    other = tmp_path / "other"
    other.mkdir()
    run_wrapper(other, monkeypatch, ["--max-usd", "1.25", "--dry-run"], runner=runner)
    assert seen[-1][-3:] == ["--max-usd", "1.25", "--dry-run"] and '"effective_cap_usd": 1.25' in capsys.readouterr().out


def test_main_executes_the_runner_from_the_bytes_the_freeze_names(tmp_path, monkeypatch):
    stage, old = make_stage(tmp_path)
    real = wrapper.load_runner
    seen = []

    def spy(path, expected_sha256=None):
        seen.append((Path(path), expected_sha256))
        module = real(path, expected_sha256)
        monkeypatch.setattr(module, "main", lambda: None)  # nothing is run
        return module

    monkeypatch.setattr(wrapper, "load_runner", spy)
    wrapper.main(["--dry-run"], stage_dir=stage, cache_dir=tmp_path / "c", old_freeze=old, inputs=("in.json",))
    assert seen == [(wrapper.RUNNER_PATH, sha(wrapper.RUNNER_PATH))]


def test_the_runner_is_not_even_imported_when_a_check_fails(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the runner was imported before the checks")

    monkeypatch.setattr(wrapper, "load_runner", boom)
    stage, old = make_stage(tmp_path, wrapper_hash="0" * 64)
    with pytest.raises(SystemExit, match="not the one in the freeze"):
        wrapper.main(["--dry-run"], stage_dir=stage, cache_dir=tmp_path / "c", old_freeze=old, inputs=("in.json",))
    other = tmp_path / "second"
    other.mkdir()
    stage, old = make_stage(other, runner_hash="1" * 64)
    with pytest.raises(SystemExit, match="not the runner of the 0.6B freeze"):
        wrapper.main(["--dry-run"], stage_dir=stage, cache_dir=tmp_path / "c", old_freeze=old, inputs=("in.json",))
    for flags, message in ((["--workers", "0"], "between 1 and 4"), (["--workers", "-2"], "between 1 and 4"), (["--workers", "5"], "between 1 and 4"),
                           (["--workers", "40"], "between 1 and 4"), (["--max-usd", "0"], "finite positive"),
                           (["--max-usd", "-1"], "finite positive"), (["--max-usd", "nan"], "finite positive"), (["--max-usd", "inf"], "finite positive")):
        with pytest.raises(SystemExit, match=message):
            wrapper.main(flags, stage_dir=stage, cache_dir=tmp_path / "c", old_freeze=old, inputs=("in.json",))


def test_the_wrapper_refuses_a_stage_freeze_that_names_a_different_runner_or_inputs(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="differs from the one recorded in the stage-B freeze"):
        run_wrapper(tmp_path, monkeypatch, ["--dry-run"], manifest_runner="2" * 64)
    other = tmp_path / "second"
    other.mkdir()
    stage, old = make_stage(other, inputs=("in.json", "results/grpo-pool-tradeoff/primary-pairs.json"))  # an extra, historical input
    with pytest.raises(SystemExit, match="exactly the expected input files"):
        wrapper.verify_wrapper(stage, old, inputs=("in.json",))


def test_the_wrapper_refuses_without_a_freeze(tmp_path):
    with pytest.raises(SystemExit, match="freeze the plan"):
        wrapper.verify_wrapper(tmp_path, tmp_path / "old.json")


def test_a_live_run_without_keys_stops_before_any_call_and_creates_nothing(tmp_path, monkeypatch):
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit, match="No API key"):
        run_wrapper(tmp_path, monkeypatch, ["--env-file", str(tmp_path / "missing.env")])
    assert not (tmp_path / "cache").exists()


def test_there_is_no_way_to_run_item_2(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_wrapper(tmp_path, monkeypatch, ["item2"])
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SystemExit):
        run_wrapper(other, monkeypatch, ["--mode", "item2"])


# ---------------------------------------------------------------- the freeze script

def freeze_world(tmp_path, monkeypatch, old_runner=None):
    stage = tmp_path / "judging"
    stage.mkdir()
    for name in freezer.FROZEN:
        (stage / name).write_text(f"contents of {name}")
    root = tmp_path / "root"
    for rel in freezer.INPUTS + freezer.HISTORICAL:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(rel)
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"runner_sha256": old_runner or sha(freezer.RUNNER)}))
    monkeypatch.setattr(freezer, "STAGE_DIR", stage)
    monkeypatch.setattr(freezer, "PROJECT_DIR", root)
    monkeypatch.setattr(freezer, "OLD_FREEZE", old)
    monkeypatch.setattr(freezer, "LEDGER", tmp_path / "cache" / "ledger.jsonl")
    monkeypatch.setattr(freezer, "check_declarations", lambda *a, **k: None)  # tested on its own below
    return stage


def test_the_freeze_pins_the_wrapper_the_runner_the_inputs_and_the_historical_inputs(tmp_path, monkeypatch):
    stage = freeze_world(tmp_path, monkeypatch)
    freezer.main([])
    manifest = json.loads((stage / "freeze.json").read_text())
    assert manifest["wrapper_sha256"] == sha(freezer.WRAPPER) and manifest["runner_sha256"] == sha(freezer.RUNNER)
    assert manifest["runner_is_the_0_6b_runner"] is True
    assert set(manifest["sha256"]) == {"pairs.json", "primary-pairs.json", "PLAN.md", "splits.json"}
    assert set(manifest["inputs_sha256"]) == set(freezer.INPUTS)
    assert set(manifest["historical_inputs_sha256"]) == set(freezer.HISTORICAL)


def test_the_freeze_calls_the_declaration_check_and_writes_nothing_if_it_fails(tmp_path, monkeypatch):
    stage = freeze_world(tmp_path, monkeypatch)

    def refuse(*args, **kwargs):
        raise SystemExit("declarations differ")

    monkeypatch.setattr(freezer, "check_declarations", refuse)
    with pytest.raises(SystemExit, match="declarations differ"):
        freezer.main([])
    assert not (stage / "freeze.json").exists()


def test_the_freeze_refuses_a_runner_that_is_not_the_0_6b_runner(tmp_path, monkeypatch):
    freeze_world(tmp_path, monkeypatch, old_runner="3" * 64)
    with pytest.raises(SystemExit, match="not byte-identical"):
        freezer.main([])


def test_the_freeze_is_one_way(tmp_path, monkeypatch):
    stage = freeze_world(tmp_path, monkeypatch)
    freezer.main([])
    with pytest.raises(SystemExit, match="already exists"):
        freezer.main([])
    freezer.main(["--replace"])
    (tmp_path / "cache" / "ledger.jsonl").write_text('{"cost_usd": 0.01}\n')
    with pytest.raises(SystemExit, match="paid calls"):
        freezer.main(["--replace"])
    (tmp_path / "cache" / "ledger.jsonl").write_text("")
    (stage / "check1-verdicts.json").write_text("{}")
    with pytest.raises(SystemExit, match="results have been seen"):
        freezer.main(["--replace"])


def test_the_freeze_refuses_while_a_judge_holds_the_ledger_lock_even_without_a_cache_directory(tmp_path, monkeypatch):
    freeze_world(tmp_path, monkeypatch)
    assert not (tmp_path / "cache").exists()
    (tmp_path / "cache").mkdir()
    with open(tmp_path / "cache" / "ledger.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="judge process is running"):
            freezer.main([])


def declared_world(tmp_path):
    """A tiny scored pool, its candidate file, and the stage files prepared from it."""
    rows = []
    for pid, spec in {
        "a": [(3.0, 100, "x"), (-1.0, 100, "y"), (-2.0, 60, "z")],          # paired
        "b": [(5.0, 400, "x"), (2.0, 100, "x\ny"), (-1.0, 100, "y")],        # skipped by the primary rule; fallback
        "c": [(-2.0, 100, "x"), (-1.0, 100, "y")],                            # no passing answer
    }.items():
        rows += [{**row(pid, i, z, w, dbert=0.9 if z > 0 else 0.1, text=t), "empty": False} for i, (z, w, t) in enumerate(spec)]
    pool = tmp_path / "pool-scores.jsonl"
    pool.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    by_prompt, questions = prep.load_scored(pool)
    primary, _ = st1.build_primary(by_prompt, questions)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps([{**p, "NOT_FROZEN": True} for p in primary]))
    stage = tmp_path / "stage"
    stage.mkdir()
    primary, fallback, declared = prep.expected_declarations(pool, candidate)
    (stage / "primary-pairs.json").write_text(json.dumps(primary, ensure_ascii=False))
    (stage / "pairs.json").write_text(json.dumps(fallback, ensure_ascii=False))
    (stage / "splits.json").write_text(json.dumps(declared))
    return stage, pool, candidate, (primary, fallback, declared)


def test_check_declarations_accepts_files_that_equal_the_rebuild(tmp_path):
    stage, pool, candidate, (primary, fallback, _) = declared_world(tmp_path)
    assert [p["prompt_id"] for p in primary] == ["a"] and [p["prompt_id"] for p in fallback] == ["b"]
    freezer.check_declarations(stage, pool, candidate)


@pytest.mark.parametrize("damage", ["unknown id", "duplicate id", "reserved name", "dropped member", "stale size", "wrong fallback", "extra pair"])
def test_check_declarations_refuses_inconsistent_files(tmp_path, damage):
    stage, pool, candidate, _ = declared_world(tmp_path)
    splits = json.loads((stage / "splits.json").read_text())
    if damage == "unknown id":
        splits["pair_ids"]["no_bold"].append("ghost:0-1")
    elif damage == "duplicate id":
        splits["pair_ids"]["no_bold"] = splits["pair_ids"]["no_bold"] * 2
    elif damage == "reserved name":
        splits["pair_ids"]["primary"] = splits["pair_ids"]["no_bold"]
    elif damage == "dropped member":
        splits["pair_ids"]["same_layout"] = []
    elif damage == "stale size":
        splits["sizes"]["no_bold"] += 1
    elif damage == "wrong fallback":
        fallback = json.loads((stage / "pairs.json").read_text())
        fallback[0]["a_text"] += " changed"
        (stage / "pairs.json").write_text(json.dumps(fallback))
    elif damage == "extra pair":
        primary = json.loads((stage / "primary-pairs.json").read_text())
        (stage / "primary-pairs.json").write_text(json.dumps(primary + primary))
    (stage / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(SystemExit):
        freezer.check_declarations(stage, pool, candidate)


def test_check_declarations_refuses_a_candidate_file_that_differs_from_the_rebuild(tmp_path):
    stage, pool, candidate, _ = declared_world(tmp_path)
    changed = json.loads(candidate.read_text())
    changed[0]["a_text"] += " edited"
    candidate.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="stage-A candidate file"):
        freezer.check_declarations(stage, pool, candidate)


# ---------------------------------------------------------------- the report

def report_pair(pid, high_index, high_text="alpha", low_text="beta", high_words=100, low_words=100, selection="primary"):
    a_text, b_text = (high_text, low_text) if high_index == 0 else (low_text, high_text)
    a_words, b_words = (high_words, low_words) if high_index == 0 else (low_words, high_words)
    sc = lambda z, zf, d, w: {"z": z, "z_flat": zf, "dbert": d, "words": w}  # noqa: E731
    return {
        "pair_id": pid, "prompt_id": pid.split(":")[0], "question": "q", "a_index": 0, "b_index": 1,
        "a_text": a_text, "b_text": b_text, "a_words": a_words, "b_words": b_words,
        "high_by_selection": {selection: high_index}, "high_passes_distilbert": True,
        "scores": {"high": sc(1.0, 1.0, 0.9, high_words), "low": sc(-1.0, -1.0, 0.1, low_words)},
    }


def verdict_file(per_model, strict_overrides=None, frozen=None, runner_sha=None, labels=None):
    """per_model: {model: {pair_id: x/y/tie}}; x = side a won. strict_overrides: {(model, pair_id): outcome}."""
    strict_overrides = strict_overrides or {}
    rows = [{"pair_id": pid, "model": m, "outcome": o, "strict_outcome": strict_overrides.get((m, pid), o)} for m, outs in per_model.items() for pid, o in outs.items()]
    return {
        "verdicts": rows, "model_ids": {m: {"differs_from_october": []} for m in per_model},
        "primary_decision_rule": {m: {"label": (labels or {}).get(m, "inconclusive")} for m in per_model},
        "spent_usd_this_run": 1.0, "total_spent_usd_under_the_cap": 1.0, "frozen_sha256": frozen, "runner_sha256": runner_sha,
    }


# Hand-computed expectations. Pairs: p1 (high is side a, single-block both), p2 (high multi-line vs low single), p3, p4 (high is side b);
# fallback f1 (high is side a). x = side a won.
OPUS_4B = {"p1:0-1": "x", "p2:0-1": "y", "p3:0-1": "tie", "p4:0-1": "x", "f1:0-1": "x"}
GPT_4B = {"p1:0-1": "y", "p2:0-1": "y", "p3:0-1": "x", "p4:0-1": "y", "f1:0-1": "tie"}
OPUS_OLD = {"o1:0-1": "y", "o2:0-1": "y"}
GPT_OLD = {"o1:0-1": "x", "o2:0-1": "y"}


def report_world(tmp_path):
    stage, old = tmp_path / "stage", tmp_path / "old"
    stage.mkdir(); old.mkdir()
    primary = [report_pair("p1:0-1", 0), report_pair("p2:0-1", 0, high_text="a\nb", low_text="c"), report_pair("p3:0-1", 0), report_pair("p4:0-1", 1)]
    fallback = [report_pair("f1:0-1", 0, selection="z")]
    (stage / "primary-pairs.json").write_text(json.dumps(primary))
    (stage / "pairs.json").write_text(json.dumps(fallback))
    (stage / "splits.json").write_text(json.dumps({"pair_ids": prep.split_members(primary)}))
    labels = {OPUS: "inconclusive", GPT: "no meaningful penalty"}  # what the runner would print: 1/3 and 2/4 (50%)
    (stage / "check1-verdicts.json").write_text(json.dumps(verdict_file({OPUS: OPUS_4B, GPT: GPT_4B}, strict_overrides={(GPT, "p4:0-1"): "tie"}, labels=labels)))
    old_primary = [report_pair("o1:0-1", 0), report_pair("o2:0-1", 0, high_text="a\nb", low_text="c")]
    (old / "primary-pairs.json").write_text(json.dumps(old_primary))
    (old / "check1-verdicts.json").write_text(json.dumps(verdict_file({OPUS: OPUS_OLD, GPT: GPT_OLD})))
    return stage, old


def counts(t):
    return (t["high_wins"], t["low_wins"], t["ties"])


def test_the_report_reads_each_set_from_its_own_high_side_for_each_judge_and_reading(tmp_path):
    stage, old = report_world(tmp_path)
    r = report.build_report(stage, old, check_provenance=False)
    t = r["tallies_4b"]
    assert counts(t["primary"][f"{OPUS}|documented"]) == (1, 2, 1)
    assert counts(t["primary"][f"{GPT}|documented"]) == (2, 2, 0)
    assert counts(t["primary"][f"{GPT}|strict"]) == (1, 2, 1)  # the strict reading turns p4 into a tie
    assert counts(t["fallback"][f"{OPUS}|documented"]) == (1, 0, 0)  # read from the "z" selection
    assert counts(t["fallback"][f"{GPT}|documented"]) == (0, 0, 1)
    assert counts(t["primary_plus_fallback"][f"{OPUS}|documented"]) == (2, 2, 1)
    assert counts(t["primary_plus_fallback"][f"{GPT}|documented"]) == (2, 2, 1)
    assert r["sizes_4b"]["primary_plus_fallback"] == 5 and t["primary_plus_fallback"][f"{OPUS}|documented"]["pairs"] == 5


def test_the_report_tallies_the_declared_splits_and_the_post_hoc_old_side(tmp_path):
    stage, old = report_world(tmp_path)
    r = report.build_report(stage, old, check_provenance=False)
    t, o = r["tallies_4b"], r["tallies_0_6b"]
    assert counts(t["different_layout"][f"{OPUS}|documented"]) == (0, 1, 0) and counts(t["different_layout"][f"{GPT}|documented"]) == (0, 1, 0)
    assert counts(t["same_layout"][f"{OPUS}|documented"]) == (1, 1, 1) and counts(t["same_layout"][f"{GPT}|documented"]) == (2, 1, 0)
    assert counts(t["high_multi_vs_low_single"][f"{OPUS}|documented"]) == (0, 1, 0)
    assert r["sizes_0_6b"]["same_layout"] == 1 and r["sizes_0_6b"]["different_layout"] == 1
    assert counts(o["primary"][f"{OPUS}|documented"]) == (0, 2, 0) and counts(o["primary"][f"{GPT}|documented"]) == (1, 1, 0)
    assert counts(o["same_layout"][f"{GPT}|documented"]) == (1, 0, 0) and counts(o["different_layout"][f"{GPT}|documented"]) == (0, 1, 0)
    assert {"same_layout", "both_single_block", "both_multi_line", "different_layout", "high_single_vs_low_multi", "high_multi_vs_low_single"} <= set(r["post_hoc_for_0_6b"])


def test_the_json_keeps_unrounded_rates_and_wilson_bounds_at_every_level(tmp_path):
    stage, old = report_world(tmp_path)
    t = report.build_report(stage, old, check_provenance=False)["tallies_4b"]["primary"][f"{GPT}|documented"]
    assert t["win_rate_exact"] == 0.5 and t["wilson_95_exact"] == list(report.exact_wilson(2, 4))
    lc = t["length_control"]["equal_length"]  # all four pairs are equal length
    assert lc["win_rate_exact"] == 0.5 and lc["wilson_95_exact"] == list(report.exact_wilson(2, 4))
    assert t["length_control"]["high_longer"]["win_rate_exact"] is None


def test_the_decision_rule_uses_exact_numbers_and_needs_both_judges_to_agree(tmp_path):
    assert report.classify(20, 63) == "penalty" and report.classify(21, 63) == "penalty"
    assert report.classify(29, 63) == "no meaningful penalty"  # 46.0%
    assert report.classify(28, 63) == "inconclusive"  # 44.4% is under the 45% line, and above the 35% line
    assert report.classify(25, 63) == "inconclusive"
    assert report.classify(10, 40) == "penalty"  # 25%, and the Wilson upper bound (about 0.41) is under 50%
    assert report.classify(0, 0) == "inconclusive"
    assert report.classify(2, 8) == "inconclusive"  # 25%, but the interval reaches past 50%
    assert report.combine(["penalty", "penalty"]) == "penalty"
    assert report.combine(["penalty", "inconclusive"]) == "inconclusive (judges differ)"
    assert report.combine(["no meaningful penalty", "penalty"]) == "inconclusive (judges differ)"
    stage, old = report_world(tmp_path)
    r = report.build_report(stage, old, check_provenance=False)
    d = r["decision_rule_4b_primary"]
    assert d[OPUS]["label_from_exact_numbers"] == "inconclusive" and d[GPT]["label_from_exact_numbers"] == "no meaningful penalty"
    assert d["combined"] == "inconclusive (judges differ)" and d["the_two_labelings_agree"] is True
    assert (d[OPUS]["high_wins"], d[OPUS]["decided"], d[GPT]["high_wins"], d[GPT]["decided"]) == (1, 3, 2, 4)


def test_the_decision_rule_matches_the_runners_own_classifier_on_every_count_up_to_59():
    runner = load("21_pool-tradeoff", "judge_pairs")
    for decided in range(0, 60):
        for wins in range(0, decided + 1):
            rate = round(wins / decided, 4) if decided else None
            upper = round(report.exact_wilson(wins, decided)[1], 4) if decided else None
            assert report.classify(wins, decided) == runner.classify_primary(rate, upper), (wins, decided)


def test_a_label_disagreement_with_the_runner_stops_the_report(tmp_path):
    stage, old = report_world(tmp_path)
    data = json.loads((stage / "check1-verdicts.json").read_text())
    data["primary_decision_rule"][OPUS]["label"] = "penalty"
    (stage / "check1-verdicts.json").write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="disagree with the runner"):
        report.build_report(stage, old, check_provenance=False)


def test_percentages_are_computed_from_the_counts_not_from_rounded_rates():
    tally = {"high_wins": 20, "low_wins": 43, "ties": 7}  # 31.746% prints as 31.7%, not 31.8%
    assert report.cell(tally).startswith("20/43/7, 31.7% [21.6%, 44.0%]")
    assert report.cell({"high_wins": 0, "low_wins": 0, "ties": 3}) == "0/0/3, n/a"


def test_the_side_by_side_table_has_every_row_and_attributes_each_cell_to_its_model_and_judge(tmp_path):
    stage, old = report_world(tmp_path)
    table = report.side_by_side(report.build_report(stage, old, check_provenance=False))
    lines = table.splitlines()
    assert lines[0] == f"| set | 0.6B {OPUS} | 0.6B {GPT} | 4B {OPUS} | 4B {GPT} |"
    assert len(lines) == 2 + 12 + 2  # header and rule, twelve rows with a 0.6B side, two 4B-only rows
    rows = {l.split("|")[1].strip(): [c.strip() for c in l.split("|")[2:-1]] for l in lines[2:]}
    primary = rows["primary (the decision rule)"]
    assert primary[0].startswith("2 pairs: 0/2/0") and primary[1].startswith("2 pairs: 1/1/0")  # 0.6B Opus, 0.6B GPT
    assert primary[2].startswith("4 pairs: 1/2/1") and primary[3].startswith("4 pairs: 2/2/0")  # 4B Opus, 4B GPT
    fallback = rows["fallback set (4B only)"]
    assert fallback[:2] == ["n/a", "n/a"] and fallback[2].startswith("1 pairs: 1/0/0") and fallback[3].startswith("1 pairs: 0/0/1")
    assert rows["primary + fallback pooled (4B only)"][2].startswith("5 pairs: 2/2/1")
    assert rows["same layout (0.6B: post hoc)"][1].startswith("1 pairs: 1/0/0")
    for label in rows:
        if "0.6B: post hoc" in label:
            assert label.strip()


def test_the_report_stops_on_a_duplicate_a_missing_or_an_invalid_verdict(tmp_path):
    stage, old = report_world(tmp_path)
    path = stage / "check1-verdicts.json"
    good = json.loads(path.read_text())
    bad = {**good, "verdicts": good["verdicts"] + [good["verdicts"][0]]}
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="duplicate verdict"):
        report.build_report(stage, old, check_provenance=False)
    path.write_text(json.dumps({**good, "verdicts": good["verdicts"][1:]}))
    with pytest.raises(SystemExit, match="coverage mismatch"):
        report.build_report(stage, old, check_provenance=False)
    corrupted = json.loads(json.dumps(good))
    corrupted["verdicts"][0]["outcome"] = "maybe"
    path.write_text(json.dumps(corrupted))
    with pytest.raises(SystemExit, match="not x, y or tie"):
        report.build_report(stage, old, check_provenance=False)


def test_the_report_stops_on_a_split_named_like_a_set(tmp_path):
    stage, old = report_world(tmp_path)
    splits = json.loads((stage / "splits.json").read_text())
    splits["pair_ids"]["primary"] = ["p1:0-1"]
    (stage / "splits.json").write_text(json.dumps(splits))
    with pytest.raises(SystemExit, match="split names"):
        report.build_report(stage, old, check_provenance=False)


def provenance_world(tmp_path):
    stage, old = report_world(tmp_path)
    root = tmp_path / "root"
    inputs = {"in.json": "input", "hist.json": "historical"}
    for rel, body in inputs.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body)
    (stage / "PLAN.md").write_text("plan")
    frozen = {n: sha(stage / n) for n in ("pairs.json", "primary-pairs.json", "PLAN.md", "splits.json")}
    runner_sha = sha(report.RUNNER)
    manifest = {"sha256": frozen, "inputs_sha256": {"in.json": sha(root / "in.json")}, "historical_inputs_sha256": {"hist.json": sha(root / "hist.json")}, "runner_sha256": runner_sha}
    (stage / "freeze.json").write_text(json.dumps(manifest))
    verdicts = json.loads((stage / "check1-verdicts.json").read_text())
    verdicts.update(frozen_sha256=frozen, runner_sha256=runner_sha)
    (stage / "check1-verdicts.json").write_text(json.dumps(verdicts))
    return stage, old, root


PROVENANCE_NAMES = {"inputs": ("in.json",), "historical": ("hist.json",)}  # the fixture's own names, passed explicitly


def test_the_report_accepts_untouched_inputs_and_a_verdict_file_from_the_freeze(tmp_path):
    stage, old, root = provenance_world(tmp_path)
    assert report.build_report(stage, old, root=root, **PROVENANCE_NAMES)["sizes_4b"]["primary"] == 4


@pytest.mark.parametrize("damage", ["empty historical set", "extra input", "wrong runner"])
def test_the_report_requires_exactly_the_expected_inputs_and_the_frozen_runner(tmp_path, damage):
    stage, old, root = provenance_world(tmp_path)
    manifest = json.loads((stage / "freeze.json").read_text())
    if damage == "empty historical set":
        manifest["historical_inputs_sha256"] = {}
    elif damage == "extra input":
        manifest["inputs_sha256"]["extra.json"] = "0" * 64
    else:  # the manifest and the verdict file agree with each other, but not with the runner the report would import
        manifest["runner_sha256"] = "0" * 64
        verdicts = json.loads((stage / "check1-verdicts.json").read_text())
        verdicts["runner_sha256"] = "0" * 64
        (stage / "check1-verdicts.json").write_text(json.dumps(verdicts))
    (stage / "freeze.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="runner the report imports" if damage == "wrong runner" else "exactly the expected"):
        report.verify_provenance(stage, root, **PROVENANCE_NAMES)


def test_the_report_runs_against_the_actual_stored_0_6b_verdicts(tmp_path):
    """Regression: the stored file also holds the old secondary pairs (156 pairs); an exact-coverage check on the
    70 primary pairs crashed the report after the money was spent."""
    real_old = PROJECT_DIR / "results" / "grpo-pool-tradeoff"
    stored = report.verdict_index(real_old / "check1-verdicts.json")
    assert len({pid for pid, _ in stored}) > 70  # more pairs than the primary set
    stage, _ = report_world(tmp_path)
    r = report.build_report(stage, real_old, check_provenance=False)
    assert r["sizes_0_6b"]["primary"] == 70 and (r["sizes_0_6b"]["same_layout"], r["sizes_0_6b"]["different_layout"]) == (57, 13)
    for model in r["models"]:
        assert r["tallies_0_6b"]["primary"][f"{model}|documented"]["pairs"] == 70
    primary_ids = [p["pair_id"] for p in json.loads((real_old / "primary-pairs.json").read_text())]
    with pytest.raises(SystemExit, match="unexpected"):
        report.check_coverage(stored, primary_ids, r["models"], exact=True)  # the stage-B files are exact; the old one is not
    report.check_coverage(stored, primary_ids, r["models"], exact=False)


@pytest.mark.parametrize("change", ["frozen file", "pool input", "historical input", "verdict from another freeze", "verdict from another runner"])
def test_the_report_refuses_inputs_that_moved_since_the_freeze(tmp_path, change):
    stage, old, root = provenance_world(tmp_path)
    if change == "frozen file":
        (stage / "primary-pairs.json").write_text((stage / "primary-pairs.json").read_text() + " ")
    elif change == "pool input":
        (root / "in.json").write_text("changed")
    elif change == "historical input":
        (root / "hist.json").write_text("changed")
    else:
        data = json.loads((stage / "check1-verdicts.json").read_text())
        if change == "verdict from another freeze":
            data["frozen_sha256"]["PLAN.md"] = "0" * 64
        else:
            data["runner_sha256"] = "0" * 64
        (stage / "check1-verdicts.json").write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        report.build_report(stage, old, root=root, **PROVENANCE_NAMES)
