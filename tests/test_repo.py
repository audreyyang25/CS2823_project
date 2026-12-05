"""The committed configs and results: every run matches its config, and the arms
differ only where they should."""

import dataclasses

from demand_sim.experiment.config import ExperimentConfig


QWEN3_SIZES = ("4b", "8b", "14b")


def _config(name: str) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(f"configs/{name}.yaml")


def _differing_keys(a: ExperimentConfig, b: ExperimentConfig) -> set[str]:
    from demand_sim.experiment.run import config_differences
    return {d.split(":")[0] for d in config_differences(dataclasses.asdict(a),
                                                        dataclasses.asdict(b))}


def test_every_arm_runs_the_same_grid():
    """Arms differ in the model and how it reasons, never in the experiment itself."""
    from pathlib import Path

    lead = _config("gpt-5-mini-think-low")
    for path in Path("configs").glob("*.yaml"):
        cfg = ExperimentConfig.from_yaml(path)
        for field in ("prices", "constant_price", "trajectories", "setups", "units",
                      "personas", "n_trials", "seed", "paired_random"):
            assert getattr(cfg, field) == getattr(lead, field), (path.name, field)


def test_qwen3_thinking_arm_mirrors_the_hosted_reasoning_run():
    """Qwen3 reasons unprompted like gpt-5-mini, so the prompt and history stay untouched;
    elicit_reasoning would swap the prompt, the one thing every arm holds fixed."""
    hosted = _config("gpt-5-mini-think-low")
    for size in QWEN3_SIZES:
        think = _config(f"qwen3-{size}-think")
        assert (think.elicit_reasoning, think.keep_reasoning_in_history) == (
            hosted.elicit_reasoning, hosted.keep_reasoning_in_history) == (False, False)
        assert think.model.chat_template_kwargs == {"enable_thinking": True}
        assert think.model.max_tokens >= 1024


def test_qwen3_configs_differ_only_where_they_should():
    """Sizes differ only in weights; each control only in the thinking switch, which is
    what makes the thinking-vs-direct comparison a one-variable contrast."""
    base = _config("qwen3-4b-think")
    for size in QWEN3_SIZES:
        think, direct = _config(f"qwen3-{size}-think"), _config(f"qwen3-{size}-direct")
        assert _differing_keys(base, think) <= {"model.name"}
        assert _differing_keys(think, direct) == {"model.chat_template_kwargs.enable_thinking"}
        assert direct.model.chat_template_kwargs == {"enable_thinking": False}


def test_qwen3_smoke_measures_length_without_truncating():
    """A shakeout's cap must exceed the full run's, or it measures its own ceiling."""
    for size in QWEN3_SIZES:
        smoke, think = _config(f"smoke/qwen3-{size}-think"), _config(f"qwen3-{size}-think")
        assert smoke.model.name == think.model.name
        assert smoke.model.max_tokens > think.model.max_tokens
        for field in ("temperature", "top_p", "top_k", "min_p"):
            assert getattr(smoke.model, field) == getattr(think.model, field)
        assert smoke.model.chat_template_kwargs == {"enable_thinking": True}
        # Enough turns for a per-turn collapse in reasoning to be visible at all.
        assert smoke.T >= 5 and not smoke.keep_reasoning_in_history


def test_c3_staging_folders_are_never_committed():
    """A tracked c3_resume/ makes the next C3 job of that config resume from stale rows;
    c3_judge/ is ~90 MB of staged copies. Both are uploaded to C3, so neither is ignored."""
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1]
    if not shutil.which("git") or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files", "c3_resume", "c3_judge"], cwd=root,
                             capture_output=True, text=True, check=True).stdout
    assert not tracked, f"untrack it: git rm --cached -r c3_resume c3_judge\n{tracked}"


def test_every_run_matches_its_manifest_config():
    """Each run in results/runs.yaml was made by configs/<its name>.yaml, and the config
    it saved must agree with that file; every config has a run."""
    import subprocess
    from pathlib import Path

    import yaml

    from demand_sim.experiment.run import config_differences
    from demand_sim.analysis.runs import REASONING, ROLES, load_runs

    root = Path(__file__).resolve().parents[1]
    runs = load_runs(root / "results")
    listed = {r.dir for r in runs}
    saved_runs = {p.parent.name for p in (root / "results").glob("*/config.yaml")}
    configs = {p.stem for p in (root / "configs").glob("*.yaml")}
    assert saved_runs == listed == configs, (saved_runs, listed, configs)
    # Tracked files, at any depth: a committed run outside the manifest (an old smoke
    # folder, say) is caught, while ignored local smoke runs are not. The product sweep
    # has its own test below.
    tracked = subprocess.run(["git", "ls-files", "results/**/config.yaml"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.split()
    tracked = [p for p in tracked if not p.startswith("results/products/")]
    assert {Path(p).parent.as_posix() for p in tracked} == {f"results/{d}" for d in listed}, tracked

    for r in runs:
        assert r.reasoning in REASONING and r.role in ROLES, r.dir
        saved = yaml.safe_load((r.path / "config.yaml").read_text())
        cfg = ExperimentConfig.from_yaml(r.config)
        assert not config_differences(saved, dataclasses.asdict(cfg)), r.dir
        assert saved["model"]["name"] == r.model, r.dir
        assert saved["n_trials"] == cfg.n_trials, r.dir


def test_runs_yaml_lists_arms_in_figure_order():
    """Every figure lists arms in runs.yaml order, so the file must follow the rule:
    GPT before Qwen3, Qwen3 by size, and within one model native reasoning, then
    prompted, then none (so each thinking arm sits just above its control)."""
    from pathlib import Path

    from demand_sim.analysis.runs import load_runs

    runs = load_runs(Path(__file__).resolve().parents[1] / "results")
    rank = {"native": 0, "prompted": 1, "none": 2}
    assert [r.is_qwen for r in runs] == sorted(r.is_qwen for r in runs)
    qwen = [r for r in runs if r.is_qwen]
    assert [int(r.size[:-1]) for r in qwen] == sorted(int(r.size[:-1]) for r in qwen)
    models = list(dict.fromkeys(r.model for r in runs))
    assert [r.model for r in runs] == sorted((r.model for r in runs), key=models.index), \
        "a model's arms must be adjacent"
    for m in models:
        modes = [rank[r.reasoning] for r in runs if r.model == m]
        assert modes == sorted(modes), m


# What a product config may change relative to the arm it extends: the product and its
# wording, the price grid, the budget wording and amount for non-groceries, and the grid
# size. Everything else (model, sampling, prompt templates) stays the main runs'.
PRODUCT_KEYS = ("name", "product", "category", "units.", "prices", "constant_price",
                "setups", "n_trials", "budget_scope", "personas.low.budget_fraction",
                "personas.high.budget_fraction")


def test_product_sweep_changes_only_the_product():
    from pathlib import Path

    from demand_sim.analysis.figures import PRODUCT_GROUPS

    arm = _config("qwen3-8b-direct")
    configs = {p.stem: p for p in Path("configs/products").glob("*.yaml")}
    listed = [n for _, names in PRODUCT_GROUPS for n in names]
    assert sorted(listed) == sorted(configs), (listed, sorted(configs))
    for name, path in configs.items():
        cfg = ExperimentConfig.from_yaml(path)
        assert cfg.name == f"products/{name}"
        stray = {k for k in _differing_keys(arm, cfg) if not k.startswith(PRODUCT_KEYS)}
        assert not stray, (name, stray)
        assert cfg.setups == ["single_turn"] and cfg.constant_price in cfg.prices, name
        # Same relative grid as rice, so elasticities compare across products.
        ratios = [round(p / cfg.constant_price, 3) for p in cfg.prices]
        assert ratios == [round(p / 6, 3) for p in arm.prices], (name, ratios)
        # The price's unit word must be a quantity alias, or the axis labels lose it.
        assert cfg.units.price_phrase.split()[-1] in cfg.units.quantity_aliases, name
    rice = ExperimentConfig.from_yaml(configs["rice"])
    assert _differing_keys(arm, rice) <= {"name", "setups", "n_trials"}


def test_product_runs_match_their_configs():
    """Each committed results/products/<name>/ was made by configs/products/<name>.yaml."""
    import subprocess
    from pathlib import Path

    import yaml

    from demand_sim.experiment.run import config_differences

    tracked = subprocess.run(["git", "ls-files", "results/products/*/config.yaml"],
                             capture_output=True, text=True, check=True).stdout.split()
    for p in map(Path, tracked):
        saved = yaml.safe_load(p.read_text())
        cfg = ExperimentConfig.from_yaml(Path("configs/products") / f"{p.parent.name}.yaml")
        assert not config_differences(saved, dataclasses.asdict(cfg)), p
