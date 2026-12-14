"""Protect notebook replay, full-test coverage, and benchmark launch boundaries."""

import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import yaml

from benchmarks.run_vllm_benchmark import file_hash, read_samples


@pytest.fixture
def helpers():
    return run_path("examples/inference-vllm-helper.py")


@pytest.mark.parametrize("agreement", [None, True, False])
def test_answer_table_distinguishes_unchecked_from_disagreement(
    helpers, tmp_path, capsys, agreement
):
    (tmp_path / "measurements.jsonl").write_text("")
    (tmp_path / "inputs.json").write_text(json.dumps({"config": {"name": "Qwen"}}))
    (tmp_path / "validation.json").write_text(json.dumps({
        "cross_engine_token_agreement": agreement,
        "kernel_token_agreement": None,
    }))

    helpers["show_answers"]([tmp_path], "example", ["vllm_tiled", "vllm_base"])
    output = capsys.readouterr().out
    if agreement is None:
        assert "Reference implementation vs. paged Triton" not in output
        assert "Generated tokens differ" not in output
    elif agreement:
        assert "Reference implementation vs. paged Triton" in output
        assert "Generated tokens match at every tested budget" in output
    else:
        assert "Generated tokens differ for at least one tested budget" in output


@pytest.fixture
def launch(tmp_path):
    config = tmp_path / "qwen.yaml"
    config.write_text("name: Qwen\n")
    source = tmp_path / "vllm"
    (source / "tools").mkdir(parents=True)
    (source / "tools/export_token_gate.py").touch()
    return {
        "configs": [config],
        "output": tmp_path / "results",
        "saved_runs": [],
        "engines": ["original", "vllm_tiled"],
        "vllm_source": source,
        "gpu": "2",
        "warmups": 1,
        "repeats": 3,
    }


@pytest.mark.parametrize("split,n,profile", [("val", 1, True), ("test", None, False)])
def test_launch_keeps_full_test_unlimited(
    helpers, launch, monkeypatch, split, n, profile
):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    runs = helpers["run_benchmarks"](**launch, split=split, n=n, profile=profile)
    assert runs == [launch["output"] / "qwen"]
    command, options = calls.pop()
    assert not calls
    assert command[:3] == [sys.executable, "-m", "benchmarks.run_vllm_benchmark"]
    assert command[command.index("--split") + 1] == split
    assert command[command.index("--gpu") + 1] == "2"
    assert command[command.index("--warmups") + 1] == "1"
    assert command[command.index("--repeats") + 1] == "3"
    start = command.index("--engines") + 1
    assert command[start : start + 2] == launch["engines"]
    assert ("--profile" in command) == profile
    assert ("--n" in command) == (n is not None)
    if n is not None:
        assert command[command.index("--n") + 1] == str(n)
    assert options["check"] is True
    assert options["cwd"] == Path.cwd()


def test_batch_plot_keeps_accuracy_separate_from_repeated_load(helpers, tmp_path):
    import matplotlib.pyplot as plt
    import pandas as pd

    def record(mode, duration, throughput, accuracy):
        return dict(
            model="Qwen",
            engine="vllm_tiled",
            budget="64",
            mode=mode,
            size=2,
            duration_s=duration,
            base_settings="matched",
            accuracy=accuracy,
            accuracy_low=40 if accuracy is not None else None,
            accuracy_high=60 if accuracy is not None else None,
            run_statistics={
                "requests_per_s": dict(mean=throughput, low=None, high=None),
                "ttft_p95_ms": dict(mean=100, low=None, high=None),
            },
        )

    table = pd.DataFrame(
        [
            record("static", 0, 5, 50),
            record("continuous", 0, 6, 50),
            record("continuous", 60, 20, None),
        ]
    )
    unpruned = table.copy()
    unpruned["budget"] = "All"
    unpruned["run_statistics"] = [
        {
            "requests_per_s": dict(mean=value, low=None, high=None),
            "ttft_p95_ms": dict(mean=200, low=None, high=None),
        }
        for value in (3, 4, 8)
    ]
    table = pd.concat([table, unpruned], ignore_index=True)
    other = table.copy()
    other["model"] = "Qwen3.5"
    table = pd.concat([table, other], ignore_index=True)
    figure = helpers["plot_batching"](table, "64", tmp_path / "batching")
    assert len(figure.axes) == 8
    assert figure.axes[0].lines[0].get_ydata().tolist() == [5]
    assert figure.axes[4].lines[0].get_ydata().tolist() == [20]
    assert figure.axes[4].lines[1].get_ydata().tolist() == [8]
    assert [line.get_linestyle() for line in figure.axes[4].lines] == ["-", ":"]
    assert figure.axes[4].lines[0].get_color() == figure.axes[4].lines[1].get_color()
    assert figure.axes[0].get_ylim()[1] > 20
    assert "Qwen3.5" in figure.axes[2].get_ylabel()
    assert all("accuracy" not in ax.get_ylabel().lower() for ax in figure.axes)
    assert table.loc[table.duration_s == 0, "accuracy"].eq(50).all()
    assert table.loc[table.duration_s > 0, "accuracy"].isna().all()
    assert all(not ax.get_title() for ax in figure.axes)
    assert all(
        (tmp_path / f"batching.{ext}").is_file() for ext in ("png", "pdf", "svg")
    )
    plt.close(figure)
    with pytest.raises(ValueError, match="paired finite"):
        helpers["plot_batching"](
            table[table.duration_s > 0], "64", tmp_path / "invalid"
        )


@pytest.mark.parametrize(
    "changed", [None, "base_files", "sample_sha256", "source_sha256"]
)
def test_batch_reader_pairs_original_and_vllm_evidence(helpers, tmp_path, changed):
    """A separate original run must match the vLLM arm's inputs, weights and code."""
    from dataclasses import asdict
    from benchmarks.batching import BatchingConfig, run_record

    config = BatchingConfig(mode="static", size=2)
    directories = []
    for engine in ("original", "vllm_tiled"):
        directory = tmp_path / engine
        directory.mkdir()
        directories.append(directory)
        inputs = dict(
            config=dict(name="Qwen", budgets=[64]),
            samples=[dict(id="a")],
            sample_sha256="same-inputs",
            gate_sha256="gate",
            adapter_sha256="adapter",
            base_files={"weights": "base"},
            source_sha256={"inference.py": "code"},
        )
        if engine == "vllm_tiled" and changed:
            inputs[changed] = "different"
        row = dict(
            model="Qwen",
            engine=engine,
            id="a",
            budget=64,
            repeat=0,
            request_id="64-0-0",
            token_ids=[7, 2],
            correct=True,
            score=1.0,
            submitted_s=1.0,
            returned_s=1.3,
            token_arrivals_s=[1.1, 1.2],
            ttft_s=0.1,
            final_s=0.2,
            wall_s=0.3,
        )
        run = dict(
            run_record([row], 1.0, 1.4, budget=64, repeat=0, config=config),
            model="Qwen",
            engine=engine,
        )
        manifest = dict(
            engines=[engine],
            repeats=1,
            batching=asdict(config),
            vllm_source=None if engine == "original" else dict(source_sha256="vllm"),
        )
        for name, value in dict(
            inputs=inputs,
            manifest=manifest,
            validation=dict(status="behavior_checked"),
            runs=[run],
        ).items():
            (directory / f"{name}.json").write_text(json.dumps(value))
        (directory / "measurements.jsonl").write_text(json.dumps(row) + "\n")
    if changed:
        with pytest.raises(ValueError, match="Changed inputs, checkpoint, or code"):
            helpers["load_batching"](directories, ["a"])
        # Different implementation snapshots require an explicit identity map.
        snapshots = {
            ("Qwen", engine): {
                "tokengate": json.loads((directory / "inputs.json").read_text())["source_sha256"],
                "vllm": None if engine == "original" else "vllm",
            }
            for engine, directory in zip(("original", "vllm_tiled"), directories)
        }
        if changed == "source_sha256":
            table = helpers["load_batching"](directories, ["a"], source_snapshots=snapshots)
            assert table.source_snapshot.nunique() == 2
            snapshots[("Qwen", "vllm_tiled")]["tokengate"] = "unapproved"
            with pytest.raises(ValueError, match="Source snapshot differs"):
                helpers["load_batching"](directories, ["a"], source_snapshots=snapshots)
        else:
            with pytest.raises(ValueError, match="Changed inputs, checkpoint, or code"):
                helpers["load_batching"](directories, ["a"], source_snapshots=snapshots)
    else:
        table = helpers["load_batching"](directories, ["a"])
        assert table.accuracy.tolist() == [100, 100]
        assert table.requests_per_s.tolist() == pytest.approx([2.5, 2.5])
        runs = directories[0] / "runs.json"
        data = json.loads(runs.read_text())
        data[0]["requests_per_s"] *= 2
        runs.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="differs from request timelines"):
            helpers["load_batching"](directories, ["a"])


def test_batch_reader_accepts_targeted_budget_subset(helpers, tmp_path):
    """A targeted sweep can reuse shared budgets from a larger verified sweep."""
    from dataclasses import asdict
    from benchmarks.batching import BatchingConfig, run_record

    config = BatchingConfig(mode="static", size=2)
    directories = []
    for engine, budgets in [("original", [2048]), ("vllm_tiled", [64, 2048])]:
        directory = tmp_path / engine
        directory.mkdir()
        directories.append(directory)
        inputs = dict(
            config=dict(name="Qwen", budgets=budgets, k_values=budgets, max_new_tokens=64),
            samples=[dict(id="a")],
            sample_sha256="same-inputs",
            gate_sha256="gate",
            adapter_sha256="adapter",
            base_files={"weights": "base"},
            source_sha256={"inference.py": "code"},
        )
        rows, runs = [], []
        for budget in budgets:
            row = dict(
                model="Qwen", engine=engine, id="a", budget=budget, repeat=0,
                request_id=f"{budget}-0-0", token_ids=[7, 2], correct=True, score=1.0,
                submitted_s=1.0, returned_s=1.3, token_arrivals_s=[1.1, 1.2],
                ttft_s=0.1, final_s=0.2, wall_s=0.3,
            )
            rows.append(row)
            runs.append(dict(
                run_record([row], 1.0, 1.4, budget=budget, repeat=0, config=config),
                model="Qwen", engine=engine,
            ))
        for name, value in dict(
            inputs=inputs,
            manifest=dict(engines=[engine], repeats=1, batching=asdict(config), vllm_source=None),
            validation=dict(status="behavior_checked"), runs=runs,
        ).items():
            (directory / f"{name}.json").write_text(json.dumps(value))
        (directory / "measurements.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n"
        )

    table = helpers["load_batching"](directories, ["a"])
    assert len(table[table.budget.astype(str) == "2048"]) == 2
    assert len(table) == 3

    # Sweep membership is independent of generation settings and row coverage.
    path = directories[1] / "inputs.json"
    inputs = json.loads(path.read_text())
    inputs["config"]["max_new_tokens"] = 32
    path.write_text(json.dumps(inputs))
    with pytest.raises(ValueError, match="Changed inputs, checkpoint, or code"):
        helpers["load_batching"](directories, ["a"])
    inputs["config"]["max_new_tokens"] = 64
    path.write_text(json.dumps(inputs))
    path = directories[1] / "measurements.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError):
        helpers["load_batching"](directories, ["a"])


def test_batch_selection_checks_source_manifest_hash(helpers, tmp_path):
    import hashlib

    source = tmp_path / "source.json"
    source.write_text(json.dumps({"inference.py": "pinned"}))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "sources": {"code": {"path": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}},
        "implementations": [{"model": "Qwen", "engine": "original", "tokengate_source": "code", "vllm_source": None}],
        "runs": ["run"],
    }))
    directories, snapshots = helpers["batching_selection"](selection)
    assert directories == [tmp_path / "run"]
    assert snapshots[("Qwen", "original")]["tokengate"] == {"inference.py": "pinned"}
    source.write_text(json.dumps({"inference.py": "changed"}))
    with pytest.raises(ValueError, match="Source manifest hash differs"):
        helpers["batching_selection"](selection)


def test_existing_later_run_blocks_all_launches(helpers, launch, monkeypatch):
    later = launch["configs"][0].with_name("later.yaml")
    later.write_text("name: Later\n")
    launch["configs"].append(later)
    (launch["output"] / "later").mkdir(parents=True)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("Started a run")
    )
    with pytest.raises(FileExistsError):
        helpers["run_benchmarks"](**launch)
    assert not (launch["output"] / "qwen").exists()


def test_saved_replay_never_launches_or_requires_vllm(
    helpers, launch, tmp_path, monkeypatch
):
    run = tmp_path / "saved"
    run.mkdir()
    for name, content in {
        "manifest": {"engines": ["vllm_tiled"], "warmups": 1, "repeats": 1},
        "validation": {"status": "behavior_checked"},
        "inputs": {"config": {"budgets": [64]}, "samples": [{"id": "a"}]},
    }.items():
        (run / f"{name}.json").write_text(json.dumps(content))
    (run / "measurements.jsonl").write_text(
        json.dumps(
            {
                "model": "Qwen",
                "engine": "vllm_tiled",
                "budget": 64,
                "id": "a",
                "repeat": 0,
                "token_ids": [7, 2],
                "correct": True,
                "score": 1.0,
                "ttft_s": 0.1,
                "final_s": 0.2,
                "wall_s": 0.3,
            }
        )
        + "\n"
    )
    launch.update(saved_runs=[run], vllm_source=tmp_path / "unavailable")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: pytest.fail("Started a run")
    )
    assert helpers["run_benchmarks"](**launch) == [run]
    assert not launch["output"].exists()


def test_failed_subprocess_preserves_log(helpers, tmp_path):
    log = tmp_path / "failed.log"
    with pytest.raises(RuntimeError, match="failed.log") as error:
        helpers["_run_logged"](
            [sys.executable, "-c", "print('failure details'); raise SystemExit(3)"],
            log,
            "Test failure",
        )
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)
    assert "failure details" in log.read_text()


def test_prepare_rejects_changed_pool_before_configs(helpers, launch, tmp_path):
    samples = tmp_path / "samples.jsonl"
    samples.write_text("changed data\n")
    with pytest.raises(ValueError, match="differs from the verified"):
        helpers["prepare_niah_configs"](launch["configs"], samples, launch["output"])
    assert not list(launch["output"].glob("*.yaml"))


def test_prepared_configs_select_only_reserved_ids(
    helpers, launch, tmp_path, monkeypatch
):
    split = helpers["NIAH_SPLIT"]
    partitions = json.loads(split.read_text())["niah_kamradt_32k"]
    samples = tmp_path / "samples.jsonl"
    examples = [
        {"id": key, "body": "text", "question": "question", "answer": "answer"}
        for key in partitions["test"] + partitions["val"]
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in examples))
    published = tmp_path / "examples/data/niah_32k_samples.jsonl"
    published.parent.mkdir(parents=True)
    published.write_text(json.dumps(examples[0]) + "\n")
    state = helpers["prepare_niah_configs"].__globals__
    monkeypatch.setitem(state, "ROOT", tmp_path)
    monkeypatch.setitem(state, "NIAH_POOL_SHA256", file_hash(samples))
    launch["configs"][0].write_text("name: Qwen\ntask: niah_kamradt\n")

    configs = helpers["prepare_niah_configs"](
        launch["configs"], samples, launch["output"]
    )
    cfg = yaml.safe_load(configs[0].read_text())
    ids = [row["id"] for row in read_samples(cfg, "test", None)]
    assert ids == partitions["test"]
    assert len(ids) == 184 and not set(ids) & set(partitions["val"])
    with pytest.raises(FileExistsError):
        helpers["prepare_niah_configs"](launch["configs"], samples, launch["output"])


def test_remote_runtime_pins_source_and_isolates_imports(
    helpers, tmp_path, monkeypatch
):
    """Use real Git and a real venv, substituting only the dependency download."""
    remote = tmp_path / "remote"
    remote.mkdir()
    subprocess.run(["git", "init", "-b", "test-branch", str(remote)], check=True)
    package = remote / "vllm"
    (package / "v1/attention/ops").mkdir(parents=True)
    (package / "__init__.py").write_text("REVISION = 'published'\n")
    (package / "v1/attention/ops/token_gate_attention.py").write_text(
        "def token_gate_prefill(): pass\n"
    )
    subprocess.run(["git", "-C", str(remote), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(remote),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            "Published code",
        ],
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(remote), "rev-parse", "HEAD"], text=True
    ).strip()
    # These working-tree changes must never reach a clone of the published commit.
    (package / "__init__.py").write_text(
        "raise RuntimeError('Local source was used')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(remote))
    monkeypatch.setattr(sys, "platform", "linux")
    state = helpers["prepare_vllm_runtime"].__globals__
    actual_run = state["_run_logged"]
    monkeypatch.setattr(state["shutil"], "which", lambda name: name)
    workspace = tmp_path / "temporary"
    workspace.mkdir()
    monkeypatch.setattr(state["tempfile"], "mkdtemp", lambda **kw: str(workspace))

    def run(command, log, description, **kwargs):
        if command[:2] == ["uv", "venv"]:
            # The real isolated interpreter has no access to the test process's packages.
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", command[-1]], check=True
            )
        elif command[:3] == ["uv", "pip", "install"]:
            python = command[command.index("--python") + 1]
            site = subprocess.check_output(
                [
                    python,
                    "-c",
                    "import sysconfig; print(sysconfig.get_path('purelib'))",
                ],
                text=True,
            ).strip()
            Path(site, "fixture.pth").write_text(str(workspace / "vllm") + "\n")
            assert kwargs["env"]["VLLM_USE_PRECOMPILED"] == "1"
            assert "PYTHONPATH" not in kwargs["env"]
        else:
            actual_run(command, log, description, **kwargs)

    monkeypatch.setitem(state, "_run_logged", run)
    runtime = helpers["prepare_vllm_runtime"](str(remote), "test-branch", revision)
    source = runtime["vllm_source"]
    assert source != remote
    assert (
        subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        == revision
    )
    assert (source / "vllm/__init__.py").read_text() == "REVISION = 'published'\n"
    assert str(source / "vllm/__init__.py") in (workspace / "verify.log").read_text()
    assert (
        "include-system-site-packages = false"
        in (workspace / "venv/pyvenv.cfg").read_text()
    )


def test_remote_runtime_rejects_unpinned_revision(helpers, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ValueError, match="full lowercase Git commit SHA"):
        helpers["prepare_vllm_runtime"]("https://example.com/repo.git", "main", "main")


def test_fresh_batching_sweep_covers_full_test_and_matched_protocol(
    helpers, launch, tmp_path, monkeypatch
):
    """Exercise preparation and CLI dispatch without loading GPU models."""
    partitions = json.loads(helpers["NIAH_SPLIT"].read_text())["niah_kamradt_32k"]
    samples = tmp_path / "samples.jsonl"
    examples = [
        dict(id=key, body="text", question="question", answer="answer")
        for key in partitions["test"] + partitions["val"]
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in examples))
    published = tmp_path / "examples/data/niah_32k_samples.jsonl"
    published.parent.mkdir(parents=True)
    published.write_text(json.dumps(examples[0]) + "\n")
    state = helpers["run_batching_benchmarks"].__globals__
    monkeypatch.setitem(state, "ROOT", tmp_path)
    monkeypatch.setitem(state, "NIAH_POOL_SHA256", file_hash(samples))
    configs = []
    for model in ("qwen3", "qwen3_5"):
        config = Path(f"benchmarks/configs/vllm_niah_{model}.yaml")
        copied = tmp_path / config.name
        copied.write_text(config.read_text())
        configs.append(copied)
    observed = []

    def run(command, **kwargs):
        def arg(name):
            return command[command.index(name) + 1]
        cfg = yaml.safe_load(Path(arg("--config")).read_text())
        assert [r["id"] for r in read_samples(cfg, arg("--split"), None)] == partitions["test"]
        assert "--n" not in command
        assert arg("--k") == "2048"
        assert arg("--warmups") == "1" and arg("--repeats") == "3"
        assert arg("--base-settings") == "matched"
        assert arg("--gpu") == "2"
        assert arg("--vllm-python") == "vllm-python"
        engines = command[command.index("--engines") + 1:command.index("--mode")]
        observed.extend(
            (cfg["name"], arg("--mode"), int(arg("--batch-size")), int(arg("--duration")), engine)
            for engine in engines
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    runs = helpers["run_batching_benchmarks"](
        configs, samples, launch["output"], gpu="2",
        vllm_source=launch["vllm_source"], vllm_python="vllm-python",
    )
    expected = {
        (model, mode, size, duration, engine)
        for model in ("Qwen3-1.7B", "Qwen3.5-2B")
        for mode, duration in (("static", 0), ("continuous", 0), ("continuous", 60))
        for size in (1, 2, 4, 8, 16)
        for engine in (["original", "vllm_tiled", "vllm_base"] if mode == "static" else ["vllm_tiled", "vllm_base"])
    }
    assert len(observed) == 70 and set(observed) == expected
    assert len(runs) == len(set(runs)) == 30
    assert json.loads((launch["output"] / "runs.json").read_text()) == list(map(str, runs))
    observed.clear()
    with pytest.raises(FileExistsError):
        helpers["run_batching_benchmarks"](
            configs, samples, launch["output"], gpu="2",
            vllm_source=launch["vllm_source"], vllm_python="vllm-python",
        )
    assert not observed


def test_batching_replay_requires_explicit_available_selection(
    helpers, tmp_path, monkeypatch
):
    monkeypatch.delenv("TOKEN_GATE_BATCH_RUNS", raising=False)
    monkeypatch.delenv("TOKEN_GATE_BATCH_SELECTION", raising=False)
    assert helpers["saved_batching_runs"]() == ([], None)
    monkeypatch.setenv("TOKEN_GATE_BATCH_SELECTION", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        helpers["saved_batching_runs"]()
    monkeypatch.setenv("TOKEN_GATE_BATCH_RUNS", '["saved"]')
    with pytest.raises(ValueError, match="either"):
        helpers["saved_batching_runs"]()
    monkeypatch.delenv("TOKEN_GATE_BATCH_SELECTION")
    assert helpers["saved_batching_runs"]() == ([Path("saved").resolve()], None)


@pytest.fixture(scope="module")
def notebook_cells():
    notebook = json.loads(Path("examples/inference-vllm.ipynb").read_text())
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}


@pytest.mark.parametrize("exists,head_matches", [(False, True), (True, True), (True, False)])
def test_colab_bootstrap_requires_the_release_checkout(
    notebook_cells, monkeypatch, exists, head_matches
):
    import importlib.util

    root = Path("/content/TokenGate-v0.2.0")
    original_exists = Path.exists
    original_is_file = Path.is_file
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace())
    monkeypatch.setattr(Path, "exists", lambda p: exists if p == root else original_exists(p))
    monkeypatch.setattr(
        Path, "is_file",
        lambda p: True if p == root / "examples/inference-vllm-helper.py" else original_is_file(p),
    )
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "rev-parse" in command:
            head = "release" if head_matches else "different-commit"
            return SimpleNamespace(stdout=f"{head}\nrelease\n", returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    # Execute the real checkout logic before loading helpers or installing packages.
    bootstrap = notebook_cells["c82ae4a8"].split("\nos.chdir(ROOT)", 1)[0]
    namespace = {}
    if head_matches:
        exec(bootstrap, namespace)
        assert namespace["ROOT"] == root
    else:
        with pytest.raises(RuntimeError, match="is not at v0.2.0"):
            exec(bootstrap, namespace)
    clones = [command for command in calls if "clone" in command]
    assert len(clones) == int(not exists)
    if clones:
        assert clones[0][clones[0].index("--branch") + 1] == "v0.2.0"
    assert calls[-1][-2:] == ["HEAD", "refs/tags/v0.2.0^{commit}"]
    assert all(command[0] == "git" for command in calls)


def test_notebook_animation_stays_inline_without_a_giant_markdown_link():
    import base64
    import hashlib
    from html.parser import HTMLParser

    notebook = json.loads(Path("examples/inference-vllm.ipynb").read_text())
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        assert max(map(len, source.splitlines()), default=0) < 2048
    animation = next(c for c in notebook["cells"] if c["id"] == "tokengate-prefill-animation")
    assert animation["cell_type"] == "markdown"
    assert "cellView" not in animation["metadata"]
    source = "".join(animation["source"])
    assert source.startswith("<div>\n") and source.endswith("</div>\n")
    assert "![" not in source
    images = []

    class ImageParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "img":
                images.append(dict(attrs))

    ImageParser().feed(source)
    assert len(images) == 1
    assert images[0]["alt"] and images[0]["width"] == "100%"
    url = images[0]["src"].replace("\n", "")
    prefix = "data:image/gif;base64,"
    assert url.startswith(prefix)
    gif = base64.b64decode(url[len(prefix):], validate=True)
    assert gif.startswith(b"GIF89a")
    assert int.from_bytes(gif[6:8], "little") == 800
    assert int.from_bytes(gif[8:10], "little") == 500
    assert len(gif) == 3458177
    assert hashlib.sha256(gif).hexdigest() == "34ff4257eae0cc833d6107f30542ed17633125d508aa6b0a3734345e82d3012c"


def test_batching_plot_survives_clearing_execution_outputs():
    import base64
    import hashlib
    from html.parser import HTMLParser

    notebook = json.loads(Path("examples/inference-vllm.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
    plot = next(c for c in notebook["cells"] if c["id"] == "saved-batching-plot")
    assert plot["cell_type"] == "markdown"
    assert "cellView" not in plot["metadata"]
    source = "".join(plot["source"])
    assert "Saved A100 80 GB results" in source
    assert max(map(len, source.splitlines())) <= 1024
    images = []

    class ImageParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if tag == "img":
                images.append(dict(attrs))

    ImageParser().feed(source)
    assert len(images) == 1 and images[0]["alt"]
    url = images[0]["src"].replace("\n", "")
    prefix = "data:image/png;base64,"
    assert url.startswith(prefix)
    png = base64.b64decode(url[len(prefix):], validate=True)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert hashlib.sha256(png).hexdigest() == "22b11dc8cdaa1ade670085c49b085ab3649f632086cfa77e8e94581307edfe48"


def execute_form(source, namespace, **values):
    """Apply form selections as Colab does, then execute the actual cell."""
    import ast

    tree = ast.parse(source)
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id in values:
                statement.value = ast.Constant(values.pop(target.id))
    assert not values, f"Unknown form controls {values}"
    exec(compile(ast.fix_missing_locations(tree), "<notebook form>", "exec"), namespace)


@pytest.fixture
def notebook_setup(helpers, monkeypatch, tmp_path, notebook_cells):
    import importlib.util
    import runpy

    saved = []
    for name in ("Qwen3-1.7B", "Qwen3.5-2B"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"config": {"name": name}}))
        saved.append(str(directory))
    monkeypatch.setenv("TOKEN_GATE_SAVED_RUNS", json.dumps(saved))
    monkeypatch.delenv("TOKEN_GATE_TEST_RUNS", raising=False)
    monkeypatch.delenv("TOKEN_GATE_BATCH_RUNS", raising=False)
    monkeypatch.delenv("TOKEN_GATE_BATCH_SELECTION", raising=False)
    monkeypatch.setattr(runpy, "run_path", lambda path: helpers)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    def forbid_subprocess(*args, **kwargs):
        pytest.fail("Replay or disabled evaluations must not install packages or launch inference")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)

    def setup(**controls):
        namespace = {}
        execute_form(notebook_cells["colab-comparison-controls"], namespace, **controls)
        exec(notebook_cells["c82ae4a8"], namespace)
        namespace["OUTPUT"] = tmp_path / "new-results"
        return namespace

    return setup


@pytest.mark.parametrize("replay_batching", [False, True])
def test_notebook_replay_and_disabled_benchmarks_need_no_gpu(
    helpers, notebook_setup, notebook_cells, monkeypatch, replay_batching
):
    namespace = notebook_setup()
    namespace["BATCH_RUNS"] = namespace["SAVED_RUNS"] if replay_batching else []
    loads = []
    monkeypatch.setitem(helpers, "load_batching", lambda *args, **kw: loads.append(args))
    for cell_id in ("published-measurements", "batching-results", "753e3b9b", "fc9b7fff", "297ce14c"):
        exec(notebook_cells[cell_id], namespace)
    assert not namespace["test_runs"]
    assert bool(loads) == replay_batching
    assert namespace["tradeoff"] is namespace["published_single"]
    assert "vllm_python" not in namespace["RUNTIME"]


def test_notebook_reproduces_published_comparisons_without_a_gpu(
    notebook_setup, notebook_cells, capsys
):
    namespace = notebook_setup(RUN_INFERENCE=False)
    for cell_id in (
        "inference-api", "example-worker", "generate-answer", "published-measurements",
        "batching-results", "serving-data", "serving-claims", "753e3b9b", "fc9b7fff",
        "297ce14c", "kernel-claims", "reference-claims",
    ):
        exec(notebook_cells[cell_id], namespace)
    assert len(namespace["serving"]) == 30  # Two models, three methods, five loads.
    assert len(namespace["tradeoff"]) == 40
    output = capsys.readouterr().out
    assert "Recorded on A100" in output and "Dolores Park" in output
    for value in ("9.0×", "25.5×", "4.9×", "12.8×", "183/184", "2.94×", "3.69×", "25.9%"):
        assert value in output


def test_serving_brackets_connect_each_models_peak_measurements(notebook_setup, notebook_cells):
    import matplotlib.pyplot as plt

    ns = notebook_setup(RUN_INFERENCE=False)
    for key in ("published-measurements", "batching-results", "serving-data"):
        exec(notebook_cells[key], ns)
    plots = {}

    def capture(fig, directory, name, source):
        plots[name] = fig.axes[0]
        plt.close(fig)

    ns["show_figure"] = capture
    exec(notebook_cells["serving-figure"], ns)
    data = ns["serving"]
    peak = data[data["size"] == data["size"].max()].set_index(["model", "engine", "budget"])
    for name, metric, scale in (("throughput", "requests_per_s", 1), ("p95-ttft", "ttft_p95_ms", 1000)):
        ax = plots[f"tokengate-vllm-serving-{name}"]
        brackets = [line for line in ax.lines if not line.get_clip_on()
                    and len(set(line.get_xdata())) == 1 and line.get_xdata()[0] > 1]
        assert len(brackets) == 2
        assert not any("C =" in text.get_text() for text in ax.texts)
        for line, model in zip(brackets, sorted(data.model.unique())):
            assert line.get_color() == ns["MODEL_STYLES"][model][0]
            base = peak.loc[(model, "vllm_base", "All"), metric] / scale
            gated = peak.loc[(model, "vllm_tiled", "2048"), metric] / scale
            assert sorted(line.get_ydata()) == pytest.approx(sorted([base, gated]))


@pytest.mark.parametrize("controls,models,engines,budgets", [
    ({}, ["Qwen3-1.7B"], ["vllm_tiled", "vllm_base"], [64, 2048]),
    ({"MODEL": "Qwen3.5-2B", "COMPARISON": "Paged Triton and tiled prefill", "RETENTION_BUDGET": "512"},
     ["Qwen3.5-2B"], ["vllm", "vllm_tiled", "vllm_base"], [512]),
    ({"MODEL": "Both models", "COMPARISON": "All implementations", "RETENTION_BUDGET": "Full sweep"},
     ["Qwen3-1.7B", "Qwen3.5-2B"], ["original", "vllm", "vllm_tiled", "vllm_base", "vllm_base_triton"],
     [64, 512, 2048, 4096, 8192]),
])
def test_notebook_dropdowns_reach_the_runner(
    helpers, notebook_setup, notebook_cells, monkeypatch, controls, models, engines, budgets
):
    comparison = dict(controls)
    namespace = notebook_setup(MODEL=comparison.pop("MODEL", "Qwen3-1.7B"))
    calls = []
    monkeypatch.setitem(helpers, "show_hardware", lambda *args: None)
    monkeypatch.setitem(helpers, "run_benchmarks", lambda *args, **kw: calls.append((args, kw)) or [])
    execute_form(notebook_cells["a26f141f"], namespace, **comparison)
    (configs, _), options = calls.pop()
    assert [yaml.safe_load(path.read_text())["name"] for path in configs] == models
    assert [path.name for path in options["saved_runs"]] == models
    assert options["engines"] == engines
    assert options["budgets"] == budgets
    assert options["n"] == 1


def test_notebook_opt_in_batching_prepares_runtime_and_uses_controls(
    helpers, notebook_setup, notebook_cells, monkeypatch
):
    namespace = notebook_setup()
    prepared, launches, loads = [], [], []
    namespace["ensure_runtime"] = lambda **kw: prepared.append(kw)
    monkeypatch.setitem(helpers, "run_batching_benchmarks", lambda *args, **kw: launches.append(kw) or ["new-run"])
    monkeypatch.setitem(helpers, "load_batching", lambda *args, **kw: loads.append(args))
    execute_form(notebook_cells["batching-results"], namespace,
                 RUN_BATCHING=True, BATCH_BUDGET="512", MAX_BATCH_SIZE="4")
    assert prepared == [{"require_reference": True}]
    assert launches[0]["budget"] == 512
    assert launches[0]["sizes"] == (1, 2, 4)
    assert loads[0][0] == ["new-run"]
    assert len(loads[0][1]) == 184
    assert namespace["BATCH_RUNS"] == []  # New runs do not become an implicit replay.


def test_notebook_accuracy_replay_creates_new_figure_directory(
    helpers, notebook_setup, notebook_cells, monkeypatch
):
    namespace = notebook_setup()
    namespace["TEST_SAVED_RUNS"] = namespace["SAVED_RUNS"]
    exec(notebook_cells["published-measurements"], namespace)
    loaded = namespace["published_single"].copy()
    monkeypatch.setitem(helpers, "run_benchmarks", lambda *args, **kw: kw["saved_runs"])
    monkeypatch.setitem(helpers, "load_tradeoff", lambda *args: loaded)
    displayed = []

    def show_results(table, configs, engines, output):
        assert table is loaded
        assert output.is_dir()
        assert engines == namespace["ALL_ENGINES"]
        displayed.append(output)

    monkeypatch.setitem(helpers, "show_test_results", show_results)
    for cell_id in ("batching-results", "serving-data", "753e3b9b", "fc9b7fff", "297ce14c"):
        exec(notebook_cells[cell_id], namespace)
    execute_form(notebook_cells["benchmark-details"], namespace, SHOW_DETAILS=True)
    assert displayed == [namespace["TEST_OUTPUT"]]
    assert displayed[0].parent == namespace["OUTPUT"]
    assert (displayed[0] / "tradeoff-summary.json").is_file()


def test_notebook_bootstrap_isolates_python_and_builds_reference_only_on_request(
    notebook_setup, monkeypatch, tmp_path
):
    import shutil

    namespace = notebook_setup()
    namespace["ROOT"] = tmp_path
    namespace["ORIGINAL_PYTHON"] = str(tmp_path / ".venv-notebook/bin/python")
    namespace["RUNTIME"] = {"gpu": "2", "original_python": namespace["ORIGINAL_PYTHON"]}
    namespace["GPU"] = "2"
    build = tmp_path / "kernels/fa2bias/build.py"
    build.parent.mkdir(parents=True)
    build.write_text('flags = ["-std=c++17"]\n')
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setenv("FA2BIAS_SITE", str(tmp_path / "fa2bias"))
    commands = []

    def run(command, **kwargs):
        commands.append((command, kwargs))
        if len(command) > 2 and "prepare_vllm_runtime" in command[2]:
            Path(command[-1]).write_text(json.dumps({
                "vllm_source": str(tmp_path / "vllm"),
                "vllm_python": str(tmp_path / "vllm-env/bin/python"),
            }))
        return SimpleNamespace(returncode=1 if kwargs.get("capture_output") else 0)

    monkeypatch.setattr(subprocess, "run", run)
    namespace["ensure_runtime"]()
    python = namespace["ORIGINAL_PYTHON"]
    assert commands[0][0][:5] == ["/bin/uv", "venv", "--python", "3.12", "--seed"]
    installs = [cmd for cmd, _ in commands if "install" in cmd]
    assert len(installs) == 1 and installs[0][installs[0].index("--python") + 1] == python
    assert "torch==2.14.0" in installs[0] and "transformers==5.22.1" in installs[0]
    assert commands[2][1]["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert commands[-1][0][0] == python
    assert namespace["VLLM_REVISION"] in commands[-1][0]
    assert "c++17" in build.read_text()
    commands.clear()
    namespace["ensure_runtime"](require_reference=True)
    assert len(commands) == 3  # Probe, build, and verify; no second environment setup.
    assert commands[1][0] == [python, str(build)]
    assert commands[1][1]["env"]["PATH"].split(":")[0] == str(Path(python).parent)
    assert commands[1][1]["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert "c++20" in build.read_text()
