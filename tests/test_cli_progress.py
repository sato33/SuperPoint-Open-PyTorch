"""Progress output is opt-in for library callers and separate from CLI results."""
import io

import pytest

from superpoint_open import cli_progress
from superpoint_open.cli_progress import Progress, progress_iter


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("tty,interval", [(False, 10), (True, 1)])
def test_progress_frequency_and_stream(monkeypatch, capsys, tty, interval):
    clock = [100.0]
    monkeypatch.setattr(cli_progress.time, "monotonic", lambda: clock[0])
    stream = Terminal() if tty else io.StringIO()
    progress = Progress(stream=stream)
    with progress.task("Writing files", 30, unit="files") as task:
        task.update(1)
        clock[0] += interval
        task.update(2)
        task.update(3)
        clock[0] += interval
        task.update(30)
    output = stream.getvalue()
    assert "started (30 files)" in output
    assert "2 / 30" in output and "6.7%" in output and "ETA " in output
    assert "completed 30 / 30 (100.0%)" in output
    assert "1 / 30" not in output and "3 / 30" not in output
    assert ("\r" in output) == tty
    assert capsys.readouterr() == ("", "")


def test_default_stderr_without_leaking_library_logs(capsys):
    source = [1, 2]
    assert progress_iter(source, None, "silent", 2) is source
    report = Progress()
    report.note("Output: test/path")
    assert list(report.iterate(iter(source), "Unknown total")) == source
    assert list(report.iterate([], "Empty", total=0)) == []
    print('{"status":"OK"}')
    captured = capsys.readouterr()
    assert captured.out == '{"status":"OK"}\n'
    assert "Output: test/path\n" in captured.err
    assert "Unknown total: completed 2 | elapsed" in captured.err
    assert "Empty: completed 0 / 0" in captured.err
    assert "ETA " not in captured.err


def test_failure_after_last_item_and_incomplete_iterators():
    stream = io.StringIO()
    progress = Progress(stream=stream, interval=0)

    def broken():
        yield 1
        raise ValueError("test failure")

    with pytest.raises(ValueError, match="test failure"):
        list(progress.iterate(broken(), "Reading", total=1))
    iterator = progress.iterate([1, 2], "Cancelled", total=2)
    assert next(iterator) == 1
    iterator.close()
    assert list(progress.iterate([1], "Short", total=2)) == [1]
    with pytest.raises(RuntimeError):
        with progress.task("Saving", 1) as task:
            task.update(1)
            raise RuntimeError
    output = stream.getvalue()
    assert "Reading: failed 1 / 1" in output
    assert "Cancelled: stopped 0 / 2" in output
    assert "Short: incomplete 1 / 2" in output
    assert "Saving: failed 1 / 1" in output
    assert ": completed" not in output


def test_resumed_task_rate_excludes_previous_work(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(cli_progress.time, "monotonic", lambda: clock[0])
    stream = io.StringIO()
    progress = Progress(stream=stream, interval=0)
    with progress.task("Training", 100, unit="updates") as task:
        task.resume_at(90)
        clock[0] += 2
        task.update(92)
        clock[0] += 8
        task.update(100)
    output = stream.getvalue()
    assert "92 / 100" in output and "1.0 updates/s | ETA 00:08" in output
    assert "completed 100 / 100" in output


def test_broken_progress_stream_does_not_interrupt_processing():
    stream = io.StringIO()
    progress = Progress(stream=stream)
    stream.close()
    assert list(progress.iterate([1], "Reading", total=1)) == [1]


def test_progress_does_not_write_during_performance_measurement(tmp_path, monkeypatch):
    from superpoint_open import evaluation_runtime as runtime

    stream = io.StringIO()
    benchmark = runtime.benchmark_feature_pipeline

    def checked_benchmark(*args, **kwargs):
        before = stream.getvalue()
        assert "timed repeats" in before
        assert "timings complete" not in before
        result = benchmark(*args, **kwargs)
        assert stream.getvalue() == before
        return result

    monkeypatch.setattr(runtime, "benchmark_feature_pipeline", checked_benchmark)
    report = runtime.run_performance_evaluation(
        tmp_path, checkpoint_path=None, image_path=None, output_path="performance.json",
        device_name="cpu", dtype_name="float32", fixture=True, warmup=1, repeats=1, top_k=8,
        progress=Progress(stream=stream),
    )
    assert report["artifact_verification"]["status"] == "VERIFIED"
    assert "timings complete" in stream.getvalue()


def test_legacy_calibration_requires_reviewed_source_and_intact_receipts(tmp_path, monkeypatch):
    import json

    from superpoint_open.storage import sha256_value
    from superpoint_open.training import stage3_pipeline as pipeline

    current = pipeline._source_hash()
    _, legacy = pipeline._compatible_source_hashes()
    files = {
        "generation.json": "stage3_generation_calibration_v1",
        "retain.json": "stage3_retain_calibration_v1",
    }

    def write(source, *, profile="formal", wrong_digest=False):
        for name, schema in files.items():
            receipt = pipeline._receipt({
                "schema": schema, "status": "COMPLETED", "parent_checkpoint_sha256": "parent",
                "selection_sha256": "selection", "source_sha256": source, "profile": profile,
                "recipe_sha256": sha256_value(pipeline.resolve_stage3_recipe()),
            })
            if wrong_digest:
                receipt["threshold"] = 0.9
            (tmp_path / name).write_text(json.dumps(receipt))

    def read():
        return pipeline._calibration_receipts(tmp_path, "parent", "selection", True)

    write(legacy)
    assert all(result["source_sha256"] == legacy for result in read())
    write("a" * 64)
    with pytest.raises(ValueError, match="source"):
        read()
    write(legacy, profile="custom")
    with pytest.raises(ValueError, match="profile"):
        read()
    write(legacy, wrong_digest=True)
    with pytest.raises(ValueError, match="invalid receipt"):
        read()
    write(legacy)
    monkeypatch.setattr(pipeline, "_source_hash", lambda: "f" * 64)
    assert pipeline._compatible_source_hashes() == ("f" * 64,)
    with pytest.raises(ValueError, match="source"):
        read()
    assert current != legacy


def test_cli_logs_can_be_disabled_for_stderr_json(monkeypatch, capsys):
    monkeypatch.setenv("SUPERPOINT_PROGRESS", "0")
    progress = Progress()
    progress.note("Starting")
    assert list(progress.iterate([1], "Measuring", 1)) == [1]
    assert capsys.readouterr() == ("", "")
