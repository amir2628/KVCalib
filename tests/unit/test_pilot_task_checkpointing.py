"""Verifies compute_or_load_loss_matrix's incremental checkpoint/resume behavior
using a fake dataset and fake generation -- no real model or network needed, so
this runs in the fast tier even though it's testing coverage_validation helper
code.
"""

import json

import pytest

from kvcalib.backends import H2OBackend
from tests.coverage_validation import pilot_task

_FAKE_RECORDS = [
    {"_id": f"id{i}", "context": f"context {i} " * 20, "input": f"question {i}?", "answers": [f"answer{i}"]}
    for i in range(5)
]


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


@pytest.fixture(autouse=True)
def _isolate_cache_and_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot_task, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(pilot_task, "_load_longbench_task", lambda task_name: _FAKE_RECORDS)


def _cache_path(tmp_path, n):
    return tmp_path / f"faketask_h2o_n{n}_maxdoc100_trunc_seed0.json"


def test_full_run_writes_all_records_and_calls_generation_for_every_prompt(monkeypatch, tmp_path):
    calls = []

    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        calls.append((budget, prompt))
        return "yes"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate)

    losses, records = pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
    )

    assert len(records) == 4
    assert len(calls) == 4 * 2  # 4 prompts x 2 budgets
    cache_path = _cache_path(tmp_path, 4)
    assert cache_path.exists()
    on_disk = json.loads(cache_path.read_text())
    assert len(on_disk["records"]) == 4


def test_checkpoint_file_grows_incrementally_during_the_run(monkeypatch, tmp_path):
    seen_prompts = []

    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        seen_prompts.append(prompt)
        return "yes"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate)

    cache_path = _cache_path(tmp_path, 4)
    orig_write_text = type(cache_path).write_text
    snapshots = []

    def spying_write_text(self, content, *args, **kwargs):
        snapshots.append(len(json.loads(content)["records"]))
        return orig_write_text(self, content, *args, **kwargs)

    monkeypatch.setattr(type(cache_path), "write_text", spying_write_text)

    pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
        checkpoint_every=1,
    )

    # With checkpoint_every=1, the cache should have been written once per
    # completed prompt (1, 2, 3, 4 records), not only once at the very end.
    assert snapshots == [1, 2, 3, 4]


def test_interrupted_run_resumes_from_partial_cache_without_regenerating(monkeypatch, tmp_path):
    calls = []

    def fake_generate_crash_after_two(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        calls.append(prompt)
        # Crash partway through prompt 3 (i.e. after prompts 0 and 1 fully completed).
        if len(calls) > 2 * 2:  # 2 prompts x 2 budgets already done
            raise RuntimeError("simulated crash mid-run")
        return "yes"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate_crash_after_two)

    with pytest.raises(RuntimeError, match="simulated crash"):
        pilot_task.compute_or_load_loss_matrix(
            task_name="faketask",
            model=object(),
            tokenizer=_FakeTokenizer(),
            backend=H2OBackend(),
            budget_grid=[1, 2],
            n=4,
            max_doc_tokens=100,
        )

    cache_path = _cache_path(tmp_path, 4)
    assert cache_path.exists()
    partial = json.loads(cache_path.read_text())
    assert len(partial["records"]) == 2  # exactly the two prompts that completed before the crash

    # Resume: a fresh call (no crash this time) must not regenerate the first
    # two prompts' generations, only the remaining two.
    calls.clear()

    def fake_generate_resume(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        calls.append(prompt)
        return "yes"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate_resume)

    losses, records = pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
    )

    assert len(records) == 4
    assert len(calls) == 2 * 2  # only the 2 remaining prompts, not all 4, were regenerated
    final = json.loads(cache_path.read_text())
    assert len(final["records"]) == 4


def test_resume_matches_an_uninterrupted_run_bit_for_bit(monkeypatch, tmp_path):
    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        return f"answer for budget {budget}"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate)

    losses_uninterrupted, records_uninterrupted = pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
        seed=1,
    )

    # Now redo it via a forced partial cache (truncate to 2 records) + resume,
    # using a distinct seed's cache file so it doesn't collide with the run above.
    cache_path = _cache_path(tmp_path, 4).parent / "faketask_h2o_n4_maxdoc100_trunc_seed2.json"
    losses_full, records_full = pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
        seed=2,
    )
    data = json.loads(cache_path.read_text())
    data["records"] = data["records"][:2]
    cache_path.write_text(json.dumps(data))

    losses_resumed, records_resumed = pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
        seed=2,
    )

    assert records_resumed == records_full
    assert (losses_resumed == losses_full).all()


def test_mismatched_partial_cache_raises_rather_than_silently_resuming(monkeypatch, tmp_path):
    def fake_generate(model, tokenizer, backend, budget, prompt, max_new_tokens=32):
        return "yes"

    monkeypatch.setattr(pilot_task, "generate_with_budget", fake_generate)

    pilot_task.compute_or_load_loss_matrix(
        task_name="faketask",
        model=object(),
        tokenizer=_FakeTokenizer(),
        backend=H2OBackend(),
        budget_grid=[1, 2],
        n=4,
        max_doc_tokens=100,
    )

    cache_path = _cache_path(tmp_path, 4)
    data = json.loads(cache_path.read_text())
    data["records"] = data["records"][:2]
    data["records"][0]["metadata"]["id"] = "some-other-id-entirely"
    cache_path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="does not match the current prompt sample"):
        pilot_task.compute_or_load_loss_matrix(
            task_name="faketask",
            model=object(),
            tokenizer=_FakeTokenizer(),
            backend=H2OBackend(),
            budget_grid=[1, 2],
            n=4,
            max_doc_tokens=100,
        )
