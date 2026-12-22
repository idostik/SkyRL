"""CPU tests for the order of a LoRA adapter sync under fully-async training (requests in flight)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

pytest.importorskip("megatron.core")

import skyrl.backends.skyrl_train.workers.megatron.megatron_worker as megatron_worker  # noqa: E402

pytestmark = pytest.mark.megatron
Worker = megatron_worker.MegatronPolicyWorkerBase


def _client(fail_load=False):
    client, calls = AsyncMock(), []

    def record(name, error=None):
        async def call(*args, **kwargs):
            calls.append((name, kwargs) if kwargs else name)
            if error:
                raise error

        return call

    client.pause_generation = record("pause")
    client.resume_generation = record("resume")
    client.reset_prefix_cache = record("reset")
    client.load_lora_adapter = record("load", RuntimeError("no adapter") if fail_load else None)
    return client, calls


RESET = ("reset", {"reset_running_requests": True})


@pytest.mark.asyncio
async def test_swap_pauses_then_loads_then_resets():
    client, calls = _client()
    await Worker._swap_lora_adapter(client, client.load_lora_adapter, True)
    assert calls == ["pause", "load", RESET, "resume"]


@pytest.mark.asyncio
async def test_swap_without_reset_only_loads():
    client, calls = _client()
    await Worker._swap_lora_adapter(client, client.load_lora_adapter, False)
    assert calls == ["load"]


@pytest.mark.asyncio
async def test_swap_resumes_when_the_load_fails():
    client, calls = _client(fail_load=True)
    with pytest.raises(RuntimeError, match="no adapter"):
        await Worker._swap_lora_adapter(client, client.load_lora_adapter, True)
    assert calls == ["pause", "load", "resume"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fully_async, clear, pause_and_reset, resets_early",
    [(True, True, True, 0), (True, False, False, 0), (False, False, False, 1)],
)
async def test_broadcast_leaves_the_reset_to_the_swap(monkeypatch, fully_async, clear, pause_and_reset, resets_early):
    """With requests in flight the reset must not run beside the export, before the new adapter is loaded."""
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(megatron_worker, "sync_params_for_export", MagicMock())
    worker = Worker.__new__(Worker)
    worker._is_lora, worker.actor_module, worker.optimizer = True, None, None
    worker.cfg = SimpleNamespace(
        fully_async=SimpleNamespace(enabled=fully_async, clear_kv_cache_on_weight_sync=clear),
        placement=SimpleNamespace(colocate_all=False),
        policy=SimpleNamespace(
            megatron_config=SimpleNamespace(lora_config=SimpleNamespace(merge_lora=False)),
        ),
    )
    worker._resolve_lora_sync_target = lambda model_id: ("adapter", "/tmp/lora")
    worker._lora_sync_mode_is_memory = lambda: False
    worker._save_lora_adapters_and_sync = AsyncMock()
    client = AsyncMock()
    await worker.broadcast_to_inference_engines(client, SimpleNamespace(enable_prefix_caching=True))
    assert worker._save_lora_adapters_and_sync.await_args.kwargs["pause_and_reset"] is pause_and_reset
    assert client.reset_prefix_cache.await_count == resets_early
