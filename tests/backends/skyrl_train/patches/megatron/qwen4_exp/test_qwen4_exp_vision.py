"""Images in Qwen4Exp's packed stream match HF run on each sequence by itself.

Covers the 3-D positions, the per-token RoPE table through megatron-core's packed RoPE (CP=1 and CP=2), the
QSA selection with it (CP=1 and CP=2, gloo), the vision tower loaded from a checkpoint and placed at the
image tokens under CP and sequence parallelism, and the hooks on a text model, which must change nothing
on a micro-batch without images.

Tiny configs, fp32, CPU.
"""

import json
import types

import pytest
import torch
from torch import nn

pytest.importorskip("megatron.core", reason="requires the megatron extra")
hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

pytestmark = pytest.mark.megatron

H, IMAGE, START, END, MERGE = 64, 90, 91, 92, 2
BUDGET, RATIO = 16, 4
GRIDS = [[1, 4, 6], [1, 8, 4], [1, 4, 4]]  # 6, 8 and 4 tokens


def _hf_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    text = dict(
        hidden_size=H,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=BUDGET,
        indexer_compress_ratio=RATIO,
        vocab_size=100,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        ple_layer_ids=[],
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
    )
    vision = dict(
        depth=2,
        hidden_size=32,
        intermediate_size=48,
        num_heads=4,
        out_hidden_size=H,
        patch_size=4,
        spatial_merge_size=MERGE,
        temporal_patch_size=2,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    return Qwen4ExpConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=IMAGE,
        vision_start_token_id=START,
        vision_end_token_id=END,
    )


def _image(grid):
    return [START] + [IMAGE] * (grid[0] * grid[1] * grid[2] // MERGE**2) + [END]


def _sequences():
    """Two images, none (with placeholders the model wrote itself), one image."""
    return [
        [1, 2, 3] + _image(GRIDS[0]) + [4] + _image(GRIDS[1]) + [5, 6, 7, 8],
        [9, 10, IMAGE, 11, START, IMAGE, 12] + list(range(13, 33)),
        _image(GRIDS[2]) + list(range(33, 60)),
    ]


def _pack(cp=1):
    """The padded stream, its bounds, the sequences and the real lengths."""
    unit, stream, bounds, sequences = 8 * cp, [], [0], _sequences()
    for sequence in sequences:
        padded = -(-len(sequence) // unit) * unit
        stream += sequence + [0] * (padded - len(sequence))
        bounds.append(len(stream))
    return torch.tensor(stream), torch.tensor(bounds, dtype=torch.int32), sequences


def _hf_positions(sequences):
    """HF's 3-D positions of each sequence by itself."""
    model = types.SimpleNamespace(config=_hf_config())
    model.get_vision_position_ids = types.MethodType(hf.Qwen4ExpModel.get_vision_position_ids, model)
    out, grids = [], [GRIDS[:2], [], GRIDS[2:]]
    for sequence, own in zip(sequences, grids):
        ids = torch.tensor([sequence])
        types_ = (ids == IMAGE).int() if own else torch.zeros_like(ids).int()
        grid = torch.tensor(own) if own else None
        out.append(hf.Qwen4ExpModel.get_rope_index(model, ids, types_, image_grid_thw=grid)[0][:, 0])
    return out


def _table(positions):
    from megatron.core.models.common.embeddings.rotary_pos_embedding import (
        RotaryEmbedding,
    )

    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.vision import (
        mrope_table,
    )

    rope = _hf_config().text_config.rope_parameters
    inv_freq = RotaryEmbedding(
        kv_channels=32,
        rotary_percent=rope["partial_rotary_factor"],
        rotary_base=rope["rope_theta"],
        use_cpu_initialization=True,
    ).inv_freq
    return mrope_table(positions, inv_freq, rope["mrope_section"])


def _locate(stream, bounds):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.vision import (
        locate_images,
    )

    return locate_images(stream, bounds, torch.tensor(GRIDS), IMAGE, START, MERGE)


def test_positions_match_hf():
    stream, bounds, sequences = _pack()
    found = _locate(stream, bounds)
    for start, sequence, expected in zip(bounds.tolist(), sequences, _hf_positions(sequences)):
        assert torch.equal(found.positions[:, start : start + len(sequence)], expected)
    # The second sequence's placeholders have no image: they stay text.
    expected = stream == IMAGE
    expected[int(bounds[1]) : int(bounds[2])] = False
    assert torch.equal(found.is_image, expected)


def test_missing_placeholders_fail():
    stream, bounds, _ = _pack()
    cut = stream.clone()
    cut[int(bounds[2]) + 2] = 5
    with pytest.raises(ValueError, match="3 images"):
        _locate(cut, bounds)


@pytest.mark.parametrize("cp", [1, 2])
def test_table_through_mcore_packed_rope_matches_hf(cp):
    from megatron.core.models.common.embeddings.rope_utils import (
        _apply_rotary_pos_emb_thd,
    )

    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        cp_global_positions,
    )

    stream, bounds, sequences = _pack(cp)
    table = _table(_locate(stream, bounds).positions)
    longest = int((bounds[1:] - bounds[:-1]).max())
    torch.manual_seed(0)
    x = torch.randn(len(stream), 4, 32)
    got = torch.empty_like(x)
    for rank in range(cp):
        group = types.SimpleNamespace(size=lambda: cp, rank=lambda rank=rank: rank)
        rows = cp_global_positions(bounds, rank, cp)
        got[rows] = _apply_rotary_pos_emb_thd(x[rows], bounds, table, cp_group=group, max_seqlen=longest)
    rotary = hf.Qwen4ExpTextRotaryEmbedding(_hf_config().text_config)
    for start, sequence, positions in zip(bounds.tolist(), sequences, _hf_positions(sequences)):
        own = x[start : start + len(sequence)]
        cos, sin = rotary(own, positions[:, None])
        expected = hf.apply_rotary_pos_emb(own[None], cos=cos, sin=sin, unsqueeze_dim=2)[0]
        torch.testing.assert_close(got[start : start + len(sequence)], expected, rtol=1e-5, atol=1e-5)


def _indexers():
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.modules import (
        Qwen4ExpQSAIndexer,
    )

    c = _hf_config().text_config
    ref = hf.Qwen4ExpTextQSAIndexer(c, layer_idx=3)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.3)
    ours = Qwen4ExpQSAIndexer(
        types.SimpleNamespace(
            hidden_size=H,
            layernorm_epsilon=1e-6,
            qwen4_indexer_n_heads=4,
            qwen4_indexer_kv_heads=1,
            qwen4_indexer_head_dim=32,
            qwen4_indexer_budget=BUDGET,
            qwen4_indexer_compress_ratio=RATIO,
        )
    )
    ours.load_state_dict(ref.state_dict())
    return ref, ours


def _packed_params(bounds):
    longest = int((bounds[1:] - bounds[:-1]).max())
    return types.SimpleNamespace(
        cu_seqlens_q=bounds, cu_seqlens_q_padded=bounds, max_seqlen_q=longest, qkv_format="thd"
    )


def test_qsa_selection_with_images_matches_hf():
    from transformers.masking_utils import build_selection_mask

    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.modules import (
        _qsa_token_mask,
    )

    ref, ours = _indexers()
    stream, bounds, sequences = _pack()
    torch.manual_seed(1)
    x = torch.randn(len(stream), 1, H)
    selection = ours.select(x, _table(_locate(stream, bounds).positions), _packed_params(bounds))
    rotary = hf.Qwen4ExpTextRotaryEmbedding(_hf_config().text_config)
    for start, sequence, positions, got in zip(
        bounds.tolist(), sequences, _hf_positions(sequences), selection.sequences
    ):
        n = len(sequence)
        own = x[start : start + n].transpose(0, 1)
        counts = torch.arange(n + 1)[None]  # what HF's create_compression_mask builds for one unpadded sequence
        expected = build_selection_mask(ref(own, rotary(own, positions[:, None]), counts), n).reshape(n, n)
        assert got.block_mask is not None
        assert torch.equal(_qsa_token_mask(got.block_mask, 0, got.length, RATIO, "cpu")[:n, :n], expected)


def _indexer_worker(rank, world_size, init_file):
    import torch.distributed as dist

    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        CPLayout,
    )

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        _, indexer = _indexers()
        stream, bounds, _ = _pack(world_size)
        torch.manual_seed(1)
        x = torch.randn(len(stream), 1, H)
        table, packed = _table(_locate(stream, bounds).positions), _packed_params(bounds)
        whole = indexer.select(x, table, packed)
        layout = CPLayout.build(bounds, dist.group.WORLD)
        assert torch.equal(layout.gather_no_grad(stream[layout.positions]), stream)
        local = indexer.select(x[layout.positions], table, packed, layout)
        for a, b, start in zip(whole.sequences, local.sequences, bounds.tolist()):
            rows = layout.positions[b.start : b.start + b.length] - start
            assert torch.equal(b.block_mask, a.block_mask[rows])
    finally:
        dist.destroy_process_group()


def test_qsa_selection_with_images_under_cp(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_indexer_worker, args=(2, str(tmp_path / "init")), nprocs=2)


class _Rotary(nn.Module):
    """megatron-core's RotaryEmbedding as GPTModel calls it; the real forward needs CUDA."""

    def __init__(self):
        super().__init__()
        self.inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2).float() / 16))

    def forward(self, longest, packed_seq=False):
        freqs = torch.outer(torch.arange(longest).float(), self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)[:, None, None, :]


class _TextModel(nn.Module):
    """The parts of GPTModel the hooks touch: its embedding ([rows, 1, hidden] out) and its rotary table."""

    def __init__(self, rows=slice(None)):
        super().__init__()
        self.embedding, self.rotary_pos_emb = _Embedding(rows), _Rotary()

    def forward(self, input_ids, longest):
        return self.embedding(input_ids), self.rotary_pos_emb(longest, packed_seq=True)


class _Embedding(nn.Module):
    def __init__(self, rows):
        super().__init__()
        torch.manual_seed(3)
        self.table, self.rows = nn.Embedding(100, H), rows

    def forward(self, input_ids):
        return self.table(input_ids).transpose(0, 1)[self.rows]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A tiny checkpoint folder with a vision tower, and HF's model of it."""
    from safetensors.torch import save_file

    folder, config = tmp_path_factory.mktemp("model"), _hf_config()
    config.save_pretrained(folder)
    torch.manual_seed(4)
    tower = hf.Qwen4ExpVisionModel._from_config(config.vision_config, attn_implementation="sdpa").eval()
    with torch.no_grad():
        for p in tower.parameters():
            p.normal_(0, 0.1)
    state = {f"model.visual.{name}": tensor.clone() for name, tensor in tower.state_dict().items()}
    names = sorted(state)
    files = {"a.safetensors": names[::2], "b.safetensors": names[1::2]}
    for filename, own in files.items():
        save_file({name: state[name] for name in own}, folder / filename)
    weight_map = {name: filename for filename, own in files.items() for name in own}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return str(folder), tower


def _pixels():
    torch.manual_seed(5)
    return torch.randn(sum(t * h * w for t, h, w in GRIDS), 3 * 2 * 4 * 4)


def _attached(folder, **kwargs):
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.vision import (
        attach_images,
    )

    model = _TextModel(kwargs.pop("rows", slice(None)))
    provider = types.SimpleNamespace(qwen4_hf_path=folder)
    return model, attach_images(model, provider, torch.float32, "cpu", **kwargs)


def test_hooks_place_images_and_leave_text_alone(checkpoint):
    folder, tower = checkpoint
    model, images = _attached(folder)
    stream, bounds, _ = _pack()
    longest = int((bounds[1:] - bounds[:-1]).max())
    plain, plain_table = _TextModel()(stream[None], longest)

    # Before any image, and after one, a text batch is what the text model gives.
    for warm in (False, True):
        if warm:
            images.set(stream[None], bounds, _pixels(), torch.tensor(GRIDS))
        for grid in (None, torch.empty(0, 3, dtype=torch.long)):
            images.set(stream[None], bounds, None, grid)
            embedded, table = model(stream[None], longest)
            assert torch.equal(embedded, plain) and torch.equal(table, plain_table)

    images.set(stream[None], bounds, _pixels(), torch.tensor(GRIDS))
    embedded, table = model(stream[None], longest)
    found = _locate(stream, bounds)
    features = tower(_pixels(), grid_thw=torch.tensor(GRIDS)).pooler_output
    expected = plain[:, 0].masked_scatter(found.is_image[:, None], features)
    torch.testing.assert_close(embedded[:, 0], expected)
    assert torch.equal(table, _table(found.positions)) and table.shape[0] == len(stream) > longest


@pytest.mark.parametrize("cp_rank", [0, 1])
@pytest.mark.parametrize("sp_rank", [0, 1])
def test_images_under_cp_and_sequence_parallelism(checkpoint, cp_rank, sp_rank):
    """Every rank embeds its own rows only, and they get the features of the whole stream's images."""
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
        cp_global_positions,
    )

    folder, _ = checkpoint
    stream, bounds, _ = _pack(2)
    whole, images = _attached(folder)
    images.set(stream[None], bounds, _pixels(), torch.tensor(GRIDS))
    expected, _ = whole(stream[None], 8)

    positions = cp_global_positions(bounds, cp_rank, 2)
    n = len(positions) // 2
    rows = slice(sp_rank * n, (sp_rank + 1) * n)
    group = types.SimpleNamespace(size=lambda: 2, rank=lambda: sp_rank)
    layout = types.SimpleNamespace(positions=positions, gather_no_grad=lambda local: stream)
    model, images = _attached(folder, rows=rows, sp_group=group)
    images.set(stream[positions][None], bounds, _pixels(), torch.tensor(GRIDS), layout)
    got, _ = model(stream[positions][None], 8)
    torch.testing.assert_close(got, expected[positions[rows]])


def test_tower_is_frozen_and_not_part_of_the_model(checkpoint):
    folder, _ = checkpoint
    model, images = _attached(folder)
    assert set(model.state_dict()) == set(_TextModel().state_dict())
    assert len(list(model.parameters())) == 1
    assert not any(p.requires_grad for p in images.tower.parameters())
    from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.vision import (
        load_vision_tower,
    )

    half = load_vision_tower(folder, torch.bfloat16, "cpu")
    assert half.dtype == torch.bfloat16
    assert all(b.dtype == torch.float32 for name, b in half.named_buffers() if "inv_freq" in name)


def test_gradient_reaches_the_text_embedding_only(checkpoint):
    folder, _ = checkpoint
    model, images = _attached(folder)
    stream, bounds, _ = _pack()
    images.set(stream[None], bounds, _pixels(), torch.tensor(GRIDS))
    embedded, _ = model(stream[None], 8)
    embedded.sum().backward()
    grad = model.embedding.table.weight.grad
    assert grad[1].abs().sum() > 0
    # The model's own two placeholders keep their embedding; the images' do not use it.
    assert torch.equal(grad[IMAGE], torch.full((H,), 2.0))
