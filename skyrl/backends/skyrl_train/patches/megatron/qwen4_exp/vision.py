"""Images for Qwen4Exp on Megatron: a frozen vision tower in front of the text model.

The text model stays the ``GPTModel`` the text-only path builds, with the same modules, parameters
and checkpoints. ``attach_images`` adds two forward hooks to it, which do nothing on a micro-batch
without images:

- the embedding's output gets the vision tower's features at the image placeholder tokens;
- the rotary table gets one row per token of the packed stream instead of one per position, with
  Qwen's 3-D positions (interleaved mRoPE). megatron-core's packed RoPE reads a table with more rows
  than the longest sequence that way, under context parallelism too, and so does the QSA indexer.

The PLE n-gram embedding needs nothing: as in HF and vLLM it hashes the placeholder ids themselves.

The tower is HF's ``Qwen4Exp`` / ``Qwen4Moe`` vision model, loaded from the checkpoint. It is not a
submodule of the text model, so LoRA, the optimizer, checkpoints, HF export and weight sync never
see it; the inference engine keeps its own, identical one.
"""

import json
import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModel

from skyrl.backends.skyrl_train.patches.megatron.qwen4_exp.context_parallel import (
    CPLayout,
)

VISION_PREFIX = "model.visual."
# Not cuDNN's: see ``modules._masked_attention``.
_SDPA_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@dataclass
class ImageTokens:
    """Where a packed stream's images are and the 3-D positions of all its tokens."""

    positions: Tensor  # [3, T] temporal, height and width positions, from 0 in every sequence
    is_image: Tensor  # [T] bool, the placeholder tokens; their k-th one takes the k-th image feature


def locate_images(
    tokens: Tensor,
    cu_seqlens: Tensor,
    grid_thw: Tensor,
    image_token_id: int,
    vision_start_token_id: int,
    merge_size: int,
) -> ImageTokens:
    """Qwen's 3-D positions (HF ``get_rope_index``) of a packed stream ``tokens`` ([T]).

    ``grid_thw`` ([images, 3]) lists the images in stream order. An image's tokens are a run of
    placeholders right after a vision-start token, as many as its grid has merged patches. Any other
    placeholder is one the model wrote itself: plain text, as for the inference engine, which places
    images by the prompt's own offsets.
    """
    ids, bounds, grids = tokens.tolist(), cu_seqlens.tolist(), grid_thw.tolist()
    positions = torch.empty(3, len(ids), dtype=torch.long)
    is_image = torch.zeros(len(ids), dtype=torch.bool)
    image = 0
    for start, end in zip(bounds[:-1], bounds[1:]):
        positions[:, start:end] = torch.arange(end - start)
        at = start + 1
        while at < end and image < len(grids):
            if ids[at] != image_token_id or ids[at - 1] != vision_start_token_id:
                at += 1
                continue
            t, h, w = grids[image][0], grids[image][1] // merge_size, grids[image][2] // merge_size
            stop = at + t * h * w
            if stop > end or any(token != image_token_id for token in ids[at:stop]):
                at += 1
                continue
            first = int(positions[0, at])
            grid = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing="ij")
            positions[:, at:stop] = torch.stack(grid).reshape(3, -1) + first
            positions[:, stop:end] = torch.arange(end - stop) + first + max(h, w)
            is_image[at:stop] = True
            at, image = stop, image + 1
    if image != len(grids):
        raise ValueError(f"{len(grids)} images for a stream with placeholders for {image}: were the prompts cut?")
    return ImageTokens(positions.to(tokens.device), is_image.to(tokens.device))


def mrope_table(positions: Tensor, inv_freq: Tensor, mrope_section: list[int]) -> Tensor:
    """megatron-core's RoPE angle table ([T, 1, 1, rot]) at 3-D ``positions`` ([3, T]), interleaved
    as HF ``Qwen4ExpTextRotaryEmbedding``."""
    freqs = positions.float().unsqueeze(-1) * inv_freq.float()
    table = freqs[0]
    for dim in (1, 2):
        index = slice(dim, mrope_section[dim] * 3, 3)
        table[..., index] = freqs[dim][..., index]
    return torch.cat((table, table), dim=-1)[:, None, None, :]


def load_vision_tower(hf_path: str, dtype: torch.dtype, device) -> nn.Module:
    """The checkpoint's vision tower, frozen."""

    def local(filename: str) -> str:
        return os.path.join(hf_path, filename) if os.path.isdir(hf_path) else hf_hub_download(hf_path, filename)

    config = AutoConfig.from_pretrained(hf_path).vision_config
    if config.deepstack_visual_indexes:
        raise NotImplementedError("Qwen4Exp on Megatron does not support a vision tower with deepstack features.")
    tower = AutoModel.from_config(config, dtype=dtype, attn_implementation="sdpa")
    with open(local("model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    names = [name for name in weight_map if name.startswith(VISION_PREFIX)]
    state = {}
    for filename in sorted({weight_map[name] for name in names}):
        with safe_open(local(filename), framework="pt") as f:
            for name in names:
                if weight_map[name] == filename:
                    state[name.removeprefix(VISION_PREFIX)] = f.get_tensor(name)
    tower.load_state_dict(state)
    return tower.to(device).requires_grad_(False).eval()  # no cast: its rotary frequencies stay fp32


class Images:
    """The images of the micro-batch in flight; ``attach_images`` hooks it into a text model."""

    def __init__(
        self,
        tower: nn.Module,
        inv_freq: Callable[[], Tensor],
        mrope_section: list[int],
        image_token_id: int,
        vision_start_token_id: int,
        sp_group=None,
    ):
        self.tower, self.inv_freq, self.mrope_section = tower, inv_freq, mrope_section
        self.image_token_id, self.vision_start_token_id = image_token_id, vision_start_token_id
        self.sp_group = sp_group
        self._rows: Optional[Tensor] = None
        self._features: Optional[Tensor] = None
        self._table: Optional[Tensor] = None

    @torch.no_grad()
    def set(
        self,
        tokens: Tensor,
        cu_seqlens: Optional[Tensor],
        pixel_values: Optional[Tensor],
        grid_thw: Optional[Tensor],
        cp_layout: Optional[CPLayout] = None,
    ) -> None:
        """Prepare one micro-batch. ``tokens`` are this rank's ids; every rank gets all the images."""
        self._rows = self._features = self._table = None
        if grid_thw is None or grid_thw.shape[0] == 0:
            return
        if cu_seqlens is None:
            raise NotImplementedError("Qwen4Exp with images needs packed sequences (remove_microbatch_padding=true).")
        tokens = tokens.reshape(-1)
        stream = tokens if cp_layout is None else cp_layout.gather_no_grad(tokens)
        found = locate_images(
            stream,
            cu_seqlens,
            grid_thw,
            self.image_token_id,
            self.vision_start_token_id,
            self.tower.config.spatial_merge_size,
        )
        self._table = mrope_table(found.positions, self.inv_freq().to(stream.device), self.mrope_section)

        # The placeholders among this rank's rows (its CP chunks, then its share of them under SP).
        rows = torch.arange(stream.shape[0], device=stream.device) if cp_layout is None else cp_layout.positions
        if self.sp_group is not None:
            n = rows.shape[0] // self.sp_group.size()
            rows = rows[self.sp_group.rank() * n : (self.sp_group.rank() + 1) * n]
        here = found.is_image[rows]
        feature_of = found.is_image.long().cumsum(0) - 1
        with sdpa_kernel(_SDPA_BACKENDS):
            features = self.tower(pixel_values.to(self.tower.dtype), grid_thw=grid_thw).pooler_output
        self._rows = here.nonzero().flatten()
        self._features = features[feature_of[rows[here]]]

    def embed(self, module: nn.Module, args, output: Tensor) -> Optional[Tensor]:
        """Forward hook of the embedding, whose output is [rows, 1, hidden]."""
        if self._features is None:
            return None
        return output.index_copy(0, self._rows, self._features.unsqueeze(1).to(output.dtype))

    def rotary(self, module: nn.Module, args, output: Tensor) -> Optional[Tensor]:
        """Forward hook of the rotary embedding, whose output is the table."""
        return self._table


def attach_images(model: nn.Module, provider, dtype: torch.dtype, device, sp_group=None) -> Images:
    """Give the text model ``model`` the vision tower of ``provider.qwen4_hf_path``."""
    config = AutoConfig.from_pretrained(provider.qwen4_hf_path)
    images = Images(
        load_vision_tower(provider.qwen4_hf_path, dtype, device),
        lambda: model.rotary_pos_emb.inv_freq,
        list(config.text_config.rope_parameters["mrope_section"]),
        config.image_token_id,
        config.vision_start_token_id,
        sp_group,
    )
    model.embedding.register_forward_hook(images.embed)
    model.rotary_pos_emb.register_forward_hook(images.rotary)
    # Tells SkyRL that this model places images in a packed stream that is already split over CP.
    model.takes_images_in_packed_stream = True
    return images
