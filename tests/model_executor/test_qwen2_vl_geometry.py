# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from vllm.model_executor.models.qwen2_vl import Qwen2VLForConditionalGeneration

MODEL_CLASSES = [Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration]
MODALITIES = ["image", "video"]


class FakeVisual:
    spatial_merge_size = 2
    dtype = torch.float32

    def __init__(self, output_rows: int) -> None:
        self.called = False
        self.metadata_called = False
        self.output_rows = output_rows

    def __call__(self, pixel_values: torch.Tensor, grid_thw: Any) -> torch.Tensor:
        self.called = True
        return torch.zeros((self.output_rows, 8), dtype=self.dtype)

    def prepare_encoder_metadata(self, *args: object, **kwargs: object) -> dict:
        self.metadata_called = True
        return {}


def _build_model(output_rows: int = 0) -> SimpleNamespace:
    model = SimpleNamespace(
        visual=FakeVisual(output_rows),
        use_data_parallel=False,
        input_norm=lambda tensor, dtype: tensor.to(dtype),
    )
    model.get_input_modality = lambda mm_kwargs: (
        "image" if "image_grid_thw" in mm_kwargs else "video"
    )
    model._get_grid_thw_by_modality = lambda mm_kwargs: mm_kwargs[
        f"{model.get_input_modality(mm_kwargs)}_grid_thw"
    ].tolist()
    model._get_pixel_values_by_modality = lambda mm_kwargs: mm_kwargs[
        "pixel_values"
        if model.get_input_modality(mm_kwargs) == "image"
        else "pixel_values_videos"
    ]
    return model


def _build_input(
    modality: str,
    input_type: str,
    grid_thw: list[list[int]],
    row_count: int,
) -> dict[str, object]:
    grid_key = f"{modality}_grid_thw"
    tensor_key = (
        f"{modality}_embeds"
        if input_type.endswith("embeds")
        else "pixel_values"
        if modality == "image"
        else "pixel_values_videos"
    )
    return {
        "type": input_type,
        tensor_key: torch.zeros((row_count, 8)),
        grid_key: torch.tensor(grid_thw),
    }


def _process_input(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
    model: SimpleNamespace,
    mm_input: dict[str, object],
) -> tuple[torch.Tensor, ...]:
    if modality == "image":
        return model_cls._process_image_input(model, mm_input)  # type: ignore[arg-type]
    return model_cls._process_video_input(model, mm_input)  # type: ignore[arg-type]


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_rejects_mismatched_pixel_rows_before_vision_encoder(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
) -> None:
    model = _build_model()
    input_type = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_input = _build_input(modality, input_type, [[1, 4, 4]], row_count=15)

    with pytest.raises(ValueError, match="pixel rows"):
        _process_input(model_cls, modality, model, mm_input)

    assert not model.visual.called


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_rejects_mismatched_embedding_rows(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
) -> None:
    model = _build_model()
    mm_input = _build_input(modality, f"{modality}_embeds", [[1, 4, 4]], row_count=3)

    with pytest.raises(ValueError, match="embedding rows"):
        _process_input(model_cls, modality, model, mm_input)


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
@pytest.mark.parametrize("modality", MODALITIES)
@pytest.mark.parametrize("grid_thw", [[[1, 0, 4]], [[1, -2, 4]]])
def test_rejects_non_positive_grid_dimensions(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
    grid_thw: list[list[int]],
) -> None:
    model = _build_model()
    input_type = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_input = _build_input(modality, input_type, grid_thw, row_count=0)

    with pytest.raises(ValueError, match="positive dimensions"):
        _process_input(model_cls, modality, model, mm_input)

    assert not model.visual.called


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_rejects_spatial_dimensions_not_divisible_by_merge_size(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
) -> None:
    model = _build_model()
    input_type = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_input = _build_input(modality, input_type, [[1, 3, 4]], row_count=12)

    with pytest.raises(ValueError, match="divisible"):
        _process_input(model_cls, modality, model, mm_input)

    assert not model.visual.called


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_accepts_consistent_geometry(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
    modality: str,
) -> None:
    model = _build_model(output_rows=8)
    input_type = "pixel_values" if modality == "image" else "pixel_values_videos"
    mm_input = _build_input(modality, input_type, [[1, 4, 4], [2, 2, 4]], row_count=32)

    embeddings = _process_input(model_cls, modality, model, mm_input)

    assert model.visual.called
    assert [embedding.shape[0] for embedding in embeddings] == [4, 4]


@pytest.mark.parametrize("model_cls", MODEL_CLASSES)
def test_rejects_invalid_cudagraph_replay_geometry_before_metadata(
    model_cls: type[Qwen2VLForConditionalGeneration]
    | type[Qwen2_5_VLForConditionalGeneration],
) -> None:
    model = _build_model()
    mm_kwargs = {
        "pixel_values": torch.zeros((15, 8)),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }

    with pytest.raises(ValueError, match="pixel rows"):
        model_cls.prepare_encoder_cudagraph_replay_buffers(
            model,
            mm_kwargs,
            max_batch_size=1,
            max_frames_per_batch=1,
        )

    assert not model.visual.metadata_called
