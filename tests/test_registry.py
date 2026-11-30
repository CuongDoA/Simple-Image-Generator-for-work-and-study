"""Registry strings point at real objects, and every model declares the shared contract attributes. Runs now."""

from __future__ import annotations

import pytest

from gen.common.base import BaseGenerativeModel
from gen.common.registry import MODELS
from tests.conftest import EXPECTED_INTERPOLATION, resolve


@pytest.mark.parametrize("name", sorted(MODELS))
def test_registry_entry_resolves_to_model_build_and_train_step(name: str) -> None:
    spec = MODELS[name]

    model_cls = resolve(spec.model_cls)
    assert issubclass(model_cls, BaseGenerativeModel)
    assert callable(resolve(spec.build))
    assert callable(resolve(spec.train_step))
    assert spec.config.is_file()


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_declares_name_and_interpolation_mode(name: str) -> None:
    model_cls = resolve(MODELS[name].model_cls)

    assert model_cls.name == name
    assert model_cls.interpolation_mode == EXPECTED_INTERPOLATION[name]
    assert model_cls.image_shape == (3, 64, 64)


def test_registry_covers_exactly_the_three_required_models() -> None:
    assert set(MODELS) == {"vae", "dcgan", "ddpm"}
