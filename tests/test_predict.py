"""Tests for src/predict.py: loading a checkpoint and reading a prediction.

The checkpoint here is a randomly initialised model saved to a temporary file,
so nothing is downloaded and the real 88.37% model is not needed. What is
checked is the plumbing: classes come from the checkpoint, the confidence is a
percentage, and the model is not reloaded for every image.
"""

import pytest
import torch
from PIL import Image

import model as scene_model
import predict as scene_predict


CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    real_builder = scene_model.models.efficientnet_b0

    def builder(*args, **kwargs):
        kwargs["weights"] = None
        return real_builder(*args, **kwargs)

    monkeypatch.setattr(scene_model.models, "efficientnet_b0", builder)

    net = scene_model.create_model(num_classes=len(CLASSES))
    path = tmp_path / "best_model.pth"
    torch.save(
        {
            "classes": CLASSES,
            "model_state_dict": net.state_dict(),
            "epoch": 1,
        },
        path,
    )
    monkeypatch.setattr(scene_predict, "MODEL_PATH", path)
    scene_predict.load_model.cache_clear()
    yield path
    scene_predict.load_model.cache_clear()


def test_classes_come_from_the_checkpoint(checkpoint):
    _, classes = scene_predict.load_model()
    assert classes == CLASSES


def test_prediction_returns_a_class_name_and_a_percentage(tmp_path, checkpoint):
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (64, 64), (120, 140, 90)).save(image_path)

    predicted, confidence = scene_predict.predict_image(image_path)

    assert predicted in CLASSES
    assert 0.0 <= confidence <= 100.0


def test_model_is_loaded_once_and_reused(checkpoint):
    first, _ = scene_predict.load_model()
    second, _ = scene_predict.load_model()
    assert first is second


def test_missing_checkpoint_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_predict, "MODEL_PATH", tmp_path / "absent.pth")
    scene_predict.load_model.cache_clear()
    with pytest.raises(FileNotFoundError):
        scene_predict.load_model()
    scene_predict.load_model.cache_clear()
