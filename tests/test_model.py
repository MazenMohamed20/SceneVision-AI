"""Tests for src/model.py.

create_model() asks torchvision for ImageNet weights by default, which would
download ~20 MB in CI. The tests swap in the same builder with weights=None so
they stay offline; everything else about the model is the real thing.
"""

import pytest
import torch

import model as scene_model


@pytest.fixture
def no_pretrained_weights(monkeypatch):
    real_builder = scene_model.models.efficientnet_b0

    def builder(*args, **kwargs):
        kwargs["weights"] = None
        return real_builder(*args, **kwargs)

    monkeypatch.setattr(scene_model.models, "efficientnet_b0", builder)


def test_classifier_head_has_the_requested_number_of_classes(no_pretrained_weights):
    net = scene_model.create_model(num_classes=6)
    assert net.classifier[1].out_features == 6


def test_feature_layers_are_frozen_and_the_head_is_trainable(no_pretrained_weights):
    net = scene_model.create_model(num_classes=6)
    assert all(not p.requires_grad for p in net.features.parameters())
    assert all(p.requires_grad for p in net.classifier.parameters())


def test_forward_pass_returns_one_score_per_class(no_pretrained_weights):
    net = scene_model.create_model(num_classes=6)
    net.eval()
    with torch.no_grad():
        scores = net(torch.zeros(2, 3, 224, 224))
    assert scores.shape == (2, 6)


def test_unknown_class_count_is_honoured(no_pretrained_weights):
    net = scene_model.create_model(num_classes=3)
    assert net.classifier[1].out_features == 3
