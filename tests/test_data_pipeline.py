"""Tests for src/data_pipeline.py against a throwaway image tree.

Intel's scene dataset is about 25,000 images and is not in the repository, so
these tests build a few tiny PNGs in three classes and point the module at
them. They check the split, the transform shape and the class-mismatch guard.
"""

import pytest
from PIL import Image

import data_pipeline as pipeline


def make_tree(root, classes, per_class=4, size=(32, 32)):
    for name in classes:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            Image.new("RGB", size, (index * 20, 90, 120)).save(
                folder / f"{name}_{index}.png"
            )


@pytest.fixture
def dataset_dirs(tmp_path, monkeypatch):
    train_root = tmp_path / "seg_train" / "seg_train"
    test_root = tmp_path / "seg_test" / "seg_test"
    classes = ["buildings", "forest", "street"]
    make_tree(train_root, classes)
    make_tree(test_root, classes, per_class=2)
    monkeypatch.setattr(pipeline, "TRAIN_DIR", train_root)
    monkeypatch.setattr(pipeline, "TEST_DIR", test_root)
    return classes


def test_split_keeps_every_training_image(dataset_dirs):
    train_loader, val_loader, test_loader, classes = pipeline.create_dataloaders()

    assert classes == dataset_dirs
    assert len(train_loader.dataset) + len(val_loader.dataset) == 12
    assert len(test_loader.dataset) == 6


def test_batches_are_normalised_224px_tensors(dataset_dirs):
    train_loader, _, _, _ = pipeline.create_dataloaders()
    images, labels = next(iter(train_loader))

    assert images.shape[1:] == (3, 224, 224)
    assert images.dtype.is_floating_point
    assert labels.max() < len(dataset_dirs)


def test_mismatched_class_folders_are_rejected(tmp_path, monkeypatch, dataset_dirs):
    test_root = tmp_path / "other_test"
    make_tree(test_root, ["buildings", "forest", "mountain"], per_class=2)
    monkeypatch.setattr(pipeline, "TEST_DIR", test_root)

    with pytest.raises(ValueError):
        pipeline.create_dataloaders()


def test_missing_folder_raises_a_readable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "TRAIN_DIR", tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError):
        pipeline.create_dataloaders()
