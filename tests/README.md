# Tests

These tests check the parts of the project that do not need the dataset or a
trained model: the model builder, the checkpoint contract, the prediction path
and the data pipeline. They run in a few seconds on a CPU.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pytest pillow scikit-learn
python -m pytest tests -q
```

The CI workflow (`.github/workflows/tests.yml`) runs the same command on every
push and pull request.

## What each file covers

| File | What it pins |
| --- | --- |
| `test_model.py` | `create_model(num_classes)` gives a classifier with that many outputs, the feature layers stay frozen, the classifier head stays trainable, and a 224x224 batch comes back as one score per class. |
| `test_predict.py` | `load_model()` reads the classes from the checkpoint and is not re-run per image; `predict_image()` returns a class name and a confidence between 0 and 100; a missing checkpoint raises. It builds its own random checkpoint, so the real model is not needed. |
| `test_data_pipeline.py` | The stratified split keeps every training image, batches come back as normalised 224px tensors, mismatched class folders are rejected, and a missing data folder raises a readable error. It builds a small throwaway image tree instead of using Intel's scene dataset. |

## What a red run means

A red run means a change broke behaviour these tests pin down, not that the
model got less accurate:

- the classifier head no longer matches the number of classes in a checkpoint,
- a checkpoint saved by `train.py` can no longer be loaded by `predict.py` or
  `app.py`, because the keys or the class list changed,
- the data pipeline stopped producing 224px normalised tensors, or started
  accepting mismatched class folders.

Fix the code or update the tests deliberately. Do not merge a red run to get it
out of the way.

Accuracy is not tested here. `evaluate.py` prints it after training and writes
`outputs/classification_report.txt`; the 88.37% figure in the README comes from
that file, and a change in that number is a training result, not a test failure.

These tests never download ImageNet weights (the model builder is called with
`weights=None`) and never read `data/`, so they stay fast and offline.
