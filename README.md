![SceneVision AI](docs/banner.png)

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f">
  <img alt="Test accuracy 88.37%" src="https://img.shields.io/badge/test_accuracy-88.37%25-C0451F">
</p>

# SceneVision AI

Six-class scene classifier: an EfficientNet-B0 trained with transfer learning in PyTorch, and a Streamlit app that takes an uploaded photo, names the scene, and shows the confidence behind it.

## What it does

Upload a photo of an outdoor scene. The app classifies it into one of six classes and shows the predicted class, its confidence, the next closest class, and the full probability distribution as a bar chart. `predict.py` does the same thing from the command line.

The six classes: `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`.

## The app

![The app before an image is uploaded](docs/app-empty.png)

`src/app.py` is a front end over the trained checkpoint. It loads `models/best_model.pth`, applies the same resize and normalisation as inference, and shows the class, the confidence, the runner-up and the per-class probabilities. If the checkpoint is missing it says which path it looked in instead of failing silently. The accuracy and F1 figures in the sidebar are constants taken from `outputs/classification_report.txt`, not recomputed at runtime.

## Architecture

![How a prediction is made](docs/architecture.png)

- **Backbone:** `torchvision` EfficientNet-B0 with ImageNet weights. Its features are frozen (`requires_grad = False` on `model.features`).
- **Head:** the original classifier is replaced with a `Linear(1280, 6)`. Only that head trains: 7,686 parameters (1,280 x 6 weights plus 6 biases).
- **Input:** 224x224 RGB with ImageNet normalisation. Training adds `RandomHorizontalFlip(0.5)` and `RandomRotation(10)`; validation, test and inference use resize and normalise only.
- **Split:** the training folder is split 80/20, stratified by class, `random_state=42`. The test folder is touched once, for the final evaluation.
- **Training:** Adam at lr 0.001 over the trainable parameters, cross-entropy loss, 10 epochs, batch size 32.
- **Checkpoint:** after each epoch the model is saved only if validation accuracy improved. `models/best_model.pth` is a dict holding `model_state_dict`, `classes`, `image_size`, `best_accuracy` and `epoch`. The evaluation script, the CLI and the app all read the class names from that checkpoint instead of hard-coding the order.

## Results

From `outputs/classification_report.txt`, the saved run on the 3,000-image test split:

| Class | Precision | Recall | F1 | Test images |
| --- | --- | --- | --- | --- |
| buildings | 0.8983 | 0.8696 | 0.8837 | 437 |
| forest | 0.9768 | 0.9789 | 0.9779 | 474 |
| glacier | 0.8569 | 0.7794 | 0.8163 | 553 |
| mountain | 0.8040 | 0.8362 | 0.8198 | 525 |
| sea | 0.9086 | 0.9157 | 0.9121 | 510 |
| street | 0.8720 | 0.9381 | 0.9038 | 501 |

**Test accuracy 88.37%.** Macro average F1 0.8856, weighted average 0.8832.

![Confusion matrix on the test split](outputs/confusion_matrix.png)

Most of the error sits on the glacier/mountain boundary: 89 glaciers are called mountains and 57 mountains are called glaciers. Glacier is the lowest-recall class at 0.7794 and mountain the lowest-precision at 0.8040. Buildings loses 56 images to street.

These are the numbers the saved run in `outputs/` reports. The run is not reproduced in this repository, because the weights and the dataset are not committed: to get your own figures, train the model and run `evaluate.py`.

## Quick start

**1. The data.** The code expects the Intel Image Classification layout under `data/` at the repository root:

```
data/
  seg_train/seg_train/<class>/  images
  seg_test/seg_test/<class>/    images
```

That is the Intel Image Classification dataset on Kaggle ([puneet6060/intel-image-classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)): around 14,000 training images and 3,000 test images over the same six classes, which matches the 3,000-image test set in the report. Download and unzip it into `data/` so the two folder levels above line up.

**2. Install.**

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

A CUDA build of PyTorch is worth having: training 10 epochs on the CPU is slow. `python src/check_gpu.py` prints the PyTorch version, whether CUDA is available, and the GPU name and memory.

**3. Train**, from `src/`, since the scripts import `model` and `data_pipeline` directly:

```
cd src
python train.py
```

The best checkpoint is written to `models/best_model.pth`. If training has to stop, that file already holds the best epoch so far.

**4. Evaluate:**

```
cd src
python evaluate.py
```

Writes `outputs/classification_report.txt` and `outputs/confusion_matrix.png`, and prints the accuracy, the per-class report and the confusion matrix.

**5. Predict one image:**

```
cd src
python predict.py
```

It asks for an image path and prints the predicted class, the confidence and every class probability.

**6. The app:**

```
cd src
streamlit run app.py
```

Running it from `src/` matters: the app imports `create_model` from `model.py` in the same folder.

## Project structure

```
src/
  app.py             Streamlit front end
  model.py           EfficientNet-B0 with a six-way head
  data_pipeline.py   transforms, ImageFolder loading, stratified 80/20 split, loaders
  train.py           training and validation loops, best-checkpoint saving
  evaluate.py        test metrics, classification report, confusion matrix
  predict.py         single-image command-line prediction
  check_gpu.py       PyTorch and CUDA diagnostics
outputs/
  classification_report.txt   accuracy, per-class report, confusion matrix from the saved run
  confusion_matrix.png        the same matrix as a heatmap
docs/                banner, architecture diagram, app screenshot
requirements.txt
```

`models/best_model.pth` and `data/` are not in the repository. Both are listed in `.gitignore`, so a fresh clone has the code and the saved results but not the weights or the images.

## Limitations

- **Glacier and mountain are the weak pair.** 89 glaciers come out as mountains and 57 mountains as glaciers, which is most of the error in both classes.
- **Buildings and street overlap.** 56 buildings are called streets.
- **Six classes, and only six.** A photo of something else is still forced into one of them, sometimes with high confidence.
- **One label per image.** A street full of buildings gets a single answer.
- **The saved run cannot be reproduced from the repository alone.** The weights and the dataset are not committed; train the model first.
- **The sidebar figures are fixed constants** copied from `outputs/classification_report.txt`, not recomputed from whatever checkpoint is loaded.
- **Training on CPU is slow.** Ten epochs on the GPU is the practical route; inference on CPU is fine.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Mazen Mohamed Fayez.
