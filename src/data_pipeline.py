
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_DIR = DATA_DIR / "seg_train" / "seg_train"
TEST_DIR = DATA_DIR / "seg_test" / "seg_test"

IMAGE_SIZE = 224
BATCH_SIZE = 32
VALIDATION_SIZE = 0.20
RANDOM_SEED = 42

NUM_WORKERS = 0  # Safe default for Windows


# ==========================================
# 2. Image Transformations
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


evaluation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. Dataset Loading
# ==========================================

def create_dataloaders():

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Training folder not found: {TRAIN_DIR}")

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"Testing folder not found: {TEST_DIR}")

    # Separate datasets allow different transforms
    train_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=train_transform
    )

    evaluation_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=evaluation_transform
    )

    # Check that training and testing classes match
    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and testing classes do not match!")

    # Stratified split
    indices = list(range(len(train_dataset)))
    labels = train_dataset.targets

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    # Create subsets
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(evaluation_dataset, val_indices)

    # Create DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes
    )


# ==========================================
# 4. Pipeline Testing
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("SceneVision AI - Data Pipeline")
    print("=" * 50)

    train_loader, val_loader, test_loader, classes = (
        create_dataloaders()
    )

    print("\nClasses:", classes)
    print("Number of Classes:", len(classes))

    print("\nDataset Statistics:")
    print("Training Images:", len(train_loader.dataset))
    print("Validation Images:", len(val_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))

    # Load one batch
    images, labels = next(iter(train_loader))

    print("\nBatch Information:")
    print("Image Shape:", images.shape)
    print("Label Shape:", labels.shape)
    print("Image Data Type:", images.dtype)

    print("\nGPU:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "CPU")

    print("\nPipeline Status: SUCCESS")
    print("=" * 50)
