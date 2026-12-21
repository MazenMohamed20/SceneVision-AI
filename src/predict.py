
import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path

from model import create_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = create_model(num_classes=len(classes))

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    return model, classes


def predict_image(image_path):

    model, classes = load_model()

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, dim=1)

    predicted_class = classes[predicted.item()]

    confidence_score = confidence.item() * 100

    print("\nSceneVision AI Prediction")
    print("-" * 35)

    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence_score:.2f}%")

    print("\nAll Class Probabilities:")

    for index, class_name in enumerate(classes):

        probability = probabilities[0][index].item() * 100

        print(f"{class_name}: {probability:.2f}%")

    return predicted_class, confidence_score


if __name__ == "__main__":

    image_path = input("Enter image path: ").strip().strip('"')

    predict_image(image_path)
