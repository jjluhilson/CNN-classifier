"""Classify an image with the best trained Food-101 model."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from experiments.train_resnet50_30_epochs import MyResNet


# Alphabetical class order used by ImageFolder during training.
CLASS_NAMES = """
apple_pie baby_back_ribs baklava beef_carpaccio beef_tartare beet_salad beignets bibimbap
bread_pudding breakfast_burrito bruschetta caesar_salad cannoli caprese_salad carrot_cake ceviche
cheese_plate cheesecake chicken_curry chicken_quesadilla chicken_wings chocolate_cake chocolate_mousse churros
clam_chowder club_sandwich crab_cakes creme_brulee croque_madame cup_cakes deviled_eggs donuts
dumplings edamame eggs_benedict escargots falafel filet_mignon fish_and_chips foie_gras
french_fries french_onion_soup french_toast fried_calamari fried_rice frozen_yogurt garlic_bread gnocchi
greek_salad grilled_cheese_sandwich grilled_salmon guacamole gyoza hamburger hot_and_sour_soup hot_dog
huevos_rancheros hummus ice_cream lasagna lobster_bisque lobster_roll_sandwich macaroni_and_cheese macarons
miso_soup mussels nachos omelette onion_rings oysters pad_thai paella
pancakes panna_cotta peking_duck pho pizza pork_chop poutine prime_rib
pulled_pork_sandwich ramen ravioli red_velvet_cake risotto samosa sashimi scallops
seaweed_salad shrimp_and_grits spaghetti_bolognese spaghetti_carbonara spring_rolls steak strawberry_shortcake sushi
tacos takoyaki tiramisu tuna_tartare waffles
""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to the image to classify.")
    args = parser.parse_args()

    checkpoint = Path(__file__).resolve().parent / "checkpoints" / "resnet50_30_epochs.pt"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    try:
        with Image.open(args.image) as image:
            inputs = transform(image.convert("RGB")).unsqueeze(0)
    except (OSError, ValueError) as error:
        parser.error(f"Could not read image: {error}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MyResNet().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    with torch.inference_mode():
        probabilities = model(inputs.to(device)).softmax(dim=1)
        confidence, index = probabilities[0].max(dim=0)

    label = CLASS_NAMES[index.item()].replace("_", " ")
    print(f"Prediction: {label} ({confidence.item():.1%})")


if __name__ == "__main__":
    main()
