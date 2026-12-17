
import os
import gradio as gr
from transformers import pipeline

MODEL_NAME = "openai/clip-vit-base-patch32"

print("Loading PetCare AI Cat Image Validator on CPU...")

# Load CLIP model using CPU
classifier = pipeline(
    "zero-shot-image-classification",
    model=MODEL_NAME,
    device=-1
)

print("Cat Image Validator loaded successfully!")

labels = [
    "a photo of a cat",
    "a close-up photo of cat fur or cat skin",
    "a photo of a human person",
    "a selfie or portrait of a human",
    "a close-up photo of human skin",
    "a photo of a dog",
    "a photo of another animal",
    "a photo of an object or scenery"
]


def validate_cat_image(image):

    if image is None:
        return {
            "valid": False,
            "message": "Please upload an image."
        }

    results = classifier(
        image,
        candidate_labels=labels
    )

    scores = {
        item["label"]: item["score"]
        for item in results
    }

    cat_score = (
        scores.get("a photo of a cat", 0)
        + scores.get(
            "a close-up photo of cat fur or cat skin", 0
        )
    )

    other_scores = [
        score
        for label, score in scores.items()
        if label not in [
            "a photo of a cat",
            "a close-up photo of cat fur or cat skin"
        ]
    ]

    strongest_other = max(other_scores, default=0)

    is_cat = (
        cat_score >= 0.50
        and cat_score >= strongest_other * 1.5
    )

    if is_cat:
        return {
            "valid": True,
            "message": "Cat image accepted.",
            "cat_score": round(cat_score * 100, 2)
        }

    return {
        "valid": False,
        "message": (
            "This image does not appear to be a cat. "
            "Please upload a valid cat image to continue."
        ),
        "cat_score": round(cat_score * 100, 2)
    }


demo = gr.Interface(
    fn=validate_cat_image,
    inputs=gr.Image(
        type="pil",
        label="Upload Cat Image"
    ),
    outputs=gr.JSON(label="Validation Result"),
    title="PetCare AI - Cat Image Validator",
    description=(
        "Checks whether an uploaded image appears "
        "to contain a cat."
    ),
    api_name="validate_cat_image"
)

demo.queue()

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "10000"))
)
