"""Private, small ResNet18 region-occlusion diagnostic for source-test images."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import torch

from static_squats.finetune import predict
from static_squats.manifest import CLASSES, OUT, REPORT
from static_squats.rgb import MODELS, SIZE, source_model


def run() -> dict:
    table = pd.read_csv(OUT / "manifest.csv")
    predictions = pd.read_csv(REPORT / "rgb_full_finetuned_predictions.csv")
    images = np.load(OUT / "rgb_full.npy", mmap_mode="r")
    network = source_model()
    network.fc = torch.nn.Linear(512, len(CLASSES))
    network.load_state_dict(torch.load(MODELS / "zenodo_resnet18_full_layer4_finetuned.pt",
                                       map_location="cpu", weights_only=True), strict=True)
    chosen = []
    for label in CLASSES:
        subset = predictions[predictions.source_class == label]
        errors = subset[subset.prediction != subset.source_class]
        chosen.append((errors.iloc[0] if len(errors) else subset.iloc[0]).image_id)
    by_id = {name: i for i, name in enumerate(table.image_id)}
    records, tiles = [], []
    for image_id in chosen:
        row = table.iloc[by_id[image_id]]
        original = np.asarray(images[by_id[image_id]]).copy()
        variants = [original]
        for band in range(3):
            masked = original.copy()
            masked[band * SIZE // 3:(band + 1) * SIZE // 3] = 127
            variants.append(masked)
        batch = np.stack(variants)
        labels, probabilities = predict(network, batch, np.arange(4))
        predicted_class = int(labels[0])
        records.append({"image_id": image_id, "source_class": row.source_class,
                        "original_prediction": CLASSES[predicted_class],
                        "original_confidence": float(probabilities[0, predicted_class]),
                        "predicted_class_probability_after_upper_middle_lower_mask":
                        [float(probabilities[i, predicted_class]) for i in (1, 2, 3)]})
        tiles.extend(variants)
    bgr = [cv2.cvtColor(tile, cv2.COLOR_RGB2BGR) for tile in tiles]
    sheet = np.vstack([np.hstack(bgr[i:i + 4]) for i in range(0, len(bgr), 4)])
    REPORT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(REPORT / "rgb_occlusion.jpg"), sheet)
    result = {"method": "fixed horizontal-third RGB occlusion of three selected test images",
              "limitation": "Masking creates out-of-distribution images; probability changes are not causal proof.",
              "records": records}
    (REPORT / "rgb_occlusion.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
