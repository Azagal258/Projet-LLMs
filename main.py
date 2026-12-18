import gc
from pathlib import Path

import torch
import yaml

from src.load_models import get_model_info, load_model


def load_config(path: str = "config.yaml") -> dict:
    config_path = Path(__file__).resolve().parent / path

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    config = load_config()

    for name, model_id in config["models"].items():
        print(f"\n{'=' * 50}")
        print(f"Testing: {name} ({model_id})")

        tokenizer, model = load_model(
            model_id=model_id,
            device=config["runtime"]["device"],
        )

        print("Architecture :", get_model_info(model))

        inputs = tokenizer(
            "Les représentations contextuelles sont intéressantes.",
            return_tensors="pt",
        )

        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        model_inputs = inputs.copy()

        with torch.inference_mode():
            outputs = model(**model_inputs)

        print("Hidden states :", len(outputs.hidden_states))
        print("Embedding shape :", outputs.hidden_states[0].shape)
        print("Last layer shape :", outputs.hidden_states[-1].shape)

        del outputs, inputs, model, tokenizer
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
