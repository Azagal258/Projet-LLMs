import gc
from pathlib import Path

import torch
import yaml

from src.extract_embeddings import extract_embeddings
from src.load_models import get_model_info, load_model


def load_config(path: str = "config.yaml") -> dict:
    """Lit le config.yaml et le charge en mémoire"""
    # Trouve la root du projet
    config_path = Path(__file__).resolve().parent / path

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_sentences(path: str = "data/wikipedia-sentences.txt") -> list[str]:
    """Charge les phrases du corpus en mémoire, une phrase par ligne"""
    # Trouve la root du projet
    file_path = Path(__file__).resolve().parent / path

    # Ouvre tout SANS les newlines
    with file_path.open(encoding="utf-8") as file:
        return file.read().splitlines()


def main():
    config = load_config()
    sentences = load_sentences()

    for name, model_id in config["models"].items():
        # Pour savoir ce qu'on lance comme modèle
        print(f"\n{'=' * 50}")
        print(f"Exécution : {name} ({model_id})")

        tokenizer, model = load_model(
            model_id=model_id,
            device=config["runtime"]["device"],
        )

        print("Architecture :", get_model_info(model))

        # Valeurs de test pour le tokeniseur
        inputs = tokenizer(
            "Les représentations contextuelles sont intéressantes.",
            return_tensors="pt",
        )

        # Y'a de la magie noire la dedans, mais ça marche donc j'y toucherais pas
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)

        print("Nombre de couches + 1 :", len(outputs.hidden_states))
        print("Géometrie du plongement :", outputs.hidden_states[0].shape)
        print("Géometrie de sortie :", outputs.hidden_states[-1].shape)

        # Actual science happening here!
        metadata_path = extract_embeddings(
            sentences=sentences,
            tokenizer=tokenizer,
            model=model,
            output_dir=Path("results/embeddings") / name,
            batch_size=4,
            model_id=model_id,
        )

        print(f"Métadonnées sauvegardées : {metadata_path}")

        # Désolé Sam Altman, ma RAM restera inutilisée ^-^)
        del outputs, inputs, model, tokenizer
        gc.collect()

        # Purge la VRAM aussi
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    # print(load_sentences())
    main()
