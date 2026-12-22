import argparse
import csv
import gc
from pathlib import Path

import torch
import yaml

from src.analysis import analyze_model, save_results
from src.extract_embeddings import extract_embeddings
from src.load_models import get_model_info, load_model
from src.visualize import main as generate_graphs

ROOT_PATH = Path(__file__).resolve().parent
CORPUS_PATH = ROOT_PATH / "data" / "corpus.txt"


def load_config(path: str = "config.yaml") -> dict:
    """Lit le config.yaml et le charge en mémoire"""
    # Trouve la root du projet
    config_path = ROOT_PATH / path

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_sentences(path: Path = CORPUS_PATH) -> list[str]:
    """Charge les phrases du corpus en mémoire, une phrase par ligne"""
    # Trouve la root du projet
    file_path = ROOT_PATH / path

    # Ouvre tout SANS les newlines
    with file_path.open(encoding="utf-8") as file:
        return file.read().splitlines()


def parse_args():
    """Récupère le point de démarrage du pipeline de traitement. Lance tout si vide"""
    parser = argparse.ArgumentParser(description="Run the embedding analysis pipeline.")

    parser.add_argument(
        "--extract",
        action="store_true",
        help="Run embedding extraction for all models.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run embedding analysis for all models.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualizations from analysis results.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # No flags means run the entire pipeline.
    run_all = not (args.extract or args.analyze or args.visualize)

    run_extraction = run_all or args.extract
    run_analysis = run_all or args.analyze
    run_visualization = run_all or args.visualize

    config = load_config()
    sentences = load_sentences() if run_extraction else []

    # ==== PARTIE NUMERO UNO : L'EXTRACTION ====

    if run_extraction:
        for name, model_id in config["models"].items():
            # Pour savoir ce qu'on lance comme modèle
            print(f"\n{'=' * 50}")
            print(f"Extraction : {name} ({model_id})")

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

    # ==== PARTIE NUMERO DOS : LA MAGIE NOIRE ====

    if run_analysis:
        print("\n" + "=" * 60)
        print("PHASE 2 : ANALYSES DES PLONGEMENTS")
        print("=" * 60)

        analysis_dir = ROOT_PATH / "results" / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        for name, model_id in config["models"].items():
            print(f"\n{'=' * 50}")
            print(f"Analyse : {name} ({model_id})")

            model_results_path = analysis_dir / f"{name}.csv"

            if model_results_path.exists():
                print(f"Résultats déjà présents, modèle ignoré : {name}")
                continue

            try:
                results = analyze_model(
                    model_name=name,
                    shard_dir=ROOT_PATH / "results" / "embeddings" / name,
                    corpus_path=CORPUS_PATH,
                )

                save_results(results, model_results_path)

                print(f"Analyse terminée : {len(results)} résultats")
                print(f"Résultats sauvegardés : {model_results_path}")

            # Si ce truc raise, je pleure...
            except Exception:
                print(f"ÉCHEC DE L'ANALYSE : {name}")
                raise

            finally:
                gc.collect()

        # Reconstruction du CSV global à partir des CSV individuels.
        all_results = []

        for name in config["models"]:
            model_results_path = analysis_dir / f"{name}.csv"

            if not model_results_path.exists():
                raise FileNotFoundError(
                    f"Résultats manquants pour {name} : {model_results_path}"
                )

            with model_results_path.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                all_results.extend(reader)

        save_results(
            all_results,
            analysis_dir / "analysis.csv",
        )

        print("\nToutes les analyses sont terminées.")
        print(f"Résultats sauvegardés dans {analysis_dir / 'analysis.csv'}")

    if run_visualization:
        print("\n" + "=" * 60)
        print("PHASE 3 : CRÉATION DES GRAPHIQUES")
        print("=" * 60)

        generate_graphs()


if __name__ == "__main__":
    # print(load_sentences())
    main()
