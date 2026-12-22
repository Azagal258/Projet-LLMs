import csv
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np  # idem
import torch
from torch._prims_common import Tensor
from tqdm import tqdm

from src.metrics import *  # temporaire

SUB_CORPUSES = ("short", "medium", "long")
# region typing
Representation = Literal["subtoken", "word"]
REPRESENTATIONS: list[Representation] = ["subtoken", "word"]

LayerEmbedding = dict[int, list[torch.Tensor]]
ShardData = dict[Representation, dict[int, dict[int, torch.Tensor]]]


class ShardPayload(TypedDict):
    sentence_indices: list[int]
    subtoken: LayerEmbedding
    word: LayerEmbedding


Metric = Literal[
    "effective_rank",
    "effective_rank_normalized",
    "variance",
    "cosine",
]

SubcorpusPopulation = Literal["short", "medium", "long", "global"]

PopulationPair = Literal[
    "short-short",
    "short-medium",
    "short-long",
    "medium-medium",
    "medium-long",
    "long-long",
]

Population = SubcorpusPopulation | PopulationPair


class ResultUnit(TypedDict):
    model: str
    layer: int
    representation: Representation
    metric: Metric
    population: SubcorpusPopulation | PopulationPair
    centered: bool
    value: float


# endregion


def get_sentences_subcorpus_group(corpus_path: Path) -> dict[int, SubcorpusPopulation]:
    """Associe la phrase au bon groupe de sous-corpus"""

    section = {}

    with corpus_path.open(encoding="utf-8") as file:
        for index, sentence in enumerate(file):
            word_count = len(sentence.split())

            if 5 <= word_count <= 10:
                section[index] = "short"
            elif 11 <= word_count <= 20:
                section[index] = "medium"
            elif 21 <= word_count <= 40:
                section[index] = "long"
            else:
                raise ValueError(
                    f"Phrase {index} : La phrase fait {word_count} mots. "
                    "C'est hors des limites de l'étude. Revoir le parser."
                )

    return section


def load_data_shard(batchfile_dir: Path) -> ShardData:
    """Charges les shard de données en mémoire.
    Travaille depuis les batchsfiles pour ne pas avoir à recharger les modèles à chaque fois"""

    data: ShardData = {
        representation: defaultdict(dict) for representation in REPRESENTATIONS
    }

    shard_paths = sorted(batchfile_dir.glob("*.pt"))

    if not shard_paths:
        raise FileNotFoundError(f"Aucun batchfile trouvé dans {batchfile_dir}")

    if not shard_paths:
        print("Y'a pas de fichiers dans le path, coupe tout!")
        raise FileNotFoundError

    for shard_path in shard_paths:
        shard_data: ShardPayload = torch.load(
            shard_path, map_location="cpu", weights_only=True
        )

        sentences_indices = shard_data["sentence_indices"]

        # dict_keys(['sentence_indices', 'subtoken', 'word'])
        for representation in REPRESENTATIONS:
            for layer, sentence_embeddings in shard_data[representation].items():
                layer = int(layer)  # just in case

                if len(sentence_embeddings) != len(sentences_indices):
                    raise ValueError(
                        f"{shard_path}: nombre de phrases inégal "
                        f"pour {representation}, couche {layer}."
                    )

                for sentence_index, embedding in zip(
                    sentences_indices, sentence_embeddings
                ):
                    sentence_index = int(sentence_index)

                    if sentence_index in data[representation][layer]:
                        raise ValueError(
                            f"Phrase {sentence_index} présente deux fois "
                            f"dans {representation}, couche {layer}"
                        )

                    out_array = np.array(embedding, dtype=np.float64)

                    if out_array.ndim != 2:
                        raise ValueError(
                            f"Phrase {sentence_index} : matrice de dimension"
                            f" {out_array.ndim}, attendu 2"
                        )

                    if out_array.shape[0] == 0:
                        raise ValueError(f"Phrase {sentence_index} : Aucun plongements")

                    if not np.all(np.isfinite(out_array)):
                        raise ValueError(
                            f"Phrase {sentence_index} : Valeurs non finies"
                        )

                    data[representation][layer][sentence_index] = out_array

    return data


# TODO : faire un validateur, validate_data() pour l'intégrité


def create_embedding_matrix(sentence_embeddings: list[Tensor]) -> np.ndarray:
    """Concatène vericalement les embeddings de plusieurs phrases. Utilisé pour le rang effectif"""
    if not sentence_embeddings:
        raise ValueError("Impossible de construire une matrice vide")

    dimension = {embedding.shape[1] for embedding in sentence_embeddings}

    if len(dimension) != 1:
        raise ValueError("Dimensions des plongements divergentes")

    return np.concatenate(sentence_embeddings, axis=0)


def calculate_variance(
    sentence_embeddings: list[Tensor],
    progress_desc: str = "Variance",
) -> float:
    """Calcule la variance intra-phrase moyenne."""

    if not sentence_embeddings:
        raise ValueError("Aucune phrase à analyser")

    variances = []

    for embedding in tqdm(
        sentence_embeddings,
        desc=progress_desc,
        unit="phrase",
        leave=False,
    ):
        if embedding.shape[0] < 2:
            raise ValueError("Une phrase contient moins de deux vecteurs-token")

        variance = np.var(embedding, axis=0, ddof=0).mean()
        variances.append(float(variance))

    return float(np.mean(variances))


def calculate_effective_rank(
    sentence_embeddings: list[Tensor], centered: bool = False
) -> tuple[float, float]:
    """Self-explanatory"""

    matrix = create_embedding_matrix(sentence_embeddings)

    if centered:
        matrix = matrix - matrix.mean(axis=0, keepdims=True)

    effective_rank = rang_effectif(matrix)
    dimension = matrix.shape[1]

    return effective_rank, effective_rank / dimension


def _get_population_pair(
    groupement_a: SubcorpusPopulation, groupement_b: SubcorpusPopulation
) -> PopulationPair:
    return cast(
        PopulationPair,
        "-".join(
            sorted(
                (groupement_a, groupement_b),
                key=SUB_CORPUSES.index,
            )
        ),
    )


def cosine_analysis(
    sentence_embeddings: dict[int, Tensor],
    subcorpus_groups: dict[int, SubcorpusPopulation],
    centered: bool = False,
) -> dict[Population, float]:

    indices = sorted(sentence_embeddings)

    if len(indices) < 2:
        raise ValueError("Deux phrases sont requises au minimum")

    if centered:
        matrix = create_embedding_matrix(
            [sentence_embeddings[index] for index in indices]
        )

        global_mean = matrix.mean(axis=0)

        embeddings = {
            index: sentence_embeddings[index] - global_mean for index in indices
        }
    else:
        embeddings = sentence_embeddings

    groups: dict[Population, list[float]] = defaultdict(list)

    # "For all possibles pairs in this godforsaken thing"
    pairs = combinations(indices, 2)

    for index_a, index_b in tqdm(
        pairs,
        total=len(indices) * (len(indices) - 1) // 2,
        desc="Paires de phrases",
        unit="paire",
        leave=False,
    ):
        groupement_a = subcorpus_groups[index_a]
        groupement_b = subcorpus_groups[index_b]

        category = _get_population_pair(groupement_a, groupement_b)

        similarity = similarite_cosinus_inter_phrases(
            embeddings[index_a],
            embeddings[index_b],
        )

        groups[category].append(similarity)

    results: dict[Population, float] = {
        category: float(np.mean(scores)) for category, scores in groups.items()
    }

    results["global"] = float(
        np.mean([score for scores in groups.values() for score in scores])
    )

    return results


def analyze_model(
    model_name: str, shard_dir: Path, corpus_path: Path
) -> list[ResultUnit]:
    """Exécute toutes les analyse, par modèle."""

    sentence_groups = get_sentences_subcorpus_group(corpus_path)
    data = load_data_shard(shard_dir)

    results: list[ResultUnit] = []
    first_pass = True

    for representation in REPRESENTATIONS:
        layers = sorted(data[representation].items())

        # Fait une barre de progression pour les couches
        progress = tqdm(layers, desc=f"{model_name} | {representation}", unit="couche")

        for layer, sentence_map in progress:
            progress.set_postfix(layer=layer)

            sorted_sen_map = sorted(sentence_map)

            if first_pass:
                print("\nSTATS CORPUS")

                for subcorp in ("short", "medium", "long"):
                    indices = [
                        index
                        for index in sentence_map
                        if sentence_groups.get(index) == subcorp
                    ]

                    print(f"{subcorp}: {len(indices)} phrases")

                print("Total phrases:", len(sentence_map))
                print("sous-corpus:", set(sentence_groups.values()))
                first_pass = False

            # Calculs de variance : valeur globale + valeur par sous-corpus
            for subcorpus in (*SUB_CORPUSES, "global"):
                selected = [
                    sentence_map[index]
                    for index in sorted_sen_map
                    if subcorpus == "global" or sentence_groups[index] == subcorpus
                ]

                results.append(
                    {
                        "model": model_name,
                        "layer": layer,
                        "representation": representation,
                        "metric": "variance",
                        "population": subcorpus,
                        "centered": False,
                        "value": calculate_variance(
                            selected,
                            progress_desc=f"Variance | {subcorpus}",
                        ),
                    }
                )

            # Calculs de rang effectif : valeur globale + valeur par sous-corpus
            for subcorpus in (*SUB_CORPUSES, "global"):
                selected = [
                    sentence_map[index]
                    for index in sorted_sen_map
                    if subcorpus == "global" or sentence_groups[index] == subcorpus
                ]

                for centered in (False, True):
                    effective_rank, normalized_rank = calculate_effective_rank(
                        selected,
                        centered=centered,
                    )

                    metric_values: tuple[tuple[Metric, float], ...] = (
                        ("effective_rank", effective_rank),
                        ("effective_rank_normalized", normalized_rank),
                    )

                    for metric, value in metric_values:
                        results.append(
                            {
                                "model": model_name,
                                "layer": layer,
                                "representation": representation,
                                "metric": metric,
                                "population": subcorpus,
                                "centered": centered,
                                "value": value,
                            }
                        )

            # Calculs de similarité cosinus : six catégories + résultat global.
            for centered in (False, True):
                cosine_results = cosine_analysis(
                    sentence_map,
                    sentence_groups,
                    centered=centered,
                )

                for subcorpus, value in cosine_results.items():
                    results.append(
                        {
                            "model": model_name,
                            "layer": layer,
                            "representation": representation,
                            "metric": "cosine",
                            "population": subcorpus,
                            "centered": centered,
                            "value": value,
                        }
                    )

    return results


def save_results(
    results: list[ResultUnit],
    output_path: Path,
) -> None:
    """Sauvegarde les résultats sous forme de CSV."""

    if not results:
        raise ValueError("Aucun résultats à sauvegarder")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(results[0])
    temporary_path = output_path.with_suffix(".tmp")

    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
            file.flush()
            os.fsync(file.fileno())

        temporary_path.replace(output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()
