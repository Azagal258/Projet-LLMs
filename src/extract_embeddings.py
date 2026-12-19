"""Extraction des représentations contextuelles des modèles Transformers.

Les représentations sont conservées sous deux formes :
- subtoken : un vecteur par sous-token non spécial, ponctuation comprise ;
- word : moyenne des vecteurs des sous-tokens de chaque unité lexicale,
  en excluant les unités constituées uniquement de ponctuation.

L'indice 0 correspond à l'état initial des embeddings.
Les indices 1 à L correspondent aux sorties des couches Transformer.
"""

# T : Ce module est vibe-codé, je comprends ce qu'il fait et comment il le fait
# mais je suis incapable de le reproduire par moi-même.
# Le cahier des charges donné à ChatGPT pour l'écriture du module est strict sur
# les méthodes, le typage et la documentation et correspond plus ou moins à ce que
# je ferais avec plus de temps pour lire la doc en détail.
#
# Le module :
# - Tokenise les phrases.
# - Fait l'inférence sur ces-dernières.
# - Enlève le padding et les ponctuations (pour le pas biaiser les stats).
# - Agrège les token en unité lexicales (sans les unité lexicales)
# - Exporte les unités et les subtokens en .pt, puis les métadonnées

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _is_punctuation(text: str) -> bool:
    """Indique si une chaîne ne contient que des caractères de ponctuation."""
    characters = [char for char in text if not char.isspace()]

    return bool(characters) and all(
        unicodedata.category(char).startswith("P") for char in characters
    )


def _get_flaubert_word_groups(
    sentence: str,
    tokenizer: PreTrainedTokenizerBase,
    input_ids: list[int],
    special_tokens_mask: list[int],
) -> list[list[int]]:
    """Reconstruit les groupes de sous-tokens des unités Moses de FlauBERT.

    La reconstruction est validée en comparant les IDs obtenus unité par
    unité aux IDs de la phrase complète.

    Les indices retournés correspondent aux positions dans input_ids,
    après suppression des tokens spéciaux.
    """
    if not hasattr(tokenizer, "moses_pipeline"):
        raise TypeError(
            "Le tokenizer n'expose pas l'interface Moses attendue par FlauBERT."
        )

    preprocessed = tokenizer.preprocess_text(sentence)
    normalized = tokenizer.moses_pipeline(preprocessed, lang="fr")
    units = tokenizer.moses_tokenize(normalized, lang="fr")

    groups = []
    reconstructed_ids = []

    for unit in units:
        if not unit:
            continue

        pieces = tokenizer._tokenize(unit, bypass_tokenizer=True)
        unit_ids = tokenizer.convert_tokens_to_ids(pieces)

        if isinstance(unit_ids, int):
            unit_ids = [unit_ids]

        reconstructed_ids.extend(unit_ids)

        if _is_punctuation(unit):
            continue

        start = len(reconstructed_ids) - len(unit_ids)
        end = len(reconstructed_ids)

        groups.append(list(range(start, end)))

    content_ids = [
        token_id
        for token_id, is_special in zip(input_ids, special_tokens_mask)
        if not is_special
    ]

    if reconstructed_ids != content_ids:
        raise ValueError(
            "Impossible de garantir l'alignement FlauBERT : "
            "les IDs reconstruits unité par unité diffèrent de ceux "
            "de la phrase complète. Aucune agrégation ne sera effectuée."
        )

    return groups


def _get_fast_word_groups(
    sentence: str,
    encoding: Any,
    batch_index: int,
    special_tokens_mask: list[int],
) -> list[list[int]]:
    """Construit les groupes de sous-tokens à partir des word_ids.

    Les offsets permettent d'exclure les unités uniquement composées
    de ponctuation.
    """
    word_ids = encoding.word_ids(batch_index=batch_index)
    offsets = encoding["offset_mapping"][batch_index].tolist()

    groups_by_word: dict[int, list[int]] = {}
    spans_by_word: dict[int, list[tuple[int, int]]] = {}

    content_position = 0

    for position, (word_id, offset, is_special) in enumerate(
        zip(word_ids, offsets, special_tokens_mask)
    ):
        if is_special or word_id is None:
            continue

        start, end = offset

        groups_by_word.setdefault(word_id, []).append(content_position)
        spans_by_word.setdefault(word_id, []).append((start, end))

        content_position += 1

    groups = []

    for word_id, positions in groups_by_word.items():
        spans = spans_by_word[word_id]

        start = min(span[0] for span in spans)
        end = max(span[1] for span in spans)

        original_unit = sentence[start:end]

        if not _is_punctuation(original_unit):
            groups.append(positions)

    return groups


def _build_word_embeddings(
    subtoken_embeddings: torch.Tensor,
    word_groups: list[list[int]],
) -> torch.Tensor:
    """Moyenne les vecteurs des sous-tokens de chaque unité lexicale.

    Parameters
    ----------
    subtoken_embeddings:
        Tensor de forme (nombre_de_sous_tokens, hidden_size).
    word_groups:
        Indices des sous-tokens appartenant à chaque unité.

    Returns
    -------
    Tensor de forme (nombre_d_unites, hidden_size).
    """
    if not word_groups:
        return subtoken_embeddings.new_empty((0, subtoken_embeddings.shape[-1]))

    return torch.stack(
        [subtoken_embeddings[group].mean(dim=0) for group in word_groups]
    )


def _get_word_groups(
    sentence: str,
    tokenizer: PreTrainedTokenizerBase,
    encoding: Any,
    batch_index: int,
    input_ids: list[int],
    special_tokens_mask: list[int],
) -> list[list[int]]:
    """Sélectionne la stratégie d'alignement adaptée au tokenizer."""
    if tokenizer.is_fast:
        return _get_fast_word_groups(
            sentence=sentence,
            encoding=encoding,
            batch_index=batch_index,
            special_tokens_mask=special_tokens_mask,
        )

    if tokenizer.__class__.__name__ == "FlaubertTokenizer":
        return _get_flaubert_word_groups(
            sentence=sentence,
            tokenizer=tokenizer,
            input_ids=input_ids,
            special_tokens_mask=special_tokens_mask,
        )

    raise NotImplementedError(
        f"Stratégie d'alignement non implémentée pour {tokenizer.__class__.__name__}."
    )


def extract_embeddings(
    sentences: list[str],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    output_dir: Path,
    batch_size: int = 4,
    model_id: str | None = None,
) -> Path:
    """Extrait et sauvegarde les représentations de toutes les couches.

    Chaque batch est sauvegardé dans un fichier distinct afin de limiter
    l'utilisation de la mémoire vive.

    Parameters
    ----------
    sentences:
        Liste des phrases prétraitées.
    tokenizer:
        Tokenizer associé au modèle.
    model:
        Modèle Transformers pré-entraîné.
    output_dir:
        Répertoire de sauvegarde des shards.
    batch_size:
        Nombre de phrases traitées simultanément.
    model_id:
        Identifiant du checkpoint, utilisé dans les métadonnées.

    Returns
    -------
    Chemin du fichier metadata.json.
    """
    if not sentences:
        raise ValueError("Le corpus ne contient aucune phrase.")

    if batch_size <= 0:
        raise ValueError("batch_size doit être strictement positif.")

    if any(
        not isinstance(sentence, str) or not sentence.strip() for sentence in sentences
    ):
        raise ValueError("Le corpus contient une phrase vide ou invalide.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Le répertoire de sortie n'est pas vide : {output_dir}. "
            "Choisissez un autre répertoire pour éviter d'écraser des résultats."
        )

    device = next(model.parameters()).device
    model.eval()

    max_positions = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    num_layers = getattr(
        model.config,
        "num_hidden_layers",
        getattr(model.config, "n_layers", None),
    )

    if num_layers is None:
        raise ValueError("Impossible de déterminer le nombre de couches du modèle.")

    hidden_size = getattr(
        model.config,
        "hidden_size",
        getattr(model.config, "dim", None),
    )

    if hidden_size is None:
        raise ValueError("Impossible de déterminer la dimension des représentations.")

    for batch_start in range(0, len(sentences), batch_size):
        batch_sentences = sentences[batch_start : batch_start + batch_size]

        # Les offsets sont nécessaires pour les tokenizers rapides.
        tokenizer_kwargs = {
            "padding": True,
            "return_tensors": "pt",
            "return_special_tokens_mask": True,
            "truncation": False,
        }

        if tokenizer.is_fast:
            tokenizer_kwargs["return_offsets_mapping"] = True

        encoding = tokenizer(batch_sentences, **tokenizer_kwargs)

        input_ids_batch = encoding["input_ids"]
        attention_mask_batch = encoding["attention_mask"]
        special_mask_batch = encoding["special_tokens_mask"]

        # Aucun tronquage silencieux : une phrase trop longue est refusée.
        if max_positions is not None:
            for index, mask in enumerate(attention_mask_batch):
                sequence_length = int(mask.sum().item())

                if sequence_length > max_positions:
                    raise ValueError(
                        f"Phrase {batch_start + index} trop longue : "
                        f"{sequence_length} tokens pour une limite "
                        f"de {max_positions}."
                    )

        model_inputs = {
            key: value.to(device)
            for key, value in encoding.items()
            if key in tokenizer.model_input_names
        }

        with torch.inference_mode():
            outputs = model(
                **model_inputs,
                output_hidden_states=True,
                return_dict=True,
            )

        if outputs.hidden_states is None:
            raise RuntimeError("Le modèle n'a pas retourné ses états cachés.")

        if len(outputs.hidden_states) != num_layers + 1:
            raise RuntimeError(
                f"Nombre d'états cachés inattendu : "
                f"{len(outputs.hidden_states)} au lieu de {num_layers + 1}."
            )

        # Les sorties sont transférées sur CPU avant leur stockage.
        subtoken_by_layer: dict[int, list[torch.Tensor]] = {
            layer: [] for layer in range(num_layers + 1)
        }
        word_by_layer: dict[int, list[torch.Tensor]] = {
            layer: [] for layer in range(num_layers + 1)
        }

        for batch_index, sentence in enumerate(batch_sentences):
            attention_mask = attention_mask_batch[batch_index].bool()
            special_mask = special_mask_batch[batch_index].bool()

            input_ids = input_ids_batch[batch_index].tolist()
            special_tokens_mask = special_mask_batch[batch_index].tolist()

            # Tokens conservés : ni padding, ni tokens spéciaux.
            keep_mask = attention_mask & ~special_mask

            word_groups = _get_word_groups(
                sentence=sentence,
                tokenizer=tokenizer,
                encoding=encoding,
                batch_index=batch_index,
                input_ids=input_ids,
                special_tokens_mask=special_tokens_mask,
            )

            for layer_index, hidden_state in enumerate(outputs.hidden_states):
                subtoken_embeddings = (
                    hidden_state[batch_index][keep_mask.to(device)].detach().cpu()
                )

                # Instrumentation possible :
                # print(sentence, subtoken_embeddings.shape)
                # print("Nombre d'unités :", len(word_groups))

                word_embeddings = _build_word_embeddings(
                    subtoken_embeddings,
                    word_groups,
                )

                subtoken_by_layer[layer_index].append(subtoken_embeddings)
                word_by_layer[layer_index].append(word_embeddings)

        shard = {
            "sentence_indices": list(
                range(batch_start, batch_start + len(batch_sentences))
            ),
            "subtoken": subtoken_by_layer,
            "word": word_by_layer,
        }

        shard_path = output_dir / f"batch_{batch_start:05d}.pt"
        torch.save(shard, shard_path)

        print(
            f"Batch {batch_start // batch_size + 1} : "
            f"{len(batch_sentences)} phrases sauvegardées dans {shard_path}"
        )

        del outputs, encoding, model_inputs, shard
        del subtoken_by_layer, word_by_layer

        if device.type == "cuda":
            torch.cuda.empty_cache()

    metadata = {
        "model_id": model_id,
        "model_type": model.config.model_type,
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "num_sentences": len(sentences),
        "batch_size": batch_size,
        "representations": {
            "subtoken": {
                "description": "Tous les sous-tokens non spéciaux, ponctuation incluse.",
            },
            "word": {
                "description": (
                    "Moyenne des sous-tokens par unité lexicale ; "
                    "unités uniquement composées de ponctuation exclues."
                ),
            },
        },
        "layer_indexing": {
            "0": "État initial des embeddings",
            "1_to_L": "Sortie de chaque couche Transformer",
        },
        "storage": "PyTorch tensors, CPU, float32",
    }

    metadata_path = output_dir / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    return metadata_path
