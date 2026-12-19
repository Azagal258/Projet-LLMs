"""Chargement des modèles Transformers pré-entraînés."""

from typing import Any

import torch
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def get_device(device: str = "auto") -> torch.device:
    """Détermine le périphérique utilisé pour l'inférence.

    Parameters
    ----------
    device: str
        "auto", "cuda" ou "cpu".

    Returns
    -------
    selected_device: torch.device
        Le périphérique PyTorch sélectionné.

    Raises
    ------
        ValueError: Si le périphérique demandé est invalide.
        RuntimeError: Si CUDA est demandé mais indisponible.
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    selected_device = torch.device(device)

    if selected_device.type not in ("cpu", "cuda"):
        raise ValueError(f"Périphérique non supporté : {device}")

    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible.")

    return selected_device


def load_model(
    model_id: str,
    device: str = "auto",
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Charge un modèle Transformer pré-entraîné et son tokenizer.

    Le modèle est placé sur le périphérique sélectionné et configuré
    en mode évaluation, sans fine-tuning.

    Parameters
    ----------
    model_id: str
        Identifiant Hugging Face du modèle.
    device: str, default "auto"
        Périphérique utilisé ("auto", "cuda" ou "cpu").

    Returns
    -------
        Un tuple avec tokenizer et model.
    """
    selected_device = get_device(device)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        output_hidden_states=True,
        torch_dtype=torch.float32,
    )

    model.to(selected_device)
    model.eval()

    return tokenizer, model


def get_model_info(model: PreTrainedModel) -> dict[str, Any]:
    """Récupère les caractéristiques architecturales du modèle."""

    config = model.config

    return {
        "model_type": config.model_type,
        "num_hidden_layers": getattr(
            config, "num_hidden_layers", getattr(config, "n_layers", None)
        ),
        "hidden_size": getattr(config, "hidden_size", getattr(config, "dim", None)),
        "num_attention_heads": getattr(
            config, "num_attention_heads", getattr(config, "n_heads", None)
        ),
        "vocab_size": config.vocab_size,
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
    }
