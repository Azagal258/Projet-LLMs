"""Métriques sur les plongements (Fosse et al., TALN 2022)."""

import numpy as np


def similarite_cosinus(plongements):
    """Similarités cosinus intra-phrase, équation (1) du papier.

    plongements : tableau (N_s, d), un token de la phrase par ligne,
                  pour une couche k donnée.
    Retourne les N_s * (N_s - 1) / 2 valeurs c_ij avec j > i.
    """
    E = np.asarray(plongements, dtype=float)
    normes = np.linalg.norm(E, axis=1, keepdims=True)
    if np.any(normes == 0):
        raise ValueError("Un plongement nul n'a pas de similarité cosinus.")
    E_unitaire = E / normes
    similarites = E_unitaire @ E_unitaire.T
    i, j = np.triu_indices(E.shape[0], k=1)  # paires j > i
    return similarites[i, j]


def distribution_normalisee(valeurs_singulieres):
    """p_i = sigma_i / somme(sigma)."""
    sigma = np.asarray(valeurs_singulieres, dtype=float)
    total = sigma.sum()
    if total == 0:
        raise ValueError("Rang effectif non défini pour une matrice nulle.")
    return sigma / total


def entropie(p):
    """Entropie de Shannon (logarithme naturel), avec 0 * log(0) = 0."""
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def rang_effectif(W):
    """Rang effectif (Roy & Vetterli, 2007) : exp(H(p)).

    W : matrice (nombre de tokens, d) des plongements d'une couche.
    Le résultat est compris entre 1 et min(nombre de tokens, d).
    """
    sigma = np.linalg.svd(np.asarray(W, dtype=float), compute_uv=False)
    p = distribution_normalisee(sigma)
    return float(np.exp(entropie(p)))
