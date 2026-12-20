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


# T: Je laisse la similarité cosinus intra-phrase, des fois qu'on s'en serve...
def similarite_cosinus_inter_phrases(
    plongements_phrases_1, plongements_phrases_2
) -> float:

    array_A = np.asarray(plongements_phrases_1, dtype=float)
    array_B = np.asarray(plongements_phrases_2, dtype=float)

    # TODO : if not 2D matrices
    # TODO : if not same lenghts

    normes_A = np.linalg.norm(array_A, axis=1, keepdims=True)
    normes_B = np.linalg.norm(array_B, axis=1, keepdims=True)

    if np.any(normes_A == 0) or np.any(normes_B == 0):
        raise ValueError("Un plongement nul n'a pas de similarité cosinus.")

    A_unitaire = array_A / normes_A
    B_unitaire = array_B / normes_B

    similarites = A_unitaire @ B_unitaire.T

    return float(similarites.mean())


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
    """Rang effectif : exp(H(p)).

    W : matrice (nombre de tokens, d) des plongements d'une couche.
    Le résultat est compris entre 1 et min(nombre de tokens, d).
    """
    sigma = np.linalg.svd(np.asarray(W, dtype=float), compute_uv=False)
    p = distribution_normalisee(sigma)
    return float(np.exp(entropie(p)))
