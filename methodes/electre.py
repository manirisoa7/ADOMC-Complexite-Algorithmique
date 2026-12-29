import numpy as np
import time

def electre(matrix, weights, impacts, seuil_concordance=0.6, seuil_discordance=0.4):
    """
    ELECTRE I — Élimination Et Choix Traduisant la Réalité
    
    Params:
        matrix               : np.array (n x m)
        weights              : liste de m poids
        impacts              : liste de '+' ou '-'
        seuil_concordance    : seuil C (défaut 0.6)
        seuil_discordance    : seuil D (défaut 0.4)
    
    Returns:
        scores      : score net de chaque alternative (surclassements nets)
        classement  : indices triés par score décroissant
        temps       : temps d'exécution
        etapes      : matrices intermédiaires
    """
    debut = time.perf_counter()

    n, m = matrix.shape
    weights = np.array(weights, dtype=float)

    # Normalisation
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    norms[norms == 0] = 1e-10
    mat_norm = matrix / norms

    # Matrice de concordance (n x n) — O(n² x m)
    concordance = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            score_c = 0.0
            for k in range(m):
                if impacts[k] == '+':
                    if mat_norm[i, k] >= mat_norm[j, k]:
                        score_c += weights[k]
                else:
                    if mat_norm[i, k] <= mat_norm[j, k]:
                        score_c += weights[k]
            concordance[i, j] = score_c

    # Matrice de discordance (n x n) — O(n² x m)
    discordance = np.zeros((n, n))
    plage = mat_norm.max(axis=0) - mat_norm.min(axis=0)
    plage[plage == 0] = 1e-10

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diffs = []
            for k in range(m):
                if impacts[k] == '+':
                    diff = mat_norm[j, k] - mat_norm[i, k]
                else:
                    diff = mat_norm[i, k] - mat_norm[j, k]
                diffs.append(diff / plage[k])
            discordance[i, j] = max(diffs) if diffs else 0

    # Matrice de surclassement
    surclassement = (concordance >= seuil_concordance) & (discordance <= seuil_discordance)

    # Score net = nombre de fois qu'une alternative surclasse - est surclassée
    scores = surclassement.sum(axis=1).astype(float) - surclassement.sum(axis=0).astype(float)

    classement = np.argsort(scores)[::-1]

    temps = time.perf_counter() - debut

    etapes = {
        "mat_norm": mat_norm,
        "concordance": concordance,
        "discordance": discordance,
        "surclassement": surclassement.astype(int),
    }

    return scores, classement, temps, etapes


def complexite_theorique(n, m):
    """Retourne le nombre d'opérations théoriques d'ELECTRE : O(n² x m)"""
    return n * n * m
