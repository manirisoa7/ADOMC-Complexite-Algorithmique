import numpy as np
import time

def topsis(matrix, weights, impacts):
    """
    TOPSIS - Technique for Order of Preference by Similarity to Ideal Solution
    
    Params:
        matrix  : np.array (n x m) — n alternatives, m critères
        weights : liste de m poids (somme = 1)
        impacts : liste de '+' ou '-' pour chaque critère
    
    Returns:
        scores      : liste des scores finaux (indice de proximité)
        classement  : indices des alternatives triées (meilleure en premier)
        temps       : temps d'exécution en secondes
        etapes      : dictionnaire des matrices intermédiaires
    """
    debut = time.perf_counter()

    n, m = matrix.shape
    weights = np.array(weights)

    # Étape 1 : Normalisation
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    norms[norms == 0] = 1e-10
    matrice_normalisee = matrix / norms

    # Étape 2 : Pondération
    matrice_ponderee = matrice_normalisee * weights

    # Étape 3 : Solution idéale positive (A+) et négative (A-)
    ideal_pos = np.zeros(m)
    ideal_neg = np.zeros(m)
    for j in range(m):
        col = matrice_ponderee[:, j]
        if impacts[j] == '+':
            ideal_pos[j] = col.max()
            ideal_neg[j] = col.min()
        else:
            ideal_pos[j] = col.min()
            ideal_neg[j] = col.max()

    # Étape 4 : Distances euclidiennes
    dist_pos = np.sqrt(((matrice_ponderee - ideal_pos) ** 2).sum(axis=1))
    dist_neg = np.sqrt(((matrice_ponderee - ideal_neg) ** 2).sum(axis=1))

    # Étape 5 : Score de proximité
    denominateur = dist_pos + dist_neg
    denominateur[denominateur == 0] = 1e-10
    scores = dist_neg / denominateur

    # Classement (meilleur score = rang 1)
    classement = np.argsort(scores)[::-1]

    temps = time.perf_counter() - debut

    etapes = {
        "matrice_normalisee": matrice_normalisee,
        "matrice_ponderee": matrice_ponderee,
        "ideal_pos": ideal_pos,
        "ideal_neg": ideal_neg,
        "dist_pos": dist_pos,
        "dist_neg": dist_neg,
    }

    return scores, classement, temps, etapes


def complexite_theorique(n, m):
    """Retourne le nombre d'opérations théoriques de TOPSIS : O(n*m)"""
    return n * m
