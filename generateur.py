import numpy as np
import pandas as pd
import time
import math

def generer_matrice(n, m, seed=42):
    """
    Génère une matrice de décision aléatoire.
    
    Params:
        n    : nombre d'alternatives
        m    : nombre de critères
        seed : graine pour la reproductibilité
    
    Returns:
        matrix  : np.array (n x m) avec valeurs entre 1 et 100
        weights : liste de m poids normalisés (somme = 1)
        impacts : liste de '+' ou '-' alternés
        noms_alt: noms des alternatives (A1, A2, ...)
        noms_crit: noms des critères (C1, C2, ...)
    """
    rng = np.random.default_rng(seed)
    
    matrix = rng.uniform(1, 100, size=(n, m)).round(2)
    
    poids_bruts = rng.uniform(1, 10, size=m)
    weights = (poids_bruts / poids_bruts.sum()).round(4).tolist()
    
    impacts = ['+' if i % 2 == 0 else '-' for i in range(m)]
    
    noms_alt  = [f"A{i+1}" for i in range(n)]
    noms_crit = [f"C{j+1}" for j in range(m)]
    
    return matrix, weights, impacts, noms_alt, noms_crit


def vers_dataframe(matrix, noms_alt, noms_crit, weights, impacts):
    """Convertit la matrice numpy en DataFrame pandas lisible."""
    df = pd.DataFrame(matrix, index=noms_alt, columns=noms_crit)
    df.index.name = "Alternative"
    
    row_poids = pd.DataFrame(
        [[f"{w:.3f}" for w in weights]],
        index=["Poids"],
        columns=noms_crit
    )
    row_impact = pd.DataFrame(
        [impacts],
        index=["Impact"],
        columns=noms_crit
    )
    
    return df, row_poids, row_impact


def generer_courbe_complexite(n_values, m_fixe=5):
    """
    Génère les données pour tracer les courbes de complexité théorique.
    
    Params:
        n_values : liste de valeurs de n
        m_fixe   : nombre de critères fixé pour la comparaison
    
    Returns:
        dict avec les opérations théoriques pour chaque méthode
    """
    return {
        "n": n_values,
        "TOPSIS O(n×m)":  [n * m_fixe for n in n_values],
        "ELECTRE O(n²×m)": [n * n * m_fixe for n in n_values],
    }

def benchmark(methode, tailles, m_fixe=5, seed=42, repetitions=3):
    """
    Benchmark temps d'exécution d'une méthode ADOMC.

    Params:
        methode      : fonction à tester (topsis, electre, etc.)
        tailles      : liste des tailles n à tester
        m_fixe       : nombre de critères fixes
        seed         : graine aléatoire
        repetitions  : nombre de répétitions pour moyenne

    Returns:
        dict {n: temps_moyen_ms}
    """
    resultats = {}

    for n in tailles:
        temps_total = 0

        for _ in range(repetitions):
            matrix, weights, impacts, _, _ = generer_matrice(
                n,
                m_fixe,
                seed=seed
            )

            debut = time.perf_counter()

            # exécution méthode
            methode(matrix, weights, impacts)

            fin = time.perf_counter()

            temps_total += (fin - debut) * 1000  # ms

        resultats[n] = temps_total / repetitions

    return resultats


def ops_big_o(n_values, m, G):
    """
    Génère différentes courbes de complexité Big-O.

    Params:
        n_values : liste des valeurs de n
        m        : nombre de critères
        G        : nombre de générations NSGA-II

    Returns:
        dict contenant les courbes
    """

    return {
        "O(1)": [
            1 for n in n_values
        ],

        "O(log n)": [
            math.log2(n) if n > 0 else 0
            for n in n_values
        ],

        "O(n)": [
            n for n in n_values
        ],

        "O(n log n)": [
            n * math.log2(n) if n > 0 else 0
            for n in n_values
        ],

        "O(n²)": [
            n**2 for n in n_values
        ],

        # ADOMC
        "TOPSIS O(n×m)": [
            n * m
            for n in n_values
        ],

        "ELECTRE O(n²×m)": [
            n**2 * m
            for n in n_values
        ],

        "NSGA-II O(G×n²×m)": [
            G * (n**2) * m
            for n in n_values
        ],
    }