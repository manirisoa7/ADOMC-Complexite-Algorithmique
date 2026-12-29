"""
NSGA-II — Non-dominated Sorting Genetic Algorithm II
Complexité : O(n² × m) par génération × G générations = O(G × n² × m)

Référence : Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002).
            A fast and elitist multiobjective genetic algorithm: NSGA-II.
            IEEE Transactions on Evolutionary Computation, 6(2), 182–197.
"""
import numpy as np
import time


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 1 — Tri par non-dominance  O(n² × m)
# ──────────────────────────────────────────────────────────────────────────────

def domine(a: np.ndarray, b: np.ndarray, impacts: list) -> bool:
    """
    Retourne True si la solution 'a' domine 'b'.
    'a' domine 'b' si :
      - a est au moins aussi bonne que b sur TOUS les critères
      - a est strictement meilleure sur AU MOINS un critère
    """
    sign = np.array([1 if imp == '+' else -1 for imp in impacts])
    a_s = a * sign
    b_s = b * sign
    return bool(np.all(a_s >= b_s) and np.any(a_s > b_s))


def tri_non_dominance(population: np.ndarray, impacts: list):
    """
    Trie la population en fronts de Pareto.
    Complexité : O(n² × m)

    Retourne
    --------
    fronts      : list[list[int]]  — indices groupés par front (front 0 = meilleur)
    rang        : np.ndarray (n,)  — rang de chaque individu
    n_domine_par: np.ndarray (n,)  — combien de solutions dominent chaque individu
    """
    n = len(population)
    domine_par  = [[] for _ in range(n)]   # liste des solutions qui dominent i
    domine_qui  = [[] for _ in range(n)]   # liste des solutions que i domine
    n_domine_par = np.zeros(n, dtype=int)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if domine(population[i], population[j], impacts):
                domine_qui[i].append(j)
            elif domine(population[j], population[i], impacts):
                domine_par[i].append(j)
                n_domine_par[i] += 1

    fronts = []
    rang   = np.zeros(n, dtype=int)
    front_courant = [i for i in range(n) if n_domine_par[i] == 0]
    fronts.append(front_courant)

    f = 0
    while fronts[f]:
        suivant = []
        for i in fronts[f]:
            for j in domine_qui[i]:
                n_domine_par[j] -= 1
                if n_domine_par[j] == 0:
                    rang[j] = f + 1
                    suivant.append(j)
        f += 1
        fronts.append(suivant)
        if not suivant:
            break

    return fronts[:-1], rang, n_domine_par


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 2 — Distance de crowding  O(n × m × log n)
# ──────────────────────────────────────────────────────────────────────────────

def distance_crowding(front: list, population: np.ndarray, impacts: list) -> np.ndarray:
    """
    Calcule la distance de crowding pour les individus d'un front.
    Favorise la diversité : un individu isolé reçoit une grande distance.
    """
    l = len(front)
    if l <= 2:
        return np.full(l, np.inf)

    dist = np.zeros(l)
    m    = population.shape[1]

    for k in range(m):
        vals  = population[front, k]
        ordre = np.argsort(vals)
        dist[ordre[0]]  = np.inf
        dist[ordre[-1]] = np.inf
        plage = vals[ordre[-1]] - vals[ordre[0]]
        if plage == 0:
            continue
        for idx in range(1, l - 1):
            dist[ordre[idx]] += (vals[ordre[idx + 1]] - vals[ordre[idx - 1]]) / plage

    return dist


# ──────────────────────────────────────────────────────────────────────────────
# ÉTAPE 3 — Opérateurs génétiques
# ──────────────────────────────────────────────────────────────────────────────

def selection_tournoi(population, rang, crowding, rng, k=2):
    """Sélection par tournoi binaire (rang puis crowding)."""
    n = len(population)
    candidats = rng.choice(n, k, replace=False)
    meilleur  = candidats[0]
    for c in candidats[1:]:
        if rang[c] < rang[meilleur]:
            meilleur = c
        elif rang[c] == rang[meilleur] and crowding[c] > crowding[meilleur]:
            meilleur = c
    return meilleur


def croisement_sbx(parent1, parent2, rng, eta=15, p_cross=0.9):
    """Simulated Binary Crossover (SBX)."""
    if rng.random() > p_cross:
        return parent1.copy(), parent2.copy()
    enfant1, enfant2 = parent1.copy(), parent2.copy()
    for i in range(len(parent1)):
        u = rng.random()
        beta = (2*u)**(1/(eta+1)) if u <= 0.5 else (1/(2*(1-u)))**(1/(eta+1))
        enfant1[i] = 0.5 * ((1+beta)*parent1[i] + (1-beta)*parent2[i])
        enfant2[i] = 0.5 * ((1-beta)*parent1[i] + (1+beta)*parent2[i])
    return enfant1, enfant2


def mutation_polynomiale(individu, rng, eta=20, p_mut=None):
    """Mutation polynomiale."""
    m = len(individu)
    if p_mut is None:
        p_mut = 1.0 / m
    mutant = individu.copy()
    for i in range(m):
        if rng.random() < p_mut:
            u = rng.random()
            delta = (2*u)**(1/(eta+1)) - 1 if u < 0.5 else 1 - (2*(1-u))**(1/(eta+1))
            mutant[i] += delta * (100 - 1)   # plage [1,100]
            mutant[i]  = np.clip(mutant[i], 1, 100)
    return mutant


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHME PRINCIPAL NSGA-II
# ──────────────────────────────────────────────────────────────────────────────

def nsga2(
    matrix:     np.ndarray,
    weights:    list,
    impacts:    list,
    n_gen:      int = 50,
    taille_pop: int = None,
    seed:       int = 42,
):
    """
    NSGA-II appliqué à une matrice de décision ADOMC.

    La population initiale = les n alternatives de la matrice.
    L'algorithme optimise simultanément tous les critères.

    Paramètres
    ----------
    matrix     : np.ndarray (n, m)
    weights    : list[float]          (non utilisés dans NSGA-II pur, mais conservés pour cohérence)
    impacts    : list[str]
    n_gen      : nombre de générations
    taille_pop : taille de la population (défaut = n alternatives)
    seed       : graine aléatoire

    Retourne
    --------
    scores     : np.ndarray (n,)   — rang de Pareto inversé (rang 0 = meilleur → score max)
    classement : np.ndarray (n,)   — indices triés par score décroissant
    temps_ms   : float
    etapes     : dict              — informations pédagogiques
    """
    debut = time.perf_counter()
    rng   = np.random.default_rng(seed)

    n, m = matrix.shape
    pop_size = taille_pop if taille_pop else max(n, 10)

    # Population initiale : les alternatives + individus aléatoires si besoin
    population = matrix.copy().astype(float)
    if pop_size > n:
        extras = rng.uniform(1, 100, (pop_size - n, m))
        population = np.vstack([population, extras])

    historique_fronts = []

    for gen in range(n_gen):  # O(G) générations

        # ── Tri non-dominance  O(n² × m) ────────────────────────────────────
        fronts, rang, _ = tri_non_dominance(population, impacts)

        # ── Distance de crowding  O(n × m × log n) ──────────────────────────
        crowding_global = np.zeros(len(population))
        for front in fronts:
            if len(front) == 0:
                continue
            cd = distance_crowding(front, population, impacts)
            for idx, sol in enumerate(front):
                crowding_global[sol] = cd[idx]

        # ── Génération de la descendance  O(n) ──────────────────────────────
        descendance = []
        while len(descendance) < pop_size:
            p1 = selection_tournoi(population, rang, crowding_global, rng)
            p2 = selection_tournoi(population, rang, crowding_global, rng)
            e1, e2 = croisement_sbx(population[p1], population[p2], rng)
            e1 = mutation_polynomiale(e1, rng)
            e2 = mutation_polynomiale(e2, rng)
            descendance.extend([e1, e2])

        # ── Population combinée  O(n² × m) ──────────────────────────────────
        combinee  = np.vstack([population, descendance[:pop_size]])
        fronts_c, rang_c, _ = tri_non_dominance(combinee, impacts)
        crowding_c = np.zeros(len(combinee))
        for front in fronts_c:
            if len(front) == 0:
                continue
            cd = distance_crowding(front, combinee, impacts)
            for idx, sol in enumerate(front):
                crowding_c[sol] = cd[idx]

        # ── Sélection de la nouvelle génération ─────────────────────────────
        nouvelle_pop_idx = []
        for front in fronts_c:
            if len(nouvelle_pop_idx) + len(front) <= pop_size:
                nouvelle_pop_idx.extend(front)
            else:
                restant = pop_size - len(nouvelle_pop_idx)
                cd_front = crowding_c[front]
                tri_cd   = np.argsort(cd_front)[::-1]
                nouvelle_pop_idx.extend([front[i] for i in tri_cd[:restant]])
                break

        population = combinee[nouvelle_pop_idx]

        if gen % 10 == 0:
            historique_fronts.append(len(fronts_c[0]) if fronts_c else 0)

    # ── Résultat final : on ne garde que les n alternatives d'origine ────────
    # On recalcule le rang sur les n premières solutions (= alternatives originales)
    pop_finale = population[:n]
    fronts_f, rang_f, _ = tri_non_dominance(pop_finale, impacts)

    # Score = rang inversé (rang 0 = meilleur = score le plus élevé)
    rang_max  = rang_f.max() if rang_f.max() > 0 else 1
    scores    = (rang_max - rang_f).astype(float)

    # Bris d'égalité par distance de crowding
    crowding_f = np.zeros(n)
    for front in fronts_f:
        if len(front) == 0:
            continue
        cd = distance_crowding(front, pop_finale, impacts)
        for idx, sol in enumerate(front):
            crowding_f[sol] = cd[idx]

    # Tri final : rang croissant, puis crowding décroissant
    classement = sorted(range(n), key=lambda i: (rang_f[i], -crowding_f[i]))
    classement = np.array(classement)

    temps_ms = (time.perf_counter() - debut) * 1000

    etapes = {
        "Rang de Pareto (final)":       rang_f,
        "Distance de crowding (finale)": crowding_f.round(4),
        "Taille front de Pareto (F0)":  len(fronts_f[0]) if fronts_f else 0,
        "Nombre de générations":        n_gen,
        "Taille population":            pop_size,
        "Historique taille F0 (/10 gén)": historique_fronts,
    }

    return scores, classement, temps_ms, etapes


def ops_theoriques(n: int, m: int, n_gen: int = 50) -> int:
    """
    Nombre d'opérations théoriques NSGA-II ≈ O(G × n² × m).
    Par défaut G=50 générations.
    """
    return n_gen * n * n * m
