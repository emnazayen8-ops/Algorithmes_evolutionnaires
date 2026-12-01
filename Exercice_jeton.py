import math
import random

N, K = 5, 10                      # taille de la grille et nombre de jetons (K doit être pair)
NN = N * N


# ----------------------------------------------------------------------------
# 1. TAILLE DE L'ESPACE DE RECHERCHE
#    On choisit k cases parmi n^2  ->  C(n^2, k)
#    n=5, k=10 : C(25,10) = 3 268 760 configurations (faisables ou non)
#    (si on ne fixe pas k : 2^(n^2) = 2^25 = 33 554 432)
# ----------------------------------------------------------------------------
def taille_espace(n=N, k=K):
    return math.comb(n * n, k)


# ----------------------------------------------------------------------------
# 2a. CODAGE : un individu = liste de K numéros de cases DISTINCTS dans [0, n^2[
#     case numéro c  <->  ligne c // n , colonne c % n
#     Le nombre de jetons est donc toujours exactement K (contrainte intégrée au codage).
#     (Codage équivalent : vecteur binaire de n^2 bits contenant exactement K uns.)
# ----------------------------------------------------------------------------
def aleatoire():
    return random.sample(range(NN), K)


# ----------------------------------------------------------------------------
# 2b. FONCTION FITNESS
#     violations = nombre de lignes impaires + nombre de colonnes impaires  (à minimiser, 0 = solution faisable)
#     fitness    = 1 / (1 + violations)                                     (à maximiser, 1 = solution faisable)
# ----------------------------------------------------------------------------
def violations(ind):
    lignes, cols = [0] * N, [0] * N
    for c in ind:
        lignes[c // N] += 1
        cols[c % N] += 1
    return sum(x % 2 for x in lignes) + sum(x % 2 for x in cols)


def fitness(ind):
    return 1.0 / (1.0 + violations(ind))


# ----------------------------------------------------------------------------
# 2c. OPÉRATEURS GÉNÉTIQUES
#   Mutation  : un jeton est déplacé vers une case libre (K reste constant).
#               Avec proba 0.5 on déplace un jeton situé dans une ligne/colonne impaire.
#   Croisement: l'enfant hérite d'un sous-ensemble des jetons du parent 1, complété
#               par des jetons du parent 2 (puis au hasard si besoin) -> toujours K cases distinctes.
# ----------------------------------------------------------------------------
def deplacer_un_jeton(ind):
    enfant = ind[:]
    lignes, cols = [0] * N, [0] * N
    for c in ind:
        lignes[c // N] += 1
        cols[c % N] += 1
    fautifs = [i for i, c in enumerate(ind) if lignes[c // N] % 2 or cols[c % N] % 2]
    i = random.choice(fautifs) if fautifs and random.random() < 0.5 else random.randrange(K)
    libres = [c for c in range(NN) if c not in enfant]
    enfant[i] = random.choice(libres)
    return enfant


def mutation(ind, pm):
    enfant = ind[:]
    for _ in range(K):
        if random.random() < pm:
            enfant = deplacer_un_jeton(enfant)
    return enfant


def croisement(p1, p2):
    nb = random.randint(1, K - 1)
    enfant = random.sample(p1, nb)
    for c in random.sample(p2, K):
        if len(enfant) == K:
            break
        if c not in enfant:
            enfant.append(c)
    while len(enfant) < K:                                   # sécurité
        c = random.randrange(NN)
        if c not in enfant:
            enfant.append(c)
    return enfant


def tournoi(pop, fits, k=3):
    return max(random.sample(range(len(pop)), k), key=lambda i: fits[i])


def algo_genetique(taille=60, generations=200, pc=0.8, pm=0.1):
    pop = [aleatoire() for _ in range(taille)]
    meilleur = min(pop, key=violations)
    hist = []
    for g in range(generations):
        fits = [fitness(x) for x in pop]
        nouvelle = [meilleur[:]]                              # élitisme
        while len(nouvelle) < taille:
            p1, p2 = pop[tournoi(pop, fits)], pop[tournoi(pop, fits)]
            e = croisement(p1, p2) if random.random() < pc else p1[:]
            nouvelle.append(mutation(e, pm))
        pop = nouvelle
        c = min(pop, key=violations)
        if violations(c) < violations(meilleur):
            meilleur = c[:]
        hist.append(violations(meilleur))
        if violations(meilleur) == 0:
            break
    return meilleur, hist


# ----------------------------------------------------------------------------
# Recuit simulé
# ----------------------------------------------------------------------------
def recuit_simule(T0=5.0, alpha=0.99, T_min=0.01, iter_par_palier=30):
    x = aleatoire()
    cx = violations(x)
    meilleur, cb = x[:], cx
    T, hist = T0, []
    while T > T_min and cb > 0:
        for _ in range(iter_par_palier):
            y = deplacer_un_jeton(x)
            cy = violations(y)
            d = cy - cx
            if d <= 0 or random.random() < math.exp(-d / T):
                x, cx = y, cy
                if cx < cb:
                    meilleur, cb = x[:], cx
        hist.append(cb)
        T *= alpha
    return meilleur, hist


# ----------------------------------------------------------------------------
# Recherche tabou 
# ----------------------------------------------------------------------------
def tabou(iterations=300, duree=7):
    x = aleatoire()
    meilleur, cb = x[:], violations(x)
    tabu = {}                                                # case -> itération de fin d'interdiction
    hist = []
    for it in range(iterations):
        meilleur_voisin = None
        libres = [c for c in range(NN) if c not in x]
        for i in range(K):                                   # voisinage complet : K x (n^2-K) déplacements
            for c in libres:
                y = x[:]
                y[i] = c
                v = violations(y)
                if tabu.get(c, -1) >= it and v >= cb:        # tabou sans aspiration
                    continue
                if meilleur_voisin is None or v < meilleur_voisin[0]:
                    meilleur_voisin = (v, i, c, y)
        if meilleur_voisin is None:
            continue
        v, i, c, y = meilleur_voisin
        tabu[x[i]] = it + duree                              # on interdit de revenir sur l'ancienne case
        x = y
        if v < cb:
            meilleur, cb = y[:], v
        hist.append(cb)
        if cb == 0:
            break
    return meilleur, hist


# ----------------------------------------------------------------------------
# PSO 
# ----------------------------------------------------------------------------
def decoder(x):
    return sorted(range(NN), key=lambda i: -x[i])[:K]


def pso(n=40, iterations=200, w_ini=0.9, w_fin=0.4, c1=2.0, c2=2.0, vmax=1.0):
    X = [[random.random() for _ in range(NN)] for _ in range(n)]
    V = [[random.uniform(-vmax, vmax) for _ in range(NN)] for _ in range(n)]
    P = [x[:] for x in X]
    cP = [violations(decoder(x)) for x in X]
    ig = min(range(n), key=lambda i: cP[i])
    G, cG = P[ig][:], cP[ig]
    hist = []
    for t in range(iterations):
        w = w_ini - (w_ini - w_fin) * t / iterations
        for i in range(n):
            for j in range(NN):
                r1, r2 = random.random(), random.random()
                V[i][j] = w * V[i][j] + c1 * r1 * (P[i][j] - X[i][j]) + c2 * r2 * (G[j] - X[i][j])
                V[i][j] = max(-vmax, min(vmax, V[i][j]))
                X[i][j] += V[i][j]
            c = violations(decoder(X[i]))
            if c < cP[i]:
                P[i], cP[i] = X[i][:], c
                if c < cG:
                    G, cG = X[i][:], c
        hist.append(cG)
        if cG == 0:
            break
    return decoder(G), hist


# ----------------------------------------------------------------------------
# ACO 
# ----------------------------------------------------------------------------
def aco(m=30, iterations=100, alpha=1.0, beta=2.0, rho=0.2, Q=5.0):
    tau = [1.0] * NN
    meilleur, cb, hist = None, float("inf"), []
    for t in range(iterations):
        tournee = []
        for _ in range(m):
            choisies = []
            lignes, cols = [0] * N, [0] * N
            libres = list(range(NN))
            for _ in range(K):
                poids = [(tau[c] ** alpha) *
                         ((1 + (lignes[c // N] % 2) + (cols[c % N] % 2)) ** beta) for c in libres]
                r, cum, idx = random.random() * sum(poids), 0.0, len(libres) - 1
                for i, p in enumerate(poids):
                    cum += p
                    if r <= cum:
                        idx = i
                        break
                c = libres.pop(idx)
                choisies.append(c)
                lignes[c // N] += 1
                cols[c % N] += 1
            v = violations(choisies)
            tournee.append((v, choisies))
            if v < cb:
                cb, meilleur = v, choisies[:]
        tau = [(1 - rho) * x for x in tau]                    # évaporation
        for v, ch in tournee:                                 # dépôt
            for c in ch:
                tau[c] += Q / (1 + v)
        hist.append(cb)
        if cb == 0:
            break
    return meilleur, hist


# ----------------------------------------------------------------------------
def afficher(ind):
    s = set(ind)
    for r in range(N):
        ligne = " ".join("●" if r * N + c in s else "·" for c in range(N))
        print("  ", ligne, "  |", sum(1 for c in range(N) if r * N + c in s))
    print("   " + " ".join(str(sum(1 for r in range(N) if r * N + c in s)) for c in range(N)))


if __name__ == "__main__":
    random.seed(3)
    print(f"Espace de recherche : C({NN},{K}) = {taille_espace():,}".replace(",", " "))
    for nom, f in [("Algorithme génétique", algo_genetique), ("Recuit simulé", recuit_simule),
                   ("Recherche tabou", tabou), ("PSO", pso), ("ACO", aco)]:
        sol, hist = f()
        v = violations(sol)
        print(f"\n=== {nom} === violations = {v}  ->  {'solution faisable' if v == 0 else 'non faisable'}"
              f" (jetons : {len(set(sol))}, itérations : {len(hist)})")
        afficher(sol)