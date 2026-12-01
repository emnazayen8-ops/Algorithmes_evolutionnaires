import math
import random
import itertools

N = 8                                 # nombre de villes (numérotées 1..8)
PENALITE = 100                        # coût ajouté pour chaque arête inexistante ("-" dans le tableau)

# ----------------------------------------------------------------------------
# 0. DONNÉES : arêtes existantes du tableau de l'énoncé (d_ij = d_ji)
#    Les cases "-" n'existent pas : on les pénalise au lieu de les interdire.
# ----------------------------------------------------------------------------
ARETES = {
    (1, 2): 14, (1, 3): 15, (1, 8): 17,
    (2, 3): 13, (2, 4): 14, (2, 5): 20, (2, 8): 21,
    (3, 4): 11, (3, 5): 21, (3, 6): 17, (3, 7): 9, (3, 8): 9,
    (4, 5): 11, (4, 6): 10, (4, 7): 8, (4, 8): 20,
    (5, 6): 15, (5, 7): 18,
    (6, 7): 9,
    (7, 8): 13,
}


def existe(i, j):
    return (min(i, j), max(i, j)) in ARETES


def dist(i, j):
    return ARETES[(min(i, j), max(i, j))]


# ----------------------------------------------------------------------------
# 1. TAILLE DE L'ESPACE DE RECHERCHE
#    On fixe la ville 1 comme départ : (n-1)! tournées = 7! = 5 040
#    (sans fixer le départ : n! = 40 320 ; en tenant compte du sens : (n-1)!/2 = 2 520)
# ----------------------------------------------------------------------------
def taille_espace(n=N):
    return math.factorial(n - 1)


# ----------------------------------------------------------------------------
# 2a. CODAGE : un individu = permutation des 8 villes, commençant par 1
#     [1, 2, 3, 4, 5, 6, 7, 8]  <->  1-2-3-4-5-6-7-8-1  (retour à la ville 1)
#     Chaque ville apparaît une seule fois (contrainte intégrée au codage).
# ----------------------------------------------------------------------------
def aleatoire():
    reste = list(range(2, N + 1))
    random.shuffle(reste)
    return [1] + reste


def afficher(t):
    return "-".join(map(str, t)) + "-" + str(t[0])


# ----------------------------------------------------------------------------
# 2b. FONCTION OBJECTIF ET FITNESS
#     violations = nombre d'arêtes inexistantes utilisées dans la tournée
#     cout       = longueur (arêtes existantes) + PENALITE * violations   (à minimiser)
#     fitness    = 1 / cout                                               (à maximiser)
# ----------------------------------------------------------------------------
def violations(t):
    return sum(1 for k in range(N) if not existe(t[k], t[(k + 1) % N]))


def cout(t):
    c = 0
    for k in range(N):
        i, j = t[k], t[(k + 1) % N]
        c += dist(i, j) if existe(i, j) else PENALITE
    return c


def fitness(t):
    return 1.0 / cout(t)


# ----------------------------------------------------------------------------
# 2c. VOISINAGE ET OPÉRATEURS
#   Échange   : on permute deux villes (la ville 1 reste fixe)
#   Insertion : on retire une ville et on la réinsère ailleurs
#   Croisement (OX, 2 points) : le segment du parent 1 est recopié,
#               le reste est complété dans l'ordre du parent 2 -> toujours une permutation
#   Mutation  : échange de deux villes
# ----------------------------------------------------------------------------
def echange(t, i, j):
    y = t[:]
    y[i], y[j] = y[j], y[i]
    return y


def insertion(t, i, j):
    y = t[:]
    v = y.pop(i)
    y.insert(j, v)
    return y


def voisin_aleatoire(t):
    i, j = random.sample(range(1, N), 2)
    return echange(t, i, j)


def croisement(p1, p2):
    i, j = sorted(random.sample(range(1, N), 2))
    enfant = [None] * N
    enfant[0] = 1
    enfant[i:j + 1] = p1[i:j + 1]
    reste = [v for v in p2 if v not in enfant]
    for k in range(N):
        if enfant[k] is None:
            enfant[k] = reste.pop(0)
    return enfant


def mutation(t, pm):
    if random.random() < pm:
        return voisin_aleatoire(t)
    return t[:]


def tournoi(pop, k=2):
    return min(random.sample(pop, k), key=cout)


# ----------------------------------------------------------------------------
# 3. RECHERCHE TABOU  (solution initiale : 1-2-3-4-5-6-7-8-1)
#    Voisinage complet = tous les échanges + toutes les insertions.
#    On prend le meilleur voisin non tabou (même s'il est moins bon).
#    Liste tabou = les villes déplacées pendant 'duree' itérations.
#    Aspiration : un mouvement tabou est accepté s'il bat le meilleur connu.
# ----------------------------------------------------------------------------
def tabou(depart=None, iterations=10, duree=3, verbose=True):
    x = depart[:] if depart else aleatoire()
    meilleur, cb = x[:], cout(x)
    tabu = {}                                   # ville -> itération de fin d'interdiction
    hist = [cb]
    if verbose:
        print(f"  it 0 : {afficher(x)}  coût = {cb}")
    for it in range(1, iterations + 1):
        choix = None
        for i in range(1, N):
            for j in range(1, N):
                if i == j:
                    continue
                for nom, y in (("échange", echange(x, i, j) if i < j else None),
                               ("insertion", insertion(x, i, j))):
                    if y is None:
                        continue
                    villes = {x[i], x[j]} if nom == "échange" else {x[i]}
                    v = cout(y)
                    est_tabou = any(tabu.get(u, -1) >= it for u in villes)
                    if est_tabou and v >= cb:
                        continue
                    if choix is None or v < choix[0]:
                        choix = (v, y, villes, nom)
        if choix is None:
            continue
        v, y, villes, nom = choix
        for u in villes:
            tabu[u] = it + duree
        x = y
        if v < cb:
            meilleur, cb = y[:], v
        hist.append(cb)
        if verbose:
            actifs = sorted(u for u, f in tabu.items() if f >= it + 1)
            print(f"  it {it} : {nom:9s} {afficher(x)}  coût = {v}   tabou = {actifs}   meilleur = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4. RECUIT SIMULÉ  (5 itérations, variation empirique de T : T <- alpha * T)
#    Voisin meilleur -> accepté ; voisin pire -> accepté avec proba exp(-delta/T)
# ----------------------------------------------------------------------------
def recuit_simule(depart=None, T0=20.0, alpha=0.7, iterations=5, verbose=True):
    x = depart[:] if depart else aleatoire()
    cx = cout(x)
    meilleur, cb = x[:], cx
    T, hist = T0, [cb]
    for it in range(1, iterations + 1):
        y = voisin_aleatoire(x)
        cy = cout(y)
        delta = cy - cx
        p = 1.0 if delta <= 0 else math.exp(-delta / T)
        r = random.random()
        accepte = r < p
        if verbose:
            print(f"  it {it} : T = {T:6.2f}  voisin {afficher(y)}  coût = {cy}  delta = {delta}"
                  f"  p = {p:.3f}  r = {r:.3f}  -> {'accepté' if accepte else 'rejeté'}")
        if accepte:
            x, cx = y, cy
            if cx < cb:
                meilleur, cb = x[:], cx
        hist.append(cb)
        T *= alpha
    return meilleur, hist


# ----------------------------------------------------------------------------
# 5. ALGORITHME GÉNÉTIQUE
#    Sélection par tournoi, croisement OX (Pc), mutation par échange (Pm), élitisme.
#    Remplacement : toute la population sauf le meilleur individu (conservé).
# ----------------------------------------------------------------------------
def algo_genetique(depart=None, taille=30, generations=50, pc=0.8, pm=0.2, verbose=True):
    pop = [aleatoire() for _ in range(taille)]
    if depart:
        pop[0] = depart[:]
    meilleur = min(pop, key=cout)
    hist = []
    for g in range(1, generations + 1):
        nouvelle = [meilleur[:]]                                  # élitisme
        while len(nouvelle) < taille:
            p1, p2 = tournoi(pop), tournoi(pop)
            e = croisement(p1, p2) if random.random() < pc else p1[:]
            nouvelle.append(mutation(e, pm))
        pop = nouvelle
        c = min(pop, key=cout)
        if cout(c) < cout(meilleur):
            meilleur = c[:]
        hist.append(cout(meilleur))
        if verbose and (g <= 5 or g % 10 == 0):
            moy = sum(cout(t) for t in pop) / taille
            print(f"  génération {g:3d} : meilleur = {afficher(meilleur)}  coût = {cout(meilleur)}  coût moyen = {moy:.1f}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 6. PSO (codage "random key")
#    Une particule = vecteur de 7 réels ; trier ses valeurs donne l'ordre des villes 2..8.
#    v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)   ;   x <- x + v
#    Inertie w décroissante (PSO évolué du cours) et vitesse bornée par vmax.
# ----------------------------------------------------------------------------
def decoder(x):
    villes = sorted(range(2, N + 1), key=lambda v: x[v - 2])
    return [1] + villes


def pso(n=30, iterations=100, w_ini=0.9, w_fin=0.4, c1=2.0, c2=2.0, vmax=1.0, verbose=True):
    D = N - 1
    X = [[random.random() for _ in range(D)] for _ in range(n)]
    V = [[random.uniform(-vmax, vmax) for _ in range(D)] for _ in range(n)]
    P = [x[:] for x in X]
    cP = [cout(decoder(x)) for x in X]
    ig = min(range(n), key=lambda i: cP[i])
    G, cG = P[ig][:], cP[ig]
    hist = []
    for t in range(iterations):
        w = w_ini - (w_ini - w_fin) * t / iterations
        for i in range(n):
            for j in range(D):
                r1, r2 = random.random(), random.random()
                V[i][j] = w * V[i][j] + c1 * r1 * (P[i][j] - X[i][j]) + c2 * r2 * (G[j] - X[i][j])
                V[i][j] = max(-vmax, min(vmax, V[i][j]))
                X[i][j] += V[i][j]
            c = cout(decoder(X[i]))
            if c < cP[i]:
                P[i], cP[i] = X[i][:], c
                if c < cG:
                    G, cG = X[i][:], c
        hist.append(cG)
        if verbose and (t < 3 or (t + 1) % 25 == 0):
            print(f"  itération {t + 1:3d} : gbest = {afficher(decoder(G))}  coût = {cG}")
    return decoder(G), hist


# ----------------------------------------------------------------------------
# 7. ACO (Ant Colony System pour le TSP)
#    p_ij = tau_ij^alpha * eta_ij^beta / somme   avec eta_ij = 1/d_ij (visibilité)
#    Évaporation : tau <- (1-rho)*tau   ;   dépôt : delta_tau = Q / L_k sur chaque arête du tour
#    Une fourmi ne prend que des arêtes existantes (si elle est bloquée, la tournée est pénalisée).
# ----------------------------------------------------------------------------
def aco(m=10, iterations=30, alpha=1.0, beta=2.0, rho=0.5, Q=100.0, verbose=True):
    tau = {(i, j): 1.0 for i in range(1, N + 1) for j in range(1, N + 1)}
    meilleur, cb, hist = None, float("inf"), []
    for it in range(1, iterations + 1):
        tournees = []
        for _ in range(m):
            t = [1]
            while len(t) < N:
                i = t[-1]
                J = [j for j in range(1, N + 1) if j not in t and existe(i, j)]
                if not J:                                       # fourmi bloquée
                    J = [j for j in range(1, N + 1) if j not in t]
                    t.append(random.choice(J))
                    continue
                poids = [(tau[i, j] ** alpha) * ((1.0 / dist(i, j)) ** beta) for j in J]
                t.append(random.choices(J, poids)[0])
            tournees.append(t)
        for k in tau:                                            # évaporation
            tau[k] *= (1 - rho)
        for t in tournees:                                       # dépôt de phéromone
            L = cout(t)
            for k in range(N):
                a, b = t[k], t[(k + 1) % N]
                tau[a, b] += Q / L
                tau[b, a] += Q / L
            if L < cb:
                cb, meilleur = L, t[:]
        hist.append(cb)
        if verbose and (it <= 5 or it % 10 == 0):
            print(f"  itération {it:3d} : meilleur = {afficher(meilleur)}  coût = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# Référence : énumération exacte des (n-1)! = 5 040 tournées
# ----------------------------------------------------------------------------
def exact():
    return min(([1] + list(p) for p in itertools.permutations(range(2, N + 1))), key=cout)


if __name__ == "__main__":
    random.seed(1)
    init = [1, 2, 3, 4, 5, 6, 7, 8]
    print(f"Espace de recherche : (n-1)! = {taille_espace():,}".replace(",", " "))
    print(f"Solution initiale {afficher(init)}  coût = {cout(init)}")
    opt = exact()
    print(f"Optimum exact     {afficher(opt)}  coût = {cout(opt)}")

    print("\n=== 1. Recherche tabou ===")
    sol, h = tabou(init)
    print(f"  -> {afficher(sol)}  coût = {cout(sol)}")

    print("\n=== 2. Recuit simulé (5 itérations) ===")
    sol, h = recuit_simule(init)
    print(f"  -> {afficher(sol)}  coût = {cout(sol)}")

    print("\n=== 3. Algorithme génétique ===")
    sol, h = algo_genetique(init)
    print(f"  -> {afficher(sol)}  coût = {cout(sol)}")

    print("\n=== 4. ACO ===")
    sol, h = aco()
    print(f"  -> {afficher(sol)}  coût = {cout(sol)}")

    print("\n=== 5. PSO ===")
    sol, h = pso()
    print(f"  -> {afficher(sol)}  coût = {cout(sol)}")