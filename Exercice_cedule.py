import math
import random
import itertools

# ----------------------------------------------------------------------------
# 0. DONNÉES DU PROBLÈME (diapositives "cédule de maintenance")
#    7 centrales (capacité en MW), 4 intervalles, demande par intervalle.
#    Les unités 1 et 2 ont besoin de 2 intervalles CONSÉCUTIFS, les autres d'un seul.
# ----------------------------------------------------------------------------
CAPACITE = [20, 15, 35, 40, 15, 15, 10]
DEMANDE = [80, 90, 65, 70]
NU, NI = len(CAPACITE), len(DEMANDE)            # nb d'unités, nb d'intervalles
TOTAL = sum(CAPACITE)                           # 150 MW

DEUX = ["1100", "0110", "0011"]                 # maintenance possible, unités 1 et 2
UN = ["1000", "0100", "0010", "0001"]           # maintenance possible, unités 3 à 7
POSSIBLES = [DEUX, DEUX, UN, UN, UN, UN, UN]


# ----------------------------------------------------------------------------
# 1. TAILLE DE L'ESPACE DE RECHERCHE
#    3 x 3 x 4^5 = 9 216 cédules possibles (toutes respectent la durée de maintenance)
# ----------------------------------------------------------------------------
def taille_espace():
    return math.prod(len(p) for p in POSSIBLES)


# ----------------------------------------------------------------------------
# 2a. CODAGE : un individu = liste de 7 gènes de 4 bits (un gène par unité)
#     ex : ["0110","0011","0001","1000","0100","0010","1000"]
#     "1" = en maintenance pendant l'intervalle, "0" = en service.
#     Les gènes ne prennent que des valeurs de POSSIBLES -> aucune cédule illogique.
# ----------------------------------------------------------------------------
def aleatoire():
    return [random.choice(p) for p in POSSIBLES]


def afficher(ind):
    return " ".join(ind)


# ----------------------------------------------------------------------------
# 2b. FONCTION OBJECTIF ET FITNESS
#     puissance en maintenance de l'intervalle t : somme des capacités des unités à "1"
#     réserve(t) = capacité totale - puissance en maintenance(t) - demande(t)
#     valeur   = plus petite réserve sur les 4 intervalles            (à maximiser)
#     fitness  = max(0, valeur)   (réserve négative -> performance 0, comme dans le cours)
# ----------------------------------------------------------------------------
def reserves(ind):
    res = []
    for t in range(NI):
        perdue = sum(CAPACITE[u] for u in range(NU) if ind[u][t] == "1")
        res.append(TOTAL - perdue - DEMANDE[t])
    return res


def valeur(ind):
    return min(reserves(ind))


def fitness(ind):
    return max(0, valeur(ind))


# ----------------------------------------------------------------------------
# 2c. OPÉRATEURS (toujours sur des blocs de 4 bits)
#   Croisement : un point de coupe entre deux gènes, on échange les queues
#   Mutation   : un gène est remplacé par une autre maintenance possible de la même unité
#   Voisinage  : changer la maintenance d'UNE unité (tous les voisins possibles)
# ----------------------------------------------------------------------------
def croisement(p1, p2):
    k = random.randint(1, NU - 1)
    return p1[:k] + p2[k:], p2[:k] + p1[k:]


def mutation(ind, pm):
    enfant = ind[:]
    for u in range(NU):
        if random.random() < pm:
            autres = [g for g in POSSIBLES[u] if g != enfant[u]]
            enfant[u] = random.choice(autres)
    return enfant


def voisins(ind):
    for u in range(NU):
        for g in POSSIBLES[u]:
            if g != ind[u]:
                y = ind[:]
                y[u] = g
                yield u, g, y


def voisin_aleatoire(ind):
    u = random.randrange(NU)
    y = ind[:]
    y[u] = random.choice([g for g in POSSIBLES[u] if g != ind[u]])
    return y


def roulette(pop, fits):
    total = sum(fits)
    if total == 0:
        return random.choice(pop)[:]
    r, cumul = random.random() * total, 0.0
    for ind, f in zip(pop, fits):
        cumul += f
        if r <= cumul:
            return ind[:]
    return pop[-1][:]


# ----------------------------------------------------------------------------
# 3. RECHERCHE TABOU
#    Départ : le chromosome exemple du cours. On prend le meilleur voisin non tabou
#    (même s'il est moins bon). Liste tabou = (unité, ancien gène) pendant 'duree' itérations
#    (interdit de remettre l'unité dans son ancienne maintenance). Aspiration si record battu.
# ----------------------------------------------------------------------------
def tabou(depart=None, iterations=10, duree=3, verbose=True):
    x = depart[:] if depart else aleatoire()
    meilleur, cb = x[:], valeur(x)
    tabu = {}                                    # (unité, gène) -> itération de fin d'interdiction
    hist = [cb]
    if verbose:
        print(f"  it 0 : {afficher(x)}  réserves = {reserves(x)}  valeur = {cb}")
    for it in range(1, iterations + 1):
        choix = None
        for u, g, y in voisins(x):
            v = valeur(y)
            if tabu.get((u, g), -1) >= it and v <= cb:
                continue
            if choix is None or v > choix[0]:
                choix = (v, u, g, y)
        if choix is None:
            continue
        v, u, g, y = choix
        tabu[(u, x[u])] = it + duree
        x = y
        if v > cb:
            meilleur, cb = y[:], v
        hist.append(cb)
        if verbose:
            print(f"  it {it} : unité {u + 1} -> {g}  {afficher(x)}  valeur = {v}   meilleur = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4. RECUIT SIMULÉ
#    On maximise la valeur : delta = valeur(voisin) - valeur(courant)
#    delta >= 0 -> accepté ; sinon accepté avec la probabilité exp(delta / T)
# ----------------------------------------------------------------------------
def recuit_simule(depart=None, T0=10.0, alpha=0.9, iterations=60, verbose=True):
    x = depart[:] if depart else aleatoire()
    vx = valeur(x)
    meilleur, cb = x[:], vx
    T, hist = T0, [cb]
    for it in range(1, iterations + 1):
        y = voisin_aleatoire(x)
        vy = valeur(y)
        delta = vy - vx
        p = 1.0 if delta >= 0 else math.exp(delta / T)
        r = random.random()
        accepte = r < p
        if verbose and it <= 8:
            print(f"  it {it:2d} : T = {T:5.2f}  voisin {afficher(y)}  valeur = {vy:4d}  delta = {delta:4d}"
                  f"  p = {p:.3f}  r = {r:.3f}  -> {'accepté' if accepte else 'rejeté'}")
        if accepte:
            x, vx = y, vy
            if vx > cb:
                meilleur, cb = x[:], vx
        hist.append(cb)
        T *= alpha
    return meilleur, hist


# ----------------------------------------------------------------------------
# 5. ALGORITHME GÉNÉTIQUE
#    Population = 6 à 7 fois le nombre de variables (7) -> 40 individus.
#    Sélection par roulette (proportionnelle à la fitness), croisement à 1 point sur
#    les blocs de 4 bits (Pc), mutation d'un bloc (Pm), élitisme (meilleur conservé).
# ----------------------------------------------------------------------------
def algo_genetique(taille=40, generations=40, pc=0.8, pm=0.05, verbose=True):
    pop = [aleatoire() for _ in range(taille)]
    meilleur = max(pop, key=valeur)
    hist = []
    for g in range(1, generations + 1):
        fits = [fitness(x) for x in pop]
        nouvelle = [meilleur[:]]                                  # élitisme
        while len(nouvelle) < taille:
            p1, p2 = roulette(pop, fits), roulette(pop, fits)
            if random.random() < pc:
                e1, e2 = croisement(p1, p2)
            else:
                e1, e2 = p1, p2
            nouvelle.append(mutation(e1, pm))
            if len(nouvelle) < taille:
                nouvelle.append(mutation(e2, pm))
        pop = nouvelle
        c = max(pop, key=valeur)
        if valeur(c) > valeur(meilleur):
            meilleur = c[:]
        hist.append(valeur(meilleur))
        if verbose and (g <= 5 or g % 10 == 0):
            moy = sum(fitness(x) for x in pop) / taille
            print(f"  génération {g:2d} : meilleur = {afficher(meilleur)}  valeur = {valeur(meilleur)}  fitness moyenne = {moy:.1f}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 6. PSO (codage réel -> discret)
#    Une particule = 7 réels x_u dans [0, nb_choix_u[ ; la maintenance choisie est
#    POSSIBLES[u][ int(x_u) ].
#    v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)  ;  x <- x + v  (position bornée)
#    Inertie w décroissante, vitesse bornée par vmax.
# ----------------------------------------------------------------------------
def decoder(x):
    return [POSSIBLES[u][min(int(x[u]), len(POSSIBLES[u]) - 1)] for u in range(NU)]


def pso(n=30, iterations=60, w_ini=0.9, w_fin=0.4, c1=2.0, c2=2.0, vmax=1.5, verbose=True):
    bornes = [len(p) for p in POSSIBLES]
    X = [[random.uniform(0, b - 1e-9) for b in bornes] for _ in range(n)]
    V = [[random.uniform(-vmax, vmax) for _ in range(NU)] for _ in range(n)]
    P = [x[:] for x in X]
    cP = [valeur(decoder(x)) for x in X]
    ig = max(range(n), key=lambda i: cP[i])
    G, cG = P[ig][:], cP[ig]
    hist = []
    for t in range(iterations):
        w = w_ini - (w_ini - w_fin) * t / iterations
        for i in range(n):
            for j in range(NU):
                r1, r2 = random.random(), random.random()
                V[i][j] = w * V[i][j] + c1 * r1 * (P[i][j] - X[i][j]) + c2 * r2 * (G[j] - X[i][j])
                V[i][j] = max(-vmax, min(vmax, V[i][j]))
                X[i][j] = max(0.0, min(bornes[j] - 1e-9, X[i][j] + V[i][j]))
            c = valeur(decoder(X[i]))
            if c > cP[i]:
                P[i], cP[i] = X[i][:], c
                if c > cG:
                    G, cG = X[i][:], c
        hist.append(cG)
        if verbose and (t < 3 or (t + 1) % 20 == 0):
            print(f"  itération {t + 1:2d} : gbest = {afficher(decoder(G))}  valeur = {cG}")
    return decoder(G), hist


# ----------------------------------------------------------------------------
# 7. ACO
#    Les fourmis construisent la cédule unité par unité. Pour chaque unité, le choix du gène g
#    a la probabilité  p ~ tau[u][g]^alpha * eta^beta,
#    avec la visibilité eta = plus petite réserve partielle obtenue si on choisit g (>= 1).
#    Évaporation tau <- (1-rho)*tau ; dépôt : Q * (valeur de la cédule) sur les choix de chaque fourmi.
# ----------------------------------------------------------------------------
def aco(m=20, iterations=40, alpha=1.0, beta=2.0, rho=0.3, Q=1.0, verbose=True):
    tau = [{g: 1.0 for g in POSSIBLES[u]} for u in range(NU)]
    meilleur, cb, hist = None, -10**9, []
    for it in range(1, iterations + 1):
        solutions = []
        for _ in range(m):
            perdue = [0] * NI
            ind = []
            for u in range(NU):
                poids = []
                for g in POSSIBLES[u]:
                    p2 = [perdue[t] + (CAPACITE[u] if g[t] == "1" else 0) for t in range(NI)]
                    eta = max(1, min(TOTAL - p2[t] - DEMANDE[t] for t in range(NI)))
                    poids.append((tau[u][g] ** alpha) * (eta ** beta))
                g = random.choices(POSSIBLES[u], poids)[0]
                ind.append(g)
                for t in range(NI):
                    if g[t] == "1":
                        perdue[t] += CAPACITE[u]
            solutions.append(ind)
        for u in range(NU):                                      # évaporation
            for g in tau[u]:
                tau[u][g] *= (1 - rho)
        for ind in solutions:                                    # dépôt de phéromone
            v = valeur(ind)
            for u in range(NU):
                tau[u][ind[u]] += Q * max(v, 0)
            if v > cb:
                cb, meilleur = v, ind[:]
        hist.append(cb)
        if verbose and (it <= 3 or it % 10 == 0):
            print(f"  itération {it:2d} : meilleur = {afficher(meilleur)}  valeur = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# Référence : énumération exacte des 9 216 cédules
# ----------------------------------------------------------------------------
def exact():
    return max((list(c) for c in itertools.product(*POSSIBLES)), key=valeur)


if __name__ == "__main__":
    random.seed(1)
    exemple = ["0110", "0011", "0001", "1000", "0100", "0010", "1000"]   # chromosome du cours
    print(f"Espace de recherche : {taille_espace():,} cédules".replace(",", " "))
    print(f"Chromosome du cours {afficher(exemple)} : réserves = {reserves(exemple)} -> performance = {fitness(exemple)}")
    opt = exact()
    print(f"Optimum exact       {afficher(opt)} : réserves = {reserves(opt)} -> valeur = {valeur(opt)}")

    print("\n=== 1. Recherche tabou (départ : chromosome du cours) ===")
    sol, h = tabou(exemple)
    print(f"  -> {afficher(sol)}  réserves = {reserves(sol)}  valeur = {valeur(sol)}")

    print("\n=== 2. Recuit simulé (départ : chromosome du cours) ===")
    sol, h = recuit_simule(exemple)
    print(f"  -> {afficher(sol)}  réserves = {reserves(sol)}  valeur = {valeur(sol)}")

    print("\n=== 3. Algorithme génétique ===")
    sol, h = algo_genetique()
    print(f"  -> {afficher(sol)}  réserves = {reserves(sol)}  valeur = {valeur(sol)}")

    print("\n=== 4. ACO ===")
    sol, h = aco()
    print(f"  -> {afficher(sol)}  réserves = {reserves(sol)}  valeur = {valeur(sol)}")

    print("\n=== 5. PSO ===")
    sol, h = pso()
    print(f"  -> {afficher(sol)}  réserves = {reserves(sol)}  valeur = {valeur(sol)}")