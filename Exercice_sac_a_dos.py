import math
import random
import itertools

# ----------------------------------------------------------------------------
# 0. DONNÉES (exemple inventé pour l'entraînement)
#    8 objets : poids p_i et utilité u_i ; capacité du sac C = 35
# ----------------------------------------------------------------------------
POIDS = [12, 7, 11, 8, 9, 6, 14, 5]
UTILITE = [24, 13, 23, 15, 16, 11, 28, 8]
C = 35
N = len(POIDS)


# ----------------------------------------------------------------------------
# 1. TAILLE DE L'ESPACE DE RECHERCHE
#    Chaque objet est pris ou non : 2^N = 2^8 = 256 configurations (faisables ou non)
# ----------------------------------------------------------------------------
def taille_espace(n=N):
    return 2 ** n


# ----------------------------------------------------------------------------
# 2a. CODAGE : un individu = liste de N bits  x_i in {0, 1}
#     x_i = 1 : l'objet i est dans le sac ; x_i = 0 : il n'y est pas
#     ex : [1, 0, 1, 1, 0, 0, 0, 0]  ->  objets 1, 3 et 4
# ----------------------------------------------------------------------------
def aleatoire():
    return [random.randint(0, 1) for _ in range(N)]


def afficher(x):
    objets = [i + 1 for i in range(N) if x[i]]
    return "".join(map(str, x)) + f" (objets {objets})"


# ----------------------------------------------------------------------------
# 2b. FONCTION OBJECTIF ET FITNESS
#     poids total  = somme x_i * p_i     (contrainte : <= C)
#     z            = somme x_i * u_i     (à maximiser)
#     valeur       = z si le sac est faisable, sinon -(excès de poids)
#                    (un sac faisable est toujours meilleur qu'un sac trop lourd)
#     fitness      = max(0, valeur)      (performance nulle si la contrainte est violée)
# ----------------------------------------------------------------------------
def poids(x):
    return sum(x[i] * POIDS[i] for i in range(N))


def utilite(x):
    return sum(x[i] * UTILITE[i] for i in range(N))


def valeur(x):
    p = poids(x)
    return utilite(x) if p <= C else -(p - C)


def fitness(x):
    return max(0, valeur(x))


# ----------------------------------------------------------------------------
# 2c. OPÉRATEURS
#   Voisinage  : inverser UN bit (prendre ou retirer un objet) -> N voisins
#   Croisement : 1 point de coupe, on échange les queues des deux parents
#   Mutation   : chaque bit est inversé avec la probabilité pm
# ----------------------------------------------------------------------------
def voisins(x):
    for i in range(N):
        y = x[:]
        y[i] = 1 - y[i]
        yield i, y


def voisin_aleatoire(x):
    i = random.randrange(N)
    y = x[:]
    y[i] = 1 - y[i]
    return y


def croisement(p1, p2):
    k = random.randint(1, N - 1)
    return p1[:k] + p2[k:], p2[:k] + p1[k:]


def mutation(x, pm):
    return [1 - b if random.random() < pm else b for b in x]


def roulette(pop, fits):
    total = sum(fits)
    if total == 0:
        return random.choice(pop)[:]
    r, cumul = random.random() * total, 0.0
    for x, f in zip(pop, fits):
        cumul += f
        if r <= cumul:
            return x[:]
    return pop[-1][:]


# ----------------------------------------------------------------------------
# 3. RECHERCHE TABOU
#    Départ : sac vide. À chaque itération on prend le meilleur voisin non tabou
#    (même s'il est moins bon). Liste tabou = indices des objets modifiés,
#    interdits pendant 'duree' itérations. Aspiration si le record est battu.
# ----------------------------------------------------------------------------
def tabou(depart=None, iterations=8, duree=3, verbose=True):
    x = depart[:] if depart else aleatoire()
    meilleur, cb = x[:], valeur(x)
    tabu = {}
    hist = [cb]
    if verbose:
        print(f"  it 0 : {afficher(x)}  poids = {poids(x)}  z = {utilite(x)}")
    for it in range(1, iterations + 1):
        choix = None
        for i, y in voisins(x):
            v = valeur(y)
            if tabu.get(i, -1) >= it and v <= cb:
                continue
            if choix is None or v > choix[0]:
                choix = (v, i, y)
        if choix is None:
            continue
        v, i, y = choix
        tabu[i] = it + duree
        x = y
        if v > cb:
            meilleur, cb = y[:], v
        hist.append(cb)
        if verbose:
            actifs = sorted(j + 1 for j, f in tabu.items() if f >= it + 1)
            print(f"  it {it} : bit {i + 1} inversé  {afficher(x)}  poids = {poids(x)}  valeur = {v}"
                  f"  tabou = {actifs}  meilleur = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4. RECUIT SIMULÉ
#    delta = valeur(voisin) - valeur(courant) ; delta >= 0 -> accepté
#    sinon accepté avec la probabilité exp(delta / T) ; T <- alpha * T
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
            print(f"  it {it:2d} : T = {T:5.2f}  voisin {''.join(map(str, y))}  valeur = {vy:4d}"
                  f"  delta = {delta:4d}  p = {p:.3f}  r = {r:.3f}  -> {'accepté' if accepte else 'rejeté'}")
        if accepte:
            x, vx = y, vy
            if vx > cb:
                meilleur, cb = x[:], vx
        hist.append(cb)
        T *= alpha
    return meilleur, hist


# ----------------------------------------------------------------------------
# 5. ALGORITHME GÉNÉTIQUE
#    Population de 6 à 7 fois le nombre de variables -> 50 individus.
#    Sélection par roulette, croisement à 1 point (Pc), mutation bit à bit (Pm), élitisme.
# ----------------------------------------------------------------------------
def algo_genetique(taille=50, generations=30, pc=0.8, pm=0.02, verbose=True):
    pop = [aleatoire() for _ in range(taille)]
    meilleur = max(pop, key=valeur)
    hist = []
    for g in range(1, generations + 1):
        fits = [fitness(x) for x in pop]
        nouvelle = [meilleur[:]]                                  # élitisme
        while len(nouvelle) < taille:
            p1, p2 = roulette(pop, fits), roulette(pop, fits)
            e1, e2 = croisement(p1, p2) if random.random() < pc else (p1, p2)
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
            print(f"  génération {g:2d} : meilleur = {afficher(meilleur)}  z = {valeur(meilleur)}  fitness moyenne = {moy:.1f}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# 6. PSO BINAIRE
#    v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)   (vitesse bornée par vmax)
#    Le bit vaut 1 avec la probabilité sigmoïde(v) = 1 / (1 + exp(-v)).
#    Inertie w décroissante.
# ----------------------------------------------------------------------------
def pso(n=30, iterations=40, w_ini=0.9, w_fin=0.4, c1=2.0, c2=2.0, vmax=4.0, verbose=True):
    X = [aleatoire() for _ in range(n)]
    V = [[random.uniform(-1, 1) for _ in range(N)] for _ in range(n)]
    P = [x[:] for x in X]
    cP = [valeur(x) for x in X]
    ig = max(range(n), key=lambda i: cP[i])
    G, cG = P[ig][:], cP[ig]
    hist = []
    for t in range(iterations):
        w = w_ini - (w_ini - w_fin) * t / iterations
        for i in range(n):
            for j in range(N):
                r1, r2 = random.random(), random.random()
                V[i][j] = w * V[i][j] + c1 * r1 * (P[i][j] - X[i][j]) + c2 * r2 * (G[j] - X[i][j])
                V[i][j] = max(-vmax, min(vmax, V[i][j]))
                X[i][j] = 1 if random.random() < 1.0 / (1.0 + math.exp(-V[i][j])) else 0
            c = valeur(X[i])
            if c > cP[i]:
                P[i], cP[i] = X[i][:], c
                if c > cG:
                    G, cG = X[i][:], c
        hist.append(cG)
        if verbose and (t < 3 or (t + 1) % 10 == 0):
            print(f"  itération {t + 1:2d} : gbest = {afficher(G)}  z = {cG}")
    return G, hist


# ----------------------------------------------------------------------------
# 7. ACO
#    Chaque fourmi parcourt les objets dans un ordre aléatoire et décide de prendre ou non
#    chaque objet (s'il rentre encore dans le sac) :
#       p(prendre) ~ tau[i][1]^alpha * eta_i^beta   avec eta_i = u_i / p_i (rapport utilité/poids)
#       p(laisser) ~ tau[i][0]^alpha * 1
#    Évaporation tau <- (1-rho)*tau ; dépôt : Q * z sur les décisions de chaque fourmi.
# ----------------------------------------------------------------------------
def aco(m=20, iterations=30, alpha=1.0, beta=1.0, rho=0.3, Q=0.05, verbose=True):
    tau = [[1.0, 1.0] for _ in range(N)]
    meilleur, cb, hist = None, -10**9, []
    for it in range(1, iterations + 1):
        solutions = []
        for _ in range(m):
            x, charge = [0] * N, 0
            ordre = list(range(N))
            random.shuffle(ordre)
            for i in ordre:
                if charge + POIDS[i] > C:
                    continue                                       # l'objet ne rentre plus
                eta = UTILITE[i] / POIDS[i]
                w1 = (tau[i][1] ** alpha) * (eta ** beta)
                w0 = (tau[i][0] ** alpha)
                if random.random() < w1 / (w1 + w0):
                    x[i] = 1
                    charge += POIDS[i]
            solutions.append(x)
        for i in range(N):                                       # évaporation
            tau[i][0] *= (1 - rho)
            tau[i][1] *= (1 - rho)
        for x in solutions:                                      # dépôt de phéromone
            v = valeur(x)
            for i in range(N):
                tau[i][x[i]] += Q * max(v, 0)
            if v > cb:
                cb, meilleur = v, x[:]
        hist.append(cb)
        if verbose and (it <= 3 or it % 10 == 0):
            print(f"  itération {it:2d} : meilleur = {afficher(meilleur)}  z = {cb}")
    return meilleur, hist


# ----------------------------------------------------------------------------
# Référence : énumération exacte des 256 configurations
# ----------------------------------------------------------------------------
def exact():
    return max((list(c) for c in itertools.product([0, 1], repeat=N)), key=valeur)


if __name__ == "__main__":
    random.seed(1)
    print(f"Espace de recherche : 2^{N} = {taille_espace()} configurations")
    print(f"Capacité C = {C}   poids = {POIDS}   utilités = {UTILITE}")
    opt = exact()
    print(f"Optimum exact : {afficher(opt)}  poids = {poids(opt)}  z = {utilite(opt)}")
    vide = [0] * N

    print("\n=== 1. Recherche tabou (départ : sac vide) ===")
    sol, h = tabou(vide)
    print(f"  -> {afficher(sol)}  poids = {poids(sol)}  z = {valeur(sol)}")

    print("\n=== 2. Recuit simulé (départ : sac vide) ===")
    sol, h = recuit_simule(vide)
    print(f"  -> {afficher(sol)}  poids = {poids(sol)}  z = {valeur(sol)}")

    print("\n=== 3. Algorithme génétique ===")
    sol, h = algo_genetique()
    print(f"  -> {afficher(sol)}  poids = {poids(sol)}  z = {valeur(sol)}")

    print("\n=== 4. ACO ===")
    sol, h = aco()
    print(f"  -> {afficher(sol)}  poids = {poids(sol)}  z = {valeur(sol)}")

    print("\n=== 5. PSO binaire ===")
    sol, h = pso()
    print(f"  -> {afficher(sol)}  poids = {poids(sol)}  z = {valeur(sol)}")