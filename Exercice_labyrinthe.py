import math
import random
from collections import deque

# ----------------------------------------------------------------------------
# 0. LE LABYRINTHE  ('#' = case tramée = mur, '.' = case blanche)
# ----------------------------------------------------------------------------
LABY = [
    "..#..#....",   # ligne 1
    "..#..#.###",   # ligne 2   
    ".....#....",   # ligne 3
    "###.#.#.#.",   # ligne 4
    "......#.#.",   # ligne 5
    "..###.#.#.",   # ligne 6
    ".#......#.",   # ligne 7   
    ".#.#.#....",   # ligne 8
    ".#.#.#.###",   # ligne 9
    ".#.#.#....",   # ligne 10
]
N = 10
DEBUT, SORTIE = (0, 0), (N - 1, N - 1)
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]        
NOMS = "HDBG"                                    


def libre(p):
    r, c = p
    return 0 <= r < N and 0 <= c < N and LABY[r][c] == '.'


def _distances_depuis_sortie():
    """BFS : distance (en cases) de chaque case libre à la sortie."""
    d = {SORTIE: 0}
    q = deque([SORTIE])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            v = (r + dr, c + dc)
            if libre(v) and v not in d:
                d[v] = d[(r, c)] + 1
                q.append(v)
    return d


DIST = _distances_depuis_sortie()
PLUS_COURT = DIST[DEBUT]                         
L = PLUS_COURT + 15                              


# ----------------------------------------------------------------------------
# 1. CODAGE  : chromosome = liste de L gènes, chaque gène dans {0,1,2,3}
#    (0=haut, 1=droite, 2=bas, 3=gauche) = suite de mouvements du robot.
# ----------------------------------------------------------------------------
def aleatoire():
    return [random.randrange(4) for _ in range(L)]


def simuler(ind):
    """Fait avancer le robot. Retourne (position finale, nb de pas, chemin)."""
    pos, vus, chemin = DEBUT, {DEBUT}, [DEBUT]
    for g in ind:
        if pos == SORTIE:
            break
        nxt = (pos[0] + DIRS[g][0], pos[1] + DIRS[g][1])
        if not libre(nxt) or nxt in vus:
            break
        pos = nxt
        vus.add(pos)
        chemin.append(pos)
    return pos, len(chemin) - 1, chemin


# ----------------------------------------------------------------------------
# 2. FONCTION FITNESS
#    coût (à minimiser) = 100 * distance restante jusqu'à la sortie
#                         (+ nb de pas si la sortie est atteinte -> chemin court)
#    fitness (à maximiser) = 1 / (1 + coût)
# ----------------------------------------------------------------------------
def cout(ind):
    pos, pas, _ = simuler(ind)
    d = DIST[pos]
    return 100 * d + (pas if d == 0 else 0)


def fitness(ind):
    return 1.0 / (1.0 + cout(ind))


# ----------------------------------------------------------------------------
# 3. OPÉRATEUR DE MUTATION
#    On remplace un gène par une direction différente. Les gènes situés après
#    le point d'arrêt du robot ne servent à rien : avec une probabilité 0.5 on
#    mute donc le gène "fautif" (le dernier utilisé / celui qui a bloqué).
# ----------------------------------------------------------------------------
def muter_un_gene(ind):
    enfant = ind[:]
    _, pas, _ = simuler(ind)
    if random.random() < 0.5:
        i = min(pas, L - 1)                      
    else:
        i = random.randrange(L)
    enfant[i] = random.choice([d for d in range(4) if d != enfant[i]])
    return enfant


def mutation(ind, pm):
    """Mutation de l'AG : chaque gène change avec la probabilité pm."""
    enfant = ind[:]
    for i in range(L):
        if random.random() < pm:
            enfant[i] = random.choice([d for d in range(4) if d != enfant[i]])
    if random.random() < 0.3:                    # + mutation ciblée
        enfant = muter_un_gene(enfant)
    return enfant


# ----------------------------------------------------------------------------
# 4a. ALGORITHME GÉNÉTIQUE (sélection par tournoi, croisement 1 point, élitisme)
# ----------------------------------------------------------------------------
def tournoi(pop, fits, k=3):
    return max(random.sample(range(len(pop)), k), key=lambda i: fits[i])


def algo_genetique(taille=100, generations=300, pc=0.8, pm=0.01):
    pop = [aleatoire() for _ in range(taille)]
    meilleur = min(pop, key=cout)
    hist = []
    for g in range(generations):
        fits = [fitness(x) for x in pop]
        nouvelle = [meilleur[:]]                                  
        while len(nouvelle) < taille:
            p1, p2 = pop[tournoi(pop, fits)], pop[tournoi(pop, fits)]
            if random.random() < pc:                              
                pt = random.randrange(1, L)
                e1, e2 = p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
            else:
                e1, e2 = p1[:], p2[:]
            nouvelle += [mutation(e1, pm), mutation(e2, pm)]
        pop = nouvelle[:taille]
        c = min(pop, key=cout)
        if cout(c) < cout(meilleur):
            meilleur = c[:]
        hist.append(cout(meilleur))
        if cout(meilleur) <= PLUS_COURT:
            break
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4b. RECUIT SIMULÉ
# ----------------------------------------------------------------------------
def recuit_simule(T0=100.0, alpha=0.995, T_min=0.01, iter_par_palier=20):
    x = aleatoire()
    cx = cout(x)
    meilleur, cb = x[:], cx
    T, hist = T0, []
    while T > T_min:
        for _ in range(iter_par_palier):
            y = muter_un_gene(x)
            cy = cout(y)
            delta = cy - cx
            if delta <= 0 or random.random() < math.exp(-delta / T):
                x, cx = y, cy
                if cx < cb:
                    meilleur, cb = x[:], cx
        hist.append(cb)
        T *= alpha
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4c. RECHERCHE TABOU  
# ----------------------------------------------------------------------------
def tabou(iterations=600, taille_voisinage=60, duree_tabou=12):
    x = aleatoire()
    meilleur, cb = x[:], cout(x)
    liste_tabou = {}                     
    hist = []
    for it in range(iterations):
        _, pas, _ = simuler(x)
        candidats = []
        for _ in range(taille_voisinage):
            i = min(pas, L - 1) if random.random() < 0.5 else random.randrange(L)
            v = random.choice([d for d in range(4) if d != x[i]])
            y = x[:]
            y[i] = v
            candidats.append(((i, v), y, cout(y)))
        admissibles = [c for c in candidats
                       if liste_tabou.get(c[0], -1) < it or c[2] < cb]
        if not admissibles:
            continue
        mv, y, cy = min(admissibles, key=lambda c: c[2])
        liste_tabou[(mv[0], x[mv[0]])] = it + duree_tabou        
        x = y
        if cy < cb:
            meilleur, cb = y[:], cy
        hist.append(cb)
    return meilleur, hist


# ----------------------------------------------------------------------------
# 4d. PSO  
# ----------------------------------------------------------------------------
def decoder(x):
    return [min(3, max(0, int(v))) for v in x]


def pso(n=100, iterations=300, w_ini=0.9, w_fin=0.4, c1=2.0, c2=2.0, vmax=1.5):
    X = [[random.uniform(0, 4) for _ in range(L)] for _ in range(n)]
    V = [[random.uniform(-vmax, vmax) for _ in range(L)] for _ in range(n)]
    P = [x[:] for x in X]
    cP = [cout(decoder(x)) for x in X]
    ig = min(range(n), key=lambda i: cP[i])
    G, cG = P[ig][:], cP[ig]
    hist = []
    for t in range(iterations):
        w = w_ini - (w_ini - w_fin) * t / iterations      # inertie dynamique (cours : APSO)
        for i in range(n):
            for j in range(L):
                r1, r2 = random.random(), random.random()
                V[i][j] = (w * V[i][j] + c1 * r1 * (P[i][j] - X[i][j])
                           + c2 * r2 * (G[j] - X[i][j]))
                V[i][j] = max(-vmax, min(vmax, V[i][j]))
                X[i][j] = max(0.0, min(3.999, X[i][j] + V[i][j]))
            c = cout(decoder(X[i]))
            if c < cP[i]:
                P[i], cP[i] = X[i][:], c
                if c < cG:
                    G, cG = X[i][:], c
        hist.append(cG)
    return decoder(G), hist


# ----------------------------------------------------------------------------
# 4e. ACO 
# ----------------------------------------------------------------------------
def aco(m=30, iterations=100, alpha=1.0, beta=2.0, rho=0.2, Q=10.0):
    tau = {}                                              # phéromone sur les arcs (i,j)
    meilleur, cb, hist = None, float("inf"), []
    for t in range(iterations):
        tournee = []
        for _ in range(m):
            pos, vus, chemin = DEBUT, {DEBUT}, [DEBUT]
            while pos != SORTIE:
                voisins = [(pos[0] + dr, pos[1] + dc) for dr, dc in DIRS]
                adm = [v for v in voisins if libre(v) and v not in vus]
                if not adm:
                    break
                poids = [(tau.get((pos, v), 1.0) ** alpha) * ((1.0 / (1 + DIST[v])) ** beta)
                         for v in adm]
                r, cum, choix = random.random() * sum(poids), 0.0, adm[-1]
                for v, p in zip(adm, poids):
                    cum += p
                    if r <= cum:
                        choix = v
                        break
                pos = choix
                vus.add(pos)
                chemin.append(pos)
            d = DIST[pos]
            c = 100 * d + (len(chemin) - 1 if d == 0 else 0)
            tournee.append((c, chemin))
            if c < cb:
                cb, meilleur = c, chemin
        for a in tau:                                      
            tau[a] *= (1 - rho)
        for c, chemin in tournee:                          
            for a, b in zip(chemin, chemin[1:]):
                tau[(a, b)] = tau.get((a, b), 1.0) + Q / (1 + c)
        hist.append(cb)
    return meilleur, hist


# ----------------------------------------------------------------------------
# Affichage
# ----------------------------------------------------------------------------
def afficher(chemin):
    g = [list(l) for l in LABY]
    for (r, c) in chemin:
        g[r][c] = '*'
    g[0][0], g[N - 1][N - 1] = 'E', ('S' if SORTIE in chemin else 'S')
    print("\n".join(" ".join(l) for l in g))


def rapport(nom, ind_ou_chemin, hist, est_chemin=False):
    if est_chemin:
        chemin = ind_ou_chemin
        mouvs = ""
    else:
        pos, pas, chemin = simuler(ind_ou_chemin)
        mouvs = "".join(NOMS[g] for g in ind_ou_chemin[:pas])
    fin = chemin[-1]
    ok = fin == SORTIE
    print(f"\n=== {nom} ===")
    print(f"Sortie atteinte : {'OUI' if ok else 'NON'} | pas : {len(chemin) - 1} "
          f"(plus court possible : {PLUS_COURT}) | distance restante : {DIST[fin]}")
    if mouvs:
        print("Mouvements :", mouvs)
    afficher(chemin)
    return ok


if __name__ == "__main__":
    random.seed(7)
    print(f"Plus court chemin (BFS) : {PLUS_COURT} pas ; longueur du chromosome L = {L}")
    res = {}
    for nom, f, ch in [("Algorithme génétique", algo_genetique, False),
                       ("Recuit simulé", recuit_simule, False),
                       ("Recherche tabou", tabou, False),
                       ("PSO", pso, False),
                       ("ACO (colonie de fourmis)", aco, True)]:
        sol, hist = f()
        res[nom] = rapport(nom, sol, hist, ch)
    print("\nRésumé :", {k: ('OK' if v else 'échec') for k, v in res.items()})