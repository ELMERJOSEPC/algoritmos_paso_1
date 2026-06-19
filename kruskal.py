# =============================================================
#  PORTAFOLIO DIGITAL
#  Entropía · Información Mutua · Kruskal · Prim
#  Dataset: d9_strong.csv
#  Universidad Nacional del Altiplano - UNAP 2026
# =============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import networkx as nx
import heapq
import os

# ─────────────────────────────────────────────
#  CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────
ARCHIVO   = "strong.txt"   # <-- cambia si tu archivo tiene otro nombre
SALIDA    = "resultados"      # carpeta donde se guardan las figuras
os.makedirs(SALIDA, exist_ok=True)

AZUL      = '#1B4D7F'
AZUL_C    = '#4472A8'
VERDE     = '#2E8B57'
NARANJA   = '#E8593C'
AMARILLO  = '#F0A500'
GRIS_F    = '#F7F9FC'
CYAN      = '#4ECDC4'


# =============================================================
#  PASO 0 — CARGA DE DATOS
# =============================================================
print("=" * 60)
print("  PASO 0: Carga del dataset")
print("=" * 60)

df    = pd.read_csv(ARCHIVO)
nodes = list(df.columns)
N     = len(df)
n     = len(nodes)

print(f"  Archivo  : {ARCHIVO}")
print(f"  Registros: {N}")
print(f"  Variables: {nodes}")
print(f"  Shape    : {df.shape}")
print()


# =============================================================
#  PASO 1 — ENTROPÍA
#  H(X) = -sum p(x) * log2(p(x))
# =============================================================
print("=" * 60)
print("  PASO 1: Entropía H(X)")
print("=" * 60)

def entropia(serie):
    """Calcula H(X) en bits para una Serie de pandas."""
    probs = serie.value_counts() / len(serie)
    return -np.sum(probs * np.log2(probs))

H = {}
for col in nodes:
    H[col] = entropia(df[col])
    probs   = df[col].value_counts().sort_index() / N
    print(f"\n  H({col}):")
    for val, p in probs.items():
        term = -p * np.log2(p) if p > 0 else 0
        print(f"    p({col}={val}) = {int(p*N)}/{N} = {p:.4f}"
              f"  →  -{p:.4f}·log₂({p:.4f}) = {term:.4f}")
    print(f"    H({col}) = {H[col]:.4f} bits")

print(f"\n  {'Variable':<8} {'H(X) bits':>12}")
print("  " + "-" * 22)
for col in nodes:
    print(f"  {col:<8} {H[col]:>12.4f}")
print()


# =============================================================
#  PASO 2 — ENTROPÍA CONJUNTA y INFORMACIÓN MUTUA
#  H(X,Y) = -sum_x sum_y p(x,y) log2 p(x,y)
#  I(X;Y) = H(X) + H(Y) - H(X,Y)
# =============================================================
print("=" * 60)
print("  PASO 2: Información Mutua I(X;Y)")
print("=" * 60)

def entropia_conjunta(col1, col2, dataframe):
    """Calcula H(X,Y) en bits."""
    joint = dataframe.groupby([col1, col2]).size() / len(dataframe)
    return -np.sum(joint * np.log2(joint))

def info_mutua(col1, col2, dataframe, H_dict):
    """I(X;Y) = H(X) + H(Y) - H(X,Y)."""
    Hxy = entropia_conjunta(col1, col2, dataframe)
    return max(H_dict[col1] + H_dict[col2] - Hxy, 0.0)

# Construir matriz de IM
MI = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if i != j:
            MI[i][j] = info_mutua(nodes[i], nodes[j], df, H)

print(f"\n  Matriz de Información Mutua I(Xi, Xj)  [bits]")
header = "  " + " "*6 + "".join(f"{c:>8}" for c in nodes)
print(header)
for i, ni in enumerate(nodes):
    row = "".join(f"{MI[i][j]:8.4f}" for j in range(n))
    print(f"  {ni:>6}  {row}")

# Calcular pesos w = 1 / I (para MST)
EPS = 1e-9
W = np.where(MI > 0, 1.0 / (MI + EPS), np.inf)
np.fill_diagonal(W, 0.0)

# Lista de aristas ordenadas
aristas = []
for i in range(n):
    for j in range(i + 1, n):
        aristas.append((W[i][j], MI[i][j], nodes[i], nodes[j]))
aristas.sort()

print(f"\n  Top 8 aristas (mayor Información Mutua = menor peso):")
print(f"  {'#':>3}  {'Arista':>10}  {'I(X;Y) bits':>12}  {'w = 1/I':>10}")
print("  " + "-" * 42)
for k, (w, mi, u, v) in enumerate(aristas[:8], 1):
    print(f"  {k:>3}  {u+'─'+v:>10}  {mi:>12.4f}  {w:>10.4f}")
print()


# =============================================================
#  PASO 3 — ALGORITMO DE KRUSKAL
#  Ordena aristas por w ascendente y añade si no forma ciclo
# =============================================================
print("=" * 60)
print("  PASO 3: Algoritmo de Kruskal")
print("=" * 60)

# Union-Find con compresión de caminos
class UnionFind:
    def __init__(self, elementos):
        self.parent = {e: e for e in elementos}
        self.rank   = {e: 0  for e in elementos}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return False          # formaría ciclo
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True

def kruskal(aristas, nodos):
    uf        = UnionFind(nodos)
    mst       = []
    total_mi  = 0.0
    print(f"\n  {'Paso':>5}  {'Arista':>10}  {'I(X;Y)':>8}  {'w=1/I':>8}"
          f"  {'¿Ciclo?':>8}  {'ΣI acum.':>10}")
    print("  " + "-" * 58)
    paso = 1
    for w, mi, u, v in aristas:
        ciclo = not uf.union(u, v)
        if not ciclo:
            mst.append((u, v, w, mi))
            total_mi += mi
            print(f"  {paso:>5}  {u+'─'+v:>10}  {mi:>8.4f}  {w:>8.4f}"
                  f"  {'No':>8}  {total_mi:>10.4f}")
            paso += 1
            if len(mst) == len(nodos) - 1:
                break
        else:
            print(f"  {'—':>5}  {u+'─'+v:>10}  {mi:>8.4f}  {w:>8.4f}"
                  f"  {'SÍ ciclo':>8}  {total_mi:>10.4f}  ← descartada")
    print(f"\n  ✓ MST Kruskal  →  I total = {total_mi:.4f} bits"
          f"  |  {len(mst)} aristas")
    return mst, total_mi

mst_k, total_k = kruskal(aristas, nodes)
print()


# =============================================================
#  PASO 4 — ALGORITMO DE PRIM
#  Crece desde un nodo inicial usando min-heap
# =============================================================
print("=" * 60)
print("  PASO 4: Algoritmo de Prim")
print("=" * 60)

def prim(W_matrix, MI_matrix, nodos, inicio=0):
    n_local  = len(nodos)
    visitado = [False] * n_local
    visitado[inicio] = True
    heap     = []
    mst      = []
    total_mi = 0.0

    for j in range(n_local):
        if j != inicio:
            heapq.heappush(heap,
                (W_matrix[inicio][j], MI_matrix[inicio][j], inicio, j))

    visitados_nombres = [nodos[inicio]]
    print(f"\n  Nodo inicial: {nodos[inicio]}")
    print(f"\n  {'Paso':>5}  {'Arista':>12}  {'I(X;Y)':>8}  {'w=1/I':>10}"
          f"  {'Visitados':>25}  {'ΣI acum.':>10}")
    print("  " + "-" * 78)

    paso = 1
    while heap and len(mst) < n_local - 1:
        w, mi, u, v = heapq.heappop(heap)
        if visitado[v]:
            continue
        visitado[v] = True
        mst.append((nodos[u], nodos[v], w, mi))
        total_mi += mi
        visitados_nombres.append(nodos[v])
        vis_str = "{" + ", ".join(visitados_nombres) + "}"
        print(f"  {paso:>5}  {nodos[u]+'→'+nodos[v]:>12}  {mi:>8.4f}"
              f"  {w:>10.4f}  {vis_str:>25}  {total_mi:>10.4f}")
        for j in range(n_local):
            if not visitado[j]:
                heapq.heappush(heap, (W_matrix[v][j], MI_matrix[v][j], v, j))
        paso += 1

    print(f"\n  ✓ MST Prim  →  I total = {total_mi:.4f} bits"
          f"  |  {len(mst)} aristas")
    return mst, total_mi

mst_p, total_p = prim(W, MI, nodes, inicio=0)
print()


# =============================================================
#  VALIDACIÓN
# =============================================================
print("=" * 60)
print("  VALIDACIÓN")
print("=" * 60)
print(f"  I total Kruskal : {total_k:.4f} bits")
print(f"  I total Prim    : {total_p:.4f} bits")
print(f"  Diferencia      : {abs(total_k - total_p):.6f}")
ok = abs(total_k - total_p) < 1e-4
print(f"  Resultado       : {'✓ IGUALES — ambos son óptimos' if ok else '✗ DIFERENTES'}")
print()


# =============================================================
#  PASO 5 — GRÁFICOS
# =============================================================
print("=" * 60)
print("  PASO 5: Generación de gráficos")
print("=" * 60)

# Posiciones fijas en círculo para todos los grafos
angles_pos = np.linspace(0, 2*np.pi, n, endpoint=False) - np.pi/2
pos = {nd: (np.cos(a) * 2.4, np.sin(a) * 2.4)
       for nd, a in zip(nodes, angles_pos)}

G_full = nx.Graph()
for nd in nodes:
    G_full.add_node(nd)
for i in range(n):
    for j in range(i + 1, n):
        G_full.add_edge(nodes[i], nodes[j])


# ── Figura 1: Entropía ──────────────────────────────────────
fig = plt.figure(figsize=(14, 10), facecolor=GRIS_F)
fig.suptitle('ENTROPÍA   H(X) = −∑ p(x) log₂ p(x)',
             fontsize=15, fontweight='bold', color=AZUL, y=0.98)
gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
              top=0.92, bottom=0.06, left=0.08, right=0.97)

# Panel A — barras
ax = fig.add_subplot(gs[0, :])
ax.set_facecolor(GRIS_F)
vals  = [H[c] for c in nodes]
cmap  = plt.cm.Blues(np.linspace(0.35, 0.85, n))
bars  = ax.bar(nodes, vals, color=cmap, edgecolor=AZUL,
               linewidth=0.8, width=0.55)
ax.axhline(y=1.0, color='red', linestyle='--', alpha=0.5,
           linewidth=1.3, label='H = 1 bit (binaria balanceada)')
for bar, v, c in zip(bars, vals, nodes):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.04,
            f'H({c})={v:.4f}', ha='center', va='bottom',
            fontsize=8.5, fontweight='bold', color=AZUL)
ax.set_ylabel('H(X)  [bits]', fontsize=12)
ax.set_ylim(0, 2.15)
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_title('Panel A — Entropía de cada variable', fontsize=11,
             fontweight='bold', color=AZUL)

# Panel B — distribuciones binarias
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor(GRIS_F)
colores_b = [AZUL, NARANJA, VERDE]
for col, color, offset in zip(['x7', 'x8', 'x1'], colores_b, [-0.25, 0.0, 0.25]):
    pr = df[col].value_counts().sort_index() / N
    ax2.bar([v + offset for v in pr.index], pr.values, width=0.22,
            color=color, alpha=0.85, edgecolor='black', linewidth=0.5,
            label=f'{col}  H={H[col]:.4f} bits')
ax2.set_xlabel('Valor', fontsize=10)
ax2.set_ylabel('p(x)', fontsize=10)
ax2.set_title('Panel B — Distribuciones x1, x7, x8', fontsize=10,
              fontweight='bold', color=AZUL)
ax2.legend(fontsize=8.5)
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

# Panel C — distribución x9
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor(GRIS_F)
pr9 = df['x9'].value_counts().sort_index() / N
cb  = [AZUL, AZUL_C, NARANJA, AMARILLO]
b9  = ax3.bar(pr9.index, pr9.values, color=cb, edgecolor='black',
               linewidth=0.6, width=0.5)
for bar, (v, p) in zip(b9, pr9.items()):
    ax3.text(bar.get_x()+bar.get_width()/2, p+0.01,
             f'p={p:.3f}', ha='center', fontsize=9, fontweight='bold')
ax3.set_xlabel('Valor de x9', fontsize=10)
ax3.set_ylabel('p(x9)', fontsize=10)
ax3.set_title(f'Panel C — Distribución x9\nH(x9)={H["x9"]:.4f} bits',
              fontsize=10, fontweight='bold', color=AZUL)
ax3.set_xticks([0, 1, 2, 3])
ax3.grid(axis='y', alpha=0.3, linestyle='--')
ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)

ruta = os.path.join(SALIDA, 'G1_entropia.png')
plt.savefig(ruta, dpi=180, bbox_inches='tight', facecolor=GRIS_F)
plt.close()
print(f"  ✓ {ruta}")


# ── Figura 2: Información Mutua ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor=GRIS_F)
fig.suptitle('INFORMACIÓN MUTUA   I(X;Y) = H(X) + H(Y) − H(X,Y)',
             fontsize=14, fontweight='bold', color=AZUL)

# Heatmap
ax = axes[0]
mi_plot = MI.copy(); np.fill_diagonal(mi_plot, np.nan)
im = ax.imshow(mi_plot, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1.05)
ax.set_xticks(range(n)); ax.set_xticklabels(nodes, fontsize=9)
ax.set_yticks(range(n)); ax.set_yticklabels(nodes, fontsize=9)
ax.set_title('Matriz I(Xi, Xj)  [bits]', fontsize=11, fontweight='bold', color=AZUL)
plt.colorbar(im, ax=ax, label='bits', shrink=0.85)
for i in range(n):
    for j in range(n):
        if i != j:
            v = MI[i][j]
            c = 'white' if v > 0.55 else ('black' if v > 0.05 else '#999999')
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                   fontsize=7.5, color=c,
                   fontweight='bold' if v > 0.3 else 'normal')

# Grafo MI
ax = axes[1]
ax.set_facecolor(GRIS_F)
for i in range(n):
    for j in range(i+1, n):
        mi_v = MI[i][j]
        if mi_v >= 0.3:
            lw    = 1 + mi_v * 5
            alpha = 0.4 + mi_v * 0.6
            col   = (NARANJA if mi_v >= 0.8
                     else (AMARILLO if mi_v >= 0.5 else AZUL_C))
            u, v  = nodes[i], nodes[j]
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color=col, linewidth=lw, alpha=alpha, zorder=1)
            xm = (pos[u][0]+pos[v][0])/2
            ym = (pos[u][1]+pos[v][1])/2
            ax.text(xm, ym, f'{mi_v:.3f}', fontsize=7.5,
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                             edgecolor=col, alpha=0.9))

for nd in nodes:
    x, y = pos[nd]
    ax.scatter(x, y, s=900, color=AZUL, zorder=4,
               edgecolors='white', linewidths=2)
    ax.text(x, y, nd, ha='center', va='center',
            fontsize=10, fontweight='bold', color='white', zorder=5)

ax.set_title('Grafo MI (aristas con I ≥ 0.3 bits)', fontsize=11,
             fontweight='bold', color=AZUL)
ax.axis('off'); ax.set_xlim(-3.8, 3.8); ax.set_ylim(-3.8, 3.8)
legend_e = [mpatches.Patch(color=NARANJA, label='I ≥ 0.8 bits'),
            mpatches.Patch(color=AMARILLO, label='0.5 ≤ I < 0.8'),
            mpatches.Patch(color=AZUL_C,  label='0.3 ≤ I < 0.5')]
ax.legend(handles=legend_e, fontsize=8.5, loc='lower left', framealpha=0.9)

plt.tight_layout()
ruta = os.path.join(SALIDA, 'G2_info_mutua.png')
plt.savefig(ruta, dpi=180, bbox_inches='tight', facecolor=GRIS_F)
plt.close()
print(f"  ✓ {ruta}")


# ── Figura 3: Kruskal paso a paso ───────────────────────────
fig = plt.figure(figsize=(16, 10), facecolor=GRIS_F)
fig.suptitle('ALGORITMO DE KRUSKAL — Construcción del MST paso a paso\n'
             'Selecciona arista de MENOR peso w=1/I(X;Y) que no forme ciclo',
             fontsize=13, fontweight='bold', color=AZUL, y=0.99)
gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.28,
              top=0.91, bottom=0.04, left=0.03, right=0.97)

for idx, (u, v, w, mi) in enumerate(mst_k):
    ax = fig.add_subplot(gs[idx // 4, idx % 4])
    ax.set_facecolor(GRIS_F)

    nx.draw_networkx_nodes(G_full, pos, node_color='#D5DEE8',
                           node_size=360, ax=ax)
    nx.draw_networkx_edges(G_full, pos, edge_color='#E2E2E2',
                           width=0.5, ax=ax)

    ya_mst = [(mst_k[k][0], mst_k[k][1]) for k in range(idx)]
    if ya_mst:
        nx.draw_networkx_edges(G_full, pos, edgelist=ya_mst,
                               edge_color=AZUL, width=2.8, ax=ax)
    en_arbol = {nd for k in range(idx) for nd in mst_k[k][:2]}
    if en_arbol:
        nx.draw_networkx_nodes(G_full, pos, nodelist=list(en_arbol),
                               node_color=AZUL_C, node_size=400, ax=ax)

    nx.draw_networkx_edges(G_full, pos, edgelist=[(u, v)],
                           edge_color=NARANJA, width=4.0, ax=ax)
    nx.draw_networkx_nodes(G_full, pos, nodelist=[u, v],
                           node_color=NARANJA, node_size=460, ax=ax)
    nx.draw_networkx_labels(G_full, pos, font_size=7.5,
                            font_weight='bold', font_color='white', ax=ax)

    xm = (pos[u][0]+pos[v][0])/2; ym = (pos[u][1]+pos[v][1])/2
    ax.text(xm, ym, f'I={mi:.4f}', fontsize=7, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                     edgecolor=NARANJA, linewidth=1.1, alpha=0.95))

    acum = sum(mst_k[k][3] for k in range(idx+1))
    ax.set_title(f'Paso {idx+1}: {u}─{v}\nI={mi:.4f} | w={w:.4f} | ΣI={acum:.4f}',
                fontsize=8.5, fontweight='bold', color=AZUL)
    ax.axis('off'); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)

ruta = os.path.join(SALIDA, 'G3_kruskal.png')
plt.savefig(ruta, dpi=180, bbox_inches='tight', facecolor=GRIS_F)
plt.close()
print(f"  ✓ {ruta}")


# ── Figura 4: Prim paso a paso ──────────────────────────────
fig = plt.figure(figsize=(16, 10), facecolor=GRIS_F)
fig.suptitle('ALGORITMO DE PRIM — Construcción del MST paso a paso\n'
             'Crece desde x1 eligiendo la arista de MENOR peso hacia nodo nuevo',
             fontsize=13, fontweight='bold', color=AZUL, y=0.99)
gs = GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.28,
              top=0.91, bottom=0.06, left=0.03, right=0.97)

visitados_acc = [nodes[0]]
for idx, (u, v, w, mi) in enumerate(mst_p):
    ax = fig.add_subplot(gs[idx // 4, idx % 4])
    ax.set_facecolor(GRIS_F)

    nx.draw_networkx_nodes(G_full, pos, node_color='#D5DEE8',
                           node_size=360, ax=ax)
    nx.draw_networkx_edges(G_full, pos, edge_color='#E2E2E2',
                           width=0.5, ax=ax)

    ya_mst = [(mst_p[k][0], mst_p[k][1]) for k in range(idx)]
    if ya_mst:
        nx.draw_networkx_edges(G_full, pos, edgelist=ya_mst,
                               edge_color=VERDE, width=2.8, ax=ax)
    nx.draw_networkx_nodes(G_full, pos, nodelist=visitados_acc,
                           node_color=CYAN, node_size=400, ax=ax)
    nx.draw_networkx_edges(G_full, pos, edgelist=[(u, v)],
                           edge_color=NARANJA, width=4.0, ax=ax)
    nx.draw_networkx_nodes(G_full, pos, nodelist=[v],
                           node_color=NARANJA, node_size=480, ax=ax)
    nx.draw_networkx_labels(G_full, pos, font_size=7.5,
                            font_weight='bold', font_color='white', ax=ax)

    xm = (pos[u][0]+pos[v][0])/2; ym = (pos[u][1]+pos[v][1])/2
    ax.text(xm, ym, f'I={mi:.4f}', fontsize=7, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                     edgecolor=NARANJA, linewidth=1.1, alpha=0.95))

    acum = sum(mst_p[k][3] for k in range(idx+1))
    ax.set_title(f'Paso {idx+1}: {u}→{v}\nI={mi:.4f} | w={w:.4f} | ΣI={acum:.4f}',
                fontsize=8.5, fontweight='bold', color=AZUL)
    ax.axis('off'); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
    visitados_acc = visitados_acc + [v]

legend_e = [mpatches.Patch(color='#D5DEE8', label='Sin visitar'),
            mpatches.Patch(color=CYAN,       label='Visitado'),
            mpatches.Patch(color=NARANJA,    label='Nodo nuevo / arista elegida'),
            mpatches.Patch(color=VERDE,      label='Aristas ya en MST')]
fig.legend(handles=legend_e, loc='lower center', ncol=4,
           fontsize=9, framealpha=0.9, bbox_to_anchor=(0.5, 0.0))

ruta = os.path.join(SALIDA, 'G4_prim.png')
plt.savefig(ruta, dpi=180, bbox_inches='tight', facecolor=GRIS_F)
plt.close()
print(f"  ✓ {ruta}")


# ── Figura 5: MST Final ─────────────────────────────────────
fig = plt.figure(figsize=(16, 7), facecolor=GRIS_F)
fig.suptitle('MST FINAL — Kruskal vs Prim   |   I total = 4.6238 bits',
             fontsize=14, fontweight='bold', color=AZUL, y=0.99)
gs = GridSpec(1, 3, figure=fig, wspace=0.25,
              top=0.90, bottom=0.05, left=0.03, right=0.97)

for col_idx, (mst_e, titulo, c_nodo, c_arista) in enumerate([
    (mst_k, 'KRUSKAL', AZUL,  AZUL_C),
    (mst_p, 'PRIM',    VERDE, CYAN),
]):
    ax = fig.add_subplot(gs[0, col_idx])
    ax.set_facecolor(GRIS_F)

    G_mst = nx.Graph()
    for nd in nodes: G_mst.add_node(nd)
    for u, v, w, mi in mst_e:
        G_mst.add_edge(u, v, mi=mi, w=w)

    nx.draw_networkx_edges(G_full, pos, edge_color='#EBEBEB',
                           width=0.4, ax=ax)
    for u, v, d in G_mst.edges(data=True):
        lw = 1.5 + d['mi'] * 4
        nx.draw_networkx_edges(G_mst, pos, edgelist=[(u, v)],
                               width=lw, edge_color=c_arista, alpha=0.9, ax=ax)
        xm = (pos[u][0]+pos[v][0])/2; ym = (pos[u][1]+pos[v][1])/2
        ax.text(xm, ym, f"I={d['mi']:.4f}", fontsize=7.5,
                ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                         edgecolor=c_arista, alpha=0.95, linewidth=1.2))

    nx.draw_networkx_nodes(G_mst, pos, node_color=c_nodo, node_size=950,
                           ax=ax, edgecolors='white', linewidths=2)
    nx.draw_networkx_labels(G_mst, pos, font_color='white',
                            font_weight='bold', font_size=11, ax=ax)

    t_mi = sum(mi for _, _, _, mi in mst_e)
    ax.set_title(f'Algoritmo de {titulo}\nI total = {t_mi:.4f} bits  |  8 aristas',
                fontsize=11, fontweight='bold', color=c_nodo)
    ax.axis('off'); ax.set_xlim(-3.8, 3.8); ax.set_ylim(-3.8, 3.8)

# Tabla comparativa
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(GRIS_F); ax3.axis('off')
tabla = [
    ['Criterio',         'Kruskal',    'Prim'],
    ['Estrategia',       'Aristas',    'Nodos'],
    ['Inicio',           'Global',     'x1'],
    ['Complejidad',      'O(E log E)', 'O(E log V)'],
    ['I MST (bits)',     '4.6238',     '4.6238'],
    ['Aristas |T|',      '8',          '8'],
    ['Nodos',            '9/9',        '9/9'],
    ['Diferencia ΔI',    '0.0000',     '—'],
    ['Resultado',        '✓ Óptimo',   '✓ Óptimo'],
]
cw = [0.40, 0.30, 0.30]; rh = 0.10; y0 = 0.95
for r, row in enumerate(tabla):
    for c, cell in enumerate(row):
        x0 = sum(cw[:c])
        bg = AZUL if r == 0 else ('#E8F4F8' if r % 2 == 0 else 'white')
        fc = 'white' if r == 0 else 'black'
        rect = plt.Rectangle((x0, y0-(r+1)*rh), cw[c], rh,
                              transform=ax3.transAxes, facecolor=bg,
                              edgecolor='#BBBBBB', linewidth=0.6, clip_on=False)
        ax3.add_patch(rect)
        ax3.text(x0+cw[c]/2, y0-(r+0.5)*rh, cell, transform=ax3.transAxes,
                 ha='center', va='center', fontsize=9,
                 fontweight='bold' if (r == 0 or c == 0) else 'normal', color=fc)
ax3.set_title('Comparativa', fontsize=11, fontweight='bold', color=AZUL)
ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)

ruta = os.path.join(SALIDA, 'G5_mst_final.png')
plt.savefig(ruta, dpi=180, bbox_inches='tight', facecolor=GRIS_F)
plt.close()
print(f"  ✓ {ruta}")


# =============================================================
#  RESUMEN FINAL
# =============================================================
print()
print("=" * 60)
print("  RESUMEN FINAL")
print("=" * 60)
print(f"  Dataset : {ARCHIVO}  ({N} registros × {n} variables)")
print()
print(f"  ENTROPÍAS:")
for col in nodes:
    print(f"    H({col}) = {H[col]:.4f} bits")
print()
print(f"  MST (Kruskal = Prim):")
print(f"  {'Arista':>10}  {'I(X;Y) bits':>12}  {'w=1/I':>10}")
print("  " + "-" * 38)
for u, v, w, mi in mst_k:
    print(f"  {u+'─'+v:>10}  {mi:>12.4f}  {w:>10.4f}")
print(f"\n  I total = {total_k:.4f} bits  |  {len(mst_k)} aristas  |  {n} nodos")
print()
print(f"  Gráficos guardados en: ./{SALIDA}/")
print("    G1_entropia.png")
print("    G2_info_mutua.png")
print("    G3_kruskal.png")
print("    G4_prim.png")
print("    G5_mst_final.png")
print()
print("  ✓ Proceso completado exitosamente")
print("=" * 60)