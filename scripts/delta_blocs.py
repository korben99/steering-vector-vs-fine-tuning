"""
delta_blocs.py — Règle delta à porte sous forme de blocs, pour l'entraînement des modèles à
attention linéaire (Qwen3.5, Qwen3.6).

En mode entraînement, mlx_lm calcule l'attention linéaire par une boucle sur les tokens
(gated_delta_ops), parce que son noyau Metal n'a pas de dérivée. La boucle garde pour la
rétropropagation un état [H, Dv, Dk] par token et par couche, et son graphe compte des
milliers de nœuds par couche : la mémoire et la durée croissent avec la longueur de séquence
multipliée par la taille de l'état.

La forme par blocs (représentation WY, comme chunk_gated_delta_rule de flash-linear-attention)
calcule le même résultat avec des produits matriciels sur des blocs de C tokens. Seul l'état
aux frontières de blocs est gardé. Dans un bloc, avec G le cumul des log-décroissances et
Kb = β·K :
- A[t, j] = Kb_t · K_j · exp(G_t − G_j) pour j < t ;
- Δ = (I + A)⁻¹ (β·V − (Kb·exp G) S₀) ;
- O = (Q·exp G) S₀ + ((Q Kᵀ) ⊙ exp(G_t − G_j), j ≤ t) Δ ;
- S = exp(G_C) S₀ + (K·exp(G_C − G))ᵀ Δ.
A est strictement triangulaire inférieure : (I + A)⁻¹ s'obtient par demi-blocs
(inverse_unitaire). Le calcul est exact, fait de produits matriciels seulement, et dérivable ;
en float32, il est plus proche d'une référence float64 que la boucle elle-même.

activer() remplace gated_delta_update dans le module qwen3_5 : le chemin d'inférence (noyau)
est inchangé ; le chemin d'entraînement sans masque et à porte scalaire passe par les blocs.
"""
import math

import mlx.core as mx
import mlx.nn as nn

BLOC = 64


def inverse_unitaire(A):
    """(I + A)⁻¹ pour A strictement triangulaire inférieure, par demi-blocs :
    [[X, 0], [Y, Z]]⁻¹ = [[X⁻¹, 0], [−Z⁻¹ Y X⁻¹, Z⁻¹]]. C'est la substitution avant faite par
    blocs : aucune puissance de A n'est formée, contrairement au produit Π (I + (−A)^(2^j)),
    dont les termes intermédiaires deviennent énormes et s'annulent mal en float32 dès que A
    a de grands coefficients. En dessous de 8, le produit nilpotent reste exact."""
    n = A.shape[-1]
    if n <= 8:
        eye = mx.eye(n, dtype=A.dtype)
        M = -A
        T = eye + M
        for _ in range(int(math.log2(n)) - 1):
            M = M @ M
            T = T @ (eye + M)
        return T
    h = n // 2
    X = inverse_unitaire(A[..., :h, :h])
    Z = inverse_unitaire(A[..., h:, h:])
    Y = -(Z @ A[..., h:, :h] @ X)
    haut = mx.concatenate([X, mx.zeros_like(A[..., :h, h:])], axis=-1)
    return mx.concatenate([haut, mx.concatenate([Y, Z], axis=-1)], axis=-2)


def delta_blocs(q, k, v, lg, beta, state, C=None):
    """Mêmes sorties que gated_delta_ops, sans masque. La porte est donnée par son logarithme
    lg [B, T, Hv] : une décroissance forte vaut exactement 0 en float32, et log(0) rendrait
    les cumuls infinis."""
    C = C or BLOC
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if (r := Hv // Hk) > 1:
        q, k = mx.repeat(q, r, -2), mx.repeat(k, r, -2)
    dt = q.dtype
    q, k, v = (x.astype(mx.float32).transpose(0, 2, 1, 3) for x in (q, k, v))
    lg = lg.astype(mx.float32).transpose(0, 2, 1)
    be = beta.astype(mx.float32).transpose(0, 2, 1)
    pad = (-T) % C
    if pad:
        # Des tokens de remplissage à k = 0, β = 0 et décroissance 1 ne changent pas l'état.
        q, k, v = (mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)]) for x in (q, k, v))
        lg, be = (mx.pad(x, [(0, 0), (0, 0), (0, pad)]) for x in (lg, be))
    N = (T + pad) // C
    q, k, v = (x.reshape(B, Hv, N, C, -1) for x in (q, k, v))
    lg, be = lg.reshape(B, Hv, N, C), be.reshape(B, Hv, N, C)

    G = mx.cumsum(lg, axis=-1)
    kb, vb = k * be[..., None], v * be[..., None]
    inf_ou_egal = mx.tril(mx.ones((C, C), dtype=mx.bool_))
    strict = mx.tril(mx.ones((C, C), dtype=mx.float32), -1)
    # exp n'est pris que sous la diagonale : au-dessus, G_t − G_j est positif et déborderait.
    D = mx.exp(mx.where(inf_ou_egal, G[..., :, None] - G[..., None, :], -mx.inf))
    A = (kb @ k.swapaxes(-1, -2)) * D * strict
    Tm = inverse_unitaire(A)
    eG = mx.exp(G)[..., None]
    U = Tm @ vb                      # β·V transformé
    W = Tm @ (kb * eG)               # Kb·exp G transformé
    QK = (q @ k.swapaxes(-1, -2)) * D
    fin = mx.exp(G[..., -1:, None] - G[..., None])   # exp(G_C − G_j), [.., C, 1]

    S = state.astype(mx.float32).swapaxes(-1, -2)    # [B, H, Dk, Dv]
    sorties = []
    for n in range(N):
        delta = U[:, :, n] - W[:, :, n] @ S
        sorties.append((q[:, :, n] * eG[:, :, n]) @ S + QK[:, :, n] @ delta)
        S = mx.exp(G[:, :, n, -1])[..., None, None] * S + (k[:, :, n] * fin[:, :, n]).swapaxes(-1, -2) @ delta
    y = mx.concatenate(sorties, axis=2)[:, :, :T].transpose(0, 2, 1, 3)
    return y.astype(dt), S.swapaxes(-1, -2)


class _CoreRoutage:
    """mlx.core vu par qwen3_next, sauf argpartition, enveloppé dans stop_gradient. Le bloc MoE
    lit les poids des experts choisis par take_along_axis(gates, argpartition(gates)) ; sans
    stop_gradient, la dérivation tente de passer par les indices et échoue. Des indices de tri
    ne portent aucun gradient : le calcul est inchangé."""

    def __getattr__(self, nom):
        return getattr(mx, nom)

    @staticmethod
    def argpartition(*a, **kw):
        return mx.stop_gradient(mx.argpartition(*a, **kw))


def activer():
    """Branche les blocs sur le chemin d'entraînement de qwen3_5 (et qwen3_5_moe, qui en hérite),
    et rend dérivable le routage MoE de qwen3_next, que qwen3_5_moe utilise."""
    import mlx_lm.models.qwen3_next as q3n
    if not isinstance(q3n.mx, _CoreRoutage):
        q3n.mx = _CoreRoutage()
    import mlx_lm.models.gated_delta as gd
    import mlx_lm.models.qwen3_5 as q35
    origine = gd.gated_delta_update
    if getattr(q35.gated_delta_update, "_blocs", False):
        return

    def update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
        if use_kernel or mask is not None:
            return origine(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel)
        # Logarithme de compute_g, sans passer par l'exponentielle.
        lg = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)
        if lg.ndim != 3:
            return origine(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel)
        if state is None:
            state = mx.zeros((q.shape[0], v.shape[2], v.shape[3], q.shape[3]), dtype=mx.float32)
        return delta_blocs(q, k, v, lg, mx.sigmoid(b), state)

    update._blocs = True
    q35.gated_delta_update = update
