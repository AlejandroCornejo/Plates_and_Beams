"""
hybrid_bim3_bim4_conformity.py
------------------------------
1. Demonstrates strict C0 inter-element conformity between a distorted BCN4
   quadrilateral and an adjacent BCN3 triangle across a skewed shared edge,
   verifying machine-precision zero jump across all 15 patch DOFs and plotting
   publication-proportioned 3D shape-function surfaces and edge traces using
   the SciencePlots palette.
2. Solves a coupled hybrid BCN4 + BCN3 plate mesh with skewed internal seams
   for (a) Irons' constant-curvature/twist & constant-shear patch tests and
   (b) uniform transverse loading against the exact Navier-Mindlin solution.
"""

import os
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# =============================================================================
# SciencePlots Styling & Publication Typography Overrides
# =============================================================================
try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "nature"])
except ImportError:
    pass

# Override 'nature' tiny 7pt defaults so labels/ticks are crisp at \textwidth
plt.rcParams.update({
    "text.usetex": False,
    "font.size": 10.5,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.9,
})

# Extract active SciencePlots palette (fallback to exact 'science' hex cycle)
_DEFAULT_SCI_CYCLE = ["#0C5DA5", "#00B945", "#FF9500", "#FF2C00", "#845B97", "#474747"]
_CYCLE = plt.rcParams.get("axes.prop_cycle", None)
SCI_COLORS = _CYCLE.by_key()["color"] if _CYCLE is not None else _DEFAULT_SCI_CYCLE
if len(SCI_COLORS) < 6:
    SCI_COLORS = _DEFAULT_SCI_CYCLE

COL_BIM4 = SCI_COLORS[0]   # #0C5DA5 (Science sapphire blue)
COL_AUX  = SCI_COLORS[1]   # #00B945 (Science emerald green)
COL_BIM3 = SCI_COLORS[2]   # #FF9500 (Science amber)
COL_SEAM = SCI_COLORS[3]   # #FF2C00 (Science vermilion red)
COL_ROT  = SCI_COLORS[4]   # #845B97 (Science purple)
COL_DARK = SCI_COLORS[5]   # #474747 (Science charcoal)

# Locate element modules in current, parent, or grandparent directories
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for candidate in [_THIS_DIR, os.path.dirname(_THIS_DIR), os.path.dirname(os.path.dirname(_THIS_DIR))]:
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import BCN3 as rmp3
import BCN4 as rmp4


class SimpleNode:
    def __init__(self, node_id, x, y):
        self.Id = int(node_id)
        self._x = float(x)
        self._y = float(y)

    def X(self):
        return self._x

    def Y(self):
        return self._y


# 1D 4-point Gauss-Legendre rule on [-1, 1] (exact up to polynomial degree 7)
_GP4 = np.array([-0.8611363115940526, -0.3399810435848563,
                  0.3399810435848563,  0.8611363115940526])
_GW4 = np.array([ 0.3478548451374538,  0.6521451548625461,
                  0.6521451548625461,  0.3478548451374538])


def integrate_uniform_load_quad(elem, q_load):
    """Exact consistent load vector on BCN4 using 4x4 Gauss-Legendre quadrature."""
    f_e = np.zeros(12)
    for i in range(4):
        for j in range(4):
            xi, eta = _GP4[i], _GP4[j]
            weight = _GW4[i] * _GW4[j]
            _, detJ = elem.JacobianInverse(xi, eta)
            Nw = elem.Evaluate_N_w(xi, eta)
            f_e += abs(detJ) * weight * Nw * q_load
    return f_e


def integrate_uniform_load_tri(elem, q_load):
    """Exact consistent load vector on BCN3 using Duffy-collapsed 4x4 quadrature."""
    f_e = np.zeros(9)
    r_pts = 0.5 * (_GP4 + 1.0)
    r_wts = 0.5 * _GW4
    detJ = abs(
        (elem.X[1] - elem.X[0]) * (elem.Y[2] - elem.Y[0])
        - (elem.X[2] - elem.X[0]) * (elem.Y[1] - elem.Y[0])
    )
    for i in range(4):
        r = r_pts[i]
        for j in range(4):
            s = r_pts[j]
            xi = r
            eta = (1.0 - r) * s
            weight = r_wts[i] * r_wts[j] * (1.0 - r)  # sums to 0.5 on unit triangle
            Nw = elem.Evaluate_N_w(xi, eta)
            f_e += detJ * weight * Nw * q_load
    return f_e


def evaluate_element_moments(elem, d_e, xi, eta, is_tri=False):
    """Evaluates (Mx, My, Mxy) via CalculateMxMy or finite-difference fallback on N_theta."""
    if hasattr(elem, "CalculateMxMy"):
        return elem.CalculateMxMy(d_e, xi, eta)

    eps = 1.0e-6
    dNx_dxi  = (elem.Evaluate_N_x(xi + eps, eta) - elem.Evaluate_N_x(xi - eps, eta)) / (2.0 * eps)
    dNx_deta = (elem.Evaluate_N_x(xi, eta + eps) - elem.Evaluate_N_x(xi, eta - eps)) / (2.0 * eps)
    dNy_dxi  = (elem.Evaluate_N_y(xi + eps, eta) - elem.Evaluate_N_y(xi - eps, eta)) / (2.0 * eps)
    dNy_deta = (elem.Evaluate_N_y(xi, eta + eps) - elem.Evaluate_N_y(xi, eta - eps)) / (2.0 * eps)

    if is_tri:
        J = np.array([
            [elem.X[1] - elem.X[0], elem.Y[1] - elem.Y[0]],
            [elem.X[2] - elem.X[0], elem.Y[2] - elem.Y[0]],
        ])
        inv_J = np.linalg.inv(J)
    else:
        inv_J, _ = elem.JacobianInverse(xi, eta)

    dNxdx = inv_J[0, 0] * dNx_dxi + inv_J[0, 1] * dNx_deta
    dNxdy = inv_J[1, 0] * dNx_dxi + inv_J[1, 1] * dNx_deta
    dNydx = inv_J[0, 0] * dNy_dxi + inv_J[0, 1] * dNy_deta
    dNydy = inv_J[1, 0] * dNy_dxi + inv_J[1, 1] * dNy_deta

    D = elem.E * elem.t**3 / (12.0 * (1.0 - elem.nu**2))
    kappa_x  = -np.dot(dNydx, d_e)
    kappa_y  =  np.dot(dNxdy, d_e)
    kappa_xy =  np.dot(dNxdx - dNydy, d_e)
    Mx  = D * (kappa_x + elem.nu * kappa_y)
    My  = D * (kappa_y + elem.nu * kappa_x)
    Mxy = D * 0.5 * (1.0 - elem.nu) * kappa_xy
    return Mx, My, Mxy


# =============================================================================
# Unified 3D Facet Builder & Clean Scientific 3D Axes Formatter
# =============================================================================
def _quad_subfacets(elem, u_global, field="w", n_sub=24):
    dofs = np.asarray(elem.DoFs, dtype=int)
    d_e = u_global[dofs]
    evaluator = {"w": elem.Evaluate_N_w, "tx": elem.Evaluate_N_x, "ty": elem.Evaluate_N_y}[field]

    s = np.linspace(-1.0, 1.0, n_sub + 1)
    P = np.zeros((n_sub + 1, n_sub + 1, 3))
    for j in range(n_sub + 1):
        for i in range(n_sub + 1):
            xi, eta = s[i], s[j]
            Ng = elem.CoodinatesShapeFunctions(xi, eta)
            P[j, i, 0] = np.dot(Ng, elem.X)
            P[j, i, 1] = np.dot(Ng, elem.Y)
            P[j, i, 2] = np.dot(evaluator(xi, eta), d_e)

    facets = []
    for j in range(n_sub):
        for i in range(n_sub):
            facets.append(np.array([P[j, i], P[j, i + 1], P[j + 1, i + 1]]))
            facets.append(np.array([P[j, i], P[j + 1, i + 1], P[j + 1, i]]))
    return facets, P[:, :, 2].ravel()


def _tri_subfacets(elem, u_global, field="w", n_sub=24):
    dofs = np.asarray(elem.DoFs, dtype=int)
    d_e = u_global[dofs]
    evaluator = {"w": elem.Evaluate_N_w, "tx": elem.Evaluate_N_x, "ty": elem.Evaluate_N_y}[field]

    pts = {}
    z_list = []
    for j in range(n_sub + 1):
        for i in range(n_sub + 1 - j):
            xi = i / n_sub
            eta = j / n_sub
            L0 = 1.0 - xi - eta
            x = L0 * elem.X[0] + xi * elem.X[1] + eta * elem.X[2]
            y = L0 * elem.Y[0] + xi * elem.Y[1] + eta * elem.Y[2]
            z = np.dot(evaluator(xi, eta), d_e)
            pts[(i, j)] = np.array([x, y, z])
            z_list.append(z)

    facets = []
    for j in range(n_sub):
        for i in range(n_sub - j):
            facets.append(np.array([pts[(i, j)], pts[(i + 1, j)], pts[(i, j + 1)]]))
            if i + j < n_sub - 1:
                facets.append(np.array([pts[(i + 1, j)], pts[(i + 1, j + 1)], pts[(i, j + 1)]]))
    return facets, np.array(z_list)


def style_3d_axes(ax, box_aspect=(1.0, 0.82, 0.64), zoom=1.16):
    """Enlarges the 3D box inside its panel and applies clean journal pane/grid styling."""
    try:
        ax.set_box_aspect(box_aspect, zoom=zoom)
    except TypeError:
        ax.set_box_aspect(box_aspect)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#D0D0D0")
        axis.set_major_locator(MaxNLocator(4))
        axis._axinfo["grid"]["color"] = "#D8D8D8"
        axis._axinfo["grid"]["linestyle"] = ":"
        axis._axinfo["grid"]["linewidth"] = 0.6

    ax.tick_params(axis="both", which="major", labelsize=9.0, pad=1)
    ax.tick_params(axis="z", which="major", labelsize=9.0, pad=2)


def add_unified_hybrid_surface(ax, quads, tris, u_global, field="w", n_sub=22, alpha=0.86):
    """Renders all BCN4 and BCN3 sub-facets in one Poly3DCollection using SciencePlots colors."""
    all_facets = []
    base_rgb = []
    z_all = []

    rgb_quad = np.array(mcolors.to_rgb(COL_BIM4))
    rgb_tri  = np.array(mcolors.to_rgb(COL_BIM3))

    for el in quads:
        f_q, z_q = _quad_subfacets(el, u_global, field=field, n_sub=n_sub)
        all_facets.extend(f_q)
        base_rgb.extend([rgb_quad] * len(f_q))
        z_all.append(z_q)

    for el in tris:
        f_t, z_t = _tri_subfacets(el, u_global, field=field, n_sub=n_sub)
        all_facets.extend(f_t)
        base_rgb.extend([rgb_tri] * len(f_t))
        z_all.append(z_t)

    facets_arr = np.array(all_facets)
    base_rgb_arr = np.array(base_rgb)
    z_concat = np.concatenate(z_all)

    # Smooth Lambertian shading in normalized coordinates
    pts_flat = facets_arr.reshape(-1, 3)
    mins = pts_flat.min(axis=0)
    span = np.ptp(pts_flat, axis=0)
    ptps = np.where(span > 1e-14, span, 1.0)
    fnorm = (facets_arr - mins) / ptps
    v1 = fnorm[:, 1] - fnorm[:, 0]
    v2 = fnorm[:, 2] - fnorm[:, 0]
    normals = np.cross(v1, v2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(n_len > 1e-15, n_len, 1.0)

    light_dir = np.array([-0.55, -0.55, 0.63])
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.abs(normals @ light_dir)
    intensity = 0.62 + 0.38 * lambert
    shaded_rgb = np.clip(base_rgb_arr * intensity[:, None], 0.0, 1.0)
    rgba = np.column_stack([shaded_rgb, np.full(len(facets_arr), alpha)])

    coll = Poly3DCollection(facets_arr, facecolors=rgba, edgecolors="none", zorder=2)
    ax.add_collection3d(coll)

    ax.set_xlim(pts_flat[:, 0].min(), pts_flat[:, 0].max())
    ax.set_ylim(pts_flat[:, 1].min(), pts_flat[:, 1].max())
    z_min, z_max = z_concat.min(), z_concat.max()
    pad = 0.05 * max(z_max - z_min, 1e-12)
    ax.set_zlim(z_min - pad, z_max + pad)
    return z_min, z_max


# =============================================================================
# PART 1: Two-Element Skewed Interface Conformity (BCN4 + BCN3)
# =============================================================================
def build_two_element_patch(t_val, E=210.0e9, nu=0.3, k=5.0 / 6.0):
    """
    Creates a distorted BCN4 quad [1, 2, 3, 4] and an adjacent BCN3 triangle [2, 5, 3]
    sharing the inclined (skewed) edge 2 -> 3.
    """
    nodes = [
        SimpleNode(1,  0.00, 0.00),
        SimpleNode(2,  1.05, 0.08),  # shared lower vertex of skewed seam
        SimpleNode(3,  0.78, 1.02),  # shared upper vertex of skewed seam
        SimpleNode(4, -0.06, 0.88),
        SimpleNode(5,  1.78, 0.58),  # outer apex of BCN3 triangle
    ]
    n_map = {nd.Id: nd for nd in nodes}
    quad = rmp4.PlateElement4N(1, E, nu, k, t_val, [n_map[1], n_map[2], n_map[3], n_map[4]])
    tri  = rmp3.PlateElement3N(2, E, nu, k, t_val, [n_map[2], n_map[5], n_map[3]])
    quad.InitializeShapeFunctions()
    tri.InitializeShapeFunctions()
    return nodes, quad, tri


def verify_and_plot_shape_conformity():
    print("=" * 88)
    print("PART 1: INTER-ELEMENT C0 CONFORMITY ACROSS A SKEWED BCN4-BCN3 INTERFACE")
    print("=" * 88)

    taus = np.linspace(-1.0, 1.0, 201)
    for label, t_val in [("Very thick (t = 0.60 m)", 0.60),
                         ("Moderately thick (t = 0.25 m)", 0.25),
                         ("Thin (t = 0.001 m)", 0.001)]:
        nodes, quad, tri = build_two_element_patch(t_val)
        n_dofs = 3 * len(nodes)
        dofs_q = np.asarray(quad.DoFs, dtype=int)
        dofs_t = np.asarray(tri.DoFs, dtype=int)

        max_jump_x = max_jump_w = max_jump_tx = max_jump_ty = 0.0
        for dof_idx in range(n_dofs):
            u_unit = np.zeros(n_dofs)
            u_unit[dof_idx] = 1.0
            d_q = u_unit[dofs_q]
            d_t = u_unit[dofs_t]

            for tau in taus:
                xi_q, eta_q = 1.0, tau
                xi_t, eta_t = 0.0, 0.5 * (1.0 + tau)

                xq = np.dot(quad.CoodinatesShapeFunctions(xi_q, eta_q), quad.X)
                yq = np.dot(quad.CoodinatesShapeFunctions(xi_q, eta_q), quad.Y)
                xt = (1.0 - eta_t) * tri.X[0] + eta_t * tri.X[2]
                yt = (1.0 - eta_t) * tri.Y[0] + eta_t * tri.Y[2]
                max_jump_x = max(max_jump_x, np.hypot(xq - xt, yq - yt))

                wq  = np.dot(quad.Evaluate_N_w(xi_q, eta_q), d_q)
                wt  = np.dot(tri.Evaluate_N_w(xi_t, eta_t), d_t)
                txq = np.dot(quad.Evaluate_N_x(xi_q, eta_q), d_q)
                txt = np.dot(tri.Evaluate_N_x(xi_t, eta_t), d_t)
                tyq = np.dot(quad.Evaluate_N_y(xi_q, eta_q), d_q)
                tyt = np.dot(tri.Evaluate_N_y(xi_t, eta_t), d_t)

                max_jump_w  = max(max_jump_w,  abs(wq - wt))
                max_jump_tx = max(max_jump_tx, abs(txq - txt))
                max_jump_ty = max(max_jump_ty, abs(tyq - tyt))

        print(f"{label}:")
        print(f"  Max coordinate mismatch |x_BIM4 - x_BIM3|       = {max_jump_x:.3e}")
        print(f"  Max jump in deflection  |[w_h]|  (all 15 DOFs)  = {max_jump_w:.3e}")
        print(f"  Max jump in rotation    |[tx_h]| (all 15 DOFs)  = {max_jump_tx:.3e}")
        print(f"  Max jump in rotation    |[ty_h]| (all 15 DOFs)  = {max_jump_ty:.3e}\n")

    # -------------------------------------------------------------------------
    # Generate Balanced 2x2 Conformity Figure (9.0 x 7.8 in -> True Journal Scale)
    # -------------------------------------------------------------------------
    nodes_thin, quad_thin, tri_thin = build_two_element_patch(0.001)
    _,          quad_thk,  tri_thk  = build_two_element_patch(0.60)
    n_dofs = 3 * len(nodes_thin)
    dofs_q_thin = np.asarray(quad_thin.DoFs, dtype=int)
    dofs_t_thin = np.asarray(tri_thin.DoFs, dtype=int)
    dofs_q_thk  = np.asarray(quad_thk.DoFs, dtype=int)
    dofs_t_thk  = np.asarray(tri_thk.DoFs, dtype=int)

    u_w2  = np.zeros(n_dofs); u_w2[3]  = 1.0  # w_2 = 1 at shared Node 2
    u_tx2 = np.zeros(n_dofs); u_tx2[4] = 1.0  # theta_{x,2} = 1 at shared Node 2

    fig = plt.figure(figsize=(9.2, 7.8))
    gs = GridSpec(2, 2, figure=fig, left=0.05, right=0.93, bottom=0.08, top=0.90,
                  wspace=0.22, hspace=0.28)

    # Shared figure-level legend at top for the 3D elements + seam
    fig.legend(
        handles=[
            Patch(facecolor=COL_BIM4, edgecolor="none", alpha=0.88, label="BCN4 (Quadrilateral)"),
            Patch(facecolor=COL_BIM3, edgecolor="none", alpha=0.88, label="BCN3 (Triangle)"),
            Line2D([0], [0], color=COL_SEAM, lw=2.4, label="Shared skewed seam $2$–$3$"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=3,
        frameon=True,
        fontsize=10.0,
    )

    panel_specs = [
        (gs[0, 0], u_w2,  "w",  r"(a) Deflection mode $N_w$ ($w_2 = 1$)",            r"$w_h$"),
        (gs[0, 1], u_tx2, "w",  r"(b) Coupled deflection $w_h$ ($\theta_{x,2} = 1$)", r"$w_h$"),
        (gs[1, 0], u_w2,  "tx", r"(c) Coupled rotation $\theta_{x,h}$ ($w_2 = 1$)",   r"$\theta_{x,h}$"),
    ]

    for spec, u_vec, fld, title, z_lbl in panel_specs:
        ax = fig.add_subplot(spec, projection="3d", computed_zorder=False)
        z_floor, _ = add_unified_hybrid_surface(
            ax, [quad_thin], [tri_thin], u_vec, field=fld, n_sub=24, alpha=0.88
        )
        style_3d_axes(ax, box_aspect=(1.0, 0.82, 0.64), zoom=1.16)

        # Base element footprint
        q_loop = [0, 1, 2, 3, 0]
        t_loop = [0, 1, 2, 0]
        ax.plot([quad_thin.X[i] for i in q_loop], [quad_thin.Y[i] for i in q_loop],
                np.full(len(q_loop), z_floor), color=COL_BIM4, lw=0.9, ls="--", alpha=0.75, zorder=1)
        ax.plot([tri_thin.X[i] for i in t_loop], [tri_thin.Y[i] for i in t_loop],
                np.full(len(t_loop), z_floor), color=COL_DARK, lw=0.9, ls="--", alpha=0.75, zorder=1)

        # Exact shared skewed seam curve (2 -> 3)
        eval_q = {"w": quad_thin.Evaluate_N_w, "tx": quad_thin.Evaluate_N_x}[fld]
        xs_seam, ys_seam, zs_seam = [], [], []
        for tau in taus:
            Ng = quad_thin.CoodinatesShapeFunctions(1.0, tau)
            xs_seam.append(np.dot(Ng, quad_thin.X))
            ys_seam.append(np.dot(Ng, quad_thin.Y))
            zs_seam.append(np.dot(eval_q(1.0, tau), u_vec[dofs_q_thin]))
        ax.plot(xs_seam, ys_seam, zs_seam, color=COL_SEAM, lw=2.5, zorder=10)

        ax.view_init(elev=27, azim=-58)
        ax.set_xlabel(r"$x$ [m]", labelpad=5)
        ax.set_ylabel(r"$y$ [m]", labelpad=5)
        ax.set_zlabel(z_lbl, labelpad=4)
        ax.set_title(title, pad=10)

    # -------------------------------------------------------------------------
    # Panel (d): Padded Sub-GridSpec + Box Aspect Matching the 3D Panels
    # -------------------------------------------------------------------------
    sub_gs = gs[1, 1].subgridspec(1, 1, wspace=0.0, hspace=0.0)
    ax4 = fig.add_subplot(sub_gs[0, 0])
    ax4.set_box_aspect(0.76)  # Matches the compact visual box of the 3D panels
    ax4.tick_params(right=False)  # Avoid clash with twinx right-hand ticks

    ax4_r = ax4.twinx()
    ax4_r.set_box_aspect(0.76)

    s_norm = 0.5 * (1.0 + taus)
    s_sub = s_norm[::14]
    tau_sub = taus[::14]

    w_q_thin  = [np.dot(quad_thin.Evaluate_N_w(1.0, tau), u_w2[dofs_q_thin]) for tau in taus]
    w_t_thin  = [np.dot(tri_thin.Evaluate_N_w(0.0, 0.5 * (1 + tau)), u_w2[dofs_t_thin]) for tau in tau_sub]
    w_q_thk   = [np.dot(quad_thk.Evaluate_N_w(1.0, tau), u_w2[dofs_q_thk]) for tau in taus]
    w_t_thk   = [np.dot(tri_thk.Evaluate_N_w(0.0, 0.5 * (1 + tau)), u_w2[dofs_t_thk]) for tau in tau_sub]

    tx_q_thin = [np.dot(quad_thin.Evaluate_N_x(1.0, tau), u_w2[dofs_q_thin]) for tau in taus]
    tx_t_thin = [np.dot(tri_thin.Evaluate_N_x(0.0, 0.5 * (1 + tau)), u_w2[dofs_t_thin]) for tau in tau_sub]
    tx_q_thk  = [np.dot(quad_thk.Evaluate_N_x(1.0, tau), u_w2[dofs_q_thk]) for tau in taus]
    tx_t_thk  = [np.dot(tri_thk.Evaluate_N_x(0.0, 0.5 * (1 + tau)), u_w2[dofs_t_thk]) for tau in tau_sub]

    # Left axis (COL_BIM4): deflection Nw for w2 = 1
    ax4.plot(s_norm, w_q_thin, "-",  color=COL_BIM4, lw=2.0)
    ax4.plot(s_sub,  w_t_thin, "o",  color=COL_BIM3, mfc="white", ms=5.2, mew=1.5)
    ax4.plot(s_norm, w_q_thk,  "--", color=COL_BIM4, lw=1.8)
    ax4.plot(s_sub,  w_t_thk,  "s",  color=COL_BIM3, mfc="white", ms=4.8, mew=1.5)

    # Right axis (COL_ROT): coupled rotation theta_x for w2 = 1
    ax4_r.plot(s_norm, tx_q_thin, "-",  color=COL_ROT, lw=2.0)
    ax4_r.plot(s_sub,  tx_t_thin, "o",  color=COL_BIM3, mfc="white", ms=5.2, mew=1.5)
    ax4_r.plot(s_norm, tx_q_thk,  "--", color=COL_ROT, lw=1.8)
    ax4_r.plot(s_sub,  tx_t_thk,  "s",  color=COL_BIM3, mfc="white", ms=4.8, mew=1.5)

    ax4.set_xlim(0.0, 1.0)
    ax4.set_ylim(-0.08, 1.08)
    ax4_r.set_ylim(-1.65, 0.15)

    ax4.set_xlabel(r"Normalised seam arc-length $s / L_{23}$")
    ax4.set_ylabel(r"Deflection $N_w|_{w_2=1}$", color=COL_BIM4)
    ax4_r.set_ylabel(r"Rotation $\theta_{x,h}|_{w_2=1}$", color=COL_ROT)
    ax4.tick_params(axis="y", colors=COL_BIM4)
    ax4_r.tick_params(axis="y", colors=COL_ROT)
    ax4.grid(True, ls=":", color="#D5D5D5", lw=0.7)
    ax4.set_title(r"(d) Seam trace & $\Phi_k$ adaptation", pad=10)

    # Complete 4-entry legend: Line style = BCN4 thin/thick, Marker = BCN3 thin/thick
    trace_legend = [
        Line2D([0], [0], color=COL_DARK, lw=2.0, ls="-",  label=r"BCN4 (thin, $t=10^{-3}$ m)"),
        Line2D([0], [0], color=COL_DARK, lw=1.8, ls="--", label=r"BCN4 (thick, $t=0.60$ m)"),
        Line2D([0], [0], color="none", marker="o", mec=COL_BIM3, mfc="white", ms=5.2, mew=1.5,
               label=r"BCN3 (thin, $t=10^{-3}$ m)"),
        Line2D([0], [0], color="none", marker="s", mec=COL_BIM3, mfc="white", ms=4.8, mew=1.5,
               label=r"BCN3 (thick, $t=0.60$ m)"),
    ]
    ax4.legend(handles=trace_legend, loc="lower left", fontsize=8.2, frameon=True, framealpha=0.92)

    out_fig1 = os.path.join(_THIS_DIR, "bim3_bim4_shape_conformity.pdf")
    fig.savefig(out_fig1, bbox_inches="tight", pad_inches=0.08)
    print(f"Saved shape-function conformity figure to: {out_fig1}\n")


# =============================================================================
# PART 2: Coupled Hybrid BCN4 + BCN3 Mesh (Patch Tests + Uniform-Load Solve)
# =============================================================================
def build_hybrid_skewed_mesh(N=8, a=1.0, E=210.0e9, nu=0.3, k=5.0 / 6.0, t=0.01):
    """
    Builds an N x N smoothly distorted mesh on [0, a]^2 (N divisible by 4 so
    all segments along the internal seam i = N/2 are inclined):
      - Left subdomain  (i < N // 2) : 4-node BCN4 quadrilaterals
      - Right subdomain (i >= N // 2): 3-node BCN3 triangles
    """
    if N % 4 != 0:
        raise ValueError("Use N divisible by 4 (e.g. 8, 16, 32) so all seam segments are skewed.")

    xs_ref = np.linspace(0.0, a, N + 1)
    ys_ref = np.linspace(0.0, a, N + 1)
    nodes = []
    grid = np.zeros((N + 1, N + 1), dtype=int)
    nid = 1
    for j in range(N + 1):
        for i in range(N + 1):
            x0, y0 = xs_ref[i], ys_ref[j]
            dx = 0.06 * a * np.sin(np.pi * x0 / a) * np.sin(2.0 * np.pi * y0 / a)
            dy = 0.06 * a * np.sin(2.0 * np.pi * x0 / a) * np.sin(np.pi * y0 / a)
            nodes.append(SimpleNode(nid, x0 + dx, y0 + dy))
            grid[j, i] = nid
            nid += 1

    node_map = {nd.Id: nd for nd in nodes}
    quad_elems, tri_elems = [], []
    left_seam_quads = {}
    right_seam_tris = {}
    eid = 1

    for j in range(N):
        for i in range(N):
            n00, n10 = grid[j, i], grid[j, i + 1]
            n11, n01 = grid[j + 1, i + 1], grid[j + 1, i]
            if i < N // 2:
                el = rmp4.PlateElement4N(
                    eid, E, nu, k, t, [node_map[n00], node_map[n10], node_map[n11], node_map[n01]]
                )
                el.InitializeShapeFunctions()
                quad_elems.append(el)
                eid += 1
                if i == (N // 2) - 1:
                    left_seam_quads[j] = (el, node_map[n10], node_map[n11])
            else:
                if (i + j) % 2 == 0:
                    tris = ([n00, n10, n11], [n00, n11, n01])
                    seam_tri_idx = 1
                else:
                    tris = ([n00, n10, n01], [n10, n11, n01])
                    seam_tri_idx = 0

                for local_k, conn in enumerate(tris):
                    el = rmp3.PlateElement3N(eid, E, nu, k, t, [node_map[c] for c in conn])
                    el.InitializeShapeFunctions()
                    tri_elems.append(el)
                    eid += 1
                    if i == (N // 2) and local_k == seam_tri_idx:
                        right_seam_tris[j] = el

    seam_pairs = [
        (left_seam_quads[j][0], right_seam_tris[j], left_seam_quads[j][1], left_seam_quads[j][2])
        for j in range(N)
    ]
    return nodes, quad_elems, tri_elems, seam_pairs


def assemble_hybrid_system(nodes, quad_elems, tri_elems, q_load=0.0):
    n_dofs = 3 * len(nodes)
    rows, cols, vals = [], [], []
    f_global = np.zeros(n_dofs)

    for el in quad_elems:
        K_e = el.CalculateK()
        dofs = np.asarray(el.DoFs, dtype=int)
        rows.append(np.repeat(dofs, len(dofs)))
        cols.append(np.tile(dofs, len(dofs)))
        vals.append(K_e.ravel())
        if abs(q_load) > 0.0:
            f_global[dofs] += integrate_uniform_load_quad(el, q_load)

    for el in tri_elems:
        K_e = el.CalculateK()
        dofs = np.asarray(el.DoFs, dtype=int)
        rows.append(np.repeat(dofs, len(dofs)))
        cols.append(np.tile(dofs, len(dofs)))
        vals.append(K_e.ravel())
        if abs(q_load) > 0.0:
            f_global[dofs] += integrate_uniform_load_tri(el, q_load)

    K_global = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dofs, n_dofs),
    ).tocsr()
    return K_global, f_global


def audit_solved_seam_jump(seam_pairs, u_sol, n_pts=41):
    """Computes max pointwise jump |[w_h]| and ||[theta_h]|| along all solved seam segments."""
    taus = np.linspace(-1.0, 1.0, n_pts)
    max_dw = max_dth = 0.0
    for q_el, t_el, _, _ in seam_pairs:
        d_q = u_sol[np.asarray(q_el.DoFs, dtype=int)]
        d_t = u_sol[np.asarray(t_el.DoFs, dtype=int)]
        for tau in taus:
            eta_t = 0.5 * (1.0 + tau)
            wq  = np.dot(q_el.Evaluate_N_w(1.0, tau), d_q)
            wt  = np.dot(t_el.Evaluate_N_w(0.0, eta_t), d_t)
            txq = np.dot(q_el.Evaluate_N_x(1.0, tau), d_q)
            txt = np.dot(t_el.Evaluate_N_x(0.0, eta_t), d_t)
            tyq = np.dot(q_el.Evaluate_N_y(1.0, tau), d_q)
            tyt = np.dot(t_el.Evaluate_N_y(0.0, eta_t), d_t)
            max_dw  = max(max_dw, abs(wq - wt))
            max_dth = max(max_dth, np.hypot(txq - txt, tyq - tyt))
    return max_dw, max_dth


def exact_navier_center_deflection(a, t, E, nu, k, q_load, n_odd=199):
    """Exact Navier double-Fourier central deflection for hard SS Reissner-Mindlin square plate."""
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    G = E / (2.0 * (1.0 + nu))
    ks = k * G * t
    w_c = 0.0
    for m in range(1, n_odd + 1, 2):
        sin_m = 1.0 if ((m - 1) // 2) % 2 == 0 else -1.0
        for n in range(1, n_odd + 1, 2):
            sin_n = 1.0 if ((n - 1) // 2) % 2 == 0 else -1.0
            q_mn = 16.0 * q_load / (np.pi**2 * m * n)
            lam = (np.pi / a) ** 2 * (m**2 + n**2)
            w_mn = q_mn * (1.0 / (D * lam**2) + 1.0 / (ks * lam))
            w_c += w_mn * sin_m * sin_n
    return w_c


def run_hybrid_patch_and_bending_tests():
    print("=" * 88)
    print("PART 2: COUPLED HYBRID BCN4 + BCN3 MESH (PATCH TESTS & UNIFORM LOAD BENCHMARK)")
    print("=" * 88)

    a = 1.0
    E, nu, k = 210.0e9, 0.3, 5.0 / 6.0

    # --- 2A. Hybrid Constant-Curvature/Twist & Constant-Shear Patch Tests ---
    print(">>> Test 2A: Hybrid Distorted-Mesh Patch Tests (N = 8, BCN4 + BCN3 Coupled) <<<")
    for label, t_val in [("Thick (a/t = 10)", 0.1), ("Thin  (a/t = 1000)", 0.001)]:
        nodes, quads, tris, _ = build_hybrid_skewed_mesh(N=8, a=a, E=E, nu=nu, k=k, t=t_val)
        K_g, _ = assemble_hybrid_system(nodes, quads, tris, q_load=0.0)
        n_dofs = 3 * len(nodes)

        u_curv = np.zeros(n_dofs)
        u_shear = np.zeros(n_dofs)
        fixed_dofs = []
        tol = 1e-12

        for nd in nodes:
            x, y = nd.X(), nd.Y()
            base = 3 * (nd.Id - 1)
            u_curv[base + 0] = 1.0 + 2.0 * x + 3.0 * y + 2.0 * x**2 + 3.0 * x * y + 4.0 * y**2
            u_curv[base + 1] = 3.0 + 3.0 * x + 8.0 * y
            u_curv[base + 2] = -(2.0 + 4.0 * x + 3.0 * y)

            u_shear[base + 0] = 0.5 + 0.02 * x - 0.03 * y
            u_shear[base + 1] = 0.0
            u_shear[base + 2] = 0.0

            if abs(x) < tol or abs(x - a) < tol or abs(y) < tol or abs(y - a) < tol:
                fixed_dofs.extend([base, base + 1, base + 2])

        fixed_dofs = np.array(fixed_dofs, dtype=int)
        free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)
        K_ff_csc = K_g[free_dofs][:, free_dofs].tocsc()
        K_fc = K_g[free_dofs][:, fixed_dofs]

        u_fem_curv = u_curv.copy()
        u_fem_curv[free_dofs] = spsolve(K_ff_csc, -(K_fc @ u_curv[fixed_dofs]))
        err_curv_u = np.linalg.norm(u_fem_curv - u_curv) / np.linalg.norm(u_curv)

        u_fem_shear = u_shear.copy()
        u_fem_shear[free_dofs] = spsolve(K_ff_csc, -(K_fc @ u_shear[fixed_dofs]))
        err_shear_u = np.linalg.norm(u_fem_shear - u_shear) / np.linalg.norm(u_shear)

        D = E * t_val**3 / (12.0 * (1.0 - nu**2))
        Mx_ex, My_ex, Mxy_ex = D * (4.0 + nu * 8.0), D * (8.0 + nu * 4.0), D * 0.5 * (1.0 - nu) * 6.0
        max_m_err = 0.0
        for el in quads:
            d_e = u_fem_curv[np.asarray(el.DoFs, dtype=int)]
            Mx, My, Mxy = evaluate_element_moments(el, d_e, 0.0, 0.0, is_tri=False)
            max_m_err = max(max_m_err, abs(Mx - Mx_ex), abs(My - My_ex), abs(Mxy - Mxy_ex))
        for el in tris:
            d_e = u_fem_curv[np.asarray(el.DoFs, dtype=int)]
            Mx, My, Mxy = evaluate_element_moments(el, d_e, 1.0 / 3.0, 1.0 / 3.0, is_tri=True)
            max_m_err = max(max_m_err, abs(Mx - Mx_ex), abs(My - My_ex), abs(Mxy - Mxy_ex))
        rel_m_err = max_m_err / max(abs(Mx_ex), abs(My_ex), abs(Mxy_ex))

        print(f"  {label}:")
        print(f"    Curvature/twist patch: Rel. DOF err = {err_curv_u:.3e}, Max rel. M err = {rel_m_err:.3e}")
        print(f"    Constant-shear patch : Rel. DOF err = {err_shear_u:.3e}")

    # --- 2B. Hybrid Simply Supported Plate Under Uniform Pressure ---
    print("\n>>> Test 2B: Simply Supported Hybrid BCN4 + BCN3 Plate Under Uniform Load <<<")
    q_load = -1.0e4  # -10 kPa
    u_plot = None
    mesh_plot_data = None

    for label, t_val in [("Thick (a/t = 10)", 0.1), ("Thin  (a/t = 1000)", 0.001)]:
        w_exact = exact_navier_center_deflection(a, t_val, E, nu, k, q_load)
        print(f"\n  {label} — Exact Navier-Mindlin w(a/2, a/2) = {w_exact:.6e} m")
        for N in (8, 16, 32):
            nodes, quads, tris, seam_pairs = build_hybrid_skewed_mesh(
                N=N, a=a, E=E, nu=nu, k=k, t=t_val
            )
            K_g, f_g = assemble_hybrid_system(nodes, quads, tris, q_load=q_load)
            n_dofs = 3 * len(nodes)

            fixed_dofs = set()
            tol = 1e-12
            for nd in nodes:
                base = 3 * (nd.Id - 1)
                on_x = abs(nd.X()) < tol or abs(nd.X() - a) < tol
                on_y = abs(nd.Y()) < tol or abs(nd.Y() - a) < tol
                if on_x or on_y:
                    fixed_dofs.add(base + 0)
                if on_x:
                    fixed_dofs.add(base + 1)
                if on_y:
                    fixed_dofs.add(base + 2)

            fixed_dofs = np.array(sorted(fixed_dofs), dtype=int)
            free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)

            u_sol = np.zeros(n_dofs)
            u_sol[free_dofs] = spsolve(K_g[free_dofs][:, free_dofs].tocsc(), f_g[free_dofs])

            center_nd = min(nodes, key=lambda n: (n.X() - 0.5 * a) ** 2 + (n.Y() - 0.5 * a) ** 2)
            w_fem = u_sol[3 * (center_nd.Id - 1)]
            rel_err = 100.0 * (w_fem - w_exact) / w_exact
            max_dw, max_dth = audit_solved_seam_jump(seam_pairs, u_sol)

            print(f"    Hybrid {N:2d}x{N:<2d} ({len(quads):3d} BCN4 + {len(tris):4d} BCN3): "
                  f"w_c = {w_fem:.6e} m ({rel_err:+.2f}%), "
                  f"seam |[w]| = {max_dw:.2e}, ||[theta]|| = {max_dth:.2e}")

            if np.isclose(t_val, 0.001) and N == 8:
                u_plot = u_sol
                mesh_plot_data = (nodes, quads, tris, seam_pairs, t_val)

    # -------------------------------------------------------------------------
    # Plot Hybrid Mesh + Unified Depth-Sorted Deflected Surface (9.2 x 4.2 in)
    # -------------------------------------------------------------------------
    nodes, quads, tris, seam_pairs, t_val = mesh_plot_data
    D_thin = E * t_val**3 / (12.0 * (1.0 - nu**2))
    w_scale = 100.0 * D_thin / (abs(q_load) * a**4)

    fig = plt.figure(figsize=(9.2, 4.3))
    gs2 = GridSpec(1, 2, figure=fig, left=0.07, right=0.95, bottom=0.13, top=0.84, wspace=0.22)

    fig.legend(
        handles=[
            Patch(facecolor=COL_BIM4, edgecolor=COL_BIM4, alpha=0.55, label="BCN4 subdomain"),
            Patch(facecolor=COL_BIM3, edgecolor=COL_BIM3, alpha=0.55, label="BCN3 subdomain"),
            Line2D([0], [0], color=COL_SEAM, lw=2.5, label="Skewed $C^0$ seam"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.98),
        ncol=3,
        frameon=True,
        fontsize=10.0,
    )

    # Left: 2D Distorted Hybrid Mesh
    ax1 = fig.add_subplot(gs2[0, 0])
    for el in quads:
        poly_x = [el.X[0], el.X[1], el.X[2], el.X[3], el.X[0]]
        poly_y = [el.Y[0], el.Y[1], el.Y[2], el.Y[3], el.Y[0]]
        ax1.fill(poly_x[:-1], poly_y[:-1], facecolor=COL_BIM4, alpha=0.22)
        ax1.plot(poly_x, poly_y, color=COL_BIM4, lw=1.0)

    for el in tris:
        poly_x = [el.X[0], el.X[1], el.X[2], el.X[0]]
        poly_y = [el.Y[0], el.Y[1], el.Y[2], el.Y[0]]
        ax1.fill(poly_x[:-1], poly_y[:-1], facecolor=COL_BIM3, alpha=0.24)
        ax1.plot(poly_x, poly_y, color=COL_BIM3, lw=0.95)

    for _, _, n_a, n_b in seam_pairs:
        ax1.plot([n_a.X(), n_b.X()], [n_a.Y(), n_b.Y()], color=COL_SEAM, lw=2.5, zorder=5)

    ax1.set_aspect("equal")
    ax1.set_xlim(0.0, a)
    ax1.set_ylim(0.0, a)
    ax1.set_xlabel(r"$x$ [m]")
    ax1.set_ylabel(r"$y$ [m]")
    ax1.set_title(r"(a) Distorted hybrid mesh ($8\times 8$)", pad=10)

    # Right: Smooth 3D Sub-Element Interpolated Deflection Surface
    ax2 = fig.add_subplot(gs2[0, 1], projection="3d", computed_zorder=False)
    u_scaled = u_plot * w_scale
    add_unified_hybrid_surface(ax2, quads, tris, u_scaled, field="w", n_sub=10, alpha=0.90)
    style_3d_axes(ax2, box_aspect=(1.0, 1.0, 0.62), zoom=1.18)

    tau_s = np.linspace(-1.0, 1.0, 25)
    for q_el, _, _, _ in seam_pairs:
        dofs_q = np.asarray(q_el.DoFs, dtype=int)
        xs_s = [np.dot(q_el.CoodinatesShapeFunctions(1.0, t_), q_el.X) for t_ in tau_s]
        ys_s = [np.dot(q_el.CoodinatesShapeFunctions(1.0, t_), q_el.Y) for t_ in tau_s]
        zs_s = [np.dot(q_el.Evaluate_N_w(1.0, t_), u_scaled[dofs_q]) for t_ in tau_s]
        ax2.plot(xs_s, ys_s, zs_s, color=COL_SEAM, lw=2.5, zorder=10)

    ax2.view_init(elev=28, azim=-52)
    ax2.set_xlabel(r"$x$ [m]", labelpad=5)
    ax2.set_ylabel(r"$y$ [m]", labelpad=5)
    ax2.set_zlabel(r"$100\,w_h D / (|q_z| a^4)$", labelpad=5)
    ax2.set_title(r"(b) Sub-element cubic deflection $w_h$ ($a/t = 1000$)", pad=10)

    out_fig2 = os.path.join(_THIS_DIR, "bim3_bim4_hybrid_plate_solution.pdf")
    fig.savefig(out_fig2, bbox_inches="tight", pad_inches=0.08)
    print(f"\nSaved hybrid mesh & deflected surface figure to: {out_fig2}")
    plt.show()


if __name__ == "__main__":
    verify_and_plot_shape_conformity()
    run_hybrid_patch_and_bending_tests()