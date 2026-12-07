import os
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

# Plate element & utility modules live two directories above this script
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import BCN4 as bcn4_mod
import BCN3 as bcn3_mod
from read_utils import read_mdpa_nodes_as_objects, read_submodelpart_node_ids, plot


# =============================================================================
# User Configuration
# =============================================================================
ELEMENT_TYPE = "BCN4"               # "BCN4" (quad) or "BCN3" (tri)
MESH_FILE    = "Morley_50_50.mdpa"  # Inside ./raw_geom/

# Material & loading properties (Morley skew plate)
E   = 10.92        # Young's modulus
t   = 0.1          # Thickness (0.1 = thin, 1.0 = intermediate, 10.0 = thick)
nu  = 0.3          # Poisson's ratio
k   = 5.0 / 6.0    # Shear correction factor
q   = -1.0e-8      # Uniform transverse load


# =============================================================================
# Mesh Reader & Consistent Load Helper
# =============================================================================
def read_mdpa_elements(file_path, all_nodes, E, nu, k, t, element_type="BCN4"):
    """
    Reads 'Begin Geometries Quadrilateral3D4' or 'Triangle3D3' blocks from an
    .mdpa file. If element_type == 'BCN3' and the file contains quads, each
    quadrilateral is automatically split into two BCN3 triangles along its
    shorter diagonal.
    """
    node_map = {n.Id: n for n in all_nodes}
    elements = []
    section = None
    next_id = 1

    with open(file_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line.startswith("Begin Geometries Quadrilateral3D4"):
                section = "quad"
                continue
            elif line.startswith("Begin Geometries Triangle3D3"):
                section = "tri"
                continue
            elif line.startswith("End Geometries"):
                section = None
                continue

            if not section or not line or line.startswith("//"):
                continue

            parts = line.split()
            if section == "quad" and len(parts) >= 5:
                elem_id = int(parts[0])
                nids = [int(p) for p in parts[1:5]]
                q_nodes = [node_map[nid] for nid in nids]

                if element_type == "BCN4":
                    elements.append(
                        bcn4_mod.PlateElement4N(elem_id, E, nu, k, t, q_nodes)
                    )
                elif element_type == "BCN3":
                    # Split along the shorter diagonal for better triangle quality
                    d02 = np.hypot(
                        q_nodes[2].X() - q_nodes[0].X(),
                        q_nodes[2].Y() - q_nodes[0].Y(),
                    )
                    d13 = np.hypot(
                        q_nodes[3].X() - q_nodes[1].X(),
                        q_nodes[3].Y() - q_nodes[1].Y(),
                    )
                    if d02 <= d13:
                        tris = (
                            [q_nodes[0], q_nodes[1], q_nodes[2]],
                            [q_nodes[0], q_nodes[2], q_nodes[3]],
                        )
                    else:
                        tris = (
                            [q_nodes[0], q_nodes[1], q_nodes[3]],
                            [q_nodes[1], q_nodes[2], q_nodes[3]],
                        )
                    for tri_nodes in tris:
                        elements.append(
                            bcn3_mod.PlateElement3N(next_id, E, nu, k, t, tri_nodes)
                        )
                        next_id += 1
                else:
                    raise ValueError(f"Unknown ELEMENT_TYPE: {element_type}")

            elif section == "tri" and len(parts) >= 4:
                if element_type != "BCN3":
                    raise ValueError(
                        "Triangle3D3 geometry found; set ELEMENT_TYPE = 'BCN3'."
                    )
                elem_id = int(parts[0])
                nids = [int(p) for p in parts[1:4]]
                t_nodes = [node_map[nid] for nid in nids]
                elements.append(
                    bcn3_mod.PlateElement3N(elem_id, E, nu, k, t, t_nodes)
                )

    return elements


def assemble_uniform_load(element, q):
    """Consistent load vector for a constant transverse pressure q (BCN3 & BCN4)."""
    n_local = len(element.DoFs)
    f_b = np.zeros(n_local, dtype=float)
    quad_pts = getattr(element, "gauss_quadrature", element.gauss_quadrature_8x8)

    for xi_ip, eta_ip, weight in quad_pts:
        Nw = element.Evaluate_N_w(xi_ip, eta_ip)
        _, detJ = element.JacobianInverse(xi_ip, eta_ip)
        f_b += abs(detJ) * weight * Nw * q

    return f_b


# =============================================================================
# Main Run
# =============================================================================
def main():
    mdpa_path = os.path.join(_THIS_DIR, "raw_geom", MESH_FILE)

    print(f"Element: {ELEMENT_TYPE} | Mesh: {mdpa_path}")
    print(f"Material: E={E}, nu={nu}, k={k:.4f}, t={t}, q={q}\n")

    nodes = read_mdpa_nodes_as_objects(mdpa_path)
    elements = read_mdpa_elements(mdpa_path, nodes, E, nu, k, t, ELEMENT_TYPE)
    fixed_w_nodes_id = read_submodelpart_node_ids(mdpa_path, "fixed")

    print(f"Nodes: {len(nodes)} | Elements: {len(elements)} | Fixed w nodes: {len(fixed_w_nodes_id)}")

    n_dofs = 3 * len(nodes)  # [w, theta_x, theta_y] per node
    f = np.zeros(n_dofs, dtype=float)

    t0 = time.perf_counter()
    rows_list, cols_list, vals_list = [], [], []

    for elem in elements:
        elem.InitializeShapeFunctions()
        K_local = elem.CalculateK()
        dofs = np.asarray(elem.DoFs, dtype=int)
        f[dofs] += assemble_uniform_load(elem, q)

        rows_list.append(np.repeat(dofs, K_local.shape[0]))
        cols_list.append(np.tile(dofs, K_local.shape[1]))
        vals_list.append(K_local.ravel())

    K_global = sp.coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_dofs, n_dofs),
    ).tocsr()
    print(f"Assembled K in {time.perf_counter() - t0:.2f} s (nnz = {K_global.nnz}).")

    # Soft simply supported BCs: fix only w on 'fixed' submodelpart
    fixed_dofs = np.array([3 * (nid - 1) for nid in fixed_w_nodes_id], dtype=int)
    free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)

    Kff = K_global[free_dofs][:, free_dofs].tocsr()
    f_bc = f.copy()
    f_bc[fixed_dofs] = 0.0
    rhs = f_bc[free_dofs]

    t_solve = time.perf_counter()
    try:
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(Kff)
        disp_free = ml.solve(rhs, accel="cg", tol=1e-12, maxiter=1500)
    except ImportError:
        disp_free = factorized(Kff.tocsc())(rhs)
    print(f"Solved {Kff.shape[0]} free DOFs in {time.perf_counter() - t_solve:.2f} s.")

    displacements = np.zeros(n_dofs, dtype=float)
    displacements[free_dofs] = disp_free
    reactions = K_global @ displacements - f_bc

    for n in nodes:
        idx = 3 * (n.Id - 1)
        n.w = displacements[idx]
        n.rot_x = displacements[idx + 1]
        n.rot_y = displacements[idx + 2]
        n.node_reaction = reactions[idx]

    # -------------------------------------------------------------------------
    # Center Deflection & Principal Bending Moments
    # -------------------------------------------------------------------------
    cx = float(np.mean([n.X() for n in nodes]))
    cy = float(np.mean([n.Y() for n in nodes]))
    center_node = min(nodes, key=lambda n: (n.X() - cx) ** 2 + (n.Y() - cy) ** 2)

    center_elems = [
        e for e in elements
        if min(e.X) - 1e-9 <= cx <= max(e.X) + 1e-9
        and min(e.Y) - 1e-9 <= cy <= max(e.Y) + 1e-9
    ]

    Mx_c = My_c = Mxy_c = 0.0
    for elem in center_elems:
        d_e = displacements[np.asarray(elem.DoFs, dtype=int)]
        # Uses each element's default centroid: (0, 0) for BCN4, (1/3, 1/3) for BCN3
        Mx_e, My_e, Mxy_e = elem.CalculateMxMy(d_e)
        Mx_c += Mx_e
        My_c += My_e
        Mxy_c += Mxy_e

    Mx_c /= len(center_elems)
    My_c /= len(center_elems)
    Mxy_c /= len(center_elems)

    avg_m = 0.5 * (Mx_c + My_c)
    rad_m = np.hypot(0.5 * (Mx_c - My_c), Mxy_c)
    M1 = avg_m + rad_m
    M2 = avg_m - rad_m

    print("\nResults:")
    print(
        f"  Center deflection w_c (node {center_node.Id}, "
        f"x={center_node.X():.4f}, y={center_node.Y():.4f}): {center_node.w:.10e}"
    )
    print(f"  Center moments (avg over {len(center_elems)} elem(s)):")
    print(f"    M1 = {M1:.10e}")
    print(f"    M2 = {M2:.10e}")

    # Optional plotting
    # plot(nodes, 0)


if __name__ == "__main__":
    main()