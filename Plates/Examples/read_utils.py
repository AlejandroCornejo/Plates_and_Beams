import numpy as np
import matplotlib.pyplot as plt
import node as node

def GetNodesList(nodes_array, node_ids_array):
    nodes_classes = []
    for node_id in node_ids_array:
        nodes_classes.append(nodes_array[node_id-1])  # node_id starts at 1
    return nodes_classes

def read_mdpa_nodes_as_objects(file_path):
    """
    Reads node data from a Kratos .mdpa file and returns a list of Node objects.

    Parameters:
    - file_path (str): Path to the .mdpa file.

    Returns:
    - list: A list of Node instances.
    """
    nodes = []
    with open(file_path, 'r') as f:
        lines = f.readlines()

    in_nodes_section = False

    for line in lines:
        line = line.strip()
        if line.startswith("Begin Nodes"):
            in_nodes_section = True
            continue
        elif line.startswith("End Nodes"):
            break

        if in_nodes_section and line and not line.startswith("//"):
            parts = line.split()
            if len(parts) >= 4:
                node_id = int(parts[0])
                x, y = float(parts[1]), float(parts[2])  # Ignore z
                class_node = node.Node(node_id, [x, y])
                nodes.append(class_node)
    return nodes

def read_mdpa_elements_to_objects(file_path, all_nodes, E, nu, k, t, ElementClass):
    """
    Reads elements from mdpa and returns list of ElementClass instances with node references.

    Parameters:
    - file_path (str): Path to the mdpa file.
    - all_nodes (list of Node): Previously loaded nodes.
    - E, nu, k, t: Material and geometric parameters for element constructor.
    - ElementClass: The class of the element to instantiate.

    Returns:
    - List of ElementClass instances
    """
    elements = []
    with open(file_path, 'r') as f:
        lines = f.readlines()

    in_elements_section = False

    for line in lines:
        line = line.strip()
        if line.startswith("Begin Elements") or line.startswith("Begin Geometries"):
            in_elements_section = True
            continue
        elif line.startswith("End Elements") or line.startswith("End Geometries"):
            break

        if in_elements_section and line and not line.startswith("//"):
            parts = line.split()
            if len(parts) >= 6:
                # element id (not used here, but can be saved if needed)
                element_id = int(parts[0])
                # skip property id parts[1]
                node_ids = list(map(int, parts[2:6]))  # 4 nodes
                node_list = GetNodesList(all_nodes, node_ids)
                element = ElementClass(element_id, E, nu, k, t, node_list)
                elements.append(element)

    return elements


def read_mdpa_elements_to_objects_triangles(file_path, all_nodes, E, nu, k, t, ElementClass):
    """
    Reads elements from mdpa and returns list of ElementClass instances with node references.

    Parameters:
    - file_path (str): Path to the mdpa file.
    - all_nodes (list of Node): Previously loaded nodes.
    - E, nu, k, t: Material and geometric parameters for element constructor.
    - ElementClass: The class of the element to instantiate.

    Returns:
    - List of ElementClass instances
    """
    elements = []
    with open(file_path, 'r') as f:
        lines = f.readlines()

    in_elements_section = False

    for line in lines:
        line = line.strip()
        if line.startswith("Begin Elements") or line.startswith("Begin Geometries"):
            in_elements_section = True
            continue
        elif line.startswith("End Elements") or line.startswith("End Geometries"):
            break

        if in_elements_section and line and not line.startswith("//"):
            parts = line.split()
            if len(parts) >= 5:
                # element id (not used here, but can be saved if needed)
                element_id = int(parts[0])
                # skip property id parts[1]
                node_ids = list(map(int, parts[2:5]))  # 4 nodes
                node_list = GetNodesList(all_nodes, node_ids)
                element = ElementClass(element_id, E, nu, k, t, node_list)
                elements.append(element)

    return elements

def read_submodelpart_node_ids(file_path, submodelpart_name):
    """
    Reads node IDs from a given submodelpart in the mdpa file.

    Parameters
    ----------
    file_path : str
        Path to the .mdpa file.
    submodelpart_name : str
        Name of the submodelpart to extract (e.g., "DISPLACEMENT_deflection").

    Returns
    -------
    list of int
        Node IDs listed in the specified SubModelPartNodes block.
    """
    node_ids = []
    with open(file_path, 'r') as f:
        lines = f.readlines()

    in_target_submodelpart = False
    in_submodelpart_nodes = False

    for line in lines:
        line = line.strip()

        if line.startswith(f"Begin SubModelPart {submodelpart_name}"):
            in_target_submodelpart = True
            continue
        elif line.startswith("End SubModelPart") and in_target_submodelpart:
            break

        if in_target_submodelpart:
            if line.startswith("Begin SubModelPartNodes"):
                in_submodelpart_nodes = True
                continue
            elif line.startswith("End SubModelPartNodes"):
                in_submodelpart_nodes = False
                continue

            if in_submodelpart_nodes and line:
                node_ids.append(int(line))
    return node_ids

def plot(nodes, DoF):
    x = [node.X() for node in nodes]
    y = [node.Y() for node in nodes]
    if DoF == 0:
        label = "Deflection w"
        w = [node.w for node in nodes]
    elif DoF == 1:
        w = [node.rot_x for node in nodes]
        label = "Rotation θ_x"
    elif DoF == 2:
        w = [node.rot_y for node in nodes]
        label = "Rotation θ_y"

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(x, y, c=w, cmap='plasma', marker='o')
    plt.colorbar(sc, label=label)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(label)
    plt.axis('equal')
    plt.grid(True)
    plt.show()

def plot_surface(nodes, DoF, grid_resolution=50, cmap='coolwarm'):
    # Extract coordinates and deflections
    x = np.array([node.X() for node in nodes])
    y = np.array([node.Y() for node in nodes])
    if DoF == 0:
        z = np.array([node.w for node in nodes])
    elif DoF == 1:
        z = np.array([node.rot_x for node in nodes])
    elif DoF == 2:
        z = np.array([node.rot_y for node in nodes])

    # Create a grid over the domain
    grid_x, grid_y = np.mgrid[
        min(x):max(x):complex(grid_resolution),
        min(y):max(y):complex(grid_resolution)
    ]

    # Interpolate the scattered data on the grid
    grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')

    # Plotting
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Create the surface plot
    surf = ax.plot_surface(grid_x, grid_y, grid_z, cmap=cmap, edgecolor='none')

    # Add labels and color bar
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    if DoF == 0:
        zlabel = 'Deflection w'
    elif DoF == 1:
        zlabel = 'Rotation θ_x'
    elif DoF == 2:
        zlabel = 'Rotation θ_y'

    ax.set_zlabel(zlabel)
    ax.set_title(zlabel)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='w')

    plt.tight_layout()
    plt.show()


def Calculate_q_load(x, y, E, nu):
    factor_1 = E / 12 / (1-nu**2)
    factor_2 = (5*x**2 - 5*x + 1)
    factor_3 = (5*y**2 - 5*y + 1)
    return factor_1 * (12*y*(y-1)*factor_2*(2*y**2*(y-1)**2+x*(x-1)*factor_3) +
                          12*x*(x-1)*factor_3*(2*x**2*(x-1)**2+y*(y-1)*factor_2))
