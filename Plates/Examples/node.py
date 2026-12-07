
import numpy as np

#----------------------------------------------------------------
class Node:
    """
    Represents a node in the finite element mesh.

    Parameters
    ----------
    coordinates : array-like
        Coordinates of the node in the form [x, y].
    """
    def __init__(self, Id, coordinates):
        self.coordinates = np.array(coordinates)
        self.Id = Id

        self.w = 0.0
        self.rot_x = 0.0
        self.rot_y = 0.0

        self.reaction_force = 0.0

        self.qz = 0.0
    
    def X(self):
        """Returns the x-coordinate of the node."""
        return self.coordinates[0]
    
    def Y(self):
        """Returns the y-coordinate of the node."""
        return self.coordinates[1]
#----------------------------------------------------------------