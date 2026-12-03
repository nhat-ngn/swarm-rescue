import numpy as np
import math
from swarm_rescue.simulation.utils.grid import Grid
from scipy.ndimage import binary_dilation

directions = {
    (-1, -1):np.sqrt(2), (-1, 0):1.0, (-1, 1):np.sqrt(2),
    (0, -1):1.0, (0, 1):1.0,
    (1, -1):np.sqrt(2), (1, 0):1.0, (1, 1):np.sqrt(2) 
}

class GridGraph():

    def __init__(self, grid: Grid):
        self.blocked = grid.blocked.copy() if hasattr(grid, "blocked") else binary_dilation(grid.grid > 0.5, iterations=3)
        self.grid = grid.grid # shape (grid.x_max_grid, grid.y_max_grid)

    def neighbors(self, node) -> list[tuple[np.ndarray, float]]:
        neighbors = []
        for (dx, dy), c in directions.items():
            if (dx, dy) == (0, 0):
                continue
            nx, ny = node[0] + dx, node[1] + dy
            if (0 <= nx < self.grid.shape[0]) and (0 <= ny < self.grid.shape[1]):
                if self.blocked[nx, ny]:
                    continue
                else:
                    if abs(self.grid[nx, ny]) <= 0.5:
                        c *= 1.5
                    neighbors.append([(nx, ny), c])
        return neighbors

    def heuristic(self, node_a, node_b):
        return math.hypot(node_a[0] - node_b[0], node_a[1] - node_b[1])