import heapq
from swarm_rescue.solutions.grid_graph import GridGraph
import numpy as np

def astar(target, start, graph: GridGraph):

    came_from = {}
    distance_to_start = np.full_like(graph.grid, np.inf, dtype = float)
    distance_to_start[start] = 0.0
    candidates = []
    heapq.heappush(candidates, (graph.heuristic(start, target), start))

    while candidates:
        current_d, current = heapq.heappop(candidates)
        if current_d > distance_to_start[current] + graph.heuristic(current, target):
            continue
        if current == target:
            break
        for n,c in graph.neighbors(current):
            tentative = distance_to_start[current] + c
            if tentative < distance_to_start[n]:
                distance_to_start[n] = tentative
                came_from[n] = current
                heapq.heappush(candidates, ((graph.heuristic(n, target) + tentative), n))
    if current != target:
        return None
    return came_from


        
        



