from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Callable

from core.grid import Grid
from core.path import Path

@dataclass(slots=True)
class Agent:
    name: str

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        raise NotImplementedError


class ExampleAgent(Agent):

    def __init__(self):
        super().__init__("Example")

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        nodes = [start]
        while nodes[-1] != goal:
            r, c = nodes[-1]
            neighbors = grid.neighbors4(r, c)

            min_dist = min(grid.manhattan(t.pos, goal) for t in neighbors)
            best_tiles = [
                tile for tile in neighbors
                if grid.manhattan(tile.pos, goal) == min_dist
            ]
            best_tile = best_tiles[random.randint(0, len(best_tiles) - 1)]

            nodes.append(best_tile.pos)

        return Path(nodes)

class DFSAgent(Agent):

    def __init__(self):
        super().__init__("DFS")

    @staticmethod
    def dir_priority(curr, nxt):
        r, c = curr
        nr, nc = nxt

        if nc > c: return 0 #East
        if nr > r: return 1 #South
        if nc < c: return 2 #West
        return 3 #North

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        stack = [start]
        visited = set()
        parent = {start: None}

        while stack:
            curr = stack.pop()

            if curr in visited:
                continue

            visited.add(curr)

            if curr == goal:
                # Rekonstrukcija puta
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node = parent.get(node)
                path.reverse()
                return Path(path)

            r, c = curr

            # 1. uzimamo susede
            neighbors = [t for t in grid.neighbors4(r, c) if t.pos not in visited]

            # 2. sort po ceni pa onda po strani sveta
            neighbors.sort(key=lambda t: (t.cost, DFSAgent.dir_priority(curr, t.pos)))

            # 3. dodavanje u stack
            for tile in reversed(neighbors):
                parent[tile.pos] = curr
                stack.append(tile.pos)

        return Path([])

class BranchAndBoundAgent(Agent):

    def __init__(self):
        super().__init__("BranchAndBound")

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        open_list = [(0, [start])]  # (cost, path)
        best_cost = {start: 0}

        while open_list:
            # best path
            open_list.sort(key=lambda x: (x[0], len(x[1])))
            cost, path = open_list.pop(0)
            curr = path[-1]

            if curr == goal:
                return Path(path)

            r, c = curr
            for tile in grid.neighbors4(r, c):
                nxt = tile.pos
                new_cost = cost + tile.cost

                # bounding
                if nxt not in best_cost or new_cost < best_cost[nxt]:
                    best_cost[nxt] = new_cost
                    open_list.append((new_cost, path + [nxt]))

        return Path([]) # path not found

import heapq

class AStar(Agent):

    def __init__(self):
        super().__init__("AStar")

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        # heap: (total_cost, cost_so_far, current_pos, path)
        heap = [(0, 0, start, [start])]  # (total_cost = cost + heuristic, cost_so_far, position, path)
        best_cost = {start: 0}

        while heap:
            total_cost, cost_so_far, current, path = heapq.heappop(heap)

            if current == goal:
                return Path(path)

            for tile in grid.neighbors4(*current):
                nxt = tile.pos
                new_cost = cost_so_far + tile.cost

                if nxt not in best_cost or new_cost < best_cost[nxt]:
                    best_cost[nxt] = new_cost
                    # Manhattan heuristika
                    heuristic = abs(goal[0] - nxt[0]) + abs(goal[1] - nxt[1])
                    heapq.heappush(heap, (new_cost + heuristic, new_cost, nxt, path + [nxt]))

        return Path([])  # path not found

class DFSWorstAgent(Agent):
    def __init__(self):
        super().__init__("DFSWorst")

    @staticmethod
    def dir_priority(curr, nxt):
        r, c = curr
        nr, nc = nxt

        if nc > c: return 0  # East
        if nr > r: return 1  # South
        if nc < c: return 2  # West
        return 3  # North

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        stack = [start]
        visited = set()
        parent = {start: None}

        while stack:
            curr = stack.pop()

            if curr in visited:
                continue

            visited.add(curr)

            if curr == goal:
                # Rekonstrukcija puta
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node = parent.get(node)
                path.reverse()
                return Path(path)

            r, c = curr

            # 1. uzimamo susede
            neighbors = [t for t in grid.neighbors4(r, c) if t.pos not in visited]

            # 2. sort po ceni pa onda po strani sveta
            neighbors.sort(key=lambda t: (-t.cost, DFSAgent.dir_priority(curr, t.pos)))

            # 3. dodavanje u stack
            for tile in reversed(neighbors):
                parent[tile.pos] = curr
                stack.append(tile.pos)

        return Path([])


class BFSAgent(Agent):

    def __init__(self):
        super().__init__("BFS")

    def find_path(self, grid: Grid, start: tuple[int, int], goal: tuple[int, int]) -> Path:
        queue = deque([start])
        parent = {start: None}
        visited = set([start])

        while queue:
            curr = queue.popleft()

            for tile in grid.neighbors4(*curr):
                nxt = tile.pos

                if nxt == goal:
                    parent[nxt] = curr

                    path = []
                    node = nxt
                    while node is not None:
                        path.append(node)
                        node = parent[node]
                    path.reverse()
                    return Path(path)

                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = curr
                    queue.append(nxt)

        return Path([]) # path not found


AGENTS: dict[str, Callable[[], Agent]] = {
    "Example": ExampleAgent,
    "DFS": DFSAgent,
    "BranchAndBound": BranchAndBoundAgent,
    "BFS": BFSAgent,
    "AStar": AStar,
    "DFSWorst": DFSWorstAgent
}


def create_agent(name: str) -> Agent:
    if name not in AGENTS:
        raise ValueError(f"Unknown agent '{name}'. Available: {', '.join(AGENTS.keys())}")
    return AGENTS[name]()
