from __future__ import annotations

import heapq
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Map parsing / data model
# ---------------------------------------------------------------------------


def _tokenize_row(raw: str) -> List[str]:
    tokens: List[str] = []
    for char in raw.strip():
        if char.isspace():
            continue
        tokens.append(char.upper())
    return tokens


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int
    cells: Tuple[Tuple[str, ...], ...]
    start: Tuple[int, int]  # First start for backward compatibility
    goals: Tuple[Tuple[int, int], ...]
    starts: Tuple[Tuple[int, int], ...]  # All starts for genetic algorithm

    @classmethod
    def from_raw_rows(cls, rows: int, cols: int, raw_rows: Sequence[str], allow_multiple_starts: bool = False) -> "Grid":
        parsed_rows: List[List[str]] = []
        starts: List[Tuple[int, int]] = []
        goals: List[Tuple[int, int]] = []

        if len(raw_rows) != rows:
            raise ValueError("Number of provided rows does not match dimension.")

        for r, line in enumerate(raw_rows):
            tokens = _tokenize_row(line)
            if len(tokens) != cols:
                raise ValueError(f"Row {r} expected {cols} columns, got {len(tokens)}.")
            parsed_row: List[str] = []
            for c, raw_token in enumerate(tokens):
                token = raw_token.upper()
                if token == "S":
                    starts.append((r, c))
                if token == "G":
                    goals.append((r, c))
                parsed_row.append(token)
            parsed_rows.append(parsed_row)

        if not starts:
            raise ValueError("Missing starting position 'S'.")
        if not allow_multiple_starts and len(starts) > 1:
            raise ValueError("Only one starting position is supported.")
        if not goals:
            raise ValueError("At least one victim 'G' is required.")

        frozen_rows = tuple(tuple(row) for row in parsed_rows)
        return cls(
            rows=rows,
            cols=cols,
            cells=frozen_rows,
            start=starts[0],  # First start for backward compatibility
            goals=tuple(goals),
            starts=tuple(starts),
        )

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def cell(self, row: int, col: int) -> str:
        return self.cells[row][col]

    def traversal_cost(self, row: int, col: int, arrival_time: int) -> int:
        value = self.cell(row, col)
        if value in {"S", "G"}:
            return 1
        if value == "L":
            cycle_pos = arrival_time % 20
            return 1 if cycle_pos < 10 else 10
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"Invalid cell value '{value}' at {(row, col)}") from exc


def parse_map_from_lines(lines: Iterable[str], allow_multiple_starts: bool = False) -> Grid:
    iterator = iter(lines)
    try:
        dims_line = next(iterator).strip()
    except StopIteration as exc:
        raise ValueError("Missing dimension line.") from exc
    if not dims_line:
        raise ValueError("Dimension line cannot be empty.")
    parts = dims_line.split()
    if len(parts) != 2:
        raise ValueError("Dimension line must contain two integers.")
    rows, cols = map(int, parts)
    raw_rows = [line.rstrip("\n") for _, line in zip(range(rows), iterator)]
    if len(raw_rows) < rows:
        raise ValueError("Insufficient rows for the declared dimensions.")
    return Grid.from_raw_rows(rows, cols, raw_rows, allow_multiple_starts=allow_multiple_starts)


# ---------------------------------------------------------------------------
# Search core
# ---------------------------------------------------------------------------

Action = str

MOVES: Tuple[Tuple[Action, int, int, bool], ...] = (
    ("UP", -1, 0, False),
    ("DOWN", 1, 0, False),
    ("LEFT", 0, -1, False),
    ("RIGHT", 0, 1, False),
    ("STAY", 0, 0, True),
)


@dataclass(frozen=True)
class SearchResult:
    cost: int
    actions: List[Action]
    expanded_nodes: int
    opened_nodes: int


class SearchLogger:
    def __init__(self, log_path: Optional[str], algorithm_name: str) -> None:
        self._log_path = Path(log_path) if log_path else None
        self._lines: List[str] = []
        self._algorithm_name = algorithm_name

    def log(self, message: str) -> None:
        if self._log_path:
            self._lines.append(message)

    def finalize(
        self,
        total_pushes: int,
        total_pops: int,
        result: Optional[SearchResult],
    ) -> None:
        if not self._log_path:
            return
        header = [
            f"Algorithm: {self._algorithm_name}",
            f"Total pushes: {total_pushes}",
            f"Total pops: {total_pops}",
        ]
        if result:
            header.append(f"Optimal cost: {result.cost}")
            header.append(f"Action count: {len(result.actions)}")
        header.append("=== Trace ===")
        content = "\n".join(header + self._lines)
        self._log_path.write_text(content, encoding="utf-8")


def _goal_bitmask(grid: Grid) -> Tuple[Dict[Tuple[int, int], int], int]:
    mapping: Dict[Tuple[int, int], int] = {}
    for idx, goal in enumerate(grid.goals):
        mapping[goal] = 1 << idx
    required = (1 << len(grid.goals)) - 1
    return mapping, required


def _neighbors(
    grid: Grid,
    row: int,
    col: int,
    current_cost: int,
) -> Iterator[Tuple[Action, int, int, int]]:
    for action, dr, dc, is_stay in MOVES:
        nr = row + dr
        nc = col + dc
        if is_stay:
            yield action, row, col, 1
            continue
        if not grid.in_bounds(nr, nc):
            continue
        step_cost = grid.traversal_cost(nr, nc, current_cost)
        yield action, nr, nc, step_cost


def _reconstruct_actions(
    parents: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], Action]],
    final_key: Tuple[int, int, int, int],
) -> List[Action]:
    actions: List[Action] = []
    cursor = final_key
    while cursor in parents:
        parent_key, action = parents[cursor]
        actions.append(action)
        cursor = parent_key
    actions.reverse()
    return actions


def _search(
    grid: Grid,
    *,
    heuristic: Optional[callable[[int, int, int], int]],
    algorithm_name: str,
    log_path: Optional[str],
) -> SearchResult:
    goal_bits, required_bits = _goal_bitmask(grid)
    start_bits = goal_bits.get(grid.start, 0)
    # State key includes (row, col, visited, time) to handle STAY actions properly
    start_key = (grid.start[0], grid.start[1], start_bits, 0)

    frontier: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
    counter = 0
    heapq.heappush(frontier, (0, counter, start_key))

    cost_so_far: Dict[Tuple[int, int, int, int], int] = {start_key: 0}
    parents: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], Action]] = {}

    logger = SearchLogger(log_path, algorithm_name)

    expansions = 0
    pushes = 1

    while frontier:
        priority, _, state_key = heapq.heappop(frontier)
        g_cost = cost_so_far[state_key]
        row, col, visited, time = state_key
        expansions += 1
        h_val = heuristic(row, col, visited) if heuristic else 0
        logger.log(f"POP state={state_key} g={g_cost} h={h_val} f={priority}")

        if visited == required_bits:
            actions = _reconstruct_actions(parents, state_key)
            result = SearchResult(
                cost=g_cost,
                actions=actions,
                expanded_nodes=expansions,
                opened_nodes=pushes,
            )
            logger.finalize(pushes, expansions, result)
            return result

        for action, nr, nc, step_cost in _neighbors(grid, row, col, time):
            if step_cost <= 0:
                continue
            new_cost = g_cost + step_cost
            new_time = time + step_cost
            new_visited = visited | goal_bits.get((nr, nc), 0)
            next_key = (nr, nc, new_visited, new_time)
            if new_cost >= cost_so_far.get(next_key, float("inf")):
                continue
            cost_so_far[next_key] = new_cost
            parents[next_key] = (state_key, action)
            counter += 1
            h_val = heuristic(nr, nc, new_visited) if heuristic else 0
            priority = new_cost + h_val
            heapq.heappush(frontier, (priority, counter, next_key))
            pushes += 1
            logger.log(
                f"PUSH state={next_key} via={action} g={new_cost} h={h_val} f={priority}"
            )

    logger.finalize(pushes, expansions, None)
    raise RuntimeError("Failed to reach all victims.")


def uniform_cost_search(grid: Grid, *, log_path: Optional[str] = None) -> SearchResult:
    return _search(
        grid,
        heuristic=lambda *_: 0,
        algorithm_name="Uniform Cost Search",
        log_path=log_path,
    )


def max_manhattan_heuristic_builder(grid: Grid):
    goal_bits, _ = _goal_bitmask(grid)

    def heuristic(row: int, col: int, visited: int) -> int:
        max_distance = 0
        for goal, bit in goal_bits.items():
            if visited & bit:
                continue
            gr, gc = goal
            max_distance = max(max_distance, abs(row - gr) + abs(col - gc))
        return max_distance

    return heuristic


def a_star_search(grid: Grid, *, log_path: Optional[str] = None) -> SearchResult:
    heuristic = max_manhattan_heuristic_builder(grid)
    return _search(
        grid,
        heuristic=heuristic,
        algorithm_name="A* Search",
        log_path=log_path,
    )


# ---------------------------------------------------------------------------
# Genetic Algorithm for Multi-Ambulance Assignment
# ---------------------------------------------------------------------------


def find_route_time_for_ambulance(
    grid: Grid, start: Tuple[int, int], assigned_goals: List[Tuple[int, int]]
) -> float:
    """Find optimal route time for an ambulance to visit assigned goals."""
    if not assigned_goals:
        return 0.0

    # Create a mapping for assigned goals only
    assigned_goal_bits: Dict[Tuple[int, int], int] = {}
    for idx, goal in enumerate(assigned_goals):
        assigned_goal_bits[goal] = 1 << idx
    required_bits = (1 << len(assigned_goals)) - 1

    # Heuristic: max Manhattan distance to unvisited assigned goals
    def filtered_heuristic(row: int, col: int, visited: int) -> int:
        max_distance = 0
        for goal in assigned_goals:
            bit = assigned_goal_bits[goal]
            if visited & bit:
                continue
            gr, gc = goal
            max_distance = max(max_distance, abs(row - gr) + abs(col - gc))
        return max_distance

    start_bits = assigned_goal_bits.get(start, 0)
    start_key = (start[0], start[1], start_bits, 0)

    frontier: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
    counter = 0
    heapq.heappush(frontier, (0, counter, start_key))

    cost_so_far: Dict[Tuple[int, int, int, int], int] = {start_key: 0}
    parents: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], Action]] = {}

    while frontier:
        priority, _, state_key = heapq.heappop(frontier)
        g_cost = cost_so_far[state_key]
        row, col, visited, time = state_key

        if visited == required_bits:
            return float(g_cost)

        for action, nr, nc, step_cost in _neighbors(grid, row, col, time):
            if step_cost <= 0:
                continue
            new_cost = g_cost + step_cost
            new_time = time + step_cost
            # Only mark goals that are in assigned_goals
            new_visited = visited | assigned_goal_bits.get((nr, nc), 0)
            next_key = (nr, nc, new_visited, new_time)
            if new_cost >= cost_so_far.get(next_key, float("inf")):
                continue
            cost_so_far[next_key] = new_cost
            parents[next_key] = (state_key, action)
            counter += 1
            h_val = filtered_heuristic(nr, nc, new_visited)
            priority = new_cost + h_val
            heapq.heappush(frontier, (priority, counter, next_key))

    return float("inf")


def genetic_algorithm(
    grid: Grid,
    *,
    population_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.1,
    crossover_rate: float = 0.8,
    elite_size: int = 5,
) -> Tuple[Dict[int, List[Tuple[int, int]]], float]:
    """
    Genetic algorithm to assign incidents to ambulances.
    Returns: (assignment_dict, makespan)
    assignment_dict maps ambulance_index -> list of assigned goal coordinates
    """
    # Find all ambulances (S) and incidents (G) in order
    starts: List[Tuple[int, int]] = list(grid.starts)
    goals: List[Tuple[int, int]] = list(grid.goals)

    if not starts:
        raise ValueError("No ambulances (S) found in the map.")
    if not goals:
        raise ValueError("No incidents (G) found in the map.")

    num_ambulances = len(starts)
    num_incidents = len(goals)

    # Genotype: list of length num_incidents, each element is ambulance index (0 to num_ambulances-1)
    # Initialize population
    population: List[List[int]] = []
    for _ in range(population_size):
        individual = [random.randint(0, num_ambulances - 1) for _ in range(num_incidents)]
        population.append(individual)

    def fitness(individual: List[int]) -> float:
        """Calculate makespan (max time across all ambulances)."""
        ambulance_assignments: Dict[int, List[Tuple[int, int]]] = {
            i: [] for i in range(num_ambulances)
        }
        for incident_idx, ambulance_idx in enumerate(individual):
            ambulance_assignments[ambulance_idx].append(goals[incident_idx])

        max_time = 0.0
        for ambulance_idx, assigned_goals in ambulance_assignments.items():
            start_pos = starts[ambulance_idx]
            route_time = find_route_time_for_ambulance(grid, start_pos, assigned_goals)
            max_time = max(max_time, route_time)

        return max_time

    def crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """Single-point crossover."""
        if random.random() > crossover_rate:
            return parent1[:], parent2[:]

        point = random.randint(1, num_incidents - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2

    def mutate(individual: List[int]) -> List[int]:
        """Random mutation: change assignment of random incident."""
        if random.random() > mutation_rate:
            return individual[:]

        mutated = individual[:]
        incident_idx = random.randint(0, num_incidents - 1)
        new_ambulance = random.randint(0, num_ambulances - 1)
        mutated[incident_idx] = new_ambulance
        return mutated

    def select_parents(population_with_fitness: List[Tuple[List[int], float]]) -> List[int]:
        """Tournament selection."""
        tournament_size = 3
        indices = random.sample(range(len(population_with_fitness)), tournament_size)
        winner = min(indices, key=lambda i: population_with_fitness[i][1])
        return population_with_fitness[winner][0]

    # Main GA loop
    best_individual = None
    best_fitness = float("inf")

    for generation in range(generations):
        # Evaluate fitness
        population_with_fitness = [(ind, fitness(ind)) for ind in population]
        population_with_fitness.sort(key=lambda x: x[1])

        # Update best
        current_best_fitness = population_with_fitness[0][1]
        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_individual = population_with_fitness[0][0][:]

        # Create new population
        new_population: List[List[int]] = []

        # Elitism: keep best individuals
        for i in range(elite_size):
            new_population.append(population_with_fitness[i][0][:])

        # Generate rest through crossover and mutation
        while len(new_population) < population_size:
            parent1 = select_parents(population_with_fitness)
            parent2 = select_parents(population_with_fitness)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutate(child1)
            child2 = mutate(child2)
            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population[:population_size]

    if best_individual is None:
        best_individual = population[0]

    # Build assignment dictionary
    assignment_dict: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(num_ambulances)}
    for incident_idx, ambulance_idx in enumerate(best_individual):
        assignment_dict[ambulance_idx].append(goals[incident_idx])

    return assignment_dict, best_fitness


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------


def main() -> int:
    # Set UTF-8 encoding for output
    if sys.stdout.encoding != 'utf-8':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    print("=" * 60)
    print("Ambulance Routing System")
    print("=" * 60)
    print()

    # انتخاب سناریو
    while True:
        scenario = input("Select scenario (uninformed/informed/genetic): ").strip().lower()
        if scenario in ("uninformed", "informed", "genetic"):
            break
        print("Please enter 'uninformed', 'informed', or 'genetic'.")

    print()
    print("Enter the map:")
    print("First line: number of rows and columns (e.g., 5 5)")
    print("Next lines: map rows (one row per line)")
    print("To finish input, enter an empty line or press Ctrl+Z (Windows) / Ctrl+D (Linux/Mac)")
    print()

    # خواندن نقشه
    lines: List[str] = []
    try:
        while True:
            line = input()
            if not line.strip():
                break
            lines.append(line)
    except EOFError:
        pass

    if not lines:
        print("Error: No input received.", file=sys.stderr)
        return 1

    # پارس کردن نقشه
    try:
        allow_multiple = scenario == "genetic"
        grid = parse_map_from_lines(lines, allow_multiple_starts=allow_multiple)
    except Exception as exc:
        print(f"Error parsing map: {exc}", file=sys.stderr)
        return 1

    # اجرای الگوریتم
    print()
    print("Searching...")
    print()

    try:
        if scenario == "uninformed":
            explanation = (
                "Chosen algorithm: Uniform Cost Search (UCS) because step costs vary across "
                "the grid. DFS/BFS ignore edge weights and can return suboptimal plans, "
                "while UCS guarantees optimality for positive costs without heuristic "
                "knowledge."
            )
            result = uniform_cost_search(grid, log_path=None)
            # نمایش خروجی
            print("=" * 60)
            print("Results:")
            print("=" * 60)
            print(explanation)
            print(f"Cost: {result.cost} min")
            print(f"Actions: {result.actions}")
            print(f"Expanded nodes: {result.expanded_nodes}")
            print(f"Opened nodes: {result.opened_nodes}")
            print("=" * 60)
        elif scenario == "informed":
            explanation = (
                "Chosen algorithm: A* with an admissible heuristic (max Manhattan distance "
                "to unvisited victims). The heuristic leverages full map knowledge, never "
                "overestimates the remaining travel time, and guides the search more "
                "efficiently than uninformed strategies."
            )
            result = a_star_search(grid, log_path=None)
            # نمایش خروجی
            print("=" * 60)
            print("Results:")
            print("=" * 60)
            print(explanation)
            print(f"Cost: {result.cost} min")
            print(f"Actions: {result.actions}")
            print(f"Expanded nodes: {result.expanded_nodes}")
            print(f"Opened nodes: {result.opened_nodes}")
            print("=" * 60)
        else:  # genetic
            # Find all ambulances and incidents in order
            starts: List[Tuple[int, int]] = list(grid.starts)
            goals: List[Tuple[int, int]] = list(grid.goals)

            assignment_dict, makespan = genetic_algorithm(grid)

            # Display results
            print("=" * 60)
            print("Results:")
            print("=" * 60)
            print(f"Best makespan (minutes): {makespan:.2f}")
            print()

            # Create incident names (I1, I2, ...) and ambulance names (S1, S2, ...)
            incident_coords = goals
            ambulance_coords = starts

            # Show all ambulances
            for amb_idx, (amb_row, amb_col) in enumerate(ambulance_coords):
                assigned_goals = assignment_dict[amb_idx]
                
                if not assigned_goals:
                    print(f"  S{amb_idx + 1} at ({amb_row}, {amb_col}) assigned incidents: [] -> coords: []")
                    print(f"  S{amb_idx + 1} route time = 0.0 minutes (visiting 0 incidents)")
                else:
                    # Find incident names for assigned goals
                    incident_names = []
                    for goal_coord in assigned_goals:
                        incident_idx = incident_coords.index(goal_coord)
                        incident_names.append(f"I{incident_idx + 1}")

                    route_time = find_route_time_for_ambulance(grid, (amb_row, amb_col), assigned_goals)
                    print(
                        f"  S{amb_idx + 1} at ({amb_row}, {amb_col}) assigned incidents: {incident_names} -> coords: {assigned_goals}"
                    )
                    print(f"  S{amb_idx + 1} route time = {route_time:.1f} minutes (visiting {len(assigned_goals)} incidents)")
            print("=" * 60)
    except Exception as exc:
        print(f"Search error: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
