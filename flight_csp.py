import sys
import time
from typing import List, Tuple, Optional, Dict, Set

class FlightCSP:
    def __init__(self):
        self.flights_db = []  # List of (origin, dest, day, price)
        self.cities = []  # Sequence of cities to visit
        self.min_price = 0
        self.max_price = 0
        self.stay_constraints = []  # List of (min_stay, max_stay) for each segment
        self.variables = []  # Each variable is a flight segment index
        self.domains = []  # Domain for each variable: list of flight indices
        self.assignment = []  # Current assignment: list of flight indices
        self.num_backtracks = 0
        self.solution = None
        
    def parse_input(self, input_lines: List[str]):
        """Parse input according to the specified format"""
        lines = [line.strip() for line in input_lines if line.strip()]
        
        M = int(lines[0])
        
        budget = lines[1].split()
        self.min_price = int(budget[0])
        self.max_price = int(budget[1])
        
        self.cities = lines[2].split()
        
        # Parse stay constraints
        stay_values = list(map(int, lines[3].split()))
        self.stay_constraints = []
        for i in range(0, len(stay_values), 2):
            self.stay_constraints.append((stay_values[i], stay_values[i+1]))
        
        # Parse flights
        for i in range(4, 4 + M):
            parts = lines[i].split()
            origin = parts[0]
            dest = parts[1]
            day = int(parts[2])
            price = int(parts[3])
            self.flights_db.append((origin, dest, day, price))
        
        # Build variables and initial domains
        # We have K-1 segments (for K cities, we need K-1 flights)
        num_segments = len(self.cities) - 1
        self.variables = list(range(num_segments))
        self.domains = []
        
        for i in range(num_segments):
            origin = self.cities[i]
            dest = self.cities[i + 1]
            domain = []
            for idx, flight in enumerate(self.flights_db):
                if flight[0] == origin and flight[1] == dest:
                    domain.append(idx)
            self.domains.append(domain)
        
        self.assignment = [None] * num_segments
    
    def is_consistent(self, var_idx: int, flight_idx: int) -> bool:
        """Check if assigning this flight to this variable is consistent with current assignment"""
        if var_idx == 0:
            # First flight - no previous constraint
            return True
        
        # Check time window constraint with previous flight
        prev_flight_idx = self.assignment[var_idx - 1]
        if prev_flight_idx is None:
            return True
        
        prev_flight = self.flights_db[prev_flight_idx]
        curr_flight = self.flights_db[flight_idx]
        
        # prev_flight: (origin, dest, day, price)
        # curr_flight: (origin, dest, day, price)
        prev_arrival_day = prev_flight[2]  # Day when we arrive at the destination
        curr_departure_day = curr_flight[2]  # Day when we leave for next city
        
        stay_duration = curr_departure_day - prev_arrival_day
        
        # Get stay constraint for this segment (var_idx - 1, since constraints are for stops)
        min_stay, max_stay = self.stay_constraints[var_idx - 1]
        
        if stay_duration < min_stay or stay_duration > max_stay:
            return False
        
        return True
    
    def check_budget_constraint(self, assignment: List[Optional[int]]) -> Tuple[bool, int]:
        """Check if the total cost is within budget and return total cost"""
        total_cost = 0
        for flight_idx in assignment:
            if flight_idx is None:
                return False, 0
            total_cost += self.flights_db[flight_idx][3]
        
        if self.min_price <= total_cost <= self.max_price:
            return True, total_cost
        return False, total_cost
    
    def forward_check(self, var_idx: int, flight_idx: int) -> bool:
        """Apply forward checking: remove inconsistent values from future variables"""
        if var_idx >= len(self.variables) - 1:
            return True  # No future variables
        
        curr_flight = self.flights_db[flight_idx]
        curr_arrival_day = curr_flight[2]  # Day when we arrive at destination
        
        # Check next variable's domain
        next_var_idx = var_idx + 1
        values_to_remove = []
        
        for next_flight_idx in self.domains[next_var_idx]:
            next_flight = self.flights_db[next_flight_idx]
            next_departure_day = next_flight[2]
            
            stay_duration = next_departure_day - curr_arrival_day
            min_stay, max_stay = self.stay_constraints[var_idx]
            
            if stay_duration < min_stay or stay_duration > max_stay:
                values_to_remove.append(next_flight_idx)
        
        # Remove inconsistent values
        for val in values_to_remove:
            self.domains[next_var_idx].remove(val)
        
        # If domain becomes empty, this assignment leads to failure
        if len(self.domains[next_var_idx]) == 0:
            return False
        
        return True
    
    def restore_domains(self, var_idx: int, saved_domains: Dict[int, List[int]]):
        """Restore domains after backtracking"""
        for idx, domain in saved_domains.items():
            self.domains[idx] = domain
    
    def backtrack(self, var_idx: int) -> bool:
        """Backtracking search with forward checking"""
        # If all variables are assigned, check if solution is valid
        if var_idx >= len(self.variables):
            is_valid, total_cost = self.check_budget_constraint(self.assignment)
            if is_valid:
                self.solution = (self.assignment.copy(), total_cost)
                return True
            return False
        
        # Try each value in the domain
        domain_copy = self.domains[var_idx].copy()
        for flight_idx in domain_copy:
            # Check consistency with previous assignments
            if not self.is_consistent(var_idx, flight_idx):
                continue
            
            # Assign value
            self.assignment[var_idx] = flight_idx
            
            # Save current domains for restoration
            saved_domains = {var_idx + 1: self.domains[var_idx + 1].copy()} if var_idx + 1 < len(self.domains) else {}
            
            # Forward checking
            if not self.forward_check(var_idx, flight_idx):
                # Forward check failed, restore and try next value
                self.restore_domains(var_idx + 1, saved_domains)
                self.assignment[var_idx] = None
                continue
            
            # Recursive call
            if self.backtrack(var_idx + 1):
                return True
            
            # Backtrack: restore domains and unassign
            self.restore_domains(var_idx + 1, saved_domains)
            self.assignment[var_idx] = None
            self.num_backtracks += 1
        
        return False
    
    def solve(self) -> bool:
        """Solve the CSP problem"""
        start_time = time.time()
        result = self.backtrack(0)
        self.execution_time = time.time() - start_time
        return result
    
    def get_output(self) -> str:
        """Generate output string"""
        if self.solution is None:
            return "No Solution"
        
        assignment, total_cost = self.solution
        output_lines = []
        
        for flight_idx in assignment:
            flight = self.flights_db[flight_idx]
            output_lines.append(f"{flight[0]} {flight[1]} {flight[2]} {flight[3]}")
        
        output_lines.append(f"Total Cost: {total_cost}")
        
        return "\n".join(output_lines)


def main():
    # Read input interactively line by line until empty line
    input_lines = []
    try:
        while True:
            line = input()
            if line.strip() == "":
                break
            input_lines.append(line)
    except EOFError:
        pass
    
    # If no lines were read, read from stdin (for file input)
    if not input_lines:
        input_lines = sys.stdin.readlines()
    
    csp = FlightCSP()
    csp.parse_input(input_lines)
    
    if csp.solve():
        print(csp.get_output())
    else:
        print("No Solution")


if __name__ == "__main__":
    main()
