
################################################################# PI project : Abdelbar & Kaoutar ##################################################################################################


###########################################   Original Version of NSGA-II#######################################################################


####################################### Task1: Individual class ##################################################
import random
import matplotlib.pyplot as plt
import time
from typing import List
import heapq
import numpy as np

class Individual:
    def __init__(self, bitstring, m):
        self.bitstring = bitstring
        self.m = m
        self.objectives = mlotz(self.bitstring, len(bitstring), m)

    def get_objective(self):
        return self.objectives

    def get_neighbors(self, population, k):
     ##Finds an individual's neighbors in a population sorted by a specific objective.
        population.sort(key=lambda ind: ind.get_objective()[k]) #sort population based on objective index
        idx = population.index(self)
        neighbors = []
        if idx > 0:  # left neighbor
          neighbors.append(population[idx - 1])
        if idx < len(population) - 1:  # right neighbor
          neighbors.append(population[idx + 1])
        return neighbors

def dominates(ind1, ind2):
    better_all = all(x >= y for x, y in zip(ind1.objectives, ind2.objectives))
    better_one = any(x > y for x, y in zip(ind1.objectives, ind2.objectives))
    worse_all = all(x <= y for x, y in zip(ind1.objectives, ind2.objectives))
    worse_one = any(x < y for x, y in zip(ind1.objectives, ind2.objectives))
    if better_all and better_one:
        return "STRICTLY_DOMINATES"
    elif worse_all and worse_one:
        return "STRICTLY_INVERSE_DOMINATES"
    elif better_all and not better_one:
        return "WEAKLY_DOMINATES"
    elif worse_all and not worse_one:
        return "WEAKLY_INVERSE_DOMINATES"
    else:
        return "INCOMPARABLE"



##############################################################################################################################

####################################### Task 2: Benchmark function ##################################################
import itertools
import pandas as pd

# Calculates the number of consecutive 1s starting from the first index
def lotz1(d):
    count = 0
    for bit in d:
        if bit == 1:
            count += 1
        else:
            break
    return count

# Calculates the number of consecutive 0s starting from the end
def lotz2(d):
    count = 0
    for i in range(len(d) - 1, -1, -1):
        if d[i] == 0:
            count += 1
        else:
            break
    return count

# Implémentation de la fonction mLOTZ
def mlotz(d, n, m):
    if m % 2 != 0:
        raise ValueError("m doit être pair.")
    if n % (m // 2) != 0:
        raise ValueError("n doit être divisible par m/2.")
    if len(d) != n:
        raise ValueError("La taille du bit_string doit correspondre à n.")

    chunk_size = (2 * n) // m  # Size of each chunk
    objectif = [0.0] * m
    n_prime = n // (m // 2)
    for k in range(1, m + 1):
       start = ((k - 1) // 2) * chunk_size
       end = start+chunk_size
       chunk = d[start:end]
       if k % 2 == 1:
            objectif[k - 1] = lotz1(chunk)
       else:
            # Objectif pair : Trailing Zeros
            objectif[k - 1] = lotz2(chunk)

    return tuple(objectif)  # Return a tuple of objectives of size m


###############################################################################################################


####################################### Task3: Nondominated sorting ##################################################
class NondominatedSorting:
    @staticmethod
    def nondominated_sorting_function(Q):
        N = len(Q)
        domination_count = [0] * N  # Number of individuals who dominate each individual
        dominated_set = [set() for _ in range(N)]  # List of individuals dominated by each individual
        # Initialization and calculation of dominations
        for i in range(N):
            for j in range(i + 1, N):
                ind1, ind2 = Q[i], Q[j]
                domination_result = dominates(ind1, ind2)

                if domination_result == "STRICTLY_DOMINATES":
                    domination_count[j] += 1
                    dominated_set[i].add(j)
                elif domination_result == "STRICTLY_INVERSE_DOMINATES":
                    domination_count[i] += 1
                    dominated_set[j].add(i)

        # Construction of fronts
        fronts = []
        first_front = [Q[i] for i in range(N) if domination_count[i] == 0]
        fronts.append(first_front)

        # Construction of other fronts
        i = 0
        while i < len(fronts):
            next_front = []
            for ind in fronts[i]:
                index = Q.index(ind)
                for dominated in dominated_set[index]:
                    domination_count[dominated] -= 1
                    if domination_count[dominated] == 0:
                        next_front.append(Q[dominated])
            ## Check if the front contains individuals before adding it
            if len(next_front)>0:
                fronts.append(next_front)
            i += 1

        return fronts

    def find_i_star(fronts, N):
        union_set = set()
        for i, front in enumerate(fronts):
            union_set.update(front)
            if len(union_set) >= N:
                return i+1
        return -1

    def cardinality_before_i_star(fronts, i_star):
        union_set = set()
        for i in range( i_star-1):
            union_set.update(fronts[i])
        return len(union_set)

def display_fronts(fronts):
    for i, front in enumerate(fronts):
        print(f"Front {i+1}:")
        for ind in front:
            print(ind.bitstring, ind.get_objective())
        print(" ")


########################################################################################################

####################################### Task4: Crowding distance ##################################################
from typing import List
import math

def c_dist(Q: List['Individual']) -> List[float]:
    N = len(Q)  # Population size
    if N == 0:
        raise ValueError("La population ne peut pas être vide.")
    m = len(Q[0].get_objective())  # Number of objectifs
    crowding_distances = [0.0] * N  # Initialize to 0

    # for each objectif
    for k in range(m):
        forobjective = k
        # Sort the population according to the objective k
        Q.sort(key=lambda ind: ind.get_objective()[forobjective])
        crowding_distances[0] = float('inf')
        crowding_distances[-1] = float('inf')

        # Calculate the distance for intermediate individuals
        min_objective = Q[0].get_objective()[k]
        max_objective = Q[-1].get_objective()[k]
        range_objective = max_objective - min_objective

        if range_objective == 0:
            # If all the objectives are the same, we skip this step.
            continue

        for i in range(1, N - 1):
            prev = Q[i - 1].get_objective()[k]
            next = Q[i + 1].get_objective()[k]
            distance = (next - prev) / range_objective
            crowding_distances[i] += distance

    return crowding_distances

##############################################################################################


####################################### Task5:  Individual with distance class ##################################################
########"Before writing the algorithm code, we will create a class called `IndividualWithDistance' that we plan to use.#####
class IndividualWithDistance:
    def __init__(self, individual, distance):
        self.individual = individual
        self.distance = distance

    def get_individual(self):
        return self.individual

    def get_distance(self):
        return self.distance
    

class IndividualWithDistance_modified:
    def __init__(self, individual, distance):
        self.individual = individual
        self.distance = distance

    def get_individual(self):
        return self.individual

    def get_distance(self):
        return self.distance

    def __lt__(self, other):
        return self.distance < other.distance


##########################################################################################################################

########################################## NSGA-II algo ####################################################
import time
############## Structure for Pareto front generation
def single_portion_pareto(n_prime):
        # Generates Pareto solutions for a portion
        pareto_solutions_front_single_chunk = []
        for k in range(n_prime+1):
            pareto_solutions_front_single_chunk.append((k, n_prime - k))  # We store the objectives as tuples
        return pareto_solutions_front_single_chunk

def global_pareto_front(n_prime,m):
        # Generate all Pareto solutions for m/2 portions
        num_portions = m // 2
        # Retrieve the Pareto solutions for each portion
        pareto_solutions = single_portion_pareto(n_prime)
        # Create all possible combinations of solutions for m/2 portions
        pareto_front = list(itertools.product(pareto_solutions, repeat=num_portions))
        flat_pareto_front = [tuple(value for solution in chunk for value in solution) for chunk in pareto_front]
        return flat_pareto_front

# Validate Pareto front and compare sizes
def validate_pareto_front(m, n):
    n_prime = n // (m // 2)
    exposant = (m // 2)
    # Get the global Pareto front (Cartesian product of individual portions)
    pareto_front = global_pareto_front(n_prime,m)

    # Calculate the theoretical size of the Pareto front
    theoretical_size = (n_prime + 1) ** exposant

    # Return the results
    return {
        'm': m,
        'n': n,
        'Code Result': len(pareto_front),
        'Theoretical Result': theoretical_size,
        'Difference': len(pareto_front) - theoretical_size,
        'pareto front': pareto_front
    }
####### To make sure the theorical size matches the experiment one #############
# Test with different values of m and n
values_to_test = [(2,4),(4, 8), (6, 12), (8, 16), (10, 20)]

# Store the results in a list of dictionaries
results = []
for m, n in values_to_test:
    results.append(validate_pareto_front(m, n))

# Create a DataFrame to display the results
df = pd.DataFrame(results)

# Display the table
print(df)

def covers_pareto_front(population, pareto_front):
    # Extracting the goals of individuals from the population
    population_objectives = [individual.get_objective() for individual in population]

    return all(objective in population_objectives for objective in pareto_front)
def generate_population(n, population_size, m):
    population = []
    random.seed(time.time())
    for _ in range(population_size):
        bit_string = [random.randint(0, 1) for _ in range(n)]
        individual = Individual(bit_string, m)
        population.append(individual)
    return population

def generate_mutated_individual(n, individual):
    random.seed(time.time())
    bit_string_mutated = individual.bitstring.copy()
    for i in range(n):
        if random.random() < 1.0 / n:
            bit_string_mutated[i] = 1 - bit_string_mutated[i]
    m = individual.m
    return Individual(bit_string_mutated, m)

############NSGAII#######
def NSGAII(n, m):
    n_prime = n // (m // 2)
    exposant = (m // 2)
    M=(n_prime+1)**exposant
    N =4* M  # Size of the population
    max_iteration = 9 * n * n  # Maximum iterations proposed in the project
    t = 0
    p = generate_population(n, N, m)  # Initialise the population
    n_prime = n // (m // 2)
    start_time = time.time()

    while t <= max_iteration:
        Q = p.copy()  # Create a copy of the current population for mutation

        # Generate mutant individuals
        for _ in range(N):
            random_index = random.randint(0, N - 1)
            selected_individual = p[random_index]
            copy_selected_individual = generate_mutated_individual(n, selected_individual)
            Q.append(copy_selected_individual)  # Add the mutated individual to Q

        # Perform non-dominated sorting on population Q
        fronts = NondominatedSorting.nondominated_sorting_function(Q)
        i_star = NondominatedSorting.find_i_star(fronts, N)
        selected_count = N - NondominatedSorting.cardinality_before_i_star(fronts, i_star)

        # Calculation of crowd distances for individuals in the i_star front
        front_istar = fronts[i_star - 1]
        crowding_distances = c_dist(front_istar)

        # Sort individuals from the i_star front by decreasing crowd distance
        individuals_with_distance = [
            IndividualWithDistance(front_istar[i], crowding_distances[i])
            for i in range(len(front_istar))
        ]
        individuals_with_distance.sort(key=lambda x: x.get_distance(), reverse=True)

        # Selecting the best individuals
        selected_individuals = [
            individuals_with_distance[i].get_individual()
            for i in range(selected_count)
        ]

        # Create the new population with the best individuals and dominated fronts
        updated_population = selected_individuals
        for i in range(i_star-1):
            updated_population.extend(fronts[i])

        updated_population = updated_population

        # Reassign to p for next iteration
        p = updated_population

        # Check if the population covers the Pareto front
        pareto_front_mlotz = global_pareto_front(n_prime, m)
        coverage = len([obj for obj in pareto_front_mlotz if obj in [ind.get_objective() for ind in p]])
        pareto_front_coverage_final=(coverage / len(pareto_front_mlotz))
        if covers_pareto_front(p,global_pareto_front(n_prime,m) ):
            end_time = time.time()
            return p,t,pareto_front_coverage_final,end_time - start_time
            break

        t += 1
    coverage = len([obj for obj in pareto_front_mlotz if obj in [ind.get_objective() for ind in p]])
    pareto_front_coverage_final=(coverage / len(pareto_front_mlotz))

    end_time = time.time()
    return p,t-1,pareto_front_coverage_final,end_time - start_time
#########################################################################################################
#########################################################################################################
#first example to see if all is good
m=2
n=2
n_prime = n // (m // 2)
exposant = (m // 2)
M=(n_prime+1)**exposant
N=4*M
P,t,L,time_algo=NSGAII(n,m)
print(t,L,time_algo)
for i, individual in enumerate(P):
    print(f"Individu {i + 1}: Bit String = {individual.bitstring}, Objectif = {individual.get_objective()}")
print(f"pareto front:{global_pareto_front(n_prime,m)}")
###########################################################################################################

############################################ Metrics implementation ###############################################################
import time
import random
import numpy as np


random.seed(42)  # Set seed for the random module
np.random.seed(42)  # Set seed for NumPy
# Define a function for running NSGA-II
def run_nsgaii(n, m, runs=5):
    pareto_front_coverage_results = []
    time_taken_results = []

    for run in range(runs):
        # Start measuring time for the run
        start_time = time.time()
        # Call the NSGA-II algorithm
        final_population, iterations, pareto_coverage, run_time = NSGAII(n, m)
        # Record results
        pareto_front_coverage_results.append(pareto_coverage)
        time_taken_results.append(run_time)

        # Print result for each run
        print(f"Run {run+1}:")
        print(f"  - Pareto Front Coverage: {pareto_coverage:.4f}")
        print(f"  - Time Taken: {run_time:.4f} seconds")
        print(f"  - Total Iterations: {iterations}")

    # Average results over all runs
    avg_coverage = np.mean(pareto_front_coverage_results, axis=0)
    avg_time = np.mean(time_taken_results)

    # Print average results
    print(f"\nAverage Pareto Front Coverage (for m={m} , original version) over {runs} runs: {avg_coverage:.4f}")
    print(f"Average Time Taken over {runs} (for m={m} , original version) runs: {avg_time:.4f} seconds")
#################################################################################################################

###############################################  Task 6: Perfermance analysis #################################################################
import time
import random
import numpy as np


random.seed(42)  # Set seed for the random module
np.random.seed(42)  # Set seed for NumPy
# Define a function for running NSGA-II
def run_nsgaii(n, m, runs=5):
    pareto_front_coverage_results = []
    time_taken_results = []

    for run in range(runs):
        # Start measuring time for the run
        start_time = time.time()
        # Call the NSGA-II algorithm
        final_population, iterations, pareto_coverage, run_time = NSGAII(n, m)
        # Record results
        pareto_front_coverage_results.append(pareto_coverage)
        time_taken_results.append(run_time)

        # Print result for each run
        print(f"Run {run+1}:")
        print(f"  - Pareto Front Coverage: {pareto_coverage:.4f}")
        print(f"  - Time Taken: {run_time:.4f} seconds")
        print(f"  - Total Iterations: {iterations}")

    # Average results over all runs
    avg_coverage = np.mean(pareto_front_coverage_results, axis=0)
    avg_time = np.mean(time_taken_results)

    # Print average results
    print(f"\nAverage Pareto Front Coverage over {runs} runs: {avg_coverage:.4f}")
    print(f"Average Time Taken over {runs} runs: {avg_time:.4f} seconds")


########################## Running the experiments for different values of n and m=2
params = [4, 10, 8, 6, 12, 14, 40, 100]

for n in params:
    print(f"Running NSGA-II for n = {n}, m = 2 (LOTZ):")
    run_nsgaii(n, 2)

#########################Running the experiments for different values of n and m=4
params = [4, 10, 8, 6, 12, 14, 40, 100]

for n in params:
    print(f"Running NSGA-II for n = {n}, m = 4 (LOTZ):")
    run_nsgaii(n, 4)
################################################################################################################


########################################################## Task7: Modified version #########################################
import random
import matplotlib.pyplot as plt
import time
from typing import List
import heapq
import numpy as np
################################## New individual class #######################
class IndividualWithDistance_modified:
    def __init__(self, individual, distance):
        self.individual = individual
        self.distance = distance

    def get_individual(self):
        return self.individual

    def get_distance(self):
        return self.distance

    def __lt__(self, other):
        return self.distance < other.distance

def c_dist_dynamic(Q: List['Individual']):
    N = len(Q)
    if N == 0:
        raise ValueError("La population ne peut pas être vide.")
    m = len(Q[0].get_objective())
    crowding_distances = [0.0] * N

    for k in range(m):
        Q.sort(key=lambda ind: ind.get_objective()[k])
        crowding_distances[0] = float('inf')
        crowding_distances[-1] = float('inf')
        min_objective = Q[0].get_objective()[k]
        max_objective = Q[-1].get_objective()[k]
        range_objective = max_objective - min_objective

        if range_objective == 0:
            continue

        for i in range(1, N - 1):
            prev = Q[i - 1].get_objective()[k]
            next = Q[i + 1].get_objective()[k]
            distance = (next - prev) / range_objective
            crowding_distances[i] += distance

    priority_queue = [IndividualWithDistance_modified(Q[i], crowding_distances[i]) for i in range(N)]
    heapq.heapify(priority_queue)
    return crowding_distances, priority_queue

def compute_new_crowding_distance(individual: 'Individual', front):
    objectives = len(individual.get_objective())
    crowding_distance = 0.0
    for k in range(objectives):
        neighbors = individual.get_neighbors(front, k)
        if not neighbors or len(neighbors) < 2:
            return float('inf')
        neighbors.sort(key=lambda ind: ind.get_objective()[k])
        front.sort(key=lambda ind: ind.get_objective()[k])
        prev = neighbors[0].get_objective()[k]
        next = neighbors[-1].get_objective()[k]
        min_objective = front[0].get_objective()[k]
        max_objective = front[-1].get_objective()[k]
        range_objective = max_objective - min_objective

        if range_objective == 0:
            continue
        crowding_distance += (next - prev) / range_objective

    return crowding_distance

def update_crowding_distance(priority_queue: List[IndividualWithDistance_modified], removed_individual: 'Individual', front):
    m=len(removed_individual.get_objective())
    updated_items = []
    for i in range(m):
       neighbors = removed_individual.get_neighbors(front,i)
       for item in priority_queue:
         if item.get_individual() in neighbors:
            updated_distance = compute_new_crowding_distance(item.get_individual(), front)
            updated_items.append(IndividualWithDistance_modified(item.get_individual(), updated_distance))
         else:
            updated_items.append(item)

    heapq.heapify(updated_items)
    return updated_items

def generate_population(n, population_size, m):
    population = []
    random.seed(time.time())
    for _ in range(population_size):
        bit_string = [random.randint(0, 1) for _ in range(n)]
        individual = Individual(bit_string, m)
        population.append(individual)
    return population

def generate_mutated_individual(n, individual):
    random.seed(time.time())
    bit_string_mutated = individual.bitstring.copy()
    for i in range(n):
        if random.random() < 1.0 / n:
            bit_string_mutated[i] = 1 - bit_string_mutated[i]
    m = individual.m
    return Individual(bit_string_mutated, m)



###################################### The modified algo #########################################

###############################################################################
def covers_pareto_front(population, pareto_front):
    # Extracting the goals of individuals from the population
    population_objectives = [individual.get_objective() for individual in population]
    return all(objective in population_objectives for objective in pareto_front)

def NSGAII_modified(n, m):
    n_prime = n // (m // 2)
    exposant = (m // 2)
    M = (n_prime + 1) ** exposant
    N = 4 * M
    max_iteration = 9 * n * n
    t = 0
    p = generate_population(n, N, m)
    start_time = time.time()

    while t <= max_iteration:
        Q = p.copy()

        for _ in range(N):
            random_index = random.randint(0, N - 1)
            selected_individual = p[random_index]
            copy_selected_individual = generate_mutated_individual(n, selected_individual)
            Q.append(copy_selected_individual)

        fronts = NondominatedSorting.nondominated_sorting_function(Q)
        i_star = NondominatedSorting.find_i_star(fronts, N)
        selected_count = len(fronts[i_star - 1]) - N - NondominatedSorting.cardinality_before_i_star(fronts, i_star)
        front_istar = fronts[i_star - 1]
        crowding_distances, priority_queue = c_dist_dynamic(front_istar)
        k = 0
        while k < selected_count:
            to_remove = heapq.heappop(priority_queue)
            update_crowding_distance(priority_queue, to_remove.get_individual(), fronts[i_star - 1])
            k += 1

        updated_population = [item.get_individual() for item in priority_queue]
        for i in range(i_star - 1):
            updated_population.extend(fronts[i])

        p = updated_population
        pareto_front_mlotz = global_pareto_front(n_prime, m)
        coverage = len([obj for obj in pareto_front_mlotz if obj in [ind.get_objective() for ind in p]])
        pareto_front_coverage_final = coverage / len(pareto_front_mlotz)

        if covers_pareto_front(p, global_pareto_front(n_prime, m)):
            end_time = time.time()
            return p, t, pareto_front_coverage_final, end_time - start_time

        t += 1

    coverage = len([obj for obj in pareto_front_mlotz if obj in [ind.get_objective() for ind in p]])
    pareto_front_coverage_final = coverage / len(pareto_front_mlotz)
    end_time = time.time()
    return p, t - 1, pareto_front_coverage_final, end_time - start_time

################################### Metrics ######################################################
def run_nsgaii_modified(n, m, runs=5):
    pareto_front_coverage_results = []
    time_taken_results = []

    for run in range(runs):
        start_time = time.time()
        final_population, iterations, pareto_coverage, run_time = NSGAII_modified(n, m)
        pareto_front_coverage_results.append(pareto_coverage)
        time_taken_results.append(run_time)
        print(f"Run {run+1}:")
        print(f"  - Pareto Front Coverage: {pareto_coverage:.4f}")
        print(f"  - Time Taken: {run_time:.4f} seconds")
        print(f"  - Total Iterations: {iterations}")

    avg_coverage = np.mean(pareto_front_coverage_results)
    avg_time = np.mean(time_taken_results)
    print(f"\nAverage Pareto Front Coverage (for m={m} , modified version) over {runs} runs: {avg_coverage:.4f}")
    print(f"Average Time Taken over {runs} runs (for m={m} , modified version) : {avg_time:.4f} seconds")
################################################################################

############################################# Performance analysis ###########################################
########################## Running the experiments for different values of n and m=2
params = [4, 10, 8, 6, 12, 14, 40, 100]

for n in params:
    print(f"Running NSGA-II (modified) for n = {n}, m = 2 (LOTZ):")
    run_nsgaii_modified(n, 2)

#########################Running the experiments for different values of n and m=4
params = [4, 12, 8, 14, 6, 4, 40, 80]

for n in params:
    print(f"\nRunning NSGA-II (modified) for n = {n}, m = 4 (4LOTZ):")
    run_nsgaii_modified(n, 4)
#############################################################################################################


############################################## Comparaison between the two versions #####################################
import matplotlib.pyplot as plt
import numpy as np

# Data for m = 4
n_values_4 = [4, 8, 10, 14]
time_original_4 = [0.7680, 41.4041, 132.7229, 815.4778]
time_modified_4 = [0.0184, 63.4586, 251.7511, 1523.8431]
coverage_original_4 = [0.9111, 0.4320, 0.3556, 0.2625]
coverage_modified_4 = [1.0000, 0.7600, 0.6056, 0.5156]

# Data for m = 2
n_values_2 = [4, 8, 10, 14]
time_original_2 = [0.0137, 0.3188, 0.0894, 1.3939]
time_modified_2 = [0.0090, 0.5560, 0.2423, 2.2344]
coverage_original_2 = [1.0000, 1.0000, 1.0000, 1.0000]
coverage_modified_2 = [1.0000, 1.0000, 1.0000, 1.0000]

# Plot for m = 4
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(n_values_4, time_original_4, 'o-', label='Original NSGA-II')
axes[0].plot(n_values_4, time_modified_4, 's-', label='Modified NSGA-II')
axes[0].set_xlabel('n values')
axes[0].set_ylabel('Time (seconds)')
axes[0].set_title('Execution Time for m = 4')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(n_values_4, coverage_original_4, 'o-', label='Original NSGA-II')
axes[1].plot(n_values_4, coverage_modified_4, 's-', label='Modified NSGA-II')
axes[1].set_xlabel('n values')
axes[1].set_ylabel('Pareto Front Coverage')
axes[1].set_title('Pareto Front Coverage for m = 4')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Plot for m = 2
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(n_values_2, time_original_2, 'o-', label='Original NSGA-II')
axes[0].plot(n_values_2, time_modified_2, 's-', label='Modified NSGA-II')
axes[0].set_xlabel('n values')
axes[0].set_ylabel('Time (seconds)')
axes[0].set_title('Execution Time for m = 2')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(n_values_2, coverage_original_2, 'o-', label='Original NSGA-II')
axes[1].plot(n_values_2, coverage_modified_2, 's-', label='Modified NSGA-II')
axes[1].set_xlabel('n values')
axes[1].set_ylabel('Pareto Front Coverage')
axes[1].set_title('Pareto Front Coverage for m = 2')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()
###################################################################################################################


####################################################### prformance analysis for dfferent values of population size #######################

import matplotlib.pyplot as plt
import numpy as np

# Data
n_values = [4, 8, 10, 14]

# m=4 Data
pareto_original_m4 = {
    "N=M": [0.5333, 0.4240, 0.3444, 0.2594],
    "N=2M": [0.8889, 0.4560, 0.3556, 0.2437],
    "N=3M": [0.9333, 0.4080, 0.3444, 0.2469],
    "N=4M": [0.9111, 0.4320, 0.3556, 0.2625],
}
pareto_modified_m4 = {
    "N=M": [0.7778, 0.4720, 0.4722, 0.2687],
    "N=2M": [1.0000, 0.6000, 0.5333, 0.3688],
    "N=3M": [1.0000, 0.6080, 0.5556, 0.2656],
    "N=4M": [1.0000, 0.76, 0.6056, 0.5156],
}
time_original_m4 = {
    "N=M": [0.1118, 2.8657, 8.9866, 54.0415],
    "N=2M": [0.2278, 10.8277, 34.1828, 206.7576],
    "N=3M": [0.3084, 24.0224, 76.4343, 469.8594],
    "N=4M": [0.7680, 41.4041, 132.7229 , 815.4778],
}
time_modified_m4 = {
    "N=M": [0.2119, 6.3050, 16.6205, 93.9700],
    "N=2M": [0.0281, 20.3727, 63.7031, 372.4051],
    "N=3M": [0.0169, 46.5672, 142.2583, 787.1902],
    "N=4M": [0.0184, 63.4586, 251.7511, 1523.8431],
}

# m=2 Data
pareto_original_m2 = {
    "N=M": [0.8400, 0.5091, 0.5111, 0.4667],
    "N=2M": [1.0000, 0.7091, 0.8222, 0.7200],
    "N=3M": [1.0000, 1.0000, 1.0000, 1.0000],
    "N=4M": [1.0000, 1.0000, 1.0000, 1.0000],
}
pareto_modified_m2 = {
    "N=M": [1.0000, 0.5455, 0.9556, 0.5733],
    "N=2M": [1.0000, 1.0000, 1.0000, 1.0000],
    "N=3M": [1.0000, 1.0000, 1.0000, 1.0000],
    "N=4M": [1.0000, 1.0000, 1.0000, 1.0000],
}
time_original_m2 = {
    "N=M": [0.0246, 0.8418, 0.3828, 3.2089],
    "N=2M": [0.0040, 3.1702, 1.0594, 11.6088],
    "N=3M": [0.0071, 0.6796, 0.1818, 3.3692],
    "N=4M": [0.0137, 0.0894, 0.3188 ,  1.3939 ],
}
time_modified_m2 = {
    "N=M": [0.0092, 1.0590, 0.4510, 4.0789],
    "N=2M": [0.0037, 0.3063, 0.0876, 2.0351],
    "N=3M": [0.0071, 0.3017, 0.1224, 1.6967],
    "N=4M": [0.0090, 0.2423, 0.556, 2.2344],
}

# Plot function
def plot_pareto_and_time(n_values, pareto_original, pareto_modified, time_original, time_modified, m):
    fig, axs = plt.subplots(2, 1, figsize=(10, 12))

    # Pareto Front Coverage
    axs[0].set_title(f"Pareto Front Coverage for m={m}")
    axs[0].set_xlabel("n")
    axs[0].set_ylabel("Pareto Front Coverage")
    for label, values in pareto_original.items():
        axs[0].plot(n_values, values, marker='o', label=f"Original {label}", linestyle='--')
    for label, values in pareto_modified.items():
        axs[0].plot(n_values, values, marker='o', label=f"Modified {label}", linestyle='-')
    axs[0].legend()
    axs[0].grid(True)

    # Time Taken
    axs[1].set_title(f"Time Taken for m={m}")
    axs[1].set_xlabel("n")
    axs[1].set_ylabel("Time Taken (seconds)")
    for label, values in time_original.items():
        axs[1].plot(n_values, values, marker='o', label=f"Original {label}", linestyle='--')
    for label, values in time_modified.items():
        axs[1].plot(n_values, values, marker='o', label=f"Modified {label}", linestyle='-')
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()

# Plot for m=4
plot_pareto_and_time(n_values, pareto_original_m4, pareto_modified_m4, time_original_m4, time_modified_m4, m=4)

# Plot for m=2
plot_pareto_and_time(n_values, pareto_original_m2, pareto_modified_m2, time_original_m2, time_modified_m2, m=2)
##################################################### The end #########################################################