"""Shared configuration for the warehouse inventory RL project.

Every training script and the comparison harness read these values, so all
three algorithms are trained and evaluated on exactly the same MDP.
"""

SEED = 42

# --- Environment -----------------------------------------------------------
MAX_INVENTORY = 50          # units of storage capacity
INITIAL_INVENTORY = 20      # starting stock at the beginning of an episode
EPISODE_LENGTH = 30         # steps (days) per episode
ORDER_ACTIONS = [0, 5, 10, 15, 20, 25]   # units a single order can add

# --- Demand ----------------------------------------------------------------
DEMAND_LAMBDA = 5           # mean daily demand, Poisson distributed

# --- Economics (per unit, in currency units) -------------------------------
SALE_PRICE = 10             # revenue per unit sold
PURCHASE_COST = 5           # cost per unit ordered
HOLDING_COST = 0.5          # holding cost per unit left in stock per day
STOCKOUT_PENALTY = 8        # penalty per unit of unmet demand

# --- Training / evaluation -------------------------------------------------
TRAIN_EPISODES = 3000       # used by the tabular agent
EVAL_EPISODES = 100
RESULTS_DIR = "results"
