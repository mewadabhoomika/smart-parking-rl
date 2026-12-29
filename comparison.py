
import numpy as np
import pandas as pd

from environment import ParkingEnvironment
from q_learning import QLearningAgent


TOTAL_SLOTS = 10
EPISODES = 500

# Load trained agent
agent = QLearningAgent(TOTAL_SLOTS)
agent.load_model("q_table.npy")
agent.epsilon = 0


def run_simulation(method):

    results = []

    for episode in range(EPISODES):

        env = ParkingEnvironment(TOTAL_SLOTS)
        env.reset()

        total_distance = 0
        successful = 0
        total_vehicles = 0

        for _ in range(TOTAL_SLOTS):

            vehicle = env.generate_vehicle()
            available = env.get_available_slots()

            if not available:
                break

            total_vehicles += 1

            if method == "Q-Learning":

                state = env.get_state()

                action = agent.choose_action(
                    state, available
                )

            elif method == "First Available":

                action = available[0]

            elif method == "Nearest Parking":

                action = min(
                    available,
                    key=lambda slot:
                    env.get_distance(slot, vehicle)
                )

            distance = env.get_distance(
                action, vehicle
            )

            reward, success = env.allocate_vehicle(
                action, vehicle
            )

            if success:
                successful += 1
                total_distance += distance

        results.append({
            "Success Rate (%)":
                successful / total_vehicles * 100
                if total_vehicles else 0,

            "Average Walking Distance":
                total_distance / successful
                if successful else 0
        })

    return results


# Run all three algorithms
all_results = {}

for method in [
    "Q-Learning",
    "First Available",
    "Nearest Parking"
]:

    print("Running:", method)

    all_results[method] = run_simulation(method)


# Calculate average performance
summary = []

for method, results in all_results.items():

    df = pd.DataFrame(results)

    summary.append({
        "Algorithm": method,
        "Success Rate (%)":
            df["Success Rate (%)"].mean(),
        "Average Walking Distance":
            df["Average Walking Distance"].mean()
    })


comparison = pd.DataFrame(summary)

print("\nALGORITHM COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "comparison_results.csv",
    index=False
)

print("\nComparison completed!")
print("Results saved in comparison_results.csv")
