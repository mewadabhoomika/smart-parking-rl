
import pandas as pd
import matplotlib.pyplot as plt

# Read comparison results
df = pd.read_csv("comparison_results.csv")

# Display comparison data
print("\nAlgorithm Performance:")
print(df.round(2).to_string(index=False))


# Graph 1: Success Rate
plt.figure(figsize=(9, 5))

plt.bar(
    df["Algorithm"],
    df["Success Rate (%)"]
)

plt.title("Parking Allocation Success Rate")
plt.xlabel("Allocation Algorithm")
plt.ylabel("Success Rate (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

plt.savefig("success_rate_graph.png")
plt.show()


# Graph 2: Average Walking Distance
plt.figure(figsize=(9, 5))

plt.bar(
    df["Algorithm"],
    df["Average Walking Distance"]
)

plt.title("Average Walking Distance Comparison")
plt.xlabel("Allocation Algorithm")
plt.ylabel("Average Walking Distance (units)")
plt.grid(axis="y", alpha=0.3)

plt.savefig("walking_distance_graph.png")
plt.show()


print("\nGraphs created successfully!")
print("1. success_rate_graph.png")
print("2. walking_distance_graph.png")
