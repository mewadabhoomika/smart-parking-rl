
import numpy as np
import matplotlib.pyplot as plt

from environment import ParkingEnvironment
from q_learning import QLearningAgent


# Project configuration
TOTAL_SLOTS = 10
EPISODES = 5000

# Create environment and agent
env = ParkingEnvironment(TOTAL_SLOTS)

agent = QLearningAgent(
    total_slots=TOTAL_SLOTS,
    learning_rate=0.1,
    discount_factor=0.9,
    epsilon=1.0
)

rewards = []
average_rewards = []

print("Starting Smart Parking RL Training...")


# Training process
for episode in range(EPISODES):

    state = env.reset()
    total_reward = 0

    while True:

        # Generate arriving vehicle
        vehicle = env.generate_vehicle()

        # Find available parking spaces
        available_slots = env.get_available_slots()

        if not available_slots:
            break

        # Agent chooses a parking space
        action = agent.choose_action(
            state,
            available_slots
        )

        # Allocate vehicle
        reward, success = env.allocate_vehicle(
            action,
            vehicle
        )

        # Get next state
        next_state = env.get_state()

        # Check whether parking is full
        done = len(env.get_available_slots()) == 0

        # Learn from the experience
        agent.learn(
            state,
            action,
            reward,
            next_state,
            done
        )

        total_reward += reward
        state = next_state

        if done:
            break

    # Reduce exploration
    agent.decay_epsilon()

    rewards.append(total_reward)

    # Calculate moving average
    if len(rewards) >= 100:
        avg = np.mean(rewards[-100:])
    else:
        avg = np.mean(rewards)

    average_rewards.append(avg)

    if (episode + 1) % 500 == 0:
        print(
            f"Episode {episode + 1}/{EPISODES} "
            f"| Reward: {total_reward:.2f} "
            f"| Average: {avg:.2f} "
            f"| Epsilon: {agent.epsilon:.3f}"
        )


# Save trained Q-table
agent.save_model("q_table.npy")


# Plot training performance
plt.figure(figsize=(10, 5))

plt.plot(
    rewards,
    alpha=0.3,
    label="Episode Reward"
)

plt.plot(
    average_rewards,
    label="Average Reward (100 episodes)"
)

plt.xlabel("Episodes")
plt.ylabel("Total Reward")

plt.title("Smart Parking Q-Learning Training Performance")

plt.legend()
plt.grid()

plt.savefig("reward_graph.png")

plt.show()


print("\nTraining completed successfully!")
print("Q-table saved as q_table.npy")
print("Reward graph saved as reward_graph.png")
print("Q-table shape:", agent.q_table.shape)
