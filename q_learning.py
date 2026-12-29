
import numpy as np
import random


class QLearningAgent:

    def __init__(
        self,
        total_slots=10,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=1.0
    ):

        self.total_slots = total_slots
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon

        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        # Q-table: states x parking actions
        self.q_table = np.zeros(
            (2 ** total_slots, total_slots)
        )

    # Convert parking state into a number
    def get_state_index(self, state):

        index = 0

        for i, occupied in enumerate(state):
            if occupied:
                index += 2 ** i

        return index

    # Select parking action
    def choose_action(self, state, available_slots):

        if not available_slots:
            return None

        state_index = self.get_state_index(state)

        # Exploration
        if random.random() < self.epsilon:
            return random.choice(available_slots)

        # Exploitation
        q_values = self.q_table[state_index]

        return max(
            available_slots,
            key=lambda slot: q_values[slot]
        )

    # Update Q-table
    def learn(
        self,
        state,
        action,
        reward,
        next_state,
        done=False
    ):

        state_index = self.get_state_index(state)
        next_index = self.get_state_index(next_state)

        current_q = self.q_table[state_index, action]

        if done:
            future_q = 0
        else:
            future_q = np.max(
                self.q_table[next_index]
            )

        new_q = current_q + self.learning_rate * (
            reward
            + self.discount_factor * future_q
            - current_q
        )

        self.q_table[state_index, action] = new_q

    # Reduce exploration after training
    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # Save trained model
    def save_model(self, filename="q_table.npy"):

        np.save(filename, self.q_table)

    # Load trained model
    def load_model(self, filename="q_table.npy"):

        self.q_table = np.load(filename)
