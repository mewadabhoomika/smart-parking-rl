
import os
import streamlit as st
import pandas as pd

from environment import ParkingEnvironment
from q_learning import QLearningAgent


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Smart Parking Allocation",
    page_icon="🅿️",
    layout="wide"
)

st.title("🅿️ Smart Parking Space Allocation")
st.subheader("Using Reinforcement Learning")

st.write(
    "An intelligent parking system that allocates "
    "suitable parking spaces using Q-Learning."
)


# --------------------------------
# INITIALIZE ENVIRONMENT AND AGENT
# --------------------------------

TOTAL_SLOTS = 10

if "env" not in st.session_state:

    st.session_state.env = ParkingEnvironment(TOTAL_SLOTS)
    st.session_state.assignments = {}
    st.session_state.vehicle_counter = 1000

if "agent" not in st.session_state:

    agent = QLearningAgent(TOTAL_SLOTS)

    if os.path.exists("q_table.npy"):
        agent.load_model("q_table.npy")
        agent.epsilon = 0
        st.session_state.agent = agent
    else:
        st.error("Please train the model first using python train.py")
        st.stop()


env = st.session_state.env
agent = st.session_state.agent
assignments = st.session_state.assignments


# --------------------------------
# PARKING STATISTICS
# --------------------------------

occupied = len(assignments)
available = TOTAL_SLOTS - occupied
occupancy = (occupied / TOTAL_SLOTS) * 100

c1, c2, c3 = st.columns(3)

c1.metric("Total Parking Slots", TOTAL_SLOTS)
c2.metric("Occupied Slots", occupied)
c3.metric("Available Slots", available)

st.progress(occupancy / 100)

st.caption(f"Parking Occupancy: {occupancy:.1f}%")


# --------------------------------
# VEHICLE ARRIVAL AND ALLOCATION
# --------------------------------

st.header("🚗 Vehicle Parking Allocation")

col1, col2 = st.columns(2)

with col1:

    vehicle_type = st.selectbox(
        "Select Vehicle Type",
        ["Bike", "Car", "SUV"]
    )

    entry_point = st.selectbox(
        "Select Entry Point",
        ["North", "South"]
    )

with col2:

    algorithm = st.selectbox(
        "Select Allocation Algorithm",
        [
            "Q-Learning",
            "First Available",
            "Nearest Parking"
        ]
    )

if st.button("Allocate Parking Space", type="primary"):

    vehicle = {
        "vehicle_id": st.session_state.vehicle_counter,
        "vehicle_type": vehicle_type,
        "entry": entry_point
    }

    st.session_state.vehicle_counter += 1

    suitable = env.get_suitable_slots(vehicle)

    if not suitable:

        st.warning(
            "No suitable parking space is currently available."
        )

    else:

        state = env.get_state()

        if algorithm == "Q-Learning":

            action = agent.choose_action(
                state,
                suitable,
                vehicle
            )

        elif algorithm == "First Available":

            action = suitable[0]

        else:

            action = min(
                suitable,
                key=lambda slot:
                env.get_distance(slot, vehicle)
            )

        distance = env.get_distance(action, vehicle)

        reward, success = env.allocate_vehicle(
            action,
            vehicle
        )

        if success:

            assignments[action] = vehicle

            st.success(
                f"Vehicle {vehicle['vehicle_id']} "
                f"allocated to Parking Slot {action + 1}."
            )

            st.info(
                f"Walking distance: {distance} units | "
                f"Reward: {reward}"
            )


# --------------------------------
# PARKING SPACE STATUS
# --------------------------------

st.header("🅿️ Live Parking Space Status")

parking_data = []

for slot in range(TOTAL_SLOTS):

    if slot in assignments:

        vehicle = assignments[slot]

        status = "Occupied"
        vehicle_name = vehicle["vehicle_type"]
        vehicle_id = vehicle["vehicle_id"]

    else:

        status = "Available"
        vehicle_name = "-"
        vehicle_id = "-"

    capacity = env.slot_capacity[slot]

    capacity_name = {
        1: "Bike",
        2: "Car",
        3: "SUV"
    }[capacity]

    parking_data.append({
        "Slot": f"Slot {slot + 1}",
        "Status": status,
        "Capacity": capacity_name,
        "Vehicle Type": vehicle_name,
        "Vehicle ID": vehicle_id
    })

parking_df = pd.DataFrame(parking_data)

st.dataframe(
    parking_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------
# RELEASE PARKING SPACE
# --------------------------------

st.header("🚙 Release Parking Space")

if assignments:

    occupied_slots = list(assignments.keys())

    selected_slot = st.selectbox(
        "Select occupied parking slot",
        occupied_slots,
        format_func=lambda x: f"Slot {x + 1}"
    )

    if st.button("Release Parking Space"):

        env.release_vehicle(selected_slot)

        released_vehicle = assignments.pop(selected_slot)

        st.success(
            f"Vehicle {released_vehicle['vehicle_id']} "
            f"released from Slot {selected_slot + 1}."
        )

else:

    st.info("No vehicles are currently parked.")


# --------------------------------
# ALGORITHM COMPARISON
# --------------------------------

st.header("📊 Algorithm Performance Comparison")

if os.path.exists("comparison_results.csv"):

    comparison_df = pd.read_csv("comparison_results.csv")

    st.dataframe(
        comparison_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        comparison_df.set_index("Algorithm")[
            "Success Rate (%)"
        ]
    )

    st.bar_chart(
        comparison_df.set_index("Algorithm")[
            "Average Walking Distance"
        ]
    )

else:

    st.info(
        "Run comparison.py to generate algorithm comparison results."
    )


# --------------------------------
# TRAINING PERFORMANCE
# --------------------------------

st.header("📈 Training Performance")

if os.path.exists("reward_graph.png"):

    st.image(
        "reward_graph.png",
        caption="Q-Learning Training Reward"
    )

else:

    st.info("Run train.py to generate the training graph.")


# --------------------------------
# RESET PARKING
# --------------------------------

st.divider()

if st.button("Reset All Parking Spaces"):

    env.reset()
    st.session_state.assignments = {}

    st.success("All parking spaces have been reset.")
    st.rerun()
