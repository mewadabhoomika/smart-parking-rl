
import random


class ParkingEnvironment:

    def __init__(self, total_slots=10):

        self.total_slots = total_slots
        self.parking = [0] * total_slots

        # 1 = Bike, 2 = Car, 3 = SUV
        self.slot_capacity = [
            1, 1, 1, 1,
            2, 2, 2, 2,
            3, 3
        ]

        self.entry_points = ["North", "South"]

        self.reset()

    def reset(self):
        self.parking = [0] * self.total_slots
        return self.get_state()

    def get_state(self):
        return tuple(self.parking)

    def generate_vehicle(self):

        return {
            "vehicle_id": random.randint(1000, 9999),
            "vehicle_type": random.choice(
                ["Bike", "Car", "SUV"]
            ),
            "entry": random.choice(self.entry_points)
        }

    def get_vehicle_size(self, vehicle):

        sizes = {
            "Bike": 1,
            "Car": 2,
            "SUV": 3
        }

        return sizes[vehicle["vehicle_type"]]

    def get_available_slots(self):

        return [
            i for i in range(self.total_slots)
            if self.parking[i] == 0
        ]

    # Important method required by app.py
    def get_suitable_slots(self, vehicle):

        vehicle_size = self.get_vehicle_size(vehicle)

        return [
            slot for slot in self.get_available_slots()
            if self.slot_capacity[slot] >= vehicle_size
        ]

    def get_distance(self, slot, vehicle):

        if vehicle["entry"] == "North":
            return slot + 1

        return self.total_slots - slot

    def allocate_vehicle(self, slot, vehicle):

        if slot not in self.get_suitable_slots(vehicle):
            return -20, False

        self.parking[slot] = 1

        distance = self.get_distance(slot, vehicle)

        reward = 20 - distance

        return reward, True

    def release_vehicle(self, slot):

        if 0 <= slot < self.total_slots:

            if self.parking[slot] == 1:
                self.parking[slot] = 0
                return True

        return False
