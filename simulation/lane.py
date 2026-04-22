"""
simulation/lane.py — Simulated Lane Model
"""

from __future__ import annotations
from typing import List, Tuple
from simulation.vehicle import SimVehicle

class SimLane:
    def __init__(self, lane_id: str, direction: str, 
                 start_pos: Tuple[float, float], 
                 stopline_pos: Tuple[float, float],
                 end_pos: Tuple[float, float]):
        self.lane_id = lane_id
        self.direction = direction
        
        self.start_x, self.start_y = start_pos
        self.stopline_x, self.stopline_y = stopline_pos
        self.end_x, self.end_y = end_pos
        
        self.vehicles: List[SimVehicle] = []
        self.signal_state = "RED"
        
        # Spawning logic
        self.spawn_accumulator = 0.0

    def get_distance_to_stopline(self, v: SimVehicle) -> float:
        if self.direction == "north":
            return v.y - self.stopline_y
        elif self.direction == "south":
            return self.stopline_y - v.y
        elif self.direction == "east":
            return self.stopline_x - v.x
        elif self.direction == "west":
            return v.x - self.stopline_x
        return 0.0

    def has_passed_stopline(self, v: SimVehicle) -> bool:
        return self.get_distance_to_stopline(v) <= 0

    def is_out_of_bounds(self, v: SimVehicle) -> bool:
        if self.direction == "north":
            return v.y < self.end_y
        elif self.direction == "south":
            return v.y > self.end_y
        elif self.direction == "east":
            return v.x > self.end_x
        elif self.direction == "west":
            return v.x < self.end_x
        return False

    def get_distance_between(self, v_back: SimVehicle, v_front: SimVehicle) -> float:
        if self.direction == "north":
            return v_back.y - v_front.y - v_front.length
        elif self.direction == "south":
            return v_front.y - v_back.y - v_front.length
        elif self.direction == "east":
            return v_front.x - v_back.x - v_front.length
        elif self.direction == "west":
            return v_back.x - v_front.x - v_front.length
        return 9999.0

    def spawn_vehicle(self):
        """Add a new vehicle at the start of the lane."""
        v = SimVehicle(self.lane_id, self.start_x, self.start_y, self.direction)
        
        # Don't spawn if there's no room
        if self.vehicles:
            last_v = self.vehicles[-1]
            if self.get_distance_between(v, last_v) < 30.0:
                return False
                
        self.vehicles.append(v)
        self._sort_vehicles()
        return True

    def update(self, dt: float, signal_state: str) -> list[SimVehicle]:
        """Update vehicles and return the vehicles that exited this lane."""
        self.signal_state = signal_state
        exited_vehicles: list[SimVehicle] = []
        self._sort_vehicles()
        
        for i, v in enumerate(self.vehicles):
            dist_to_ahead = 9999.0
            if i > 0:
                dist_to_ahead = self.get_distance_between(v, self.vehicles[i-1])
                
            dist_to_stopline = self.get_distance_to_stopline(v)
            v.update(dt, dist_to_ahead, dist_to_stopline, signal_state)
            if i > 0:
                self._enforce_spacing(v, self.vehicles[i - 1])

        # Remove vehicles that left the screen
        active_vehicles = []
        for v in self.vehicles:
            if self.is_out_of_bounds(v):
                exited_vehicles.append(v)
            else:
                active_vehicles.append(v)
        self.vehicles = active_vehicles
        self._sort_vehicles()
        
        return exited_vehicles

    def _sort_vehicles(self) -> None:
        if self.direction == "north":
            self.vehicles.sort(key=lambda v: v.y)
        elif self.direction == "south":
            self.vehicles.sort(key=lambda v: -v.y)
        elif self.direction == "east":
            self.vehicles.sort(key=lambda v: -v.x)
        elif self.direction == "west":
            self.vehicles.sort(key=lambda v: v.x)

    def _enforce_spacing(self, vehicle: SimVehicle, vehicle_ahead: SimVehicle) -> None:
        min_gap = 8.0
        if self.direction == "north":
            max_y = vehicle_ahead.y + vehicle_ahead.length + min_gap
            if vehicle.y < max_y:
                vehicle.y = max_y
                vehicle.speed = min(vehicle.speed, vehicle_ahead.speed)
        elif self.direction == "south":
            min_y = vehicle_ahead.y - vehicle_ahead.length - min_gap
            if vehicle.y > min_y:
                vehicle.y = min_y
                vehicle.speed = min(vehicle.speed, vehicle_ahead.speed)
        elif self.direction == "east":
            min_x = vehicle_ahead.x - vehicle_ahead.length - min_gap
            if vehicle.x > min_x:
                vehicle.x = min_x
                vehicle.speed = min(vehicle.speed, vehicle_ahead.speed)
        elif self.direction == "west":
            max_x = vehicle_ahead.x + vehicle_ahead.length + min_gap
            if vehicle.x < max_x:
                vehicle.x = max_x
                vehicle.speed = min(vehicle.speed, vehicle_ahead.speed)
