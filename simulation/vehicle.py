"""
simulation/vehicle.py — Simulated Vehicle Model
"""

from __future__ import annotations
import uuid
import numpy as np

class SimVehicle:
    def __init__(self, lane_id: str, x: float, y: float, direction: str):
        self.id = str(uuid.uuid4())[:8]
        self.lane_id = lane_id
        
        self.x = float(x)
        self.y = float(y)
        self.direction = direction  # 'north', 'south', 'east', 'west'
        
        # Physics (pixels per second)
        self.speed = 0.0
        self.max_speed = 60.0
        self.acceleration = 18.0
        self.deceleration = 36.0
        
        self.length = 20.0
        self.width = 10.0
        
        self.state = "stopped"  # moving, stopping, stopped
        self.has_crossed_stopline = False
        self.startup_delay = float(np.random.uniform(0.5, 1.2))
        self._green_wait_remaining = self.startup_delay
        self.color = (np.random.randint(50, 200), np.random.randint(50, 200), np.random.randint(50, 200))

    def update(self, dt: float, dist_to_vehicle_ahead: float, dist_to_stopline: float, signal_state: str):
        """Update vehicle physics based on surroundings and signals."""
        
        target_speed = self.max_speed
        near_stopline = dist_to_stopline > 0 and dist_to_stopline < 35.0
        self.has_crossed_stopline = self.has_crossed_stopline or dist_to_stopline <= 0

        # 1. Obey traffic signals
        if signal_state == "RED" and not self.has_crossed_stopline:
            if dist_to_stopline > 0:
                if near_stopline or dist_to_stopline < max(12.0, self.speed * 1.2):
                    target_speed = 0.0
        elif signal_state == "YELLOW":
            if not self.has_crossed_stopline and dist_to_stopline > 0:
                target_speed = 0.0
        elif signal_state == "GREEN":
            if not self.has_crossed_stopline and dist_to_stopline > 0 and self.speed <= 0.5:
                if self._green_wait_remaining > 0:
                    self._green_wait_remaining = max(0.0, self._green_wait_remaining - dt)
                    target_speed = 0.0
            else:
                self._green_wait_remaining = 0.0
        else:
            self._green_wait_remaining = self.startup_delay

        # 2. Avoid rear-ending
        if dist_to_vehicle_ahead < 9999:
            safe_dist = 20.0 + (self.speed * 0.7)
            if dist_to_vehicle_ahead < safe_dist:
                target_speed = 0.0
            elif dist_to_vehicle_ahead < safe_dist * 1.6:
                target_speed = min(target_speed, self.max_speed * 0.35)

        # 3. Apply acceleration/deceleration
        if self.speed < target_speed:
            self.speed += self.acceleration * dt
            self.speed = min(self.speed, target_speed)
        elif self.speed > target_speed:
            self.speed -= self.deceleration * dt
            self.speed = max(self.speed, 0.0)

        # 4. Update state
        if self.speed > 5.0:
            self.state = "moving"
        elif target_speed == 0 and self.speed > 0:
            self.state = "stopping"
        else:
            self.state = "stopped"

        # 5. Move position
        dist_moved = max(0.0, self.speed * dt)
        if self.direction == "north":
            self.y -= dist_moved
        elif self.direction == "south":
            self.y += dist_moved
        elif self.direction == "east":
            self.x += dist_moved
        elif self.direction == "west":
            self.x -= dist_moved
