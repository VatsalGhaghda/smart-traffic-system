"""
simulation/renderer.py — 2D Top-Down OpenCV Renderer
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import Dict
from simulation.lane import SimLane

class SimRenderer:
    def __init__(self, width: int = 800, height: int = 800):
        self.width = width
        self.height = height
        
        # Geometry
        self.center_x = width // 2
        self.center_y = height // 2
        self.road_width = 120
        self.lane_width = self.road_width // 2
        
        # Colors (BGR)
        self.bg_color = (30, 40, 30)      # Dark green/grass
        self.road_color = (60, 60, 60)    # Asphalt
        self.line_color = (200, 200, 200) # White lines
        self.yellow_line = (0, 200, 255)  # Yellow center line
        
        # Pre-render static background
        self.background = np.full((self.height, self.width, 3), self.bg_color, dtype=np.uint8)
        self._draw_static_background()

    def _draw_static_background(self):
        hw = self.road_width // 2
        
        # Vertical Road (North/South)
        cv2.rectangle(self.background, 
                     (self.center_x - hw, 0), 
                     (self.center_x + hw, self.height), 
                     self.road_color, -1)
                     
        # Horizontal Road (East/West)
        cv2.rectangle(self.background, 
                     (0, self.center_y - hw), 
                     (self.width, self.center_y + hw), 
                     self.road_color, -1)
                     
        # Center Yellow Lines
        # North
        cv2.line(self.background, (self.center_x, 0), (self.center_x, self.center_y - hw), self.yellow_line, 2)
        # South
        cv2.line(self.background, (self.center_x, self.center_y + hw), (self.center_x, self.height), self.yellow_line, 2)
        # West
        cv2.line(self.background, (0, self.center_y), (self.center_x - hw, self.center_y), self.yellow_line, 2)
        # East
        cv2.line(self.background, (self.center_x + hw, self.center_y), (self.width, self.center_y), self.yellow_line, 2)

        # White Dashed Lines (Lane dividers)
        for y in range(0, self.center_y - hw, 20):
            cv2.line(self.background, (self.center_x - self.lane_width//2, y), (self.center_x - self.lane_width//2, y+10), self.line_color, 1)
            cv2.line(self.background, (self.center_x + self.lane_width//2, y), (self.center_x + self.lane_width//2, y+10), self.line_color, 1)

    def render(self, lanes: Dict[str, SimLane]) -> np.ndarray:
        frame = self.background.copy()
        
        # Draw Stoplines & Signals
        hw = self.road_width // 2
        for lid, lane in lanes.items():
            color = (0, 0, 255) # RED
            if lane.signal_state == "GREEN": color = (0, 255, 0)
            elif lane.signal_state == "YELLOW": color = (0, 255, 255)
            
            # Thick stop line colored by signal
            if lane.direction == "south":
                # Approach from North (lane_1)
                cv2.line(frame, (self.center_x - hw, lane.stopline_y), (self.center_x, lane.stopline_y), color, 6)
            elif lane.direction == "north":
                # Approach from South (lane_3)
                cv2.line(frame, (self.center_x, lane.stopline_y), (self.center_x + hw, lane.stopline_y), color, 6)
            elif lane.direction == "west":
                # Approach from East (lane_2)
                cv2.line(frame, (lane.stopline_x, self.center_y - hw), (lane.stopline_x, self.center_y), color, 6)
            elif lane.direction == "east":
                # Approach from West (lane_4)
                cv2.line(frame, (lane.stopline_x, self.center_y), (lane.stopline_x, self.center_y + hw), color, 6)

        # Draw Vehicles
        for lane in lanes.values():
            for v in lane.vehicles:
                # Rectangle geometry
                if lane.direction in ["north", "south"]:
                    w, h = v.width, v.length
                else:
                    w, h = v.length, v.width
                    
                x1, y1 = int(v.x - w/2), int(v.y - h/2)
                x2, y2 = int(v.x + w/2), int(v.y + h/2)
                
                # Draw vehicle body
                cv2.rectangle(frame, (x1, y1), (x2, y2), v.color, -1)
                
                # Draw headlights if stopped/stopping (brake lights)
                if v.state in ["stopping", "stopped"]:
                    if lane.direction == "south": cv2.line(frame, (x1+2, y1), (x2-2, y1), (0,0,255), 2)
                    elif lane.direction == "north": cv2.line(frame, (x1+2, y2), (x2-2, y2), (0,0,255), 2)
                    elif lane.direction == "east": cv2.line(frame, (x1, y1+2), (x1, y2-2), (0,0,255), 2)
                    elif lane.direction == "west": cv2.line(frame, (x2, y1+2), (x2, y2-2), (0,0,255), 2)

        return frame
