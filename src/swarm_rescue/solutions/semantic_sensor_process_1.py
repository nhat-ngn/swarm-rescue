"""
This program can be launched directly.
Example of how to use semantic sensor, grasping and dropping
"""

import math
import heapq
import random
import sys
from enum import Enum
from typing import Optional, List, Type, Tuple

import numpy as np


from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from swarm_rescue.simulation.elements.rescue_center import RescueCenter
from swarm_rescue.simulation.elements.wounded_person import WoundedPerson
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.utils.utils import normalize_angle, circular_mean

def process_semantic_sensor(drone:DroneAbstract, detection_semantic) -> Tuple[List[Tuple[float, np.ndarray]], float, bool]:

    """ 
    shall return a list of world coordinates of wounded or rescue center
    """
    command = {"forward": 0.5,
                "lateral": 0.0,
                "rotation": 0.0}
    angular_vel_controller_max = 1.0
    pose = drone.estimated_pose
    wounded = []
    heapq.heapify(wounded)
    if detection_semantic is not None:
        for data in detection_semantic:
            # If the wounded person detected is held by nobody
            if (data.entity_type ==
                    DroneSemanticSensor.TypeEntity.WOUNDED_PERSON and
                    not data.grasped):
                v = (data.angle * data.angle) + \
                    (data.distance * data.distance / 10 ** 5)
                pos_x = pose.position[0] + data.distance * np.cos(pose.orientation + data.angle)
                pos_y = pose.position[1] + data.distance * np.sin(pose.orientation + data.angle)
                heapq.heappush(wounded, (v, (pos_x, pos_y)))

    found_rescue_center = False
    rescue_positions = []
    min_rc_dist = float("inf")
    rescue_approach_pos = None
    is_near = False
    if detection_semantic is not None:
        for data in detection_semantic:
            if (data.entity_type ==
                    DroneSemanticSensor.TypeEntity.RESCUE_CENTER):
                found_rescue_center = True
                angle_world = pose.orientation + data.angle
                # Interior point (+30 px past the edge) used only during DROPPING_AT_RESCUE_CENTER
                rx = pose.position[0] + (data.distance + 30.0) * np.cos(angle_world)
                ry = pose.position[1] + (data.distance + 30.0) * np.sin(angle_world)
                rescue_positions.append((rx, ry))
                # Free-space approach point (16 px in front of the closest edge ray) so A* can always reach it
                if data.distance < min_rc_dist:
                    min_rc_dist = data.distance
                    d_approach = max(data.distance - 16.0, 0.0)
                    rescue_approach_pos = np.array([
                        pose.position[0] + d_approach * np.cos(angle_world),
                        pose.position[1] + d_approach * np.sin(angle_world),
                    ])
                is_near = (data.distance < 30) or is_near

    rescue_center_pos = (
        np.mean(rescue_positions, axis=0) if found_rescue_center else None
    )

    return wounded, rescue_center_pos, rescue_approach_pos, found_rescue_center, is_near

