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
from swarm_rescue.solutions.my_great_drone import MyGreatDrone
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from swarm_rescue.simulation.elements.rescue_center import RescueCenter
from swarm_rescue.simulation.elements.wounded_person import WoundedPerson
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.utils.utils import normalize_angle, circular_mean

def process_semantic_sensor(drone:MyGreatDrone, detection_semantic) -> Tuple[List[Tuple[float, np.ndarray]], float, bool]:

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
    found_wounded = False
    if detection_semantic is not None:
        for data in detection_semantic:
            # If the wounded person detected is held by nobody
            if (data.entity_type ==
                    DroneSemanticSensor.TypeEntity.WOUNDED_PERSON and
                    not data.grasped):
                found_wounded = True
                v = (data.angle * data.angle) + \
                    (data.distance * data.distance / 10 ** 5)
                pos_x = pose.position[0] + data.distance * np.cos(pose.orientation + data.angle)
                pos_y = pose.position[1] + data.distance * np.sin(pose.orientation + data.angle)
                heapq.heappush(wounded, (v, (pos_x, pos_y)))

    found_rescue_center = False
    is_near = False
    angles_list = []
    if detection_semantic is not None:
        for data in detection_semantic:
            if (data.entity_type ==
                    DroneSemanticSensor.TypeEntity.RESCUE_CENTER):
                found_rescue_center = True
                angles_list.append(data.angle)
                is_near = (data.distance < 30)

        if found_rescue_center:
            best_angle = circular_mean(np.array(angles_list))
            # that's the heading for rescue center
    # then we need to find the nearest free space tile on the heading line
    # if we don't see the any rescue center heading, we'll go back to the farthest known tile
    semantic_grid = drone.grid.grid
    free_cells = np.argwhere((semantic_grid < -0.5) & (~drone.grid.blocked))
    if len(free_cells) == 0:
        free_cells = np.argwhere(semantic_grid < -0.5)
    fx, fy = np.array(free_cells).T
    world_f = np.column_stack(drone.grid._conv_grid_to_world(fx, fy))
    distances = np.linalg.norm(world_f - np.array(drone.x_hat[:2]), axis=1)
    farthest_idx = np.argmax(distances)

    theta = pose.orientation + best_angle
    u = np.array([np.cos(theta), np.sin(theta)])    # unitary vector from ego to rescue
    n = np.array([-np.sin(theta), np.cos(theta)])   # perpendicular to the ray

    v = world_f - pose.position                     # shape (N, 2)
    t = v @ u                                       # forward projection along ray
    d_perp = np.abs(v @ n)                          # perpendicular distance to line

    # Only consider tiles strictly in front of the drone
    ahead = np.where(t > 16.0)[0]
    if len(ahead) > 0:
        # Minimize distance to the line while rewarding forward distance along the ray
        best_local = np.argmin(d_perp[ahead] - 0.2 * t[ahead])
        gx, gy = free_cells[ahead[best_local]]
        target_tile = (int(gx), int(gy))
    else:
        gx, gy = free_cells[farthest_idx]
        target_tile = (int(gx), int(gy))

    if found_rescue_center or found_wounded:
        # simple P controller
        # The robot will turn until best_angle is 0
        kp = 2.0
        a = kp * best_angle
        a = min(a, 1.0)
        a = max(a, -1.0)
        command["rotation"] = a * angular_vel_controller_max

        # reduce speed if we need to turn a lot
        if abs(a) == 1:
            command["forward"] = 0.2

    if found_rescue_center and is_near:
        command["forward"] = 0.0
        command["rotation"] = -1.0
    
    return wounded, target_tile, command

