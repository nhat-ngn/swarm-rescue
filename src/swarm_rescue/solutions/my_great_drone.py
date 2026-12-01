import math
from copy import deepcopy
from typing import Optional, Tuple, Dict, Any

import numpy as np
from scipy.linalg import solve, solve_discrete_are
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.utils.utils import normalize_angle, sign
from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.solutions.OccupancyGrid import OccupancyGrid
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.solutions.grid_graph import GridGraph
from swarm_rescue.solutions.astar import astar
from swarm_rescue.solutions.semantic_sensor_process_1 import process_semantic_sensor
from enum import Enum
import heapq

class MyGreatDrone(DroneAbstract):

    class Activity(Enum):
        """
        All the states of the drone as a state machine
        """
        SEARCHING_WOUNDED = 1
        GRASPING_WOUNDED = 2
        SEARCHING_RESCUE_CENTER = 3
        DROPPING_AT_RESCUE_CENTER = 4

    K: np.ndarray
    P: np.ndarray
    A: np.ndarray
    B: np.ndarray
    x_hat: np.ndarray
    sigma: np.ndarray # covariance matrix for Kalman Filter
    last_u: np.ndarray # last acceleration command for Kalman prediction
    Q_noise: np.ndarray # Process Noise Covariance (those values are handpicked based on how much i trust the model)
    H_gps: np.ndarray # masking matrix to bridge state and gps observation (first two attributes of state)
    H_vel: np.ndarray # masking matrix to bridge state and vel observation (last two attributes of state)
    R_gps: np.ndarray # a matrix measuring gps noise based on it's gaussian sd (standard deviation)
    R_vel: np.ndarray # same for vel
    last_heading: float # in radians
    
    def __init__(self,
                 identifier: Optional[int] = None,
                 misc_data: Optional[MiscData] = None,
                 **kwargs):

        super().__init__(identifier=identifier,
                         misc_data=misc_data,
                         display_lidar_graph=False,
                         **kwargs)
        self.state = self.Activity.SEARCHING_WOUNDED
        I = np.identity(4)   
        delta_t = 1.0     
        self.A = np.array([[0.0, 0.0, delta_t , 0.0],
                        [0.0, 0.0, 0.0,  delta_t],
                        [0.0,   0.0,  0.0,   0.0],
                        [0.0,    0.0,   0.0, 0.0]]) + I
        
        self.B = np.array([[0.5*delta_t**2, 0.0],
                        [0.0, 0.5*delta_t**2],
                        [delta_t,        0.0],
                        [0.0,        delta_t]])

        Q = 0.2*I
        R = np.identity(2)
        # P is the solution of the discrete time algebraic ricatti (DARE) equation for Bellman optimisation equations
        self.P = solve_discrete_are(self.A, self.B, Q, R)
        M = R + self.B.T @ self.P @ self.B
        Y = self.B.T @ self.P @ self.A
        self.K = solve(M, Y)
        self.x_hat = None
        self.last_heading = self.measured_compass_angle()
        self.sigma = np.eye(4) * 10.0
        self.last_u = np.zeros(2)
        self.Q_noise = np.diag([0.1, 0.1, 1.5, 1.5])
        self.R_gps = np.eye(2) * 25.0
        self.R_vel = np.eye(2) * 1.0
        self.H_gps = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ])  # shape (2, 4) -> extracts [p_x, p_y]

        self.H_vel = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])  # shape (2, 4) -> extracts [v_x, v_y]
        self.estimated_pose = Pose()
        resolution = 8
        self.grid = OccupancyGrid(size_area_world=self.size_area,
                                    resolution=resolution,
                                    lidar=self.lidar())
        

    @staticmethod
    def _stop():
        return {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}

    def _kf_update(self, z, H, R):
        """
        This function computes the initiative relative to observation z and current state x_hat
        """
        init = z - H @ self.x_hat
        # innovation covariance
        S = H @ self.sigma @ H.T + R
        L = solve(S.T, H@self.sigma.T).T
        self.x_hat += L@init
        self.sigma = (np.eye(4)-L@H)@self.sigma

    def predict(self) -> np.ndarray:
        # we predict next action based on internal observation
        prediction = self.A @ self.x_hat + self.B @ self.last_u
        self.sigma = self.A @ self.sigma @ self.A.T + self.Q_noise
        return prediction
        

    def update_action(self, target:np.ndarray):
        target_state = np.array([target[0], target[1], 0.0, 0.0])
        error = self.x_hat - target_state
        u = -self.K @ error
        self.last_u = u


    def go_to(self, target) -> CommandsDict:
        """
        In this egocentric approach, we define our drone as a double integrator model which means 
        v is derived from p and u is derived from v.
        """
        self.update_action(target)
        heading = self.last_heading
        R_psi = np.array([[np.cos(heading), np.sin(heading)],
                        [np.sin(-heading), np.cos(heading)]])
        next_step = self.A @ self.x_hat + self.B @ self.last_u
        actions = R_psi @ next_step[2:4] / 11.4
        speed_ratio = np.linalg.norm(actions)
        if speed_ratio > 1.0:
            actions /= speed_ratio  # preserve direction while capping at full speed
            
        return {
            "forward": float(actions[0]),  # Move forward at full speed
            "lateral": float(actions[1]),  # No sideways movement
            "rotation": 0.0,  # No rotation
            "grasper": 0      # Don't grasp anything
        }

    def define_message_for_all(self) -> None:
    # For assessment one no com is needed
        pass

    def update_state(self):
        heading = self.measured_compass_angle()
        if heading is None:
            if self.last_heading is None:
                # could integrate angular vel
                heading = 0.0
            else:
                heading = self.last_heading
        self.last_heading = heading
        gps = self.measured_gps_position()
        vel = self.measured_velocity()
        if self.x_hat is None:
            p0 = gps if gps is not None else np.zeros(2)
            v0 = vel if vel is not None else np.zeros(2)
            self.x_hat = np.concatenate([p0, v0])
        else:
            self.x_hat = self.predict()
        if gps is not None:
            self._kf_update(gps, self.H_gps, self.R_gps)
        if vel is not None:
            self._kf_update(vel, self.H_vel, self.R_vel)



    def astar_lookahead(self, target):
        # target is in grid coordinates
        k = 5
        graph = GridGraph(self.grid)
        start = self.grid._conv_world_to_grid(float(self.x_hat[0]), float(self.x_hat[1]))
        start = (
            max(0, min(start[0], self.grid.x_max_grid - 1)),
            max(0, min(start[1], self.grid.y_max_grid - 1)),
        )
        graph.blocked[start] = False
        graph.blocked[target] = False
        came_from = astar(target, start, graph)
        if came_from is None:
            return None
        current = target
        waypath = [current]
        while current != start:
            parent = came_from[current]
            waypath.append(parent)
            current = parent
        waypath = waypath[::-1]
        # shape = (p_0 = start, p_1,...,p_f = target)
        gx, gy = np.array(waypath).T
        world_waypath = np.column_stack(self.grid._conv_grid_to_world(gx, gy))
        distances = np.linalg.norm(np.array(world_waypath) - np.array(self.x_hat[:2]), axis=1)
        closest_idx = np.argmin(distances)
        j = min(closest_idx + k, len(waypath)-1)
        return world_waypath[j]

    def closest(self, l):
        # convert l to world coordinate
        lx, ly = np.array(l).T
        world_l = np.column_stack(self.grid._conv_grid_to_world(lx, ly))
        distances = np.linalg.norm(world_l - np.array(self.x_hat[:2]), axis=1)
        closest_idx = np.argmin(distances)
        # end of closest():
        gx, gy = l[closest_idx]
        return (int(gx), int(gy))

    def explore(self):
        frontiers = self.grid.find_frontier()
        if len(frontiers) == 0:
            return self._stop()
        candidate_frontier = self.closest(frontiers)
        waypoint = self.astar_lookahead(candidate_frontier)
        if waypoint is None:
            return self._stop()
        return self.go_to(waypoint)


    def wounded_target(self):
        wounded_q = process_semantic_sensor(self, self.semantic_values())[0]
        nearest = heapq.heappop(wounded_q)
        (pos_x, pos_y) = nearest[1]
        grid_pos = self.grid._conv_world_to_grid(pos_x, pos_y)
        return grid_pos

    def rescue_center_target(self):
        return process_semantic_sensor(self, self.semantic_values())[1]

    def drop(self):
        command: CommandsDict = {"forward": 0.0,
                                "lateral": 0.0,
                                "rotation": 0.0,
                                "grasper": 0}
        if self.state is self.Activity.SEARCHING_RESCUE_CENTER and process_semantic_sensor(self, self.semantic_values())[2]:
            command["forward"] = 0.0
            command["rotation"] = -1.0
        return command


    def control(self) -> CommandsDict:
        command: CommandsDict = {"forward": 0.0,
                                 "lateral": 0.0,
                                 "rotation": 0.0,
                                 "grasper": 0}
        #############
        # TRANSITIONS OF THE STATE MACHINE
        #############
        found_wounded = len(self.wounded_target) > 0

        if self.state is self.Activity.SEARCHING_WOUNDED and found_wounded:
            self.state = self.Activity.GRASPING_WOUNDED

        elif (self.state is self.Activity.GRASPING_WOUNDED and
              self.grasper.grasped_wounded_persons):
            self.state = self.Activity.SEARCHING_RESCUE_CENTER

        elif (self.state is self.Activity.GRASPING_WOUNDED and
              not found_wounded):
            self.state = self.Activity.SEARCHING_WOUNDED

        elif (self.state is self.Activity.SEARCHING_RESCUE_CENTER):
            self.state = self.Activity.DROPPING_AT_RESCUE_CENTER

        elif (self.state is self.Activity.DROPPING_AT_RESCUE_CENTER and
              not self.grasper.grasped_wounded_persons):
            self.state = self.Activity.SEARCHING_WOUNDED

        elif (self.state is self.Activity.DROPPING_AT_RESCUE_CENTER):
            self.state = self.Activity.SEARCHING_RESCUE_CENTER

        ##########
        # COMMANDS FOR EACH STATE
        # Searching randomly, but when a rescue center or wounded person is
        # detected, we use a special command
        ##########
        if self.state is self.Activity.SEARCHING_WOUNDED:
            command = self.go_to(self.explore())
            command["grasper"] = 0

        elif self.state is self.Activity.GRASPING_WOUNDED:
            command = self.dr()
            command["grasper"] = 1

        elif self.state is self.Activity.SEARCHING_RESCUE_CENTER:
            command = self.control_random()
            command["grasper"] = 1

        elif self.state is self.Activity.DROPPING_AT_RESCUE_CENTER:
            command = command_semantic
            command["grasper"] = 1
        command: CommandsDict = {"forward": 0.0,
                                "lateral": 0.0,
                                "rotation": 0.0,
                                "grasper": 0}
        self.update_state()
        self.estimated_pose = Pose(np.asarray(self.x_hat[:2]), self.last_heading)
        self.grid.update_grid(pose=self.estimated_pose)
        command = self.explore()
        return command

    
