import math
from copy import deepcopy
from typing import Optional, Tuple, Dict, Any

import numpy as np
from scipy.linalg import solve, solve_discrete_are
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.utils.utils import normalize_angle, sign
from swarm_rescue.simulation.drone.controller import CommandsDict

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract

class MyGreatDrone(DroneAbstract):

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
        self.Q_noise = np.diag([0.1, 0.1, 0.5, 0.5])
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
        self.cell_size = 10.0
        self.grid_width = 1366
        self.grid_height = 768
        self.occupancy_grid = np.full((self.grid_width, self.grid_height), 2, dtype=int)

    def world_to_grid(self, x, y):
        pos = (int(x/self.cell_size + self.grid_width/2), int(y/self.cell_size + self.grid_height/2))
        in_bound = (0 <= pos[0] & pos[0] < self.grid_width) and (0 <= pos[1] < self.grid_height)
        return (pos, in_bound)

    def update_world_map(self) -> bool:
        """
        returns true if managed to update the world map
        """
        # x_hat is the kl-filtered pos
        grid_pos = self.world_to_grid(self.x_hat)
        angle = self.last_heading
        distances = self.lidar_values()
        ray_angles = self.lidar_rays_angles()
        absolute = ray_angles + angle
        if distances is None:
            return False
        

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
        error = self.x_hat - target
        u = -self.K @ error
        self.last_u = u


    def go_to(self, target) -> CommandsDict:
        """
        In this egocentric approach, we define our drone as a double integrator model which means 
        v is derived from p and u is derived from v.
        """
        heading = self.measured_compass_angle()
        if heading is None:
            if self.last_heading is None:
                # could integrate angular vel
                heading = 0.0
            else:
                heading = self.last_heading
        self.last_heading = heading
        R_psi = np.array([[np.cos(heading), np.sin(heading)],
                            [np.sin(-heading), np.cos(heading)]])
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
        self.update_action(target)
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

    def process_lidar_sensor(self, lidar_sensor) -> Tuple[Dict[str, float], bool]:
        """
        Args:
            lidar_sensor: the lidar object
        
        Returns:
            Tuple[Dict[str, float], bool]: the command and collision status
        """
        command = {"forward": 1.0,
                   "lateral": 0.0,
                   "rotation": 0.0}
        values = lidar_sensor.get_sensor_values()

        if values is None:
            return command, False

        ray_angles = lidar_sensor.ray_angles
        size = lidar_sensor.resolution

    def control(self):
