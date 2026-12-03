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
        self.estimated_pose = Pose()
        resolution = 8
        self.grid = OccupancyGrid(size_area_world=self.size_area,
                                    resolution=resolution,
                                    lidar=self.lidar())
        self.state = self.Activity.SEARCHING_WOUNDED
        self.current_frontier = None
        self.replan_counter = 0
        self.home_pos: Optional[np.ndarray] = None
        self.rescue_center_pos: Optional[np.ndarray] = None
        # past blue home, used only to drop victims
        self.rescue_approach_pos: Optional[np.ndarray] = None
        self.drop_step_counter = 0
        

    @staticmethod
    def _stop():
        return {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}

    def _kf_update(self, z, H, R):
        """
        This function computes the initiative relative to observation z and current state x_hat then updates the current position estimation based on the initiative
        """
        init = z - H @ self.x_hat
        # innovation covariance
        S = H @ self.sigma @ H.T + R
        L = solve(S.T, H@self.sigma.T).T
        self.x_hat += L@init
        self.sigma = (np.eye(4)-L@H)@self.sigma

    def predict(self) -> np.ndarray:
        # kalman filter prediction step
        prediction = self.A @ self.x_hat
        self.sigma = self.A @ self.sigma @ self.A.T + self.Q_noise
        return prediction
        

    def update_action(self, target:np.ndarray):
        target_state = np.array([target[0], target[1], 0.0, 0.0])
        error = self.x_hat - target_state
        u = -self.K @ error
        self.last_u = u


    def _apply_lidar_repulsion(self, actions: np.ndarray,
                               safe_dist: float = 36.0,
                               contact_dist: float = 22.0) -> np.ndarray:
        """
        before outputing an action, we add a lidar repulsion guard so a drone don't stay stuck beside a wall or hugging it (i encountered this issue several times)
        """
        lidar_vals = self.lidar_values()
        if lidar_vals is None:
            return actions
        ray_angles = self.lidar().ray_angles
        min_d = float(np.min(lidar_vals))
        if min_d >= safe_dist:
            # don't do anything if safe
            return actions

        close = lidar_vals < safe_dist
        d = lidar_vals[close]
        a = ray_angles[close]
        # we look at the deviation from the safe distance
        w = ((safe_dist - d) / safe_dist) ** 2
        # then step back from that distance in the opposite direction as the direction toward it
        out_vec = np.array([-np.sum(w * np.cos(a)), -np.sum(w * np.sin(a))])
        norm = np.linalg.norm(out_vec)
        if norm < 1e-6:
            # if we don't need to step much then no correction is needed
            return actions
        # unitary stepping out vec
        n_out = out_vec / norm

        # scale the repulsive action
        alpha = float(np.clip((safe_dist - min_d) / (safe_dist - contact_dist), 0.0, 1.0))

        # Remove the component of `actions` pushing in the wall, preserving tangential slide
        into_wall = -float(np.dot(actions, n_out))
        if into_wall > 0.0:
            actions = actions + (alpha * into_wall) * n_out

        # Add outward push so the drone detaches from wall
        actions = actions + (0.65 * (alpha ** 2)) * n_out
        return actions

    def go_to(self, target, avoid_walls: bool = True) -> CommandsDict:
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
            actions /= speed_ratio  # cap desired command
        if avoid_walls:
            actions = self._apply_lidar_repulsion(actions)
            speed_ratio = np.linalg.norm(actions)
            if speed_ratio > 1.0:
                actions /= speed_ratio
            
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
        odom = self.odometer_values()
        # we'll use the odometry values as a fallback in no gps zone
        heading = self.measured_compass_angle()
        if heading is None:
            base_heading = self.last_heading if self.last_heading is not None else 0.0
            heading = normalize_angle(base_heading + odom[2]) if odom is not None else base_heading
        self.last_heading = heading

        gps = self.measured_gps_position()
        vel = self.measured_velocity()
        if vel is None and odom is not None:
            vel = np.array([
                odom[0] * math.cos(self.last_heading + odom[1]),
                odom[0] * math.sin(self.last_heading + odom[1]),
            ])
        if self.x_hat is None:
            p0 = gps if gps is not None else np.zeros(2)
            v0 = vel if vel is not None else np.zeros(2)
            self.x_hat = np.concatenate([p0, v0])
            self.home_pos = self.x_hat[:2].copy()
        else:
            self.x_hat = self.predict()
        if gps is not None:
            self._kf_update(gps, self.H_gps, self.R_gps)
        if vel is not None:
            self._kf_update(vel, self.H_vel, self.R_vel)



    def astar_lookahead(self, target):
        # target is in grid coordinates
        # we look ahead three tiles to prevent jitter advance (jumping from one point to another stopping at each position)
        k = 3
        graph = GridGraph(self.grid)
        start = self.grid._conv_world_to_grid(float(self.x_hat[0]), float(self.x_hat[1]))
        start = (
            max(0, min(start[0], self.grid.x_max_grid - 1)),
            max(0, min(start[1], self.grid.y_max_grid - 1)),
        )
        # Unblock inflated cells around start and target
        for cx, cy in (start, target):
            x0, x1 = max(0, cx - 3), min(self.grid.x_max_grid, cx + 4)
            y0, y1 = max(0, cy - 3), min(self.grid.y_max_grid, cy + 4)
            graph.blocked[x0:x1, y0:y1] &= (self.grid.grid[x0:x1, y0:y1] > 0.5)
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

    def closest_and_aligned(self, l):
        # convert l to world coordinate
        lx, ly = np.array(l).T
        world_l = np.column_stack(self.grid._conv_grid_to_world(lx, ly))
        diffs = world_l - np.array(self.x_hat[:2])
        distances = np.linalg.norm(diffs, axis=1)

        # Ignores frontiers too close
        far_mask = distances >= 20.0
        if np.any(far_mask):
            l = l[far_mask]
            diffs = diffs[far_mask]
            distances = distances[far_mask]

        # Prefers frontiers aligned with current vel/heading
        vel = self.x_hat[2:4]
        speed = np.linalg.norm(vel)
        if speed > 0.5:
            dir_vec = vel / speed
        else:
            # drone is stationnary so we take the unitary vector guided by heading
            dir_vec = np.array([np.cos(self.last_heading), np.sin(self.last_heading)])

        # scalar product btw the unitary vector and the frontiers
        # we want the most aligned one with the unitary vector
        cos_angle = (diffs @ dir_vec) / np.maximum(distances, 1e-6)
        scores = distances + 40.0 * (1.0 - cos_angle)
        closest_idx = np.argmin(scores)
        gx, gy = l[closest_idx]
        return (int(gx), int(gy))

    def explore(self):
        frontiers = self.grid.find_frontier()
        if len(frontiers) == 0:
            self.current_frontier = None
            return self._stop()

        # we don't replan the next goal every step. we only replan if we reach it (or at least get pretty close) or we are stuck before a wall
        need_replan = (
            self.current_frontier is None
            or self.grid.blocked[self.current_frontier]
        )
        if not need_replan:
            fw = np.array(self.grid._conv_grid_to_world(self.current_frontier[0], self.current_frontier[1]))
            if np.linalg.norm(fw - self.x_hat[:2]) < 25.0:
                need_replan = True

        if need_replan:
            self.current_frontier = self.closest_and_aligned(frontiers)

        waypoint = self.astar_lookahead(self.current_frontier)
        if waypoint is None:
            self.current_frontier = self.closest_and_aligned(frontiers)
            waypoint = self.astar_lookahead(self.current_frontier)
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

    def drop(self) -> CommandsDict:
        return {"forward": 0.0, 
                "lateral": 0.0, 
                "rotation": -1.0, 
                "grasper": 1}


    def _astar_to_world(self, world_pos: np.ndarray) -> Optional[np.ndarray]:
        grid_pos = self.grid._conv_world_to_grid(float(world_pos[0]), float(world_pos[1]))
        grid_pos = (
            max(0, min(int(grid_pos[0]), self.grid.x_max_grid - 1)),
            max(0, min(int(grid_pos[1]), self.grid.y_max_grid - 1)),
        )
        return self.astar_lookahead(grid_pos)

    def control(self) -> CommandsDict:
        command: CommandsDict = {"forward": 0.0,
                                 "lateral": 0.0,
                                 "rotation": 0.0,
                                 "grasper": 0}
        #############
        # TRANSITIONS OF THE STATE MACHINE
        #############
        
        self.update_state()
        self.estimated_pose = Pose(np.asarray(self.x_hat[:2]), self.last_heading)
        self.grid.update_grid(pose=self.estimated_pose)
        wounded, rescue_center_pos, rescue_approach_pos, found_rescue_center, is_near = process_semantic_sensor(
            self, self.semantic_values()
        )
        if found_rescue_center:
            if rescue_center_pos is not None:
                self.rescue_center_pos = rescue_center_pos
            if rescue_approach_pos is not None:
                self.rescue_approach_pos = rescue_approach_pos
        found_wounded = len(wounded) > 0

        if self.state is self.Activity.SEARCHING_WOUNDED and found_wounded:
            self.state = self.Activity.GRASPING_WOUNDED

        elif (self.state is self.Activity.GRASPING_WOUNDED and
              self.grasper.grasped_wounded_persons):
            self.state = self.Activity.SEARCHING_RESCUE_CENTER

        elif (self.state is self.Activity.GRASPING_WOUNDED and
              not found_wounded):
            self.state = self.Activity.SEARCHING_WOUNDED

        elif self.state is self.Activity.SEARCHING_RESCUE_CENTER and found_rescue_center and is_near:
            self.state = self.Activity.DROPPING_AT_RESCUE_CENTER
            self.drop_step_counter = 0

        elif self.state is self.Activity.DROPPING_AT_RESCUE_CENTER and not self.grasper.grasped_wounded_persons:
            self.state = self.Activity.SEARCHING_WOUNDED

        elif self.state is self.Activity.DROPPING_AT_RESCUE_CENTER and not is_near:
            self.state = self.Activity.SEARCHING_RESCUE_CENTER

        ##########
        # COMMANDS FOR EACH STATE
        # Searching randomly, but when a rescue center or wounded person is
        # detected, we use a special command
        ##########
        if self.state is self.Activity.SEARCHING_WOUNDED:
            command = self.explore()
            command["grasper"] = 0

        elif self.state is self.Activity.GRASPING_WOUNDED:
            # Always plan route via A* (disabling repulsion only in the final 50 px to touch the victim)
            _, (pos_x, pos_y) = wounded[0]
            target_world = np.array([pos_x, pos_y])
            dist_to_victim = np.linalg.norm(target_world - self.x_hat[:2])
            waypoint = self._astar_to_world(target_world)
            command = self.go_to(
                waypoint if waypoint is not None else target_world,
                avoid_walls=(dist_to_victim > 50.0),
            )
            command["grasper"] = 1

        elif self.state is self.Activity.SEARCHING_RESCUE_CENTER:
            # Always plan via A* to the free-space approach point outside the Rescue Center
            # (falling back to A* to spawn `home_pos` if approach point isn't known or reachable yet)
            waypoint = None
            target_world = self.rescue_approach_pos if self.rescue_approach_pos is not None else self.home_pos
            if target_world is not None:
                waypoint = self._astar_to_world(target_world)
            if waypoint is None and self.home_pos is not None:
                target_world = self.home_pos
                waypoint = self._astar_to_world(self.home_pos)
            if waypoint is not None:
                dist_rc = (
                    np.linalg.norm(self.rescue_approach_pos - self.x_hat[:2])
                    if self.rescue_approach_pos is not None
                    else float("inf")
                )
                command = self.go_to(waypoint, avoid_walls=(not found_rescue_center or dist_rc > 55.0))
            elif target_world is not None:
                command = self.go_to(target_world)
            else:
                command = self.explore()
            command["grasper"] = 1

        elif self.state is self.Activity.DROPPING_AT_RESCUE_CENTER:
            # i encountered some issues with a drone getting reaally close to the rescue center, spinning to release it's carry and never able to release as it spins 1 inch too far...
            # so i decided it had to keep straight with an orientation, try it for some step and then only turn
            # there was also some times where since the red block to bring victim is considered as an obstacle it would not approach close enough
            # so actually there is two step for bringing someone to the hospital : first a* brings you to rescue blue center (home) then when you are home, you go a little past to get to hospital
            phase = self.drop_step_counter % 15
            self.drop_step_counter += 1
            if self.rescue_center_pos is not None:
                command = self.go_to(self.rescue_center_pos, avoid_walls=False)
                command["rotation"] = -1.0 if phase >= 10 else 0.0
                command["grasper"] = 1
            else:
                command = self.drop()
                if phase < 10:
                    command["rotation"] = 0.0

        return command

    
