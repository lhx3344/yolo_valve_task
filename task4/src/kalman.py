# -*- coding: utf-8 -*-
"""Small numpy Kalman filters used by the task-4 pipeline.

- PointKF : constant-velocity 2D point (nut/dot/head centres), bridges hand occlusion.
- AngleKF : (theta, omega) for the wrench-head axis; theta is mod pi.
"""
import math

import numpy as np


class PointKF:
    def __init__(self, xy, q=20.0, r=40.0):
        self.F = np.array([[1, 0, 1, 0],
                           [0, 1, 0, 1],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=np.float64)
        self.H = np.array([[1, 0, 0, 0],
                           [0, 1, 0, 0]], dtype=np.float64)
        self.Q = np.eye(4) * q
        self.R = np.eye(2) * r
        self.x = np.array([xy[0], xy[1], 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(4) * 400.0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]

    def update(self, xy):
        z = np.asarray(xy, dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:4].copy()


class AngleKF:
    """State [theta, omega], theta measured modulo pi."""

    def __init__(self, theta, q=0.02, r=0.08):
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = np.eye(2) * q
        self.R = np.array([[r]])
        self.x = np.array([theta, 0.0], dtype=np.float64)
        self.P = np.eye(2) * 0.5

    @staticmethod
    def _wrap_pi(a):
        while a >= math.pi:
            a -= 2 * math.pi
        while a < -math.pi:
            a += 2 * math.pi
        return a

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[0]

    def update(self, theta):
        # innovation wrapped to [-pi/2, pi/2) because the axis is undirected
        y = self._wrap_pi(theta - self.x[0])
        if y > math.pi / 2:
            y -= math.pi
        if y < -math.pi / 2:
            y += math.pi
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ np.array([[y]]))[:, 0]
        self.P = (np.eye(2) - K @ self.H) @ self.P
        self.x[0] = self._wrap_pi(self.x[0])
        return self.x[0]

    @property
    def theta(self):
        return float(self.x[0])

    @property
    def omega(self):
        return float(self.x[1])
