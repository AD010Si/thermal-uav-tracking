"""Constant-velocity Kalman filter for one bounding box.

State x = [cx, cy, w, h, vcx, vcy, vw, vh]   (pixels, pixels per frame)
Measurement z = [cx, cy, w, h]

Noise is proportional to box height, as in DeepSORT/ByteTrack: a 15 px person and a
60 px car should not share one absolute pixel uncertainty.
"""
import numpy as np


class KalmanBoxFilter:
    ndim = 4

    def __init__(self, std_pos=1 / 20, std_vel=1 / 160):
        self.std_pos = std_pos
        self.std_vel = std_vel
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)  # x_{t+1} = x_t + v_t
        self.H = np.eye(4, 8)

    def _scale(self, h):
        return max(float(h), 1.0)

    def initiate(self, z):
        """Start a track from one measurement: position known, velocity unknown (zero, wide)."""
        z = np.asarray(z, float)
        mean = np.r_[z, np.zeros(4)]
        s = self._scale(z[3])
        std = np.r_[[2 * self.std_pos * s] * 4, [10 * self.std_vel * s] * 4]
        return mean, np.diag(std ** 2)

    def predict(self, mean, cov):
        s = self._scale(mean[3])
        q = np.r_[[self.std_pos * s] * 4, [self.std_vel * s] * 4] ** 2
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(q)
        return mean, cov

    def project(self, mean, cov):
        """Predicted measurement and its covariance (innovation covariance S)."""
        s = self._scale(mean[3])
        r = np.full(4, (self.std_pos * s) ** 2)
        return self.H @ mean, self.H @ cov @ self.H.T + np.diag(r)

    def update(self, mean, cov, z):
        z_pred, S = self.project(mean, cov)
        K = np.linalg.solve(S, (cov @ self.H.T).T).T  # K = P H^T S^-1 without an explicit inverse
        mean = mean + K @ (np.asarray(z, float) - z_pred)
        cov = cov - K @ S @ K.T
        return mean, cov

    def mahalanobis(self, mean, cov, zs):
        """Squared Mahalanobis distance from the prediction to each measurement (rows of zs)."""
        z_pred, S = self.project(mean, cov)
        d = np.atleast_2d(zs) - z_pred
        return np.einsum("ij,ij->i", d, np.linalg.solve(S, d.T).T)


def xyxy_to_cxcywh(b):
    b = np.asarray(b, float)
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2,
                     b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]], -1)


def cxcywh_to_xyxy(b):
    b = np.asarray(b, float)
    return np.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2,
                     b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)
