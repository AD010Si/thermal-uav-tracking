"""Camera motion compensation (CMC), as in BoT-SORT (Aharon et al., 2022).

A drone camera pans, tilts and jerks. From the image's point of view every object
then jumps by the same amount, often by more than its own width, and the Kalman
prediction misses. CMC estimates that global motion between consecutive frames and
moves every track by it before association:

1. pick corner features in the previous frame (Shi-Tomasi),
2. follow them into the current frame (pyramidal Lucas-Kanade optical flow),
3. fit a similarity transform (rotation, uniform scale, translation) with RANSAC,
   which ignores the features that sit on moving objects.
"""
import cv2
import numpy as np


class CameraMotion:
    def __init__(self, max_corners=400, downscale=1):
        self.max_corners = max_corners
        self.downscale = downscale
        self.prev = None

    def __call__(self, frame):
        """Return the 2x3 affine mapping previous-frame pixels to current-frame pixels."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.downscale > 1:
            gray = cv2.resize(gray, None, fx=1 / self.downscale, fy=1 / self.downscale)
        A = np.eye(2, 3)
        if self.prev is not None:
            pts = cv2.goodFeaturesToTrack(self.prev, self.max_corners, qualityLevel=0.01, minDistance=8)
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
                good = st.ravel() == 1
                if good.sum() >= 8:
                    M, _ = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC,
                                                       ransacReprojThreshold=2.0)
                    if M is not None:
                        A = M
                        A[:, 2] *= self.downscale
        self.prev = gray
        return A


def warp_track(track, A):
    """Move a track's Kalman state by the camera motion A (2x3)."""
    R, t = A[:, :2], A[:, 2]
    s = float(np.sqrt(abs(np.linalg.det(R))))
    T = np.eye(8)
    T[0:2, 0:2] = R          # centre
    T[2:4, 2:4] *= s         # width, height
    T[4:6, 4:6] = R          # centre velocity
    T[6:8, 6:8] *= s
    track.mean = T @ track.mean
    track.mean[:2] += t
    track.cov = T @ track.cov @ T.T
