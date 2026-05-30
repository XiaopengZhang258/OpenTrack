import numpy as np
import scipy.linalg
from scipy.optimize import linear_sum_assignment
from collections import deque


class Track:
    def __init__(self, track_id, mean, covariance, embedding, n_init=3, max_age=30, memory_size=32):
        self.track_id = track_id
        self.state = 1  # 1 -> tentative; 2 -> confirmed; 3 -> Deleted

        self.mean, self.covariance = mean, covariance

        self.embed_memory = deque(maxlen=memory_size)
        self.embed_memory.append(embedding)

        self.time_since_update = 0
        self.age = 1

        self._n_init = n_init
        self._max_age = max_age

    def predict(self, kf):
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.time_since_update += 1

    def update(self, kf, bbox, embedding):
        self.mean, self.covariance = kf.update(self.mean, self.covariance, box_ltwh_to_cxcyah_numpy(bbox))
        self.embed_memory.append(embedding)

        self.time_since_update = 0
        self.age += 1
        if self.is_tentative() and self.age >= self._n_init:
            self.state = 2

    def get_weighted_embedding(self):
        if len(self.embed_memory) == 0:
            return None
        t = len(self.embed_memory)
        weights = np.arange(1, t+1) / t
        weighted_embedding = np.sum([w * emb for w, emb in zip(weights, self.embed_memory)], axis=0)
        return weighted_embedding / np.sum(weights)

    def box_ltwh(self):
        box = self.mean[:4].copy()
        box = box_cxcyah_to_ltwh_numpy(box)
        return box

    def mark_missed(self):
        """Mark this track as missed (no association at the current time step).
        """
        if self.state == 1:
            self.state = 3
        elif self.time_since_update >= self._max_age:
            self.state = 3

    def is_tentative(self):
        """Returns True if this track is tentative (unconfirmed).
        """
        return self.state == 1

    def is_confirmed(self):
        """Returns True if this track is confirmed."""
        return self.state == 2

    def is_deleted(self):
        """Returns True if this track is dead and should be deleted."""
        return self.state == 3


class KalmanFilter:
    """
        The implementation is referred to https://github.com/nwojke/deep_sort.
    """
    chi2inv95 = {
        1: 3.8415,
        2: 5.9915,
        3: 7.8147,
        4: 9.4877,
        5: 11.070,
        6: 12.592,
        7: 14.067,
        8: 15.507,
        9: 16.919
    }

    def __init__(self, center_only=False):
        self.center_only = center_only
        if self.center_only:
            self.gating_threshold = self.chi2inv95[2]
        else:
            self.gating_threshold = self.chi2inv95[4]
        ndim, dt = 4, 1.0

        # Create Kalman filter model matrices
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)  # matrix F
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)  # matrix H

        # Motion and observation uncertainty are chosen relative to the current state estimate. These weights control
        # the amount of uncertainty in the model.
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 80

    def initiate(self, measurement: np.ndarray) -> tuple:
        """
        Create a track from an unassociated measurement.

        Args:
            measurement (np.ndarray): Bounding box coordinates (x, y, a, h) with center position (x, y), aspect ratio a,
                and height h.

        Returns:
            (tuple[ndarray, ndarray]): Returns the mean vector (8-dimensional) and covariance matrix (8x8 dimensional)
                of the new track. Unobserved velocities are initialized to 0 mean.

        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple:
        """
        Run Kalman filter prediction step.

        Args:
            mean (np.ndarray): The 8-dimensional mean vector of the object state at the previous time step.
            covariance (np.ndarray): The 8x8-dimensional covariance matrix of the object state at the previous time step.

        Returns:
            (tuple[ndarray, ndarray]): Returns the mean vector and covariance matrix of the predicted state. Unobserved
                velocities are initialized to 0 mean.
        """
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov

        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple:
        """
        Project state distribution to measurement space.

        Args:
            mean (np.ndarray): The state's mean vector (8 dimensional array).
            covariance (np.ndarray): The state's covariance matrix (8x8 dimensional).

        Returns:
            (tuple[ndarray, ndarray]): Returns the projected mean and covariance matrix of the given state estimate.
        """
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def multi_predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple:
        """
        Run Kalman filter prediction step for multiple object states (Vectorized version).

        Args:
            mean (np.ndarray): The Nx8 dimensional mean matrix of the object states at the previous time step.
            covariance (np.ndarray): The Nx8x8 covariance matrix of the object states at the previous time step.

        Returns:
            (tuple[ndarray, ndarray]): Returns the mean matrix and covariance matrix of the predicted states.
                The mean matrix has shape (N, 8) and the covariance matrix has shape (N, 8, 8). Unobserved velocities
                are initialized to 0 mean.
        """
        std_pos = [
            self._std_weight_position * mean[:, 3],
            self._std_weight_position * mean[:, 3],
            1e-2 * np.ones_like(mean[:, 3]),
            self._std_weight_position * mean[:, 3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[:, 3],
            self._std_weight_velocity * mean[:, 3],
            1e-5 * np.ones_like(mean[:, 3]),
            self._std_weight_velocity * mean[:, 3],
        ]
        sqr = np.square(np.r_[std_pos, std_vel]).T  # Nx8

        motion_cov = [np.diag(sqr[i]) for i in range(len(mean))]
        motion_cov = np.asarray(motion_cov)

        mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov

        return mean, covariance

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray) -> tuple:
        """
        Run Kalman filter correction step.

        Args:
            mean (np.ndarray): The predicted state's mean vector (8 dimensional).
            covariance (np.ndarray): The state's covariance matrix (8x8 dimensional).
            measurement (np.ndarray): The 4 dimensional measurement vector (x, y, a, h), where (x, y) is the center
                position, a is the aspect ratio, and h the height of the bounding box.

        Returns:
            (tuple[ndarray, ndarray]): Returns the measurement-corrected state distribution.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower), np.dot(covariance, self._update_mat.T).T, check_finite=False
        ).T
        innovation = measurement - projected_mean

        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance

    def gating_distance(self, mean: np.ndarray, covariance: np.ndarray, measurements: np.ndarray) -> np.ndarray:
        """
        Compute gating distance between state distribution and measurements.

        A suitable distance threshold can be obtained from `chi2inv95`. If `only_position` is False, the chi-square
        distribution has 4 degrees of freedom, otherwise 2.

        Args:
            mean (np.ndarray): Mean vector over the state distribution (8 dimensional).
            covariance (np.ndarray): Covariance of the state distribution (8x8 dimensional).
            measurements (np.ndarray): An (N, 4) matrix of N measurements, each in format (x, y, a, h) where (x, y) is the
                bounding box center position, a is the aspect ratio, and h the height.

        Returns:
            (np.ndarray): Returns an array of length N, where the i-th element contains the squared distance between
                (mean, covariance) and `measurements[i]`.
        """
        mean, covariance = self.project(mean, covariance)
        if self.center_only:
            mean, covariance = mean[:2], covariance[:2, :2]
            measurements = measurements[:, :2]

        cholesky_factor = np.linalg.cholesky(covariance)
        d = measurements - mean
        z = scipy.linalg.solve_triangular(
            cholesky_factor,
            d.T,
            lower=True,
            check_finite=False,
            overwrite_b=True)
        squared_maha = np.sum(z * z, axis=0)
        return squared_maha


class Associator:
    def __init__(self, min_iou_distance=0.25, max_age=1, n_init=3, memory_size=32, mode='mot'):
        self.kf = KalmanFilter()
        self.min_iou_distance = min_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.memory_size = memory_size

        self.tracks = []
        self._next_id = 1

        self.mode = mode
        print(self.mode)

    def reset(self):
        self.tracks = []
        self._next_id = 1

    def predict(self):
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections):
        matches, unmatched_tracks, unmatched_detections = self._match(detections)

        # Update track set.
        for detection_idx, track_idx in matches:
            self.tracks[track_idx].update(
                self.kf, detections['boxes'][detection_idx], detections['feat_embed'][detection_idx])
            
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        
        for detection_idx in unmatched_detections:
            if self.mode=='mot' or len(self.tracks) == 0:
                if detections['scores'][detection_idx] > 0.5:
                    self._initiate_track(detections['boxes'][detection_idx], detections['feat_embed'][detection_idx])
        
    def _initiate_track(self, box, embedding):
        mean, covariance = self.kf.initiate(box_ltwh_to_cxcyah_numpy(box))
        self.tracks.append(Track(self._next_id, mean, covariance, embedding,
                                 self.n_init, self.max_age, self.memory_size))
        self._next_id += 1

    def _match(self, detections):

        det_boxes = detections['boxes']

        N = len(det_boxes)
        M = len(self.tracks)

        if N == 0 or M == 0:
            matches = []
            unmatched_tracks = list(range(M))
            unmatched_detections = list(range(N))
        else:
            iou_matrix = self._compute_iou(det_boxes, np.array([track.box_ltwh() for track in self.tracks]))  # NxM
            l2_matrix = self._compute_norm_L2(det_boxes, np.array([track.box_ltwh() for track in self.tracks]))

            conf = 0.25
            fusion_matrix = conf * l2_matrix + (1-conf) * iou_matrix

            row_indices, col_indices = linear_sum_assignment(fusion_matrix)

            matches = []
            unmatched_tracks = []
            unmatched_detections = []

            for d in range(N):
                if d not in row_indices:
                    unmatched_detections.append(d)
            for t in range(M):
                if t not in col_indices:
                    unmatched_tracks.append(t)

            for r, c in zip(row_indices, col_indices):
                if fusion_matrix[r, c] < 0.9:
                    matches.append((r, c))
                else:
                    unmatched_detections.append(r)
                    unmatched_tracks.append(c)

        return matches, unmatched_tracks, unmatched_detections

    @staticmethod
    def _compute_iou(boxes1: np.ndarray, boxes2: np.ndarray):
        boxes1 = boxes1.copy()
        boxes2 = boxes2.copy()
        area1 = boxes1[:, 2] * boxes1[:, 3]
        area2 = boxes2[:, 2] * boxes2[:, 3]

        # ltwh -> xyxy
        boxes1[:, 2:] += boxes1[:, :2]
        boxes2[:, 2:] += boxes2[:, :2]

        lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
        rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])  # expand the dimension
        wh = np.maximum(0.0, rb-lt)
        inter = np.prod(wh, axis=-1)

        union = area1[:, None] + area2[None, :] - inter
        return inter / (union + 1e-8)
    
    @staticmethod
    def _compute_norm_L2(boxes1: np.ndarray, boxes2: np.ndarray):
        centers1 = boxes1[:, :2] + boxes1[:, 2:]
        centers2 = boxes2[:, :2] + boxes2[:, 2:]

        diff = centers1[:, None, :] - centers2[None, :, :]
        l2_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
        
        min_val = np.min(l2_matrix)
        max_val = np.max(l2_matrix)

        if max_val - min_val < 1e-8:
            norm_l2_matrix = np.zeros_like(l2_matrix)
        else:
            norm_l2_matrix = (l2_matrix - min_val) / (max_val - min_val)
        return norm_l2_matrix


def box_ltwh_to_cxcyah_numpy(boxes):
    l, t, w, h = tuple(boxes[..., i] for i in range(4))
    b = [l + w / 2., t + h / 2., w / h, h]
    return np.stack(b, axis=-1)


def box_cxcyah_to_ltwh_numpy(boxes):
    cx, cy, a, h = tuple(boxes[..., i] for i in range(4))
    b = [cx - a * h / 2., cy - h / 2., a * h, h]
    return np.stack(b, axis=-1)
