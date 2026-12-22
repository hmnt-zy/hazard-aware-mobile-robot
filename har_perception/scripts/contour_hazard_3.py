#!/usr/bin/env python3

import os

# Enforce thread caps before importing numpy or cv2
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, LaserScan, Image
from nav2_msgs.msg import SpeedLimit
from std_msgs.msg import String
from cv_bridge import CvBridge
from ament_index_python import get_package_share_directory

import cv2
import numpy as np
import yaml
import json
import math
import time
from collections import deque

try:
    import psutil
except ImportError:
    psutil = None


class PerfMonitor:
    """Rolling latency / processing time / FPS / process CPU, logged by a timer."""
    def __init__(self, node, window=30, period_sec=2.0):
        self.log = node.get_logger()
        self.latency = deque(maxlen=window)  # callback -> publish done, ms
        self.proc = deque(maxlen=window)     # process_frame only, ms
        self.done = deque(maxlen=window)     # completion timestamps
        self.new_frames = 0
        self.ps = psutil.Process() if psutil else None
        if self.ps:
            self.ps.cpu_percent(None)        # prime; first value is invalid
        self.timer = node.create_timer(period_sec, self.report)

    def record(self, t_rx, t_start):
        t_end = time.perf_counter()
        latency = (t_end - t_rx) * 1e3
        proc = (t_end - t_start) * 1e3
        self.latency.append(latency)
        self.proc.append(proc)
        self.done.append(t_end)
        self.new_frames += 1
        self.log.debug(f"frame: latency={latency:.1f} ms, proc={proc:.1f} ms")

    def report(self):
        cpu = f"{self.ps.cpu_percent(None):.0f}%" if self.ps else "n/a"
        if not self.new_frames:
            self.done.clear()  # keep stalls out of the next FPS window
            self.log.warn(f"PERF: no frames processed | CPU {cpu}")
            return
        self.new_frames = 0
        span = self.done[-1] - self.done[0]
        fps = (len(self.done) - 1) / span if span > 0 else 0.0
        n = len(self.latency)
        self.log.info(
            f"PERF (n={n}): latency avg/max {sum(self.latency)/n:.1f}/{max(self.latency):.1f} ms | "
            f"proc avg/max {sum(self.proc)/n:.1f}/{max(self.proc):.1f} ms | "
            f"FPS {fps:.1f} | CPU {cpu}"
        )


class TemporalContourFilter:
    """Tracks detected obstacle shapes across frames via IoU association and EMA smoothing."""
    def __init__(self, alpha=0.65, min_hits=2, max_misses=3):
        self.alpha = alpha
        self.min_hits = min_hits
        self.max_misses = max_misses
        self.tracks = []

    @staticmethod
    def _box_iou(b1, b2):
        xA = max(b1[0], b2[0])
        yA = max(b1[1], b2[1])
        xB = min(b1[0] + b1[2], b2[0] + b2[2])
        yB = min(b1[1] + b1[3], b2[1] + b2[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        union = b1[2] * b1[3] + b2[2] * b2[3] - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections):
        matched = set()
        active = []

        for track in self.tracks:
            best_iou = 0.0
            best_idx = -1
            for i, det in enumerate(detections):
                if i in matched:
                    continue
                iou = self._box_iou(track["bbox"], det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou > 0.20 and best_idx != -1:
                det = detections[best_idx]
                track["bbox"] = [
                    self.alpha * det["bbox"][j] + (1.0 - self.alpha) * track["bbox"][j]
                    for j in range(4)
                ]
                track["polygon"] = det["polygon"]
                track["contact_poly"] = det["contact_poly"]
                track["hazard_type"] = det["hazard_type"]
                track["hits"] = min(track["hits"] + 1, 15)
                track["misses"] = 0
                matched.add(best_idx)
                active.append(track)
            else:
                track["misses"] += 1
                if track["misses"] <= self.max_misses:
                    active.append(track)

        for i, det in enumerate(detections):
            if i not in matched:
                active.append({
                    "bbox": [float(v) for v in det["bbox"]],
                    "polygon": det["polygon"],
                    "contact_poly": det["contact_poly"],
                    "hazard_type": det["hazard_type"],
                    "hits": 1,
                    "misses": 0,
                })

        self.tracks = active
        return [t for t in self.tracks if t["hits"] >= self.min_hits and t["misses"] == 0]


class ContourHazardNode(Node):
    def __init__(self):
        super().__init__('contour_hazard_node')

        pkg_share_dir = get_package_share_directory('har_perception')
        calib_file_dir = os.path.join(pkg_share_dir, 'config', 'calibration-data.yaml')
        config_file_dir = os.path.join(pkg_share_dir, 'config', 'new_config.json')

        # --- Parameters ---
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('use_camera_info', False)
        self.declare_parameter('calib_yaml_path', calib_file_dir)
        self.declare_parameter('config_file', config_file_dir)
        self.declare_parameter('override_vision_config', False)
        self.declare_parameter('blur_kernel', 7)
        self.declare_parameter('close_kernel', 5)
        self.declare_parameter('canny_min', 40)
        self.declare_parameter('canny_max', 120)
        self.declare_parameter('glare_cutoff', 215)
        self.declare_parameter('glare_dilate', 7)
        self.declare_parameter('min_area', 400)
        self.declare_parameter('use_color_edges', False)
        self.declare_parameter('enable_gui', False)

        # Wet / Glare Direct SpeedLimit Publishing
        self.declare_parameter('detect_wet_glare', True)
        self.declare_parameter('speed_limit_topic', '/speed_limit')
        self.declare_parameter('wet_speed_limit_pct', 50.0)   # 50.0 = cap speed at 50% of max
        self.declare_parameter('wet_max_saturation', 45)
        self.declare_parameter('wet_min_area', 900)
        self.declare_parameter('wet_use_adaptive_contrast', False)
        self.declare_parameter('wet_contrast_delta', 35)

        # Debug image
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_image_topic', '/hazard/contour_debug_image')
        self.declare_parameter('debug_scale', 0.4)

        # Compute throttling
        self.declare_parameter('process_rate_hz', 15.0)
        self.declare_parameter('num_threads', 1)

        # Optional YOLO exclusion (subscribes to yolo_hazard_node detections)
        self.declare_parameter('use_yolo_exclusion', False)
        self.declare_parameter('yolo_detections_topic', '/hazard/yolo_detections')
        self.declare_parameter('yolo_mask_pad_px', 10)
        self.declare_parameter('yolo_max_age_sec', 0.5)

        # Contour Approximation
        self.declare_parameter('poly_epsilon_px', 3.0)
        self.declare_parameter('use_convex_hull', False)

        # Extrinsics & Frames
        self.declare_parameter('camera_optical_frame_id', 'camera_optical_frame')
        self.declare_parameter('camera_x_offset', 0.0)
        self.declare_parameter('camera_y_offset', 0.0)
        self.declare_parameter('camera_height', 0.17)
        self.declare_parameter('camera_pitch_deg', 15.0)

        # Detection Trapezoid
        self.declare_parameter('trapezoid_min_dist', 0.15)
        self.declare_parameter('trapezoid_max_dist', 0.45)
        self.declare_parameter('trapezoid_width', 0.45)

        # Floor Transition Filters
        self.declare_parameter('max_aspect_ratio', 10.0)
        self.declare_parameter('min_pixel_height', 10)

        # LaserScan output (solid edges)
        self.declare_parameter('scan_topic', '/hazard/contour_scan')
        self.declare_parameter('scan_frame_id', 'base_footprint')
        self.declare_parameter('scan_angle_min_deg', -45.0)
        self.declare_parameter('scan_angle_max_deg', 45.0)
        self.declare_parameter('scan_angle_increment_deg', 1.0)
        self.declare_parameter('scan_range_min', 0.05)
        self.declare_parameter('scan_range_max', 5.0)
        self.declare_parameter('scan_min_v_ratio', 0.0)

        self.image_topic = self.get_parameter('image_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.use_camera_info = bool(self.get_parameter('use_camera_info').value)
        self.calib_path = self.get_parameter('calib_yaml_path').value
        self.config_path = self.get_parameter('config_file').value
        self.override_vision_config = bool(self.get_parameter('override_vision_config').value)
        self.use_color_edges = bool(self.get_parameter('use_color_edges').value)
        self.enable_gui = bool(self.get_parameter('enable_gui').value)

        self.detect_wet_glare = bool(self.get_parameter('detect_wet_glare').value)
        self.speed_limit_topic = self.get_parameter('speed_limit_topic').value
        self.wet_speed_limit_pct = float(self.get_parameter('wet_speed_limit_pct').value)
        self.wet_max_saturation = int(self.get_parameter('wet_max_saturation').value)
        self.wet_min_area = int(self.get_parameter('wet_min_area').value)
        self.wet_use_adaptive = bool(self.get_parameter('wet_use_adaptive_contrast').value)
        self.wet_contrast_delta = int(self.get_parameter('wet_contrast_delta').value)

        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_topic = self.get_parameter('debug_image_topic').value
        self.debug_scale = float(self.get_parameter('debug_scale').value)

        self.process_rate_hz = max(1.0, float(self.get_parameter('process_rate_hz').value))
        self.num_threads = max(1, int(self.get_parameter('num_threads').value))
        cv2.setNumThreads(self.num_threads)

        self.use_yolo_exclusion = bool(self.get_parameter('use_yolo_exclusion').value)
        self.yolo_detections_topic = self.get_parameter('yolo_detections_topic').value
        self.yolo_mask_pad = int(self.get_parameter('yolo_mask_pad_px').value)
        self.yolo_max_age = float(self.get_parameter('yolo_max_age_sec').value)

        self.poly_epsilon = float(self.get_parameter('poly_epsilon_px').value)
        self.use_convex_hull = bool(self.get_parameter('use_convex_hull').value)

        self.optical_frame = self.get_parameter('camera_optical_frame_id').value
        self.cam_x = float(self.get_parameter('camera_x_offset').value)
        self.cam_y = float(self.get_parameter('camera_y_offset').value)
        self.cam_h = float(self.get_parameter('camera_height').value)
        self.cam_pitch = float(self.get_parameter('camera_pitch_deg').value)

        self.trap_min_dist = float(self.get_parameter('trapezoid_min_dist').value)
        self.trap_max_dist = float(self.get_parameter('trapezoid_max_dist').value)
        self.trap_width = float(self.get_parameter('trapezoid_width').value)
        self.trap_half_width = self.trap_width / 2.0

        self.max_aspect_ratio = float(self.get_parameter('max_aspect_ratio').value)
        self.min_pixel_height = int(self.get_parameter('min_pixel_height').value)

        self.scan_topic = self.get_parameter('scan_topic').value
        self.scan_frame = self.get_parameter('scan_frame_id').value
        self.scan_amin = math.radians(float(self.get_parameter('scan_angle_min_deg').value))
        self.scan_amax = math.radians(float(self.get_parameter('scan_angle_max_deg').value))
        self.scan_inc = math.radians(float(self.get_parameter('scan_angle_increment_deg').value))
        self.scan_rmin = float(self.get_parameter('scan_range_min').value)
        self.scan_rmax = float(self.get_parameter('scan_range_max').value)
        self.scan_n = int(round((self.scan_amax - self.scan_amin) / self.scan_inc)) + 1

        # Publishers (RELIABLE default QoS matches controller_server's SpeedLimit subscription)
        self.scan_pub = self.create_publisher(LaserScan, self.scan_topic, qos_profile_sensor_data)
        self.speed_limit_pub = None
        if self.detect_wet_glare:
            self.speed_limit_pub = self.create_publisher(SpeedLimit, self.speed_limit_topic, 10)

        self._last_speed_limit = None
        self._last_speed_pub_sec = 0.0

        self.debug_pub = None
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, self.debug_topic, qos_profile_sensor_data)

        self.bridge = CvBridge()

        self.latest_frame = None
        self._frame_seq = 0
        self._last_processed_seq = -1

        # Performance metrics
        self.latest_t_rx = 0.0
        self.perf = PerfMonitor(self, window=30, period_sec=2.0)

        # Latest YOLO detections (for exclusion mask)
        self._yolo_boxes = []
        self._yolo_rx_time = None

        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, qos_profile_sensor_data
        )
        if self.use_yolo_exclusion:
            self.yolo_sub = self.create_subscription(
                String, self.yolo_detections_topic, self.yolo_callback, 5
            )

        self.img_w, self.img_h, self.K, self.dist = self.load_calibration(self.calib_path)
        self.cfg = self.load_hazard_config(self.config_path)
        if self.override_vision_config:
            k_blur = int(self.get_parameter('blur_kernel').value)
            k_close = int(self.get_parameter('close_kernel').value)
            self.cfg = {
                "actual_blur_kernel": max(3, k_blur | 1),
                "actual_close_kernel": max(1, k_close | 1),
                "canny_min": int(self.get_parameter('canny_min').value),
                "canny_max": int(self.get_parameter('canny_max').value),
                "glare_cutoff": int(self.get_parameter('glare_cutoff').value),
                "glare_dilate": int(self.get_parameter('glare_dilate').value),
                "min_area": int(self.get_parameter('min_area').value),
            }

        self._camera_info_initialized = False
        self.trapezoid_pts = None
        self._init_projection_maps()

        if self.use_camera_info:
            self.camera_info_sub = self.create_subscription(
                CameraInfo, self.camera_info_topic, self.camera_info_callback, qos_profile_sensor_data
            )

        self.tracker = TemporalContourFilter(alpha=0.65, min_hits=3, max_misses=2)

        self.timer = self.create_timer(1.0 / self.process_rate_hz, self.process_frame)
        self.get_logger().info(
            f"Contour Hazard Node Ready ({self.process_rate_hz} Hz)! "
            f"Edges -> {self.scan_topic} | Wet SpeedLimit -> "
            f"{f'{self.speed_limit_topic} ({self.wet_speed_limit_pct}% cap)' if self.detect_wet_glare else 'disabled'}"
        )

    # ------------------------------------------------------------------ geometry
    def metric_ground_to_pixel(self, lateral_x, forward_z):
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        theta = math.radians(self.cam_pitch)

        cam_z = forward_z * math.cos(theta) + self.cam_h * math.sin(theta)
        cam_y = -forward_z * math.sin(theta) + self.cam_h * math.cos(theta)
        cam_x = lateral_x

        if cam_z <= 1e-3:
            return None

        u = int(round(fx * (cam_x / cam_z) + cx))
        v = int(round(fy * (cam_y / cam_z) + cy))
        return (u, v)

    def pixel_to_metric_ground(self, u, v):
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        theta = math.radians(self.cam_pitch)

        xn = (u - cx) / fx
        yn = (v - cy) / fy
        denominator = yn * math.cos(theta) + math.sin(theta)
        if denominator <= 0.01:
            return None, None

        t = self.cam_h / denominator
        forward_z = t * math.cos(theta) - (t * yn) * math.sin(theta)
        lateral_x = t * xn
        return lateral_x, forward_z

    def _compute_trapezoid_polygon(self):
        _, bottom_fov_z = self.pixel_to_metric_ground(self.img_w / 2.0, self.img_h - 1)
        effective_min_z = self.trap_min_dist
        if bottom_fov_z is not None and effective_min_z < bottom_fov_z:
            effective_min_z = bottom_fov_z

        corners_metric = [
            (-self.trap_half_width, effective_min_z),
            (self.trap_half_width, effective_min_z),
            (self.trap_half_width, self.trap_max_dist),
            (-self.trap_half_width, self.trap_max_dist)
        ]

        pts = []
        for lat_x, fwd_z in corners_metric:
            px = self.metric_ground_to_pixel(lat_x, fwd_z)
            if px is not None:
                u = max(0, min(self.img_w - 1, px[0]))
                v = max(0, min(self.img_h - 1, px[1]))
                pts.append([u, v])

        if len(pts) == 4:
            return np.array(pts, dtype=np.int32)
        return None

    def _init_projection_maps(self):
        self.scan_min_v = float(self.get_parameter('scan_min_v_ratio').value) * self.img_h
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.K, (self.img_w, self.img_h), cv2.CV_32FC1
        )
        sensor_canvas = np.full((self.img_h, self.img_w), 255, dtype=np.uint8)
        warped_mask = cv2.remap(sensor_canvas, self.map1, self.map2, interpolation=cv2.INTER_NEAREST)
        border_k = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
        self.valid_lens_mask = cv2.erode(warped_mask, border_k)

        fy, cy = self.K[1, 1], self.K[1, 2]
        theta_rad = math.radians(self.cam_pitch)
        v_horizon = int(cy - fy * math.tan(theta_rad))
        self.safe_horizon_y = max(0, min(self.img_h - 1, v_horizon + 20))

        self.trapezoid_pts = self._compute_trapezoid_polygon()
        trapezoid_mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        if self.trapezoid_pts is not None:
            cv2.fillPoly(trapezoid_mask, [self.trapezoid_pts], 255)
        else:
            trapezoid_mask[:] = 255

        combined_mask = cv2.bitwise_and(self.valid_lens_mask, trapezoid_mask)
        self.roi_valid_mask = combined_mask[self.safe_horizon_y:self.img_h, 0:self.img_w]

    # ------------------------------------------------------------------ io
    def camera_info_callback(self, msg):
        if self._camera_info_initialized:
            return
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            self.img_w = int(msg.width)
            self.img_h = int(msg.height)
            self.K = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            self.dist = np.array(msg.d if len(msg.d) > 0 else [0.0] * 5, dtype=np.float64)
            self._init_projection_maps()
            self._camera_info_initialized = True

    def load_calibration(self, yaml_path):
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Calibration file '{yaml_path}' not found.")
        with open(yaml_path, "r") as f:
            calib = yaml.safe_load(f)

        w, h = int(calib["image_width"]), int(calib["image_height"])
        K = np.array(calib["camera_matrix"]["data"], dtype=np.float64).reshape((3, 3))
        dist = np.array(calib["distortion_coefficients"]["data"], dtype=np.float64)
        return w, h, K, dist

    def load_hazard_config(self, json_path):
        cfg = {
            "actual_blur_kernel": 9, "canny_min": 40, "canny_max": 120,
            "glare_cutoff": 215, "glare_dilate": 7, "actual_close_kernel": 5, "min_area": 400
        }
        if os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    data = json.load(f)
                k_blur = data.get("actual_blur_kernel", (2 * data.get("blur_slider", 4)) + 1)
                cfg["actual_blur_kernel"] = max(3, k_blur | 1)
                cfg["canny_min"] = data.get("canny_min", 40)
                cfg["canny_max"] = data.get("canny_max", 120)
                cfg["glare_cutoff"] = data.get("glare_cutoff", 215)
                cfg["glare_dilate"] = data.get("glare_dilate", 7)
                k_close = data.get("actual_close_kernel", (2 * data.get("close_slider", 2)) + 1)
                cfg["actual_close_kernel"] = max(1, k_close | 1)
                cfg["min_area"] = data.get("min_area", data.get("min_area_div100", 4) * 100)
            except Exception:
                pass
        return cfg

    def image_callback(self, msg):
        t_rx = time.perf_counter()
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.latest_t_rx = t_rx
            self._frame_seq += 1
        except Exception as e:
            self.get_logger().error(f'Failed to convert image from {self.image_topic}: {e}')

    def yolo_callback(self, msg):
        try:
            data = json.loads(msg.data)
            self._yolo_boxes = [d["box"] for d in data.get("detections", [])]
            self._yolo_rx_time = self.get_clock().now()
        except Exception as e:
            self.get_logger().warn(f'Bad YOLO detections message: {e}')

    def _build_yolo_exclusion_mask(self):
        mask = np.full((self.img_h, self.img_w), 255, dtype=np.uint8)
        if not self.use_yolo_exclusion or self._yolo_rx_time is None:
            return mask
        age = (self.get_clock().now() - self._yolo_rx_time).nanoseconds * 1e-9
        if age > self.yolo_max_age:
            return mask

        pad = self.yolo_mask_pad
        for yx, yy, yw, yh in self._yolo_boxes:
            x1 = max(0, yx - pad)
            y1 = max(0, yy - pad)
            x2 = min(self.img_w, yx + yw + pad)
            y2 = min(self.img_h, yy + yh + pad)
            mask[y1:y2, x1:x2] = 0
        return mask

    # ------------------------------------------------------------------ wet glare & speed limit helpers
    def _build_wet_glare_mask(self, roi, gray_roi, roi_free_mask, close_k):
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        sat_mask = hsv_roi[:, :, 1] <= self.wet_max_saturation

        if self.wet_use_adaptive:
            local_bg = cv2.GaussianBlur(gray_roi, (51, 51), 0)
            bright_mask = cv2.subtract(gray_roi, local_bg) >= self.wet_contrast_delta
        else:
            bright_mask = hsv_roi[:, :, 2] >= self.cfg["glare_cutoff"]

        wet_mask = np.where(sat_mask & bright_mask, 255, 0).astype(np.uint8)
        wet_mask = cv2.bitwise_and(wet_mask, roi_free_mask)

        wet_open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        wet_mask = cv2.morphologyEx(wet_mask, cv2.MORPH_OPEN, wet_open_k)
        wet_mask = cv2.morphologyEx(wet_mask, cv2.MORPH_CLOSE, close_k)
        return wet_mask

    def _project_polygon_to_ground(self, poly_uv):
        map_pts = []
        img_pts = []
        for (u, v) in poly_uv:
            if v < self.scan_min_v:
                continue
            lat_x, fwd_z = self.pixel_to_metric_ground(u, v)
            if (lat_x is not None and fwd_z is not None and
                    self.trap_min_dist <= fwd_z <= self.trap_max_dist and
                    abs(lat_x) <= self.trap_half_width):
                map_pts.append((fwd_z + self.cam_x, -lat_x + self.cam_y))
                img_pts.append((int(round(u)), int(round(v))))
        return map_pts, img_pts

    def publish_speed_limit(self, wet_detected, stamp):
        if self.speed_limit_pub is None:
            return

        target_limit = float(self.wet_speed_limit_pct) if wet_detected else 0.0
        now_sec = stamp.sec + stamp.nanosec * 1e-9

        # Publish immediately on state transition, plus a 1 Hz heartbeat
        if target_limit != self._last_speed_limit or (now_sec - self._last_speed_pub_sec) >= 1.0:
            msg = SpeedLimit()
            msg.header.stamp = stamp
            msg.header.frame_id = self.scan_frame
            msg.percentage = True
            msg.speed_limit = target_limit
            self.speed_limit_pub.publish(msg)
            self._last_speed_limit = target_limit
            self._last_speed_pub_sec = now_sec

    # ------------------------------------------------------------------ scan helpers
    def _init_empty_ranges(self):
        ranges = [float('nan')] * self.scan_n
        fov_half_angle = math.atan2(self.trap_half_width, self.trap_min_dist + self.cam_x)
        for i in range(self.scan_n):
            a = self.scan_amin + i * self.scan_inc
            if abs(a) <= fov_half_angle:
                ranges[i] = float('inf')
        return ranges

    def _build_scan_msg(self, ranges, stamp):
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = self.scan_frame
        scan.angle_min = float(self.scan_amin)
        scan.angle_max = float(self.scan_amin + (self.scan_n - 1) * self.scan_inc)
        scan.angle_increment = float(self.scan_inc)
        scan.time_increment = 0.0
        scan.scan_time = 1.0 / self.process_rate_hz
        scan.range_min = float(self.scan_rmin)
        scan.range_max = float(self.scan_rmax)
        scan.ranges = ranges
        return scan

    def extract_lower_contact_polyline(self, cnt, bbox):
        bx, by, bw, bh = bbox
        local_mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted_cnt = cnt.copy()
        shifted_cnt[:, 0, 0] -= bx
        shifted_cnt[:, 0, 1] -= by
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=cv2.FILLED)

        bottom_pts = []
        for col in range(bw):
            ys = np.where(local_mask[:, col] > 0)[0]
            if ys.size > 0:
                bottom_pts.append([bx + col, by + int(ys[-1])])

        if len(bottom_pts) < 2:
            return np.array([[bx, by + bh], [bx + bw, by + bh]], dtype=np.float32)

        curve = np.array(bottom_pts, dtype=np.int32).reshape((-1, 1, 2))
        approx = cv2.approxPolyDP(curve, epsilon=self.poly_epsilon, closed=False)
        return approx.reshape((-1, 2)).astype(np.float32)

    def add_segment_to_scan(self, ranges, p1, p2):
        x1, y1 = p1
        x2, y2 = p2

        a1 = math.atan2(y1, x1)
        a2 = math.atan2(y2, x2)
        a_lo, a_hi = min(a1, a2), max(a1, a2)

        i_lo = int(math.ceil((a_lo - self.scan_amin) / self.scan_inc))
        i_hi = int(math.floor((a_hi - self.scan_amin) / self.scan_inc))

        if i_lo > i_hi:
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            i = int(round((math.atan2(my, mx) - self.scan_amin) / self.scan_inc))
            if 0 <= i < self.scan_n:
                r = math.hypot(mx, my)
                if self.scan_rmin <= r <= self.scan_rmax:
                    if math.isnan(ranges[i]) or r < ranges[i]:
                        ranges[i] = r
            return

        dx = x2 - x1
        dy = y2 - y1

        for i in range(max(i_lo, 0), min(i_hi, self.scan_n - 1) + 1):
            a = self.scan_amin + i * self.scan_inc
            rx, ry = math.cos(a), math.sin(a)
            denom = rx * dy - ry * dx
            if abs(denom) < 1e-6:
                r = min(math.hypot(x1, y1), math.hypot(x2, y2))
            else:
                r = (x1 * dy - y1 * dx) / denom

            if self.scan_rmin <= r <= self.scan_rmax:
                if math.isnan(ranges[i]) or r < ranges[i]:
                    ranges[i] = r

    def add_polyline_to_scan(self, ranges, map_pts):
        if len(map_pts) == 0:
            return
        if len(map_pts) == 1:
            mx, my = map_pts[0]
            self.add_segment_to_scan(ranges, (mx, my - 0.03), (mx, my + 0.03))
            return

        total_span = math.hypot(map_pts[-1][0] - map_pts[0][0], map_pts[-1][1] - map_pts[0][1])
        if total_span < 0.06:
            mx, my = map_pts[len(map_pts) // 2]
            self.add_segment_to_scan(ranges, (mx, my - 0.03), (mx, my + 0.03))
            return

        for idx in range(len(map_pts) - 1):
            self.add_segment_to_scan(ranges, map_pts[idx], map_pts[idx + 1])

    def publish_debug_frame(self, frame, stamp):
        if self.debug_scale != 1.0:
            frame = cv2.resize(
                frame, None, fx=self.debug_scale, fy=self.debug_scale,
                interpolation=cv2.INTER_AREA
            )
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='passthrough')
        msg.header.stamp = stamp
        msg.header.frame_id = self.optical_frame
        self.debug_pub.publish(msg)

    # ------------------------------------------------------------------ main loop
    def process_frame(self):
        if self.latest_frame is None or self._frame_seq == self._last_processed_seq:
            return
        t_start = time.perf_counter()
        t_rx = self.latest_t_rx
        self._last_processed_seq = self._frame_seq

        raw_frame = self.latest_frame
        if raw_frame.shape[1] != self.img_w or raw_frame.shape[0] != self.img_h:
            raw_frame = cv2.resize(raw_frame, (self.img_w, self.img_h))

        now = self.get_clock().now().to_msg()

        publish_dbg_now = (
            self.debug_pub is not None and self.debug_pub.get_subscription_count() > 0
        )
        draw_debug = self.enable_gui or publish_dbg_now

        frame = cv2.remap(raw_frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        edge_ranges = self._init_empty_ranges()
        wet_detected = False

        yolo_exclusion_mask = self._build_yolo_exclusion_mask()

        if draw_debug and self.use_yolo_exclusion:
            for yx, yy, yw, yh in self._yolo_boxes:
                cv2.rectangle(frame, (yx, yy), (yx + yw, yy + yh), (255, 140, 0), 1)

        # Canny Contour + Wet Glare Detection on unmasked regions
        roi = frame[self.safe_horizon_y:self.img_h, 0:self.img_w]
        if roi.size > 0:
            roi_free_mask = cv2.bitwise_and(
                self.roi_valid_mask,
                yolo_exclusion_mask[self.safe_horizon_y:self.img_h, 0:self.img_w]
            )

            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            if self.use_color_edges:
                blurred_bgr = cv2.medianBlur(roi, self.cfg["actual_blur_kernel"])
                edges = cv2.Canny(blurred_bgr, self.cfg["canny_min"], self.cfg["canny_max"])
            else:
                blurred_roi = cv2.medianBlur(gray_roi, self.cfg["actual_blur_kernel"])
                edges = cv2.Canny(blurred_roi, self.cfg["canny_min"], self.cfg["canny_max"])
            edges[:5, :] = 0
            edges_cleaned = cv2.bitwise_and(edges, edges, mask=roi_free_mask)

            close_k = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (self.cfg["actual_close_kernel"], self.cfg["actual_close_kernel"])
            )

            # Suppress all high-brightness glare borders from Canny edges so glare never leaks into contour_scan
            _, glare_mask = cv2.threshold(gray_roi, self.cfg["glare_cutoff"], 255, cv2.THRESH_BINARY)
            if self.cfg["glare_dilate"] > 0:
                glare_k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (2 * self.cfg["glare_dilate"] + 1, 2 * self.cfg["glare_dilate"] + 1)
                )
                glare_mask = cv2.dilate(glare_mask, glare_k)
            edges_cleaned[glare_mask > 0] = 0

            closed = cv2.morphologyEx(edges_cleaned, cv2.MORPH_CLOSE, close_k)
            dilated = cv2.dilate(closed, close_k, iterations=1)

            wet_mask = None
            if self.detect_wet_glare:
                wet_mask = self._build_wet_glare_mask(roi, gray_roi, roi_free_mask, close_k)
                detection_mask = cv2.bitwise_or(dilated, wet_mask)
            else:
                detection_mask = dilated

            contours, _ = cv2.findContours(detection_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            raw_boxes, confidences, candidates = [], [], []

            for cnt in contours:
                if self.use_convex_hull:
                    cnt = cv2.convexHull(cnt)

                area = cv2.contourArea(cnt)
                bx, by, bw, bh = cv2.boundingRect(cnt)

                is_wet = False
                if wet_mask is not None and area > 0:
                    wet_roi_crop = wet_mask[by:by + bh, bx:bx + bw]
                    wet_pixels = cv2.countNonZero(wet_roi_crop)
                    is_wet = (wet_pixels / max(1.0, area)) > 0.35

                min_req_area = self.wet_min_area if is_wet else self.cfg["min_area"]
                if area < min_req_area:
                    continue

                _, (rw, rh), _ = cv2.minAreaRect(cnt)
                short_side = min(rw, rh)
                long_side = max(rw, rh)
                if short_side <= 0.0:
                    continue
                if short_side < self.min_pixel_height or (long_side / short_side) > self.max_aspect_ratio:
                    continue

                full_poly = cv2.approxPolyDP(cnt, epsilon=self.poly_epsilon, closed=True).reshape((-1, 2)).astype(np.float32)
                contact_poly = self.extract_lower_contact_polyline(cnt, (bx, by, bw, bh))

                raw_boxes.append([int(bx), int(by), int(bw), int(bh)])
                confidences.append(float(area))
                candidates.append({
                    "bbox": [int(bx), int(by), int(bw), int(bh)],
                    "polygon": full_poly,
                    "contact_poly": contact_poly,
                    "hazard_type": "WET" if is_wet else "Edge",
                })

            nms_candidates = []
            if len(raw_boxes) > 0:
                indices = cv2.dnn.NMSBoxes(
                    raw_boxes, confidences, float(min(self.cfg["min_area"], self.wet_min_area)), 0.35
                )
                if len(indices) > 0:
                    for idx in np.array(indices).flatten():
                        nms_candidates.append(candidates[idx])

            stabilized_tracks = self.tracker.update(nms_candidates)

            for track in stabilized_tracks:
                full_poly = track["polygon"].copy()
                full_poly[:, 1] += self.safe_horizon_y

                contact_poly = track["contact_poly"].copy()
                contact_poly[:, 1] += self.safe_horizon_y

                is_wet = track.get("hazard_type") == "WET"

                if is_wet:
                    wet_map_pts, wet_img_pts = self._project_polygon_to_ground(full_poly)
                    if len(wet_map_pts) == 0:
                        continue
                    wet_detected = True
                    label_pts = wet_map_pts
                    highlight_img_pts = wet_img_pts
                else:
                    valid_map_pts, valid_img_pts = self._project_polygon_to_ground(contact_poly)
                    if len(valid_map_pts) == 0:
                        continue
                    self.add_polyline_to_scan(edge_ranges, valid_map_pts)
                    label_pts = valid_map_pts
                    highlight_img_pts = valid_img_pts

                if draw_debug:
                    poly_color = (255, 165, 0) if is_wet else (0, 0, 255)
                    label_prefix = f"Wet({int(self.wet_speed_limit_pct)}%)" if is_wet else "Edge"

                    cv2.polylines(frame, [np.int32(np.round(full_poly))], isClosed=True, color=poly_color, thickness=2)
                    if not is_wet and len(highlight_img_pts) >= 2:
                        cv2.polylines(frame, [np.array(highlight_img_pts, dtype=np.int32)], isClosed=False, color=(255, 255, 0), thickness=3)
                    for pt in highlight_img_pts:
                        cv2.circle(frame, pt, 3, (255, 0, 255), -1)

                    closest_x, closest_y = min(label_pts, key=lambda p: math.hypot(p[0], p[1]))
                    top_v = int(np.min(full_poly[:, 1]))
                    left_u = int(np.min(full_poly[:, 0]))
                    cv2.putText(
                        frame, f"{label_prefix} X:{closest_x:.2f}m Y:{closest_y:.2f}m",
                        (left_u, max(20, top_v - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 2
                    )

        # Trapezoid overlay
        if draw_debug and self.trapezoid_pts is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.trapezoid_pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [self.trapezoid_pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # Publish Lethal Edge LaserScan and direct SpeedLimit
        self.scan_pub.publish(self._build_scan_msg(edge_ranges, now))
        self.publish_speed_limit(wet_detected, now)

        if publish_dbg_now:
            self.publish_debug_frame(frame, now)

        if self.enable_gui:
            cv2.imshow("Contour Hazard", frame)
            cv2.waitKey(1)

        self.perf.record(t_rx, t_start)

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ContourHazardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()