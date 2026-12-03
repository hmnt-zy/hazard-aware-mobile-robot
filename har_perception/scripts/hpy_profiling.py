#!/usr/bin/env python3

import os

# Enforce thread caps before importing numpy, cv2, or onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "2")

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, LaserScan, Image
from tf2_ros import TransformBroadcaster
from cv_bridge import CvBridge
from ament_index_python import get_package_share_directory

import cv2
import numpy as np
import onnxruntime as ort
import yaml
import json
import math
import time
import threading


class StageProfiler:
    """Accumulates per-stage timings and logs a sorted table every `every` frames."""
    def __init__(self, logger, every=30):
        self.log, self.every = logger, every
        self.reset()
        self.t = self.t0 = time.perf_counter()

    def reset(self):
        self.sum, self.cnt, self.frames, self.total = {}, {}, 0, 0.0

    def start(self):
        self.t = self.t0 = time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.sum[name] = self.sum.get(name, 0.0) + (now - self.t) * 1e3
        self.cnt[name] = self.cnt.get(name, 0) + 1
        self.t = time.perf_counter()

    def end(self):
        self.total += (time.perf_counter() - self.t0) * 1e3
        self.frames += 1
        if self.frames >= self.every:
            lines = [f"[PROFILE] {self.frames} frames | total {self.total/self.frames:.2f} ms/frame "
                     f"(max ~{1000.0*self.frames/self.total:.1f} Hz)"]
            for k, v in sorted(self.sum.items(), key=lambda kv: -kv[1]):
                lines.append(f"  {k:24s} {v/self.frames:7.2f} ms/frame | "
                             f"{v/self.cnt[k]:7.2f} ms/call | {100*v/self.total:5.1f}% | n={self.cnt[k]}")
            self.log.info("\n".join(lines))
            self.reset()


class YOLO26OnnxDetector:
    """ONNX Runtime wrapper for YOLO26n supporting both end-to-end (N, 6) and raw (4+C, N) heads."""
    def __init__(self, model_path, conf_thresh=0.40, iou_thresh=0.45, num_threads=2):
        self.prof = None

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO ONNX model not found at '{model_path}'")

        cv2.setNumThreads(num_threads)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.enable_cpu_mem_arena = True
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path, sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape  # [batch, 3, H, W]
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 640

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # Warmup pass at startup so allocation/JIT finishes before USB camera stream begins
        dummy = np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def _letterbox(self, img):
        h, w = img.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        pad_x = (self.input_w - nw) // 2
        pad_y = (self.input_h - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def infer(self, bgr_img):
        orig_h, orig_w = bgr_img.shape[:2]
        lb_img, scale, pad_x, pad_y = self._letterbox(bgr_img)

        rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        if self.prof: self.prof.lap('yolo_preprocess')

        outputs = self.session.run(None, {self.input_name: blob})[0]
        if self.prof: self.prof.lap('yolo_onnx_run')

        preds = np.squeeze(outputs, axis=0) if outputs.ndim == 3 else outputs

        detections = []

        # Case A: End-to-end NMS-free YOLO26 output -> (N, 6): [x1, y1, x2, y2, conf, cls_id]
        if preds.ndim == 2 and preds.shape[1] == 6:
            for row in preds:
                conf = float(row[4])
                if conf < self.conf_thresh:
                    continue
                x1 = max(0.0, min(orig_w - 1.0, (row[0] - pad_x) / scale))
                y1 = max(0.0, min(orig_h - 1.0, (row[1] - pad_y) / scale))
                x2 = max(0.0, min(orig_w - 1.0, (row[2] - pad_x) / scale))
                y2 = max(0.0, min(orig_h - 1.0, (row[3] - pad_y) / scale))
                if x2 > x1 and y2 > y1:
                    detections.append({
                        "box": [int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))],
                        "conf": conf,
                        "cls_id": int(row[5]),
                    })
            return detections

        # Case B: Standard raw head -> (4 + num_classes, num_boxes)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> (num_boxes, 4 + num_classes)

        boxes_xywh, scores, class_ids = [], [], []
        for row in preds:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.conf_thresh:
                continue

            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
            x1 = max(0.0, min(orig_w - 1.0, ((cx - bw / 2.0) - pad_x) / scale))
            y1 = max(0.0, min(orig_h - 1.0, ((cy - bh / 2.0) - pad_y) / scale))
            x2 = max(0.0, min(orig_w - 1.0, ((cx + bw / 2.0) - pad_x) / scale))
            y2 = max(0.0, min(orig_h - 1.0, ((cy + bh / 2.0) - pad_y) / scale))

            w_box = int(round(x2 - x1))
            h_box = int(round(y2 - y1))
            if w_box > 0 and h_box > 0:
                boxes_xywh.append([int(round(x1)), int(round(y1)), w_box, h_box])
                scores.append(conf)
                class_ids.append(cls_id)

        if boxes_xywh:
            indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_thresh, self.iou_thresh)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    detections.append({
                        "box": boxes_xywh[idx],
                        "conf": scores[idx],
                        "cls_id": class_ids[idx],
                    })

        return detections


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
                    "hits": 1,
                    "misses": 0,
                })

        self.tracks = active
        return [t for t in self.tracks if t["hits"] >= self.min_hits and t["misses"] == 0]


class HazardLaserScanNode(Node):
    def __init__(self):
        super().__init__('hazard_laserscan_node')

        pkg_share_dir = get_package_share_directory('har_perception')

        calib_file_dir = os.path.join(pkg_share_dir, 'config', 'calibration-data.yaml')
        config_file_dir = os.path.join(pkg_share_dir, 'config', 'hazard_vision_config.json')
        yolo_model_dir = os.path.join(pkg_share_dir, 'config', 'yolo26n.onnx')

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

        # Debug image (raw sensor_msgs/Image topic)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_image_topic', '/hazard/debug_image')
        self.declare_parameter('debug_scale', 0.5)

        # Compute & Rate Throttling Parameters (Power-Safe Defaults for Pi 5)
        self.declare_parameter('process_rate_hz', 15.0)
        self.declare_parameter('yolo_skip_frames', 2)
        self.declare_parameter('num_threads', 3)

        # YOLO26 ONNX Parameters
        self.declare_parameter('enable_yolo', False)
        self.declare_parameter('yolo_model_path', yolo_model_dir)
        self.declare_parameter('yolo_conf_thresh', 0.40)
        self.declare_parameter('yolo_iou_thresh', 0.45)
        self.declare_parameter('yolo_mask_pad_px', 10)

        # Contour Approximation Parameters
        self.declare_parameter('poly_epsilon_px', 3.0)
        self.declare_parameter('use_convex_hull', False)

        # Extrinsics & Frames
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('camera_frame_id', 'camera_link')
        self.declare_parameter('camera_optical_frame_id', 'camera_optical_frame')
        self.declare_parameter('camera_x_offset', 0.0)
        self.declare_parameter('camera_y_offset', 0.0)
        self.declare_parameter('camera_height', 0.17)
        self.declare_parameter('camera_pitch_deg', 15.0)

        # Detection Trapezoid
        self.declare_parameter('trapezoid_min_dist', 0.15)
        self.declare_parameter('trapezoid_max_dist', 1.1)
        self.declare_parameter('trapezoid_width', 0.50)

        # Floor Transition Filters
        self.declare_parameter('max_aspect_ratio', 10.0)
        self.declare_parameter('min_pixel_height', 10)

        # LaserScan output
        self.declare_parameter('scan_topic', '/hazard/scan')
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

        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_topic = self.get_parameter('debug_image_topic').value
        self.debug_scale = float(self.get_parameter('debug_scale').value)

        self.process_rate_hz = max(1.0, float(self.get_parameter('process_rate_hz').value))
        self.yolo_skip_frames = max(1, int(self.get_parameter('yolo_skip_frames').value))
        self.num_threads = max(1, int(self.get_parameter('num_threads').value))
        cv2.setNumThreads(self.num_threads)

        self.enable_yolo = bool(self.get_parameter('enable_yolo').value)
        self.yolo_model_path = self.get_parameter('yolo_model_path').value
        self.yolo_conf_thresh = float(self.get_parameter('yolo_conf_thresh').value)
        self.yolo_iou_thresh = float(self.get_parameter('yolo_iou_thresh').value)
        self.yolo_mask_pad = int(self.get_parameter('yolo_mask_pad_px').value)

        self.poly_epsilon = float(self.get_parameter('poly_epsilon_px').value)
        self.use_convex_hull = bool(self.get_parameter('use_convex_hull').value)

        self.base_frame = self.get_parameter('base_frame_id').value
        self.camera_frame = self.get_parameter('camera_frame_id').value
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

        # Profiler (logs every 30 processed frames)
        self.prof = StageProfiler(self.get_logger(), every=10)

        self.yolo_detector = None
        if self.enable_yolo:
            try:
                self.yolo_detector = YOLO26OnnxDetector(
                    self.yolo_model_path,
                    conf_thresh=self.yolo_conf_thresh,
                    iou_thresh=self.yolo_iou_thresh,
                    num_threads=self.num_threads
                )
                self.yolo_detector.prof = self.prof
                self.get_logger().info(
                    f"Loaded & warmed up YOLO26 ONNX model from {self.yolo_model_path} "
                    f"(threads={self.num_threads}, skip={self.yolo_skip_frames})"
                )
            except Exception as e:
                self.get_logger().error(f"Failed to load YOLO26 ONNX model: {e}. Falling back to contour-only mode.")
                self.yolo_detector = None

        self.scan_pub = self.create_publisher(LaserScan, self.scan_topic, qos_profile_sensor_data)

        # Debug image publisher (sensor_msgs/Image)
        self.debug_pub = None
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, self.debug_topic, qos_profile_sensor_data)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.bridge = CvBridge()

        self.latest_frame = None
        self._frame_seq = 0
        self._last_processed_seq = -1
        self._yolo_tick = 0
        self.cached_yolo_detections = []

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        self.img_w, self.img_h, self.K, self.dist, self.camera_info_template = self.load_calibration(self.calib_path)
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
                CameraInfo,
                self.camera_info_topic,
                self.camera_info_callback,
                qos_profile_sensor_data
            )

        self.tracker = TemporalContourFilter(alpha=0.65, min_hits=2, max_misses=3)

        self.timer = self.create_timer(1.0 / self.process_rate_hz, self.process_frame)
        self.get_logger().info(
            f"Hybrid YOLO26 + Contour LaserScan Node Ready ({self.process_rate_hz} Hz)! Publishing {self.scan_topic}"
        )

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

    def camera_info_callback(self, msg):
        if self._camera_info_initialized:
            return
        if msg.width > 0 and msg.height > 0 and len(msg.k) == 9:
            self.img_w = int(msg.width)
            self.img_h = int(msg.height)
            self.K = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            self.dist = np.array(msg.d if len(msg.d) > 0 else [0.0] * 5, dtype=np.float64)
            self.camera_info_template = msg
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

        ci = CameraInfo()
        ci.width, ci.height = w, h
        ci.distortion_model = calib.get("distortion_model", "plumb_bob")
        ci.d = [float(x) for x in dist.flatten()]
        ci.k = [float(x) for x in K.flatten()]
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

        P = np.zeros((3, 4), dtype=np.float64)
        P[0:3, 0:3] = K
        ci.p = [float(x) for x in P.flatten()]

        return w, h, K, dist, ci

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

    def image_callback(self, msg):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._frame_seq += 1
        except Exception as e:
            self.get_logger().error(f'Failed to convert image from {self.image_topic}: {e}')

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
        """Publish debug overlay as sensor_msgs/Image (bgr8)."""
        if self.debug_scale != 1.0:
            frame = cv2.resize(
                frame, None, fx=self.debug_scale, fy=self.debug_scale,
                interpolation=cv2.INTER_AREA
            )
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = stamp
        msg.header.frame_id = self.optical_frame
        self.debug_pub.publish(msg)

    def process_frame(self):
        if self.latest_frame is None or self._frame_seq == self._last_processed_seq:
            return
        self._last_processed_seq = self._frame_seq
        self.prof.start()

        raw_frame = self.latest_frame
        if raw_frame.shape[1] != self.img_w or raw_frame.shape[0] != self.img_h:
            raw_frame = cv2.resize(raw_frame, (self.img_w, self.img_h))

        now = self.get_clock().now().to_msg()
        self.camera_info_template.header.stamp = now
        self.camera_info_template.header.frame_id = self.optical_frame

        # Draw/publish only if GUI on or a subscriber exists on the debug topic
        publish_dbg_now = (
            self.debug_pub is not None and self.debug_pub.get_subscription_count() > 0
        )
        draw_debug = self.enable_gui or publish_dbg_now

        frame = cv2.remap(raw_frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        ranges = [float('nan')] * self.scan_n

        # Mark only rays inside the actual camera trapezoid as 'inf' (observed free space)
        fov_half_angle = math.atan2(self.trap_half_width, self.trap_min_dist + self.cam_x)
        for i in range(self.scan_n):
            a = self.scan_amin + i * self.scan_inc
            if abs(a) <= fov_half_angle:
                ranges[i] = float('inf')
        self.prof.lap('remap+scan_init')

        # =====================================================================
        # STAGE 1: YOLO26 ONNX Detection & Exclusion Mask Generation
        # =====================================================================
        yolo_exclusion_mask = np.full((self.img_h, self.img_w), 255, dtype=np.uint8)

        if self.yolo_detector is not None:
            if self._yolo_tick % self.yolo_skip_frames == 0:
                self.cached_yolo_detections = self.yolo_detector.infer(frame)
                self.prof.lap('yolo_postprocess_nms')
            self._yolo_tick += 1

            for det in self.cached_yolo_detections:
                yx, yy, yw, yh = det["box"]
                conf = det["conf"]
                cls_id = det["cls_id"]

                # Zero out padded YOLO region so Canny skips already-detected obstacles
                pad = self.yolo_mask_pad
                x1_pad = max(0, yx - pad)
                y1_pad = max(0, yy - pad)
                x2_pad = min(self.img_w, yx + yw + pad)
                y2_pad = min(self.img_h, yy + yh + pad)
                yolo_exclusion_mask[y1_pad:y2_pad, x1_pad:x2_pad] = 0

                # Project YOLO bottom floor-contact edge into LaserScan
                contact_v = yy + yh
                contact_u_mid = yx + (yw / 2.0)
                if contact_v < self.scan_min_v:
                    continue

                lat_mid, fwd_mid = self.pixel_to_metric_ground(contact_u_mid, contact_v)
                if (lat_mid is not None and fwd_mid is not None and
                        self.trap_min_dist <= fwd_mid <= self.trap_max_dist and
                        abs(lat_mid) <= self.trap_half_width):

                    lat_l, fwd_l = self.pixel_to_metric_ground(yx, contact_v)
                    lat_r, fwd_r = self.pixel_to_metric_ground(yx + yw, contact_v)

                    if lat_l is not None and fwd_l is not None and lat_r is not None and fwd_r is not None:
                        lat_l = max(-self.trap_half_width, min(self.trap_half_width, lat_l))
                        lat_r = max(-self.trap_half_width, min(self.trap_half_width, lat_r))
                        p1_map = (fwd_l + self.cam_x, -lat_l + self.cam_y)
                        p2_map = (fwd_r + self.cam_x, -lat_r + self.cam_y)
                    else:
                        metric_w = max(0.08, (yw * fwd_mid) / self.K[0, 0])
                        map_x, map_y = fwd_mid + self.cam_x, -lat_mid + self.cam_y
                        p1_map = (map_x, map_y - metric_w / 2.0)
                        p2_map = (map_x, map_y + metric_w / 2.0)

                    self.add_segment_to_scan(ranges, p1_map, p2_map)

                    if draw_debug:
                        map_x, map_y = fwd_mid + self.cam_x, -lat_mid + self.cam_y
                        cv2.rectangle(frame, (yx, yy), (yx + yw, yy + yh), (255, 140, 0), 2)
                        cv2.line(frame, (yx, contact_v), (yx + yw, contact_v), (0, 255, 255), 3)
                        cv2.putText(
                            frame, f"YOLO[{cls_id}] {conf:.2f} X:{map_x:.2f}m Y:{map_y:.2f}m",
                            (yx, max(20, yy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 2
                        )
        self.prof.lap('yolo_mask+project+draw')

        # =====================================================================
        # STAGE 2: Canny Contour Detection on Remaining Unmasked Regions
        # =====================================================================
        roi = frame[self.safe_horizon_y:self.img_h, 0:self.img_w]
        if roi.size > 0:
            roi_yolo_free_mask = cv2.bitwise_and(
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
            edges_cleaned = cv2.bitwise_and(edges, edges, mask=roi_yolo_free_mask)
            self.prof.lap('gray+blur+canny')

            _, glare_mask = cv2.threshold(gray_roi, self.cfg["glare_cutoff"], 255, cv2.THRESH_BINARY)
            if self.cfg["glare_dilate"] > 0:
                glare_k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (2 * self.cfg["glare_dilate"] + 1, 2 * self.cfg["glare_dilate"] + 1)
                )
                glare_mask = cv2.dilate(glare_mask, glare_k)
            edges_cleaned[glare_mask > 0] = 0
            self.prof.lap('glare')

            close_k = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (self.cfg["actual_close_kernel"], self.cfg["actual_close_kernel"])
            )
            closed = cv2.morphologyEx(edges_cleaned, cv2.MORPH_CLOSE, close_k)
            dilated = cv2.dilate(closed, close_k, iterations=1)
            self.prof.lap('morph_close_dilate')

            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self.prof.lap('findContours')

            raw_boxes, confidences, candidates = [], [], []

            for cnt in contours:
                if self.use_convex_hull:
                    cnt = cv2.convexHull(cnt)

                area = cv2.contourArea(cnt)
                if area < self.cfg["min_area"]:
                    continue

                _, (rw, rh), _ = cv2.minAreaRect(cnt)
                short_side = min(rw, rh)
                long_side = max(rw, rh)
                if short_side <= 0.0:
                    continue
                if short_side < self.min_pixel_height or (long_side / short_side) > self.max_aspect_ratio:
                    continue

                bx, by, bw, bh = cv2.boundingRect(cnt)
                full_poly = cv2.approxPolyDP(cnt, epsilon=self.poly_epsilon, closed=True).reshape((-1, 2)).astype(np.float32)
                contact_poly = self.extract_lower_contact_polyline(cnt, (bx, by, bw, bh))

                raw_boxes.append([int(bx), int(by), int(bw), int(bh)])
                confidences.append(float(area))
                candidates.append({
                    "bbox": [int(bx), int(by), int(bw), int(bh)],
                    "polygon": full_poly,
                    "contact_poly": contact_poly,
                })
            self.prof.lap('contour_filter+poly')

            nms_candidates = []
            if len(raw_boxes) > 0:
                indices = cv2.dnn.NMSBoxes(raw_boxes, confidences, float(self.cfg["min_area"]), 0.35)
                if len(indices) > 0:
                    for idx in np.array(indices).flatten():
                        nms_candidates.append(candidates[idx])
            self.prof.lap('contour_nms')

            stabilized_tracks = self.tracker.update(nms_candidates)
            self.prof.lap('tracker')

            for track in stabilized_tracks:
                full_poly = track["polygon"].copy()
                full_poly[:, 1] += self.safe_horizon_y

                contact_poly = track["contact_poly"].copy()
                contact_poly[:, 1] += self.safe_horizon_y

                valid_map_pts = []
                valid_img_pts = []
                for (u, v) in contact_poly:
                    if v < self.scan_min_v:
                        continue
                    lat_x, fwd_z = self.pixel_to_metric_ground(u, v)
                    if (lat_x is not None and fwd_z is not None and
                            self.trap_min_dist <= fwd_z <= self.trap_max_dist and
                            abs(lat_x) <= self.trap_half_width):
                        valid_map_pts.append((fwd_z + self.cam_x, -lat_x + self.cam_y))
                        valid_img_pts.append((int(round(u)), int(round(v))))

                if len(valid_map_pts) == 0:
                    continue

                self.add_polyline_to_scan(ranges, valid_map_pts)

                if draw_debug:
                    cv2.polylines(frame, [np.int32(np.round(full_poly))], isClosed=True, color=(0, 0, 255), thickness=2)
                    if len(valid_img_pts) >= 2:
                        cv2.polylines(frame, [np.array(valid_img_pts, dtype=np.int32)], isClosed=False, color=(255, 255, 0), thickness=3)
                    for pt in valid_img_pts:
                        cv2.circle(frame, pt, 3, (255, 0, 255), -1)

                    closest_x, closest_y = min(valid_map_pts, key=lambda p: math.hypot(p[0], p[1]))
                    top_v = int(np.min(full_poly[:, 1]))
                    left_u = int(np.min(full_poly[:, 0]))
                    cv2.putText(
                        frame, f"Edge X:{closest_x:.2f}m Y:{closest_y:.2f}m",
                        (left_u, max(20, top_v - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 2
                    )
            self.prof.lap('track_project+scan+draw')

        # Draw Trapezoid Zone in debug view
        if draw_debug and self.trapezoid_pts is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.trapezoid_pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [self.trapezoid_pts], isClosed=True, color=(0, 255, 0), thickness=2)
        self.prof.lap('debug_trapezoid')

        # Publish the LaserScan
        scan = LaserScan()
        scan.header.stamp = now
        scan.header.frame_id = self.scan_frame
        scan.angle_min = float(self.scan_amin)
        scan.angle_max = float(self.scan_amin + (self.scan_n - 1) * self.scan_inc)
        scan.angle_increment = float(self.scan_inc)
        scan.time_increment = 0.0
        scan.scan_time = 1.0 / self.process_rate_hz
        scan.range_min = float(self.scan_rmin)
        scan.range_max = float(self.scan_rmax)
        scan.ranges = ranges
        self.scan_pub.publish(scan)
        self.prof.lap('scan_build+publish')

        # Debug image (sensor_msgs/Image)
        if publish_dbg_now:
            self.publish_debug_frame(frame, now)
        self.prof.lap('debug_publish')

        if self.enable_gui:
            cv2.imshow("Camera Tracking", frame)
            cv2.waitKey(1)
        self.prof.lap('gui')
        self.prof.end()

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = HazardLaserScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()