#!/usr/bin/env python3

import os

# Enforce thread caps before importing numpy, cv2, or ncnn
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "2")

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, LaserScan, Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from ament_index_python import get_package_share_directory

import cv2
import numpy as np
import ncnn
import yaml
import json
import math


class YOLO26ObbNcnnDetector:
    """Pure NCNN wrapper for YOLO26n-OBB supporting both raw (4+C+1, N) and end-to-end (N, 7) heads."""
    def __init__(self, param_path, bin_path, input_size=320, conf_thresh=0.40, iou_thresh=0.45, num_threads=2):
        if not os.path.exists(param_path) or not os.path.exists(bin_path):
            raise FileNotFoundError(f"YOLO-OBB NCNN files not found at '{param_path}' or '{bin_path}'")

        cv2.setNumThreads(num_threads)

        self.net = ncnn.Net()
        # Must be set before load_param() / load_model()
        self.net.opt.num_threads = num_threads
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_packing_layout = True
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = True

        self.net.load_param(param_path)
        self.net.load_model(bin_path)

        in_names = self.net.input_names()
        out_names = self.net.output_names()
        self.input_name = in_names[0] if in_names else "in0"
        self.output_name = out_names[0] if out_names else "out0"

        self.input_w = int(input_size)
        self.input_h = int(input_size)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # Warmup pass at startup so allocation finishes before USB camera stream begins
        dummy = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        self.infer(dummy)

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

    def _format_detection(self, rbox, conf, cls_id, orig_w, orig_h):
        corners = cv2.boxPoints(rbox)
        corners[:, 0] = np.clip(corners[:, 0], 0, orig_w - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, orig_h - 1)
        corners_int = np.round(corners).astype(np.int32)

        # Axis-aligned bounding box [x, y, w, h] for backward compatibility
        x_min = int(corners_int[:, 0].min())
        y_min = int(corners_int[:, 1].min())
        x_max = int(corners_int[:, 0].max())
        y_max = int(corners_int[:, 1].max())

        return {
            "box": [x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)],
            "corners": corners_int.tolist(),  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            "angle_deg": float(rbox[2]),
            "conf": float(conf),
            "cls_id": int(cls_id),
        }

    def infer(self, bgr_img):
        orig_h, orig_w = bgr_img.shape[:2]
        lb_img, scale, pad_x, pad_y = self._letterbox(bgr_img)

        mat_in = ncnn.Mat.from_pixels(
            lb_img, ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.input_w, self.input_h
        )
        mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

        ex = self.net.create_extractor()
        ex.input(self.input_name, mat_in)
        _, mat_out = ex.extract(self.output_name)

        preds = np.array(mat_out)
        if preds.ndim == 3:
            preds = np.squeeze(preds, axis=0)

        # Handle transposed end-to-end OBB output: (7, N) -> (N, 7)
        if preds.ndim == 2 and preds.shape[0] == 7 and preds.shape[1] != 7:
            preds = preds.T

        detections = []

        # Case A: End-to-end NMS-free OBB output -> (N, 7): [cx, cy, w, h, conf, cls_id, angle_rad]
        if preds.ndim == 2 and preds.shape[1] == 7:
            for row in preds:
                conf = float(row[4])
                if conf < self.conf_thresh:
                    continue
                cx = (float(row[0]) - pad_x) / scale
                cy = (float(row[1]) - pad_y) / scale
                bw = float(row[2]) / scale
                bh = float(row[3]) / scale
                angle_deg = math.degrees(float(row[6]))
                if bw > 0 and bh > 0:
                    rbox = ((cx, cy), (bw, bh), angle_deg)
                    detections.append(self._format_detection(rbox, conf, int(row[5]), orig_w, orig_h))
            return detections

        # Case B: Raw OBB head -> (4 + num_classes + 1, num_boxes) [vectorized]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> (num_boxes, 4 + num_classes + 1)

        cls_scores = preds[:, 4:-1]
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), class_ids]

        mask = scores >= self.conf_thresh
        if not np.any(mask):
            return detections

        f_boxes = preds[mask, :4]
        f_angles = preds[mask, -1]
        f_scores = scores[mask]
        f_ids = class_ids[mask]

        cx = (f_boxes[:, 0] - pad_x) / scale
        cy = (f_boxes[:, 1] - pad_y) / scale
        bw = f_boxes[:, 2] / scale
        bh = f_boxes[:, 3] / scale
        angles_deg = np.degrees(f_angles)

        rboxes = [
            ((float(cx[i]), float(cy[i])), (float(bw[i]), float(bh[i])), float(angles_deg[i]))
            for i in range(len(f_scores))
            if bw[i] > 0 and bh[i] > 0
        ]
        valid_scores = [float(f_scores[i]) for i in range(len(f_scores)) if bw[i] > 0 and bh[i] > 0]
        valid_ids = [int(f_ids[i]) for i in range(len(f_scores)) if bw[i] > 0 and bh[i] > 0]

        if rboxes:
            indices = cv2.dnn.NMSBoxesRotated(rboxes, valid_scores, self.conf_thresh, self.iou_thresh)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    detections.append(
                        self._format_detection(rboxes[idx], valid_scores[idx], valid_ids[idx], orig_w, orig_h)
                    )

        return detections


class YoloHazardNode(Node):
    def __init__(self):
        super().__init__('yolo_hazard_node')

        pkg_share_dir = get_package_share_directory('har_perception')
        calib_file_dir = os.path.join(pkg_share_dir, 'config', 'calibration-data.yaml')
        ncnn_param_dir = os.path.join(pkg_share_dir, 'config', 'yolo26n-obb_ncnn_model', 'model.ncnn.param')
        ncnn_bin_dir = os.path.join(pkg_share_dir, 'config', 'yolo26n-obb_ncnn_model', 'model.ncnn.bin')

        # --- Parameters ---
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('use_camera_info', False)
        self.declare_parameter('calib_yaml_path', calib_file_dir)
        self.declare_parameter('enable_gui', False)

        # Debug image
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_image_topic', '/hazard/yolo_debug_image')
        self.declare_parameter('debug_scale', 0.5)

        # Compute throttling
        self.declare_parameter('process_rate_hz', 15.0)
        self.declare_parameter('yolo_skip_frames', 2)
        self.declare_parameter('num_threads', 2)

        # YOLO26-OBB NCNN
        self.declare_parameter('yolo_ncnn_param_path', ncnn_param_dir)
        self.declare_parameter('yolo_ncnn_bin_path', ncnn_bin_dir)
        self.declare_parameter('yolo_input_size', 320)
        self.declare_parameter('yolo_conf_thresh', 0.40)
        self.declare_parameter('yolo_iou_thresh', 0.45)

        # Detections topic (JSON in std_msgs/String, consumed by contour node for exclusion mask)
        self.declare_parameter('detections_topic', '/hazard/yolo_detections')

        # Extrinsics & Frames
        self.declare_parameter('camera_optical_frame_id', 'camera_optical_frame')
        self.declare_parameter('camera_x_offset', 0.0)
        self.declare_parameter('camera_y_offset', 0.0)
        self.declare_parameter('camera_height', 0.17)
        self.declare_parameter('camera_pitch_deg', 15.0)

        # Detection Trapezoid
        self.declare_parameter('trapezoid_min_dist', 0.15)
        self.declare_parameter('trapezoid_max_dist', 1.1)
        self.declare_parameter('trapezoid_width', 0.50)

        # LaserScan output
        self.declare_parameter('scan_topic', '/hazard/yolo_scan')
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
        self.enable_gui = bool(self.get_parameter('enable_gui').value)

        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_topic = self.get_parameter('debug_image_topic').value
        self.debug_scale = float(self.get_parameter('debug_scale').value)

        self.process_rate_hz = max(1.0, float(self.get_parameter('process_rate_hz').value))
        self.yolo_skip_frames = max(1, int(self.get_parameter('yolo_skip_frames').value))
        self.num_threads = max(1, int(self.get_parameter('num_threads').value))
        cv2.setNumThreads(self.num_threads)

        self.yolo_ncnn_param_path = self.get_parameter('yolo_ncnn_param_path').value
        self.yolo_ncnn_bin_path = self.get_parameter('yolo_ncnn_bin_path').value
        self.yolo_input_size = int(self.get_parameter('yolo_input_size').value)
        self.yolo_conf_thresh = float(self.get_parameter('yolo_conf_thresh').value)
        self.yolo_iou_thresh = float(self.get_parameter('yolo_iou_thresh').value)
        self.detections_topic = self.get_parameter('detections_topic').value

        self.optical_frame = self.get_parameter('camera_optical_frame_id').value
        self.cam_x = float(self.get_parameter('camera_x_offset').value)
        self.cam_y = float(self.get_parameter('camera_y_offset').value)
        self.cam_h = float(self.get_parameter('camera_height').value)
        self.cam_pitch = float(self.get_parameter('camera_pitch_deg').value)

        self.trap_min_dist = float(self.get_parameter('trapezoid_min_dist').value)
        self.trap_max_dist = float(self.get_parameter('trapezoid_max_dist').value)
        self.trap_width = float(self.get_parameter('trapezoid_width').value)
        self.trap_half_width = self.trap_width / 2.0

        self.scan_topic = self.get_parameter('scan_topic').value
        self.scan_frame = self.get_parameter('scan_frame_id').value
        self.scan_amin = math.radians(float(self.get_parameter('scan_angle_min_deg').value))
        self.scan_amax = math.radians(float(self.get_parameter('scan_angle_max_deg').value))
        self.scan_inc = math.radians(float(self.get_parameter('scan_angle_increment_deg').value))
        self.scan_rmin = float(self.get_parameter('scan_range_min').value)
        self.scan_rmax = float(self.get_parameter('scan_range_max').value)
        self.scan_n = int(round((self.scan_amax - self.scan_amin) / self.scan_inc)) + 1

        # YOLO-OBB NCNN model
        self.yolo_detector = YOLO26ObbNcnnDetector(
            self.yolo_ncnn_param_path,
            self.yolo_ncnn_bin_path,
            input_size=self.yolo_input_size,
            conf_thresh=self.yolo_conf_thresh,
            iou_thresh=self.yolo_iou_thresh,
            num_threads=self.num_threads
        )
        self.get_logger().info(
            f"Loaded & warmed up YOLO26-OBB NCNN model from {self.yolo_ncnn_param_path} "
            f"(imgsz={self.yolo_input_size}, threads={self.num_threads}, skip={self.yolo_skip_frames})"
        )

        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, self.scan_topic, qos_profile_sensor_data)
        self.det_pub = self.create_publisher(String, self.detections_topic, 5)
        self.debug_pub = None
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, self.debug_topic, qos_profile_sensor_data)

        self.bridge = CvBridge()

        self.latest_frame = None
        self._frame_seq = 0
        self._last_processed_seq = -1
        self._yolo_tick = 0
        self.cached_yolo_detections = []

        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, qos_profile_sensor_data
        )

        self.img_w, self.img_h, self.K, self.dist = self.load_calibration(self.calib_path)

        self._camera_info_initialized = False
        self.trapezoid_pts = None
        self._init_projection_maps()

        if self.use_camera_info:
            self.camera_info_sub = self.create_subscription(
                CameraInfo, self.camera_info_topic, self.camera_info_callback, qos_profile_sensor_data
            )

        self.timer = self.create_timer(1.0 / self.process_rate_hz, self.process_frame)
        self.get_logger().info(
            f"YOLO26-OBB NCNN Hazard Node Ready ({self.process_rate_hz} Hz)! "
            f"Publishing {self.scan_topic}, {self.detections_topic}"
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
        self.trapezoid_pts = self._compute_trapezoid_polygon()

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

    def image_callback(self, msg):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._frame_seq += 1
        except Exception as e:
            self.get_logger().error(f'Failed to convert image from {self.image_topic}: {e}')

    # ------------------------------------------------------------------ scan helpers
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

    def publish_debug_frame(self, frame, stamp):
        if self.debug_scale != 1.0:
            frame = cv2.resize(
                frame, None, fx=self.debug_scale, fy=self.debug_scale,
                interpolation=cv2.INTER_AREA
            )
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = stamp
        msg.header.frame_id = self.optical_frame
        self.debug_pub.publish(msg)

    # ------------------------------------------------------------------ main loop
    def process_frame(self):
        if self.latest_frame is None or self._frame_seq == self._last_processed_seq:
            return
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
        ranges = [float('nan')] * self.scan_n

        # Mark only rays inside the actual camera trapezoid as 'inf' (observed free space)
        fov_half_angle = math.atan2(self.trap_half_width, self.trap_min_dist + self.cam_x)
        for i in range(self.scan_n):
            a = self.scan_amin + i * self.scan_inc
            if abs(a) <= fov_half_angle:
                ranges[i] = float('inf')

        # YOLO-OBB inference (cached between skipped frames)
        if self._yolo_tick % self.yolo_skip_frames == 0:
            self.cached_yolo_detections = self.yolo_detector.infer(frame)
        self._yolo_tick += 1

        for det in self.cached_yolo_detections:
            corners = np.array(det["corners"], dtype=np.int32)
            conf = det["conf"]
            cls_id = det["cls_id"]

            # Select the two lowest corners (largest v/y) as the floor-contact edge
            bottom_two = corners[np.argsort(corners[:, 1])[-2:]]
            (u1, v1), (u2, v2) = bottom_two[0], bottom_two[1]
            contact_u_mid = 0.5 * (u1 + u2)
            contact_v_mid = 0.5 * (v1 + v2)

            if max(v1, v2) < self.scan_min_v:
                continue

            lat_mid, fwd_mid = self.pixel_to_metric_ground(contact_u_mid, contact_v_mid)
            if (lat_mid is not None and fwd_mid is not None and
                    self.trap_min_dist <= fwd_mid <= self.trap_max_dist and
                    abs(lat_mid) <= self.trap_half_width):

                lat_1, fwd_1 = self.pixel_to_metric_ground(u1, v1)
                lat_2, fwd_2 = self.pixel_to_metric_ground(u2, v2)

                if lat_1 is not None and fwd_1 is not None and lat_2 is not None and fwd_2 is not None:
                    lat_1 = max(-self.trap_half_width, min(self.trap_half_width, lat_1))
                    lat_2 = max(-self.trap_half_width, min(self.trap_half_width, lat_2))
                    p1_map = (fwd_1 + self.cam_x, -lat_1 + self.cam_y)
                    p2_map = (fwd_2 + self.cam_x, -lat_2 + self.cam_y)
                else:
                    yx, yy, yw, yh = det["box"]
                    metric_w = max(0.08, (yw * fwd_mid) / self.K[0, 0])
                    map_x, map_y = fwd_mid + self.cam_x, -lat_mid + self.cam_y
                    p1_map = (map_x, map_y - metric_w / 2.0)
                    p2_map = (map_x, map_y + metric_w / 2.0)

                self.add_segment_to_scan(ranges, p1_map, p2_map)

                if draw_debug:
                    map_x, map_y = fwd_mid + self.cam_x, -lat_mid + self.cam_y
                    top_x, top_y = int(corners[:, 0].min()), int(corners[:, 1].min())
                    cv2.polylines(frame, [corners], isClosed=True, color=(255, 140, 0), thickness=2)
                    cv2.line(frame, (int(u1), int(v1)), (int(u2), int(v2)), (0, 255, 255), 3)
                    cv2.putText(
                        frame, f"OBB[{cls_id}] {conf:.2f} X:{map_x:.2f}m Y:{map_y:.2f}m",
                        (top_x, max(20, top_y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 2
                    )

        # Publish detections (both AABB 'box' and rotated 'corners') for the contour node's exclusion mask
        det_msg = String()
        det_msg.data = json.dumps({
            "stamp": {"sec": int(now.sec), "nanosec": int(now.nanosec)},
            "img_w": self.img_w,
            "img_h": self.img_h,
            "detections": [
                {
                    "box": [int(v) for v in d["box"]],
                    "corners": d["corners"],
                    "conf": float(d["conf"]),
                    "cls_id": int(d["cls_id"]),
                }
                for d in self.cached_yolo_detections
            ],
        })
        self.det_pub.publish(det_msg)

        # Trapezoid overlay
        if draw_debug and self.trapezoid_pts is not None:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.trapezoid_pts], (0, 255, 0))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            cv2.polylines(frame, [self.trapezoid_pts], isClosed=True, color=(0, 255, 0), thickness=2)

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

        if publish_dbg_now:
            self.publish_debug_frame(frame, now)

        if self.enable_gui:
            cv2.imshow("YOLO-OBB Hazard", frame)
            cv2.waitKey(1)

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YoloHazardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()