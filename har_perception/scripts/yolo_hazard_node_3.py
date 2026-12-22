#!/usr/bin/env python3
 
import os
 
# Enforce thread caps before importing numpy, cv2, or onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "2")
 
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from nav2_msgs.msg import SpeedLimit
from std_msgs.msg import String
from cv_bridge import CvBridge
from ament_index_python import get_package_share_directory
 
import cv2
import numpy as np
import onnxruntime as ort
import yaml
import json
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
 
 
class YOLO26OnnxDetector:
    """ONNX Runtime wrapper for YOLO26n supporting both end-to-end (N, 6) and raw (4+C, N) heads."""
    def __init__(self, model_path, conf_thresh=0.40, iou_thresh=0.45, num_threads=2):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO ONNX model not found at '{model_path}'")
 
        cv2.setNumThreads(num_threads)
 
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.enable_cpu_mem_arena = False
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
 
        outputs = self.session.run(None, {self.input_name: blob})[0]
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
 
 
class YoloHazardNode(Node):
    def __init__(self):
        super().__init__('yolo_hazard_node')
 
        pkg_share_dir = get_package_share_directory('har_perception')
        calib_file_dir = os.path.join(pkg_share_dir, 'config', 'calibration-data.yaml')
        yolo_model_dir = os.path.join(pkg_share_dir, 'config', 'yolo26n_192_256.onnx')
 
        # --- Parameters ---
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('use_camera_info', False)
        self.declare_parameter('calib_yaml_path', calib_file_dir)
        self.declare_parameter('enable_gui', False)
 
        # Debug image
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_image_topic', '/hazard/yolo_debug_image')
        self.declare_parameter('debug_scale', 0.4)
        self.declare_parameter('camera_optical_frame_id', 'camera_optical_frame')
 
        # Compute throttling
        self.declare_parameter('process_rate_hz', 6.0)       # timer poll rate
        self.declare_parameter('process_every_n_frames', 5)   # run on 1 of every N camera frames
        self.declare_parameter('num_threads', 2)
 
        # YOLO26 ONNX
        self.declare_parameter('yolo_model_path', yolo_model_dir)
        self.declare_parameter('yolo_conf_thresh', 0.40)
        self.declare_parameter('yolo_iou_thresh', 0.45)
 
        # Detections topic (JSON in std_msgs/String)
        self.declare_parameter('detections_topic', '/hazard/yolo_detections')
 
        # Dynamic obstacle SpeedLimit (COCO ids: 0=person, 15=cat, 16=dog)
        self.declare_parameter('speed_limit_topic', '/speed_limit')
        self.declare_parameter('speed_limit_frame_id', 'base_footprint')
        self.declare_parameter('dynamic_class_ids', [0, 15, 16])
        self.declare_parameter('dynamic_speed_limit_pct', 80.0)   # cap at 75% of max velocity
        # Detection region: bottom-up fraction of image height (0.75 = lower 75% of the image)
        self.declare_parameter('detect_roi_height_ratio', 0.75)
        self.declare_parameter('dynamic_hold_sec', 1.0)           # hold slow-down after last sighting
 
        self.image_topic = self.get_parameter('image_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.use_camera_info = bool(self.get_parameter('use_camera_info').value)
        self.calib_path = self.get_parameter('calib_yaml_path').value
        self.enable_gui = bool(self.get_parameter('enable_gui').value)
 
        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_topic = self.get_parameter('debug_image_topic').value
        self.debug_scale = float(self.get_parameter('debug_scale').value)
        self.optical_frame = self.get_parameter('camera_optical_frame_id').value
 
        self.process_rate_hz = max(1.0, float(self.get_parameter('process_rate_hz').value))
        self.process_every_n = max(1, int(self.get_parameter('process_every_n_frames').value))
        self.num_threads = max(1, int(self.get_parameter('num_threads').value))
        cv2.setNumThreads(self.num_threads)
 
        self.yolo_model_path = self.get_parameter('yolo_model_path').value
        self.yolo_conf_thresh = float(self.get_parameter('yolo_conf_thresh').value)
        self.yolo_iou_thresh = float(self.get_parameter('yolo_iou_thresh').value)
        self.detections_topic = self.get_parameter('detections_topic').value
 
        self.speed_limit_topic = self.get_parameter('speed_limit_topic').value
        self.limit_frame = self.get_parameter('speed_limit_frame_id').value
        self.dynamic_ids = set(int(v) for v in self.get_parameter('dynamic_class_ids').value)
        self.dynamic_limit_pct = float(self.get_parameter('dynamic_speed_limit_pct').value)
        self.roi_ratio = min(1.0, max(0.05, float(self.get_parameter('detect_roi_height_ratio').value)))
        self.dynamic_hold_sec = float(self.get_parameter('dynamic_hold_sec').value)
 
        # YOLO model (fatal in this node: it has no purpose without it)
        self.yolo_detector = YOLO26OnnxDetector(
            self.yolo_model_path,
            conf_thresh=self.yolo_conf_thresh,
            iou_thresh=self.yolo_iou_thresh,
            num_threads=self.num_threads
        )
        self.get_logger().info(
            f"Loaded & warmed up YOLO26 ONNX model from {self.yolo_model_path} "
            f"(input {self.yolo_detector.input_w}x{self.yolo_detector.input_h}, "
            f"threads={self.num_threads}, every {self.process_every_n} frames)"
        )
 
        # Publishers (RELIABLE default QoS matches controller_server's SpeedLimit subscription)
        self.det_pub = self.create_publisher(String, self.detections_topic, 5)
        self.speed_limit_pub = self.create_publisher(SpeedLimit, self.speed_limit_topic, 10)
        self.debug_pub = None
        if self.publish_debug:
            self.debug_pub = self.create_publisher(Image, self.debug_topic, qos_profile_sensor_data)
 
        self._last_speed_limit = None
        self._last_speed_pub_sec = 0.0
        self._last_dynamic_seen_sec = -1e9
 
        self.bridge = CvBridge()
 
        self.latest_frame = None
        self._frame_seq = 0
        self._last_processed_seq = -1
        self._img_count = 0
 
        # Performance metrics
        self.latest_t_rx = 0.0
        self.perf = PerfMonitor(self, window=30, period_sec=2.0)
 
        self.image_sub = self.create_subscription(
            Image, self.image_topic, self.image_callback, qos_profile_sensor_data
        )
 
        self.img_w, self.img_h, self.K, self.dist = self.load_calibration(self.calib_path)
 
        self._camera_info_initialized = False
        self._init_projection_maps()
 
        if self.use_camera_info:
            self.camera_info_sub = self.create_subscription(
                CameraInfo, self.camera_info_topic, self.camera_info_callback, qos_profile_sensor_data
            )
 
        self.timer = self.create_timer(1.0 / self.process_rate_hz, self.process_frame)
        self.get_logger().info(
            f"YOLO26 Hazard Node Ready! Publishing {self.detections_topic}, "
            f"{self.speed_limit_topic} ({self.dynamic_limit_pct}% for classes {sorted(self.dynamic_ids)}, "
            f"lower {self.roi_ratio:.0%} of image)"
        )
 
    # ------------------------------------------------------------------ setup / io
    def _init_projection_maps(self):
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.K, (self.img_w, self.img_h), cv2.CV_32FC1
        )
 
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
        t_rx = time.perf_counter()
        # Keep only 1 of every N frames; the rest are dropped before any conversion work
        self._img_count += 1
        if (self._img_count - 1) % self.process_every_n != 0:
            return
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_t_rx = t_rx
            self._frame_seq += 1
        except Exception as e:
            self.get_logger().error(f'Failed to convert image from {self.image_topic}: {e}')
 
    # ------------------------------------------------------------------ speed limit
    def _dynamic_obstacle_present(self, detections):
        return any(det["cls_id"] in self.dynamic_ids for det in detections)
 
    def publish_speed_limit(self, dynamic_detected, stamp):
        now_sec = stamp.sec + stamp.nanosec * 1e-9
 
        if dynamic_detected:
            self._last_dynamic_seen_sec = now_sec
 
        active = (now_sec - self._last_dynamic_seen_sec) <= self.dynamic_hold_sec
        target_limit = self.dynamic_limit_pct if active else 0.0  # 0.0 = restore full speed in Nav2
 
        # Publish immediately on state transition, plus a 1 Hz heartbeat
        if target_limit != self._last_speed_limit or (now_sec - self._last_speed_pub_sec) >= 1.0:
            msg = SpeedLimit()
            msg.header.stamp = stamp
            msg.header.frame_id = self.limit_frame
            msg.percentage = True
            msg.speed_limit = float(target_limit)
            self.speed_limit_pub.publish(msg)
            self._last_speed_limit = target_limit
            self._last_speed_pub_sec = now_sec
 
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
 
        # Detect only in the bottom-up ROI (lower roi_ratio of the image)
        roi_y0 = self.img_h - int(round(self.roi_ratio * self.img_h))
        detections = self.yolo_detector.infer(frame[roi_y0:, :])
        for d in detections:
            d["box"][1] += roi_y0  # back to full-frame coordinates
 
        # Dynamic obstacle (person/cat/dog) -> SpeedLimit
        self.publish_speed_limit(self._dynamic_obstacle_present(detections), now)
 
        # Publish detections (undistorted-frame pixel boxes)
        det_msg = String()
        det_msg.data = json.dumps({
            "stamp": {"sec": int(now.sec), "nanosec": int(now.nanosec)},
            "img_w": self.img_w,
            "img_h": self.img_h,
            "detections": [
                {"box": [int(v) for v in d["box"]], "conf": float(d["conf"]), "cls_id": int(d["cls_id"])}
                for d in detections
            ],
        })
        self.det_pub.publish(det_msg)
 
        if draw_debug:
            cv2.line(frame, (0, roi_y0), (self.img_w - 1, roi_y0), (0, 255, 0), 1)
            for det in detections:
                yx, yy, yw, yh = det["box"]
                is_dyn = det["cls_id"] in self.dynamic_ids
                color = (0, 0, 255) if is_dyn else (255, 140, 0)
                cv2.rectangle(frame, (yx, yy), (yx + yw, yy + yh), color, 2)
                label = f"YOLO[{det['cls_id']}] {det['conf']:.2f}"
                if is_dyn:
                    label += f" DYN {int(self.dynamic_limit_pct)}%"
                cv2.putText(
                    frame, label, (yx, max(20, yy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2
                )
 
        if publish_dbg_now:
            self.publish_debug_frame(frame, now)
 
        if self.enable_gui:
            cv2.imshow("YOLO Hazard", frame)
            cv2.waitKey(1)
 
        self.perf.record(t_rx, t_start)
 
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
 