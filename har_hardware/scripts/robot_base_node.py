#!/usr/bin/env python3

import math
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import serial
from tf2_ros import TransformBroadcaster


class RobotBaseNode(Node):
    def __init__(self):
        super().__init__('robot_base_node')

        # =====================================================
        # PARAMETERS
        # =====================================================
        self.declare_parameter('port', '/dev/arduino')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('publish_serial_topics', False)

        self.declare_parameter('wheel_base', 0.185)       # meters
        self.declare_parameter('wheel_radius_l', 0.033)   # meters (left wheel)
        self.declare_parameter('wheel_radius_r', 0.033)   # meters (right wheel)
        self.declare_parameter('ticks_per_rev', 4680.0)   # encoder counts per full wheel rev

        self.declare_parameter('left_joint_name', 'j1')
        self.declare_parameter('right_joint_name', 'j2')

        # Retrieve parameters
        self.port_name = self.get_parameter('port').get_parameter_value().string_value
        self.baud_rate = self.get_parameter('baudrate').get_parameter_value().integer_value
        self.publish_serial_topics = (
            self.get_parameter('publish_serial_topics').get_parameter_value().bool_value
        )

        self.wheel_base = self.get_parameter('wheel_base').value
        self.wheel_radius_l = self.get_parameter('wheel_radius_l').value
        self.wheel_radius_r = self.get_parameter('wheel_radius_r').value
        self.ticks_per_rev = self.get_parameter('ticks_per_rev').value

        self.left_joint_name = self.get_parameter('left_joint_name').value
        self.right_joint_name = self.get_parameter('right_joint_name').value

        # Pre-calculate conversion constants
        self.meters_per_tick_l = (2.0 * math.pi * self.wheel_radius_l) / self.ticks_per_rev
        self.meters_per_tick_r = (2.0 * math.pi * self.wheel_radius_r) / self.ticks_per_rev
        self.rad_per_tick = (2.0 * math.pi) / self.ticks_per_rev

        # =====================================================
        # SERIAL CONNECTION
        # =====================================================
        self.ser_lock = threading.Lock()
        try:
            self.ser = serial.Serial(self.port_name, self.baud_rate, timeout=1.0)
            self.get_logger().info(f"Connected to {self.port_name} at {self.baud_rate} baud.")
        except serial.SerialException as e:
            self.get_logger().error(f"Failed to connect to serial port: {e}")
            sys.exit(1)

        # =====================================================
        # ROS PUBLISHERS, SUBSCRIBERS & TF
        # =====================================================
        self.cmd_vel_sub = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            10
        )
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        # Optional /serial_in and /serial_out debug topics
        self.pub_serial_out = None
        self.pub_serial_in_mirror = None
        self.sub_serial_in = None

        if self.publish_serial_topics:
            self.pub_serial_out = self.create_publisher(String, '/serial_out', 10)
            self.pub_serial_in_mirror = self.create_publisher(String, '/serial_in', 10)
            self.sub_serial_in = self.create_subscription(
                String,
                '/serial_in',
                self.serial_in_callback,
                10
            )

        # =====================================================
        # ODOMETRY & JOINT STATE
        # =====================================================
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.left_pos = 0.0
        self.right_pos = 0.0
        self.last_time = self.get_clock().now()

        # Start daemon thread to read telemetry from Arduino
        self.read_thread = threading.Thread(target=self.read_serial_loop, daemon=True)
        self.read_thread.start()

        self.get_logger().debug(
            f"robot_base_node started | serial_topics={self.publish_serial_topics} | "
            f"wheel_base={self.wheel_base}m | radius_L={self.wheel_radius_l}m | "
            f"radius_R={self.wheel_radius_r}m | ticks_per_rev={self.ticks_per_rev}"
        )

    # =========================================================
    # SERIAL WRITE HELPERS
    # =========================================================
    def _write_serial(self, data: str):
        if not data.endswith('\n'):
            data += '\n'

        with self.ser_lock:
            try:
                if self.ser and self.ser.is_open:
                    self.ser.write(data.encode('utf-8'))
                    self.get_logger().debug(f"Wrote to serial: {data.strip()}")
            except (serial.SerialException, OSError) as e:
                self.get_logger().error(f"Failed to write to serial: {e}")

    def serial_in_callback(self, msg: String):
        """Allows external nodes to inject raw serial commands when serial topics are enabled."""
        self._write_serial(msg.data)

    # =========================================================
    # CMD_VEL -> SERIAL WRITE
    # =========================================================
    def cmd_vel_callback(self, msg: Twist):
        v = msg.linear.x       # m/s
        omega = msg.angular.z  # rad/s

        # Differential-drive wheel linear velocities
        v_left = v - (omega * self.wheel_base / 2.0)
        v_right = v + (omega * self.wheel_base / 2.0)

        # Convert wheel linear velocity to angular velocity (rad/s)
        rad_s_left = v_left / self.wheel_radius_l
        rad_s_right = v_right / self.wheel_radius_r

        # Convert rad/s -> encoder ticks/sec
        ticks_s_left = rad_s_left * self.ticks_per_rev / (2.0 * math.pi)
        ticks_s_right = rad_s_right * self.ticks_per_rev / (2.0 * math.pi)

        command = f"T:{ticks_s_left:.2f},{ticks_s_right:.2f}\n"

        if self.publish_serial_topics and self.pub_serial_in_mirror is not None:
            serial_msg = String()
            serial_msg.data = command
            self.pub_serial_in_mirror.publish(serial_msg)
        else:
            self._write_serial(command)

    # =========================================================
    # SERIAL READ -> ODOMETRY, TF & JOINT STATES
    # =========================================================
    def _reconnect_serial(self) -> bool:
        while rclpy.ok():
            with self.ser_lock:
                try:
                    if self.ser and self.ser.is_open:
                        self.ser.close()
                except Exception:
                    pass
                try:
                    self.ser = serial.Serial(self.port_name, self.baud_rate, timeout=1.0)
                    self.get_logger().info(f"Reconnected to {self.port_name} at {self.baud_rate} baud.")
                    self.last_time = self.get_clock().now()
                    return True
                except (serial.SerialException, OSError) as e:
                    self.get_logger().warn(f"Reconnect failed for {self.port_name}: {e}")
            time.sleep(1.0)
        return False

    def read_serial_loop(self):
        """Background thread loop for reading Arduino telemetry."""
        while rclpy.ok():
            try:
                with self.ser_lock:
                    if not self.ser or not self.ser.is_open:
                        raise serial.SerialException("Serial port is not open")
                    waiting = self.ser.in_waiting
                    line = ""
                    if waiting > 0:
                        line = self.ser.readline().decode('utf-8', errors='replace').strip()

                if line:
                    if self.publish_serial_topics and self.pub_serial_out is not None:
                        out_msg = String()
                        out_msg.data = line
                        self.pub_serial_out.publish(out_msg)

                    self.process_telemetry(line)
                else:
                    time.sleep(0.01)

            except (serial.SerialException, OSError) as e:
                if not rclpy.ok():
                    break
                self.get_logger().error(f"Serial I/O error in read thread: {e}. Reconnecting...")
                if not self._reconnect_serial():
                    break
            except Exception as e:
                if not rclpy.ok():
                    break
                self.get_logger().error(f"Unexpected error in read thread: {e}")
                time.sleep(0.2)

    def process_telemetry(self, data: str):
        if not data.startswith("V:"):
            return

        try:
            parts = data[2:].split(',')
            if len(parts) != 2:
                return
            ticks_s_left = float(parts[0])
            ticks_s_right = float(parts[1])
        except ValueError:
            return

        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds / 1e9
        self.last_time = current_time

        if dt <= 0.0:
            return

        # Convert ticks/s to m/s independently for each wheel
        v_left = ticks_s_left * self.meters_per_tick_l
        v_right = ticks_s_right * self.meters_per_tick_r

        # Differential drive kinematics
        v = (v_right + v_left) / 2.0
        omega = (v_right - v_left) / self.wheel_base

        # Odometry integration
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta += omega * dt

        # Normalize theta to [-pi, pi]
        self.theta = (self.theta + math.pi) % (2.0 * math.pi) - math.pi

        # Quaternion from yaw (theta)
        q_z = math.sin(self.theta / 2.0)
        q_w = math.cos(self.theta / 2.0)

        timestamp = current_time.to_msg()

        # 1. Publish TF transform (odom -> base_footprint)
        t = TransformStamped()
        t.header.stamp = timestamp
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_footprint'
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = q_z
        t.transform.rotation.w = q_w
        self.tf_broadcaster.sendTransform(t)

        # 2. Publish nav_msgs/Odometry
        odom_msg = Odometry()
        odom_msg.header.stamp = timestamp
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'base_footprint'

        odom_msg.pose.pose.position.x = self.x
        odom_msg.pose.pose.position.y = self.y
        odom_msg.pose.pose.position.z = 0.0
        odom_msg.pose.pose.orientation.x = 0.0
        odom_msg.pose.pose.orientation.y = 0.0
        odom_msg.pose.pose.orientation.z = q_z
        odom_msg.pose.pose.orientation.w = q_w

        odom_msg.twist.twist.linear.x = v
        odom_msg.twist.twist.linear.y = 0.0
        odom_msg.twist.twist.angular.z = omega
        self.odom_pub.publish(odom_msg)

        # 3. Publish sensor_msgs/JointState
        w_left = ticks_s_left * self.rad_per_tick
        w_right = ticks_s_right * self.rad_per_tick
        self.left_pos += w_left * dt
        self.right_pos += w_right * dt

        js = JointState()
        js.header.stamp = timestamp
        js.name = [self.left_joint_name, self.right_joint_name]
        js.position = [self.left_pos, self.right_pos]
        js.velocity = [w_left, w_right]
        self.joint_pub.publish(js)

    def destroy_node(self):
        with self.ser_lock:
            try:
                if self.ser and self.ser.is_open:
                    self.ser.close()
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RobotBaseNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down robot_base_node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
