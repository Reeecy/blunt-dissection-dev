import rclpy
from rclpy.node import Node

from tf2_ros import Buffer, TransformListener, TransformException

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
from cv_bridge import CvBridge

import numpy as np
import cv2


class Blunt3DTargetNode(Node):
    """
    Node that:
      - receives segmentation mask (mono8)
      - receives depth image
      - receives camera intrinsics
      - extracts dissection region centroid
      - converts to 3D point
      - publishes PoseStamped in camera frame
    """

    def __init__(self):
        super().__init__('blunt_3d_target_node')

        self.bridge = CvBridge()

        # Camera intrinsics
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        # Subscribers
        self.mask_sub = self.create_subscription(
            Image,
            '/blunt_segmentation/mask',
            self.mask_callback,
            10
        )

        self.depth_sub = self.create_subscription(
            Image,
            '/camera/aligned_depth_to_color/image_raw',
            self.depth_callback,
            10
        )

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',
            self.info_callback,
            10
        )

        # Publisher in camera frame
        self.target_pub = self.create_publisher(
            PoseStamped,
            '/blunt_segmentation/target_pose',
            10
        )

        # --------------------------
        # TF2 BUFFER + LISTENER
        # --------------------------
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publisher in robot frame
        self.robot_target_pub = self.create_publisher(
            PoseStamped,
            '/blunt_segmentation/target_pose_robot',
            10
        )

        # Internal state
        self.last_mask = None
        self.last_depth = None

        # Timer at 10 Hz
        self.timer = self.create_timer(0.1, self.process)


    def info_callback(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        # Only need once
        self.info_sub.destroy()

    def mask_callback(self, msg: Image):
        self.last_mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')

    def depth_callback(self, msg: Image):
        # Depth can be 16UC1 or 32FC1
        if msg.encoding == '16UC1':
            depth = self.bridge.imgmsg_to_cv2(msg, 'passthrough').astype(np.float32)
        else:
            depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
        self.last_depth = depth

    def process(self):
        if self.last_mask is None or self.last_depth is None:
            return
        if self.fx is None:
            return

        mask = self.last_mask
        depth = self.last_depth

        # class 2 = dissection region
        ys, xs = np.where(mask == 2)

        if len(xs) < 10:
            self.get_logger().warn("Dissection region too small or not found")
            return

        # centroid
        u = int(np.mean(xs))
        v = int(np.mean(ys))

        d = depth[v, u]
        if d <= 0:
            self.get_logger().warn("Invalid depth at target")
            return

        # Convert depth meters or mm → meters
        if d > 20:  # probably mm
            d = d / 1000.0

        # pinhole projection → camera frame
        X = (u - self.cx) * d / self.fx
        Y = (v - self.cy) * d / self.fy
        Z = d

        # Publish PoseStamped in camera frame
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_color_optical_frame'

        msg.pose.position.x = float(X)
        msg.pose.position.y = float(Y)
        msg.pose.position.z = float(Z)

        msg.pose.orientation.w = 1.0  # no rotation yet

        self.target_pub.publish(msg)

        self.get_logger().info(
            f"3D target: X={X:.3f}, Y={Y:.3f}, Z={Z:.3f}"
        )

        # Now transform to robot_base_link frame
        try:
            target_robot = self.tf_buffer.transform(
                msg,
                'robot_base_link',
                timeout=rclpy.duration.Duration(seconds=0.2)
            )

            self.robot_target_pub.publish(target_robot)

            self.get_logger().info(
                f"[ROBOT FRAME] X={target_robot.pose.position.x:.3f}, "
                f"Y={target_robot.pose.position.y:.3f}, "
                f"Z={target_robot.pose.position.z:.3f}"
            )

        except TransformException as ex:
            self.get_logger().warn(f"TF transform failed: {ex}")


def main():
    rclpy.init()
    node = Blunt3DTargetNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
