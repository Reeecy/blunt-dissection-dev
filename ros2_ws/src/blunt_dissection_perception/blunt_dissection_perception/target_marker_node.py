import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker


class TargetMarkerNode(Node):
    """
    RViz marker publisher for 3D target point.
    Subscribes to /blunt_segmentation/target_pose_robot
    Publishes a sphere marker at the target location.
    """

    def __init__(self):
        super().__init__('target_marker_node')

        self.target_sub = self.create_subscription(
            PoseStamped,
            '/blunt_segmentation/target_pose_robot',
            self.target_callback,
            10
        )

        self.marker_pub = self.create_publisher(
            Marker,
            '/blunt_segmentation/target_marker',
            10
        )

        self.get_logger().info("Target Marker Node started.")

    def target_callback(self, msg: PoseStamped):
        marker = Marker()
        marker.header = msg.header
        marker.ns = "target_point"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        # Position from pose
        marker.pose = msg.pose

        # Sphere size
        marker.scale.x = 0.01  # 1 cm radius
        marker.scale.y = 0.01
        marker.scale.z = 0.01

        # Color (red)
        marker.color.r = 1.0
        marker.color.g = 0.1
        marker.color.b = 0.1
        marker.color.a = 1.0

        marker.lifetime.sec = 0  # forever

        self.marker_pub.publish(marker)

        self.get_logger().info(
            f"Published marker at X={msg.pose.position.x:.3f}, "
            f"Y={msg.pose.position.y:.3f}, "
            f"Z={msg.pose.position.z:.3f}"
        )


def main():
    rclpy.init()
    node = TargetMarkerNode()
    rclpy.spin(node)
    rclpy.shutdown()
