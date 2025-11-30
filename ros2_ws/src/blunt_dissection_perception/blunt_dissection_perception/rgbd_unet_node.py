import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge

import torch

from .model_unet import load_unet_model, get_default_model_path
from .utils_image import build_rgbd_tensor, logits_to_mask, colorize_mask


class RGBDUnetNode(Node):
    def __init__(self):
        super().__init__('rgbd_unet_node')

        self.declare_parameter('rgb_topic', '/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('model_path', '')
        self.declare_parameter('use_gpu', True)

        rgb_topic = self.get_parameter('rgb_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        model_path_param = self.get_parameter('model_path').value
        use_gpu = self.get_parameter('use_gpu').value

        if use_gpu and torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.get_logger().info('Using CUDA')
        else:
            self.device = torch.device('cpu')
            self.get_logger().warn('Using CPU')

        model_path = model_path_param if model_path_param else get_default_model_path()
        self.get_logger().info(f'Loading model from: {model_path}')

        self.model = load_unet_model(model_path, self.device, 4)
        self.bridge = CvBridge()

        self.last_rgb = None
        self.last_depth = None
        self.last_header = None

        self.rgb_sub = self.create_subscription(Image, rgb_topic, self.rgb_cb, 10)
        self.depth_sub = self.create_subscription(Image, depth_topic, self.depth_cb, 10)

        self.mask_pub = self.create_publisher(Image, '/blunt_segmentation/mask', 10)
        self.overlay_pub = self.create_publisher(Image, '/blunt_segmentation/overlay', 10)

        self.timer = self.create_timer(0.1, self.inference_cb)

    def rgb_cb(self, msg):
        self.last_rgb = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        self.last_header = msg.header

    def depth_cb(self, msg):
        if msg.encoding == '16UC1':
            self.last_depth = self.bridge.imgmsg_to_cv2(msg)
        else:
            self.last_depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')

    def inference_cb(self):
        if self.last_rgb is None or self.last_depth is None:
            return

        x = build_rgbd_tensor(self.last_rgb, self.last_depth, self.device)

        with torch.no_grad():
            logits = self.model(x)

        mask = logits_to_mask(logits)
        overlay = colorize_mask(mask)
        overlay_bgr = overlay[:, :, ::-1]

        # publish mask
        m = self.bridge.cv2_to_imgmsg(mask, 'mono8')
        m.header = self.last_header
        self.mask_pub.publish(m)

        # publish overlay
        o = self.bridge.cv2_to_imgmsg(overlay_bgr, 'bgr8')
        o.header = self.last_header
        self.overlay_pub.publish(o)


def main():
    rclpy.init()
    node = RGBDUnetNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
