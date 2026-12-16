import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2


# ==========================================
# Configuration
# ==========================================

IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128

DISPLAY_SCALE = 5  # 128 * 5 = 640 pixels

IMAGE_TOPIC = '/camera/camera/color/image_raw'


# ==========================================
# Image preprocessing
# ==========================================

def preprocess_frame(frame_bgr, width, height):

    h, w = frame_bgr.shape[:2]

    # Center crop to square
    side = min(h, w)

    x0 = (w - side) // 2
    y0 = (h - side) // 2

    frame = frame_bgr[y0:y0 + side, x0:x0 + side]

    # Resize to target resolution
    frame = cv2.resize(
        frame,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    return frame


# ==========================================
# ROS 2 Node
# ==========================================

class RGBViewer(Node):

    def __init__(self):

        super().__init__('rgb_viewer')

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            IMAGE_TOPIC,
            self.image_callback,
            qos_profile_sensor_data
        )

        self.window_name = 'RealSense D455 RGB'

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_AUTOSIZE
        )

        self.get_logger().info('RGB Viewer started')

    def image_callback(self, msg):

        # ROS Image -> OpenCV BGR
        frame_bgr = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )

        # Center crop + resize to 128x128
        frame = preprocess_frame(
            frame_bgr,
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

        # Enlarge image only for visualization
        display_frame = cv2.resize(
            frame,
            (
                IMAGE_WIDTH * DISPLAY_SCALE,
                IMAGE_HEIGHT * DISPLAY_SCALE
            ),
            interpolation=cv2.INTER_NEAREST
        )

        # Display image
        cv2.imshow(self.window_name, display_frame)

        # Press Q to quit
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            self.get_logger().info('Closing RGB Viewer')
            raise KeyboardInterrupt


# ==========================================
# Main
# ==========================================

def main():

    rclpy.init()

    node = RGBViewer()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
