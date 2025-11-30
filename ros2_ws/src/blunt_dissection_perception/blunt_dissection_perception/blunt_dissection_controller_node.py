import math
from enum import Enum, auto

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


class DissectionState(Enum):
    WAIT_TARGET = auto()
    REACH_IN = auto()
    PENETRATE = auto()
    SPREAD = auto()
    RETRACT = auto()


class BluntDissectionController(Node):
    """
    High-level blunt dissection controller.

    Finite State Machine inspired by:
      - Elek et al.: find target → approach → penetrate → open → retract loop
      - Smith et al.: Reach-in / Resect / Retract structure

    CURRENTLY:
      - Only publishes a "virtual" commanded pose for visualization / future robot bridge.
    """

    def __init__(self):
        super().__init__('blunt_dissection_controller')

        # Parameters (később átírhatod param serverrel)
        self.approach_offset = 0.02      # [m] mennyivel a célpont fölé álljunk rá (Z irányban)
        self.penetration_depth = 0.01    # [m] mennyit menjünk be a szövet közé
        self.spread_amplitude = 0.005    # [m] oldalirányú "nyitó" mozgás
        self.spread_cycles = 3           # hányszor hintázzunk
        self.motion_duration = 1.5       # [s] mennyi idő alatt érjük el az új pozíciót (csak lerajzolt timing)

        # Bemenet: 3D target a robot frame-ben
        self.target_sub = self.create_subscription(
            PoseStamped,
            '/blunt_segmentation/target_pose_robot',
            self.target_callback,
            10
        )

        # Kimenet: "virtuális PSM" parancspozíció
        self.cmd_pub = self.create_publisher(
            PoseStamped,
            '/blunt_psm/command_pose',
            10
        )

        # Debug / state vizualizáció (rqt, ros2 topic echo)
        self.state_pub = self.create_publisher(
            String,
            '/blunt_dissection/state',
            10
        )

        # FSM belső állapot
        self.state = DissectionState.WAIT_TARGET
        self.last_state_change = self.get_clock().now()
        self.current_target = None

        # spread belső számláló
        self.spread_step = 0

        # Timer – 20 Hz
        self.timer = self.create_timer(0.05, self.update)

        self.get_logger().info("BluntDissectionController node started.")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def target_callback(self, msg: PoseStamped):
        """
        Új target érkezett a /blunt_segmentation/target_pose_robot-ról.
        Csak akkor vesszük figyelembe, ha épp várunk targetre.
        """
        if self.state != DissectionState.WAIT_TARGET:
            # ha nagyon fancy akarsz lenni, elmentheted queue-ba is
            return

        self.current_target = msg
        self.to_state(DissectionState.REACH_IN)
        self.get_logger().info(
            f"New target received: "
            f"X={msg.pose.position.x:.3f}, "
            f"Y={msg.pose.position.y:.3f}, "
            f"Z={msg.pose.position.z:.3f}"
        )

    # ------------------------------------------------------------------
    # FSM helper
    # ------------------------------------------------------------------
    def to_state(self, new_state: DissectionState):
        self.state = new_state
        self.last_state_change = self.get_clock().now()
        s = String()
        s.data = self.state.name
        self.state_pub.publish(s)
        self.get_logger().info(f"STATE → {self.state.name}")

    def elapsed(self) -> float:
        return (self.get_clock().now() - self.last_state_change).nanoseconds / 1e9

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def update(self):
        if self.current_target is None and self.state != DissectionState.WAIT_TARGET:
            # safety reset
            self.to_state(DissectionState.WAIT_TARGET)

        if self.state == DissectionState.WAIT_TARGET:
            # semmi – várunk targetre
            return

        if self.state == DissectionState.REACH_IN:
            self.do_reach_in()

        elif self.state == DissectionState.PENETRATE:
            self.do_penetrate()

        elif self.state == DissectionState.SPREAD:
            self.do_spread()

        elif self.state == DissectionState.RETRACT:
            self.do_retract()

    # ------------------------------------------------------------------
    # State implementations
    # ------------------------------------------------------------------
    def do_reach_in(self):
        """
        Robot rááll a célpont FÖLÉ, kicsit felette megáll (approach).
        """
        if self.current_target is None:
            self.to_state(DissectionState.WAIT_TARGET)
            return

        tgt = self.current_target

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = tgt.header.frame_id  # robot_base_link

        pose.pose.position.x = tgt.pose.position.x
        pose.pose.position.y = tgt.pose.position.y
        pose.pose.position.z = tgt.pose.position.z + self.approach_offset

        # egyszerű orientáció: identity (később alignolhatod normálvektorral)
        pose.pose.orientation.w = 1.0

        self.cmd_pub.publish(pose)

        if self.elapsed() > self.motion_duration:
            self.to_state(DissectionState.PENETRATE)

    def do_penetrate(self):
        """
        Behúzzuk az eszközt a szövetek közé: approach Z-ből megyünk a target Z alá kicsit.
        """
        tgt = self.current_target
        if tgt is None:
            self.to_state(DissectionState.WAIT_TARGET)
            return

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = tgt.header.frame_id

        pose.pose.position.x = tgt.pose.position.x
        pose.pose.position.y = tgt.pose.position.y
        pose.pose.position.z = tgt.pose.position.z - self.penetration_depth

        pose.pose.orientation.w = 1.0
        self.cmd_pub.publish(pose)

        if self.elapsed() > self.motion_duration:
            # init spread
            self.spread_step = 0
            self.to_state(DissectionState.SPREAD)

    def do_spread(self):
        """
        Oldalirányú "nyitó" mozgás – imitáljuk, hogy a disszektor szétnyitja a két réteget.
        Egyszerű sinus/hintázás X irányban.
        """
        tgt = self.current_target
        if tgt is None:
            self.to_state(DissectionState.WAIT_TARGET)
            return

        t = self.elapsed()
        # egyszerű periódus: 0..motion_duration → -amp..+amp
        phase = (t / self.motion_duration) * math.pi
        offset_x = self.spread_amplitude * math.sin(phase)

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = tgt.header.frame_id

        pose.pose.position.x = tgt.pose.position.x + offset_x
        pose.pose.position.y = tgt.pose.position.y
        pose.pose.position.z = tgt.pose.position.z - self.penetration_depth

        pose.pose.orientation.w = 1.0
        self.cmd_pub.publish(pose)

        if t > self.motion_duration:
            self.spread_step += 1
            self.last_state_change = self.get_clock().now()  # új ciklus
            if self.spread_step >= self.spread_cycles:
                self.to_state(DissectionState.RETRACT)

    def do_retract(self):
        """
        Eszköz visszahúzása biztonságos "home" pozícióba a célpont fölé.
        """
        tgt = self.current_target
        if tgt is None:
            self.to_state(DissectionState.WAIT_TARGET)
            return

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = tgt.header.frame_id

        pose.pose.position.x = tgt.pose.position.x
        pose.pose.position.y = tgt.pose.position.y
        pose.pose.position.z = tgt.pose.position.z + self.approach_offset

        pose.pose.orientation.w = 1.0
        self.cmd_pub.publish(pose)

        if self.elapsed() > self.motion_duration:
            # Egy iteráció kész – itt döntheted el, hogy:
            #  - új targetet kérsz (vision loop), vagy
            #  - ugyanazon a régión még egyszer futsz
            self.current_target = None
            self.to_state(DissectionState.WAIT_TARGET)


def main():
    rclpy.init()
    node = BluntDissectionController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
