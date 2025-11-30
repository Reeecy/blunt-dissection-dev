import math
import time
from enum import Enum, auto

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class DissectionState(Enum):
    """High-level blunt dissection finite state machine."""
    IDLE = auto()
    APPROACH = auto()
    PENETRATE = auto()
    DISSECT = auto()
    RETRACT = auto()


class BluntDissectionMotionNode(Node):
    """
    Single-node solution for:
      - Receiving 3D target in robot frame (/blunt_segmentation/target_pose_robot)
      - High-level blunt dissection FSM (approach → penetrate → dissect → retract)
      - Simple PSM-like IK to compute joint targets
      - Publishing /joint_states to move the PSM URDF in RViz
    """

    def __init__(self):
        super().__init__('blunt_dissection_motion_node')

        # --- PSM1 joint names from PSM1 URDF (Si) ---
        self.joint_names = [
            'yaw',          # 0
            'pitch',        # 1
            'pitch_2',      # 2
            'pitch_3',      # 3
            'insertion',    # 4 (prismatic)
            'roll',         # 5
            'wrist_pitch',  # 6
        ]

        n_j = len(self.joint_names)

        # Simple joint limits (rough, only for visualization)
        self.joint_limits = {
            'yaw': (-1.57, 1.57),
            'pitch': (-1.0, 1.0),
            'pitch_2': (-1.0, 1.0),
            'pitch_3': (-1.0, 1.0),
            'insertion': (0.05, 0.25),  # meters
            'roll': (-3.14, 3.14),
            'wrist_pitch': (-1.0, 1.0),
        }

        # "Home" configuration (safe pose) – SAME ORDER as joint_names
        self.home_joints = [
            0.0,    # yaw
            -0.3,   # pitch slight down
            -0.1,   # pitch_2
            0.2,    # pitch_3
            0.10,   # insertion
            0.0,    # roll
            0.0,    # wrist_pitch
        ]

        # Current & target joint vectors
        self.current_joints = self.home_joints.copy()
        self.target_joints = self.home_joints.copy()

        # --- Dissection parameters ---
        self.approach_offset = 0.02          # m above target before penetrate
        self.penetration_depth = 0.01        # m below target for penetration
        self.dissect_cycles = 3              # how many oscillation cycles
        self.dissect_cycle_duration = 2.0    # seconds per cycle
        self.dissect_amp_pitch = math.radians(5.0)   # +/- degrees (wrist_pitch)
        self.dissect_amp_roll = math.radians(3.0)    # +/- degrees (roll)
        self.approach_time = 1.5             # seconds
        self.retract_time = 1.5              # seconds
        self.max_joint_step = math.radians(2.0)  # max rad / control step

        # For DISSECT state
        self.dissect_start_time = None
        self.dissect_base_joints = None

        # FSM
        self.state = DissectionState.IDLE
        self.last_state_change = self.get_clock().now()
        self.current_target_pose = None  # PoseStamped in robot_base_link

        # Publishers
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.state_pub = self.create_publisher(String, '/blunt_dissection/state', 10)
        self.cmd_pose_pub = self.create_publisher(
            PoseStamped,
            '/blunt_psm/command_pose',
            10
        )  # optional debug

        # Subscribers
        self.target_sub = self.create_subscription(
            PoseStamped,
            '/blunt_segmentation/target_pose_robot',
            self.target_callback,
            10
        )

        # Control loop timer (50 Hz)
        self.timer = self.create_timer(0.02, self.control_loop)

        self.start_time = time.time()

        self.get_logger().info("BluntDissectionMotionNode started.")

    # ------------------------------------------------------------------
    # Helper: FSM transitions
    # ------------------------------------------------------------------
    def set_state(self, new_state: DissectionState):
        if new_state == self.state:
            return
        self.state = new_state
        self.last_state_change = self.get_clock().now()
        msg = String()
        msg.data = self.state.name
        self.state_pub.publish(msg)
        self.get_logger().info(f"[FSM] State → {self.state.name}")

        # state entry actions
        if self.state == DissectionState.DISSECT:
            self.dissect_start_time = time.time()
            self.dissect_base_joints = self.current_joints.copy()

    def elapsed_in_state(self) -> float:
        return (self.get_clock().now() - self.last_state_change).nanoseconds / 1e9

    # ------------------------------------------------------------------
    # Target callback
    # ------------------------------------------------------------------
    def target_callback(self, msg: PoseStamped):
        """
        Receive new target in robot_base_link frame.
        We only actively accept new targets when IDLE.
        """
        if self.state != DissectionState.IDLE:
            # Could enqueue here if you want queue of targets
            return

        self.current_target_pose = msg
        self.get_logger().info(
            f"New target: X={msg.pose.position.x:.3f}, "
            f"Y={msg.pose.position.y:.3f}, Z={msg.pose.position.z:.3f}"
        )
        self.set_state(DissectionState.APPROACH)

    # ------------------------------------------------------------------
    # Main control loop
    # ------------------------------------------------------------------
    def control_loop(self):
        # Always publish current joints, even if IDLE, so RViz robot is stable
        self.publish_joint_state()

        if self.state == DissectionState.IDLE:
            # Slowly move back to home if not already there
            self.target_joints = self.home_joints.copy()
            self.step_joints_towards(self.target_joints)
            return

        # Safety: if we lost the target while in active phases, go back to IDLE
        if self.current_target_pose is None:
            self.set_state(DissectionState.IDLE)
            return

        if self.state == DissectionState.APPROACH:
            self.do_approach()

        elif self.state == DissectionState.PENETRATE:
            self.do_penetrate()

        elif self.state == DissectionState.DISSECT:
            self.do_dissect()

        elif self.state == DissectionState.RETRACT:
            self.do_retract()

    # ------------------------------------------------------------------
    # State implementations
    # ------------------------------------------------------------------
    def do_approach(self):
        """
        Move to a pose above the target (safe approach height).
        """
        tgt = self.current_target_pose
        tx = tgt.pose.position.x
        ty = tgt.pose.position.y
        tz = tgt.pose.position.z + self.approach_offset

        desired = self.ik_from_target(tx, ty, tz)
        self.target_joints = desired
        self.step_joints_towards(desired)

        # Debug commanded pose
        self.publish_cmd_pose(tx, ty, tz)

        if self.elapsed_in_state() > self.approach_time:
            self.set_state(DissectionState.PENETRATE)

    def do_penetrate(self):
        """
        Move "into" the tissue by going slightly below the target Z.
        """
        tgt = self.current_target_pose
        tx = tgt.pose.position.x
        ty = tgt.pose.position.y
        tz = tgt.pose.position.z - self.penetration_depth

        desired = self.ik_from_target(tx, ty, tz)
        self.target_joints = desired
        self.step_joints_towards(desired)

        self.publish_cmd_pose(tx, ty, tz)

        if self.elapsed_in_state() > self.approach_time:
            self.set_state(DissectionState.DISSECT)

    def do_dissect(self):
        """
        Blunt dissection pattern: small oscillations around base configuration.
        We add oscillations on roll + wrist_pitch in addition to holding the tool at target depth.
        """
        if self.dissect_base_joints is None:
            # fallback
            self.dissect_base_joints = self.current_joints.copy()

        base = self.dissect_base_joints

        # Time since DISSECT started
        t = time.time() - self.dissect_start_time
        total_duration = self.dissect_cycles * self.dissect_cycle_duration

        # Normalized phase [0..1] for each cycle
        phase = (t % self.dissect_cycle_duration) / self.dissect_cycle_duration
        omega = 2.0 * math.pi * phase

        # Oscillations
        pitch_offset = self.dissect_amp_pitch * math.sin(omega)
        roll_offset = self.dissect_amp_roll * math.sin(2.0 * omega)

        # Start from base joints and add offsets
        desired = base.copy()
        # indexes:
        #   5 = roll
        #   6 = wrist_pitch
        desired[6] = self.clamp('wrist_pitch', base[6] + pitch_offset)
        desired[5] = self.clamp('roll', base[5] + roll_offset)

        # target joints
        self.target_joints = desired
        self.step_joints_towards(desired)

        # Use last known target for debug pose
        tgt = self.current_target_pose
        if tgt is not None:
            self.publish_cmd_pose(
                tgt.pose.position.x,
                tgt.pose.position.y,
                tgt.pose.position.z - self.penetration_depth
            )

        if t > total_duration:
            self.set_state(DissectionState.RETRACT)

    def do_retract(self):
        """
        Move back to a safe approach height above the same target,
        then transition back to IDLE.
        """
        tgt = self.current_target_pose
        tx = tgt.pose.position.x
        ty = tgt.pose.position.y
        tz = tgt.pose.position.z + self.approach_offset

        desired = self.ik_from_target(tx, ty, tz)
        self.target_joints = desired
        self.step_joints_towards(desired)

        self.publish_cmd_pose(tx, ty, tz)

        if self.elapsed_in_state() > self.retract_time:
            # One full cycle done; clear target and go back to IDLE
            self.current_target_pose = None
            self.set_state(DissectionState.IDLE)

    # ------------------------------------------------------------------
    # IK + joint stepping helpers
    # ------------------------------------------------------------------
    def ik_from_target(self, x: float, y: float, z: float):
        """
        Very simplified PSM-like IK in robot_base_link:
          - yaw       ~ atan2(y, x)
          - pitch     ~ -atan2(z, sqrt(x^2 + y^2))
          - insertion ~ clamped z (distance proxy)
        pitch_2 and pitch_3 just loosely follow pitch.
        This is ONLY for RViz visualization, not clinical use.
        """
        eps = 1e-6
        r_xy = math.sqrt(x * x + y * y) + eps

        yaw = math.atan2(y, x)
        pitch = -math.atan2(z, r_xy)

        # use z as "distance" proxy; clamp to safe [min,max]
        ins_min, ins_max = self.joint_limits['insertion']
        insertion = max(ins_min, min(ins_max, z))

        desired = self.current_joints.copy()
        desired[0] = self.clamp('yaw', yaw)
        desired[1] = self.clamp('pitch', pitch)
        desired[2] = self.clamp('pitch_2', pitch * 0.7)
        desired[3] = self.clamp('pitch_3', pitch * 0.3)
        desired[4] = insertion  # already clamped by min/max above

        # wrists (roll, wrist_pitch) maradnak a current_joints értékein,
        # csak DISSECT állapotban mozgatjuk őket
        return desired

    def clamp(self, joint_name: str, value: float) -> float:
        low, high = self.joint_limits[joint_name]
        return max(low, min(high, value))

    def step_joints_towards(self, target):
        """
        Move current_joints towards target with limited step per control cycle.
        """
        new_joints = []
        for idx, (cj, tj) in enumerate(zip(self.current_joints, target)):
            diff = tj - cj
            # limit step
            if abs(diff) > self.max_joint_step:
                step = self.max_joint_step if diff > 0 else -self.max_joint_step
                nj = cj + step
            else:
                nj = tj
            # clamp each joint individually if limit is defined
            jname = self.joint_names[idx]
            if jname in self.joint_limits:
                nj = self.clamp(jname, nj)
            new_joints.append(nj)

        self.current_joints = new_joints

    # ------------------------------------------------------------------
    # Publishing helpers
    # ------------------------------------------------------------------
    def publish_joint_state(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.joint_names
        js.position = self.current_joints
        self.joint_pub.publish(js)

    def publish_cmd_pose(self, x: float, y: float, z: float):
        """
        Optional debug topic to see commanded Cartesian pose.
        """
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'robot_base_link'
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        msg.pose.orientation.w = 1.0
        self.cmd_pose_pub.publish(msg)


def main():
    rclpy.init()
    node = BluntDissectionMotionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
