#!/usr/bin/env python3

"""
Single Drone Flight Control with Waypoints (Time-based + Auto-Land)

This node autonomously:
1. Arms the drone
2. Takes off (PX4 AUTO_TAKEOFF)
3. Climb to 5 meters altitude
4. Switch to OFFBOARD
5. Fly through 4 waypoints (time-based per waypoint)
6. Return to home
7. Land at home and disarm

Designed for PX4 SITL with Gazebo Classic iris:
  make px4_sitl gazebo-classic_iris
"""

import rclpy
from rclpy.node import Node
import numpy as np
from rclpy.clock import Clock
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import VehicleStatus
from px4_msgs.msg import VehicleAttitude
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import VehicleLocalPosition
from geometry_msgs.msg import Vector3
from std_msgs.msg import Bool
import time


class SingleDroneControl(Node):
    """
    ROS2 Node for controlling a single drone to fly a waypoint mission.

    State Machine:
    IDLE -> ARMING -> TAKEOFF -> CLIMBING -> REACHING_TARGET -> MISSION -> LANDING -> (IDLE)
    """

    def __init__(self):
        super().__init__('single_drone_control')
        
        # QoS profile for PX4 communication
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscriptions
        self.status_sub = self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v1',
            self.vehicle_status_callback,
            qos_profile)
        
        self.attitude_sub = self.create_subscription(
            VehicleAttitude,
            '/fmu/out/vehicle_attitude',
            self.attitude_callback,
            qos_profile)
            
        self.local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position',
            self.local_position_callback,
            qos_profile)

        # Publishers
        self.publisher_offboard_mode = self.create_publisher(
            OffboardControlMode, '/fmu/in/offboard_control_mode', qos_profile)
        self.publisher_trajectory = self.create_publisher(
            TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos_profile)
        self.vehicle_command_publisher_ = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10)

        # Timers
        timer_period = 0.02  # 50 Hz control loop
        self.timer = self.create_timer(timer_period, self.control_loop_callback)
        
        state_timer_period = 0.1  # 10 Hz state machine
        self.state_timer = self.create_timer(state_timer_period, self.state_machine_callback)

        # State variables
        self.current_state = "IDLE"
        self.last_state = "IDLE"

        # NED frame: z negative is up
        self.target_altitude = -5.0  # 5 m above ground
        self.altitude_tolerance = 0.2
        self.position_tolerance = 1.0   # for initial target (not critical here)
        
        # Timing
        self.arming_start_time = 0.0
        self.arming_timeout = 10.0
        self.startup_delay = 5.0
        
        # PX4 status
        self.nav_state = VehicleStatus.NAVIGATION_STATE_MAX
        self.arm_state = VehicleStatus.ARMING_STATE_DISARMED
        self.failsafe = False
        self.flight_check = False

        # Offboard bookkeeping
        self.offboard_mode_requested = False  # we sent DO_SET_MODE
        self.offboard_active = False          # nav_state == OFFBOARD
        self.reaching_target_enter_time = 0.0 # when we entered REACHING_TARGET

        # Pose (for logging only now)
        self.current_altitude = 0.0
        self.current_position = Vector3()
        self.takeoff_position = Vector3()
        self.home_position = Vector3()
        self.yaw = 0.0
        
        # Mission / waypoints
        self.mission_waypoints = []           # list of np.array([x,y,z])
        self.current_waypoint_index = 0
        self.current_wp_start_time = 0.0      # when we switched to this waypoint
        self.wp_hold_time = 6.0               # seconds to stay on each waypoint

        # Landing
        self.landing_command_sent = False
        self.landing_start_time = 0.0
        self.landing_repeat_interval = 2.0    # resend land cmd every 2s if needed

        # Misc
        self.counter = 0
        self.start_time = time.time()
        
        self.get_logger().info("Single Drone Control Node Initialized")
        self.get_logger().info(f"Target altitude: {-self.target_altitude} meters above ground")

    # ================== Callbacks ==================

    def vehicle_status_callback(self, msg: VehicleStatus):
        if msg.nav_state != self.nav_state:
            self.get_logger().info(f"Navigation State: {msg.nav_state}")
        if msg.arming_state != self.arm_state:
            self.get_logger().info(f"Arming State: {msg.arming_state}")
        if msg.failsafe != self.failsafe:
            self.get_logger().info(f"Failsafe: {msg.failsafe}")
        if msg.pre_flight_checks_pass != self.flight_check:
            self.get_logger().info(f"Flight Check: {msg.pre_flight_checks_pass}")

        self.nav_state = msg.nav_state
        self.arm_state = msg.arming_state
        self.failsafe = msg.failsafe
        self.flight_check = msg.pre_flight_checks_pass

        # Consider OFFBOARD "active" if nav_state is OFFBOARD
        if self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            if not self.offboard_active:
                self.get_logger().info("OFFBOARD mode active.")
            self.offboard_active = True
        else:
            self.offboard_active = False

    def attitude_callback(self, msg: VehicleAttitude):
        q = msg.q
        # Yaw from quaternion
        self.yaw = float(-(np.arctan2(
            2.0 * (q[3] * q[0] + q[1] * q[2]),
            1.0 - 2.0 * (q[0] * q[0] + q[1] * q[1])
        )))

    def local_position_callback(self, msg: VehicleLocalPosition):
        # NOTE: In your logs this stays at 0,0,0, but we log it anyway
        self.current_position.x = msg.x
        self.current_position.y = msg.y
        self.current_position.z = msg.z
        self.current_altitude = msg.z  # NED z (negative up)

    # ================== PX4 Commands ==================

    def publish_vehicle_command(self, command, param1=0.0, param2=0.0, param7=0.0):
        msg = VehicleCommand()
        msg.timestamp = int(Clock().now().nanoseconds / 1000)
        msg.param1 = param1
        msg.param2 = param2
        msg.param7 = param7
        msg.command = command
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_publisher_.publish(msg)

    def arm(self):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
        self.get_logger().info("Arm command sent")

    def takeoff(self, altitude=5.0):
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF, param1=1.0, param7=altitude)
        self.get_logger().info(f"Takeoff command sent - altitude: {altitude}m")

    def request_offboard_mode(self):
        # DO_SET_MODE: main_mode = 1, sub_mode = 6 (OFFBOARD) for PX4
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
        self.offboard_mode_requested = True
        self.get_logger().info("Requested OFFBOARD mode")

    def land(self):
        """
        Command PX4 to land at current position (AUTO_LAND).
        In SITL this will land vertically where it is.
        """
        # VEHICLE_CMD_NAV_LAND = 21
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND, param1=0.0, param2=0.0, param7=0.0)
        self.get_logger().info("Land command sent (NAV_LAND).")

    # ================== Mission Setup ==================

    def setup_waypoints(self):
        """
        Define mission waypoints relative to home at 5 m altitude.

        Pattern: square 5 x 5 m, then back to home.
        """
        hx = self.home_position.x
        hy = self.home_position.y
        hz = self.target_altitude  # -5.0

        self.mission_waypoints = [
            np.array([hx + 5.0, hy,        hz]),  # WP1: +X
            np.array([hx + 5.0, hy + 5.0, hz]),  # WP2: +X,+Y
            np.array([hx,        hy + 5.0, hz]),  # WP3: +Y
            np.array([hx,        hy,        hz])  # WP4: back to home
        ]
        self.current_waypoint_index = 0
        self.current_wp_start_time = time.time()
        self.get_logger().info("Mission waypoints set (5m square around home).")

    def advance_waypoint(self):
        """Go to next waypoint or finish mission."""
        self.current_waypoint_index += 1
        if self.current_waypoint_index < len(self.mission_waypoints):
            self.current_wp_start_time = time.time()
            self.get_logger().info(
                f"Switching to waypoint {self.current_waypoint_index + 1}/"
                f"{len(self.mission_waypoints)}."
            )
        else:
            # All waypoints done -> go to LANDING instead of HOVERING
            self.current_state = "LANDING"
            self.landing_command_sent = False
            self.landing_start_time = 0.0
            self.get_logger().info("All waypoints completed. Starting landing sequence at home.")

    # ================== State Machine ==================

    def state_machine_callback(self):
        if self.current_state != self.last_state:
            self.get_logger().info(f"State transition: {self.last_state} -> {self.current_state}")
            self.last_state = self.current_state

        # ---- IDLE ----
        if self.current_state == "IDLE":
            now = time.time()
            if self.flight_check and (now - self.start_time) > self.startup_delay:
                self.current_state = "ARMING"
                self.arming_start_time = now
                self.get_logger().info("Flight checks OK, starting arming sequence.")

        # ---- ARMING ----
        elif self.current_state == "ARMING":
            now = time.time()
            if (now - self.arming_start_time) > self.arming_timeout:
                self.current_state = "IDLE"
                self.get_logger().warn("Arming timeout, back to IDLE.")
                return

            if not self.flight_check:
                self.current_state = "IDLE"
                self.get_logger().warn("Flight check failed during arming.")
            elif self.arm_state == VehicleStatus.ARMING_STATE_ARMED and self.counter > 10:
                self.current_state = "TAKEOFF"
                # Record takeoff & home positions
                self.takeoff_position.x = self.current_position.x
                self.takeoff_position.y = self.current_position.y
                self.takeoff_position.z = self.current_position.z
                self.home_position.x = self.takeoff_position.x
                self.home_position.y = self.takeoff_position.y
                self.home_position.z = self.target_altitude
                self.get_logger().info(
                    f"Armed, takeoff position: ({self.takeoff_position.x:.2f}, "
                    f"{self.takeoff_position.y:.2f}, {self.takeoff_position.z:.2f})"
                )
            else:
                if self.counter % 10 == 0:
                    self.arm()

        # ---- TAKEOFF ----
        elif self.current_state == "TAKEOFF":
            if not self.flight_check:
                self.current_state = "IDLE"
                self.get_logger().warn("Flight check failed during TAKEOFF.")
            elif self.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_TAKEOFF:
                self.current_state = "CLIMBING"
                self.get_logger().info("AUTO_TAKEOFF started, climbing.")
            else:
                if self.counter % 10 == 0:
                    self.arm()
                    self.takeoff(5.0)

        # ---- CLIMBING ----
        elif self.current_state == "CLIMBING":
            if (not self.flight_check or 
                self.arm_state != VehicleStatus.ARMING_STATE_ARMED or 
                self.failsafe):
                self.current_state = "IDLE"
                self.get_logger().warn("Safety condition failed during CLIMBING.")
            elif self.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER:
                # We are hovering after PX4 AUTO_TAKEOFF, now we start REACHING_TARGET
                self.current_state = "REACHING_TARGET"
                self.reaching_target_enter_time = time.time()
                self.offboard_mode_requested = False
                self.get_logger().info(
                    "Reached LOITER after takeoff, entering REACHING_TARGET and starting OFFBOARD init."
                )
            else:
                if self.counter % 10 == 0:
                    self.arm()

        # ---- REACHING_TARGET ----
        elif self.current_state == "REACHING_TARGET":
            if (not self.flight_check or 
                self.arm_state != VehicleStatus.ARMING_STATE_ARMED or 
                self.failsafe):
                self.current_state = "IDLE"
                self.get_logger().warn("Safety condition failed in REACHING_TARGET.")
            else:
                now = time.time()
                # After ~0.5 s of streaming setpoints, request OFFBOARD
                if not self.offboard_mode_requested and (now - self.reaching_target_enter_time) > 0.5:
                    self.request_offboard_mode()

                # As soon as OFFBOARD is active, start the waypoint mission
                if self.offboard_active:
                    self.setup_waypoints()
                    self.current_state = "MISSION"
                    self.get_logger().info(
                        f"OFFBOARD active, starting waypoint mission with "
                        f"{len(self.mission_waypoints)} waypoints."
                    )

        # ---- MISSION (waypoints, time-based) ----
        elif self.current_state == "MISSION":
            if (not self.flight_check or 
                self.arm_state != VehicleStatus.ARMING_STATE_ARMED or 
                self.failsafe):
                self.current_state = "IDLE"
                self.get_logger().warn("Safety condition failed during MISSION.")
            else:
                if self.current_waypoint_index >= len(self.mission_waypoints):
                    # Should not happen because advance_waypoint sets LANDING
                    self.current_state = "LANDING"
                    self.get_logger().info("No more waypoints. Switching to LANDING.")
                else:
                    now = time.time()
                    elapsed = now - self.current_wp_start_time
                    if self.counter % 20 == 0:
                        target = self.mission_waypoints[self.current_waypoint_index]
                        self.get_logger().info(
                            f"MISSION: WP {self.current_waypoint_index + 1}/"
                            f"{len(self.mission_waypoints)} "
                            f"(hold {elapsed:.1f}/{self.wp_hold_time:.1f}s), "
                            f"pos=({self.current_position.x:.2f}, "
                            f"{self.current_position.y:.2f}, "
                            f"{self.current_altitude:.2f}), "
                            f"target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})"
                        )
                    if elapsed >= self.wp_hold_time:
                        self.advance_waypoint()

        # ---- LANDING ----
        elif self.current_state == "LANDING":
            # Here we stop OFFBOARD setpoints (control_loop won't run OFFBOARD for LANDING),
            # and just send NAV_LAND commands until disarmed.
            if not self.flight_check or self.failsafe:
                self.current_state = "IDLE"
                self.get_logger().warn("Safety condition failed during LANDING. Going to IDLE.")
            else:
                now = time.time()
                if (not self.landing_command_sent) or (
                    now - self.landing_start_time > self.landing_repeat_interval
                ):
                    self.land()
                    self.landing_command_sent = True
                    self.landing_start_time = now

                # When disarmed, assume landed
                if self.arm_state == VehicleStatus.ARMING_STATE_DISARMED:
                    self.get_logger().info("Landed and disarmed. Mission complete.")
                    self.current_state = "IDLE"

        # Global safety: if disarmed in any active state (except LANDING finishing), go to IDLE
        if (self.arm_state != VehicleStatus.ARMING_STATE_ARMED and 
            self.current_state not in ["IDLE", "ARMING", "LANDING"] and
            self.counter > 20):
            self.current_state = "IDLE"
            self.get_logger().warn("Vehicle disarmed unexpectedly, back to IDLE.")

        self.counter += 1

    # ================== Control Loop ==================

    def control_loop_callback(self):
        """
        Publish OffboardControlMode + TrajectorySetpoint whenever we are in
        REACHING_TARGET or MISSION.

        NOTE: We intentionally do NOT send OFFBOARD setpoints in LANDING,
        so PX4 can take over with AUTO_LAND.
        """
        if self.current_state not in ["REACHING_TARGET", "MISSION"]:
            return

        # Offboard control mode
        offboard_msg = OffboardControlMode()
        offboard_msg.timestamp = int(Clock().now().nanoseconds / 1000)
        offboard_msg.position = True
        offboard_msg.velocity = False
        offboard_msg.acceleration = False
        offboard_msg.attitude = False
        offboard_msg.body_rate = False
        self.publisher_offboard_mode.publish(offboard_msg)

        # Trajectory setpoint
        trajectory_msg = TrajectorySetpoint()
        trajectory_msg.timestamp = int(Clock().now().nanoseconds / 1000)

        if self.current_state == "REACHING_TARGET":
            # Go to home @ target altitude (basically hold)
            trajectory_msg.position[0] = self.home_position.x
            trajectory_msg.position[1] = self.home_position.y
            trajectory_msg.position[2] = self.target_altitude
            trajectory_msg.yaw = self.yaw

        elif self.current_state == "MISSION":
            if self.current_waypoint_index < len(self.mission_waypoints):
                target = self.mission_waypoints[self.current_waypoint_index]
                trajectory_msg.position[0] = float(target[0])
                trajectory_msg.position[1] = float(target[1])
                trajectory_msg.position[2] = float(target[2])
            else:
                # Fallback to home
                trajectory_msg.position[0] = self.home_position.x
                trajectory_msg.position[1] = self.home_position.y
                trajectory_msg.position[2] = self.target_altitude
            trajectory_msg.yaw = self.yaw

        # Mark all unused fields as NaN
        trajectory_msg.velocity[0] = float('nan')
        trajectory_msg.velocity[1] = float('nan')
        trajectory_msg.velocity[2] = float('nan')
        trajectory_msg.acceleration[0] = float('nan')
        trajectory_msg.acceleration[1] = float('nan')
        trajectory_msg.acceleration[2] = float('nan')
        trajectory_msg.yawspeed = float('nan')

        self.publisher_trajectory.publish(trajectory_msg)


def main(args=None):
    rclpy.init(args=args)
    
    print("=" * 60)
    print("Single Drone Flight Control with Waypoints (PX4 OFFBOARD, time-based, auto-land)")
    print("=" * 60)
    print("Sequence:")
    print("  1. Arm the drone")
    print("  2. AUTO_TAKEOFF to 5m")
    print("  3. Switch to OFFBOARD")
    print("  4. Fly 4-waypoint square (time-based)")
    print("  5. Return home")
    print("  6. Land at home and disarm")
    print("=" * 60)
    
    node = SingleDroneControl()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

