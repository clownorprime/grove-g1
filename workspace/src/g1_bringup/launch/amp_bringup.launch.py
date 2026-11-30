"""Run the MuJoCo G1 with the full-body AMP policy."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command, FindExecutable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

SHARE = get_package_share_directory("g1_bringup")
CONTROLLERS = os.path.join(get_package_share_directory("g1_controllers"), "config", "amp_controllers.yaml")
def _simulator():
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(SHARE, "launch", "sim.launch.py")),
        launch_arguments={
            "headless": LaunchConfiguration("headless"),
            "world": LaunchConfiguration("world"),
            "sensors": "false",
            "pin_pelvis": "false",
            "sim_start_delay_s": LaunchConfiguration("sim_start_delay_s"),
            "controllers_overrides": CONTROLLERS,
            "start_control": "false",
        }.items(),
    )

def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="true"),
            DeclareLaunchArgument("world", default_value="navigation"),
            DeclareLaunchArgument("sim_start_delay_s", default_value="2.0"),
            _simulator(),
            Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": ParameterValue(Command([FindExecutable(name="xacro"), " ", os.path.join(get_package_share_directory("g1_description"), "urdf", "g1_lowcmd.urdf.xacro")]), value_type=str)}]),
            Node(package="controller_manager", executable="ros2_control_node", parameters=[CONTROLLERS], remappings=[("~/robot_description", "/robot_description")], output="screen"),
            ExecuteProcess(cmd=["ros2", "run", "controller_manager", "spawner", "joint_state_broadcaster", "imu_sensor_broadcaster", "locomotion_safety_controller", "amp_controller", "--activate-as-group"], output="screen"),
            ExecuteProcess(cmd=["ros2", "run", "controller_manager", "spawner", "locomotion_freeze_controller", "--inactive"], output="screen"),
        ]
    )
