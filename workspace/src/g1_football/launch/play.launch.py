"""Simulation-only soccer: prepare randomized scene in C++, then start a single control chain."""
import os
import shutil
import tempfile
from pathlib import Path
from ament_index_python.packages import get_package_share_directory, get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, EmitEvent, TimerAction
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _setup(context):
    if os.environ.get("ROS_DOMAIN_ID") != "1" or os.environ.get("RMW_IMPLEMENTATION") != "rmw_fastrtps_cpp":
        raise RuntimeError("Use the same DDS environment as g1_bringup: ROS_DOMAIN_ID=1 and RMW_IMPLEMENTATION=rmw_fastrtps_cpp")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            command = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if command and os.path.basename(os.fsdecode(command[0])) in ("unitree_mujoco", "ros2_control_node"):
            raise RuntimeError(
                f"An existing simulator/controller manager is running (PID {proc.name}). "
                "Stop that launch before starting football; both would share the Unitree DDS command channels."
            )
    share = get_package_share_directory("g1_football")
    run = tempfile.mkdtemp(prefix="g1_football_")
    config = LaunchConfiguration("controllers_file").perform(context)
    prepare = ExecuteProcess(cmd=[os.path.join(get_package_prefix("g1_football"), "lib", "g1_football", "spawn_ball"), run, LaunchConfiguration("model_xml"), share, LaunchConfiguration("seed"), config], output="screen")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = "/opt/unitree_robotics/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["GROVE_G1_SENSOR_CONFIG"] = os.path.join(run, "sensors.yaml")
    env["GROVE_G1_CAMERAS"] = ""
    gui = LaunchConfiguration("headless").perform(context).lower() not in ("true", "1")
    simulator = ExecuteProcess(cmd=[LaunchConfiguration("simulator"), "-r", "g1", "-s", os.path.join(run, "scene.xml")], env=env, output="screen")
    if not gui:
        # A separate X server owned by this launch; do not collide with bringup's :133.
        env["DISPLAY"] = ":" + str(200 + os.getpid() % 30000)
        simulator = ExecuteProcess(cmd=[LaunchConfiguration("simulator"), "-r", "g1", "-s", os.path.join(run, "scene.xml")], env=env, output="screen")
        display = ExecuteProcess(cmd=["Xvfb", env["DISPLAY"], "-screen", "0", "1280x1024x24", "-nolisten", "tcp"], output="log")
    control = Node(package="controller_manager", executable="ros2_control_node", parameters=[config], remappings=[("~/robot_description", "/robot_description")], output="screen")
    description = Command([FindExecutable(name="xacro"), " ", os.path.join(get_package_share_directory("g1_description"), "urdf", "g1_lowcmd.urdf.xacro")])
    robot = Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[{"robot_description": ParameterValue(description, value_type=str)}], output="log")
    truth = Node(package="g1_football", executable="soccer_truth", parameters=[{"socket_path": os.path.join(run, "truth.sock")}], output="screen")
    freeze = Node(package="controller_manager", executable="spawner", arguments=["locomotion_freeze_controller", "kick_controller", "--inactive", "--controller-manager-timeout", "30"], output="screen")
    group = Node(package="controller_manager", executable="spawner", arguments=["joint_state_broadcaster", "imu_sensor_broadcaster", "locomotion_safety_controller", "amp_controller", "--activate-as-group", "--controller-manager-timeout", "30"], output="screen")
    def after_prepare(event, _context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason="C++ scene preparation failed"))]
        actions = [truth, robot, control, freeze, Node(package="g1_football", executable="football_approach", parameters=[{"rotation_weight_m_per_rad": ParameterValue(LaunchConfiguration("rotation_weight"), value_type=float), "translation_weight": ParameterValue(LaunchConfiguration("translation_weight"), value_type=float)}], output="screen")]
        if not gui:
            actions.append(display)
        actions.append(TimerAction(period=1.0, actions=[simulator]))
        return actions
    def after_freeze(event, _context):
        return [group] if event.returncode == 0 else [EmitEvent(event=Shutdown(reason="Failed to preload freeze controller"))]
    handlers = [RegisterEventHandler(OnProcessExit(target_action=prepare, on_exit=after_prepare)), RegisterEventHandler(OnProcessExit(target_action=freeze, on_exit=after_freeze))]
    for critical in (simulator, control, truth):
        handlers.append(RegisterEventHandler(OnProcessExit(target_action=critical, on_exit=[EmitEvent(event=Shutdown(reason="Soccer simulation process exited"))])))
    handlers.append(RegisterEventHandler(OnProcessExit(target_action=group, on_exit=lambda event, ctx: [] if event.returncode == 0 else [EmitEvent(event=Shutdown(reason="Soccer controllers failed to activate"))])))
    handlers.append(RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=lambda ctx: shutil.rmtree(run, ignore_errors=True) or [])])))
    return [*handlers, prepare]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("headless", default_value="true"),
        DeclareLaunchArgument("rotation_weight", default_value="1.0"),
        DeclareLaunchArgument("translation_weight", default_value="0.5"),
        DeclareLaunchArgument("controllers_file", default_value=os.path.join(get_package_share_directory("g1_football"), "config", "controllers.yaml")),
        DeclareLaunchArgument("seed", default_value="-1", description="Negative: fresh random ball; nonnegative: reproducible seed"),
        DeclareLaunchArgument("model_xml", default_value="/opt/unitree_robotics/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"),
        DeclareLaunchArgument("simulator", default_value="/opt/unitree_robotics/unitree_mujoco/simulate/build/unitree_mujoco"),
        OpaqueFunction(function=_setup),
    ])
