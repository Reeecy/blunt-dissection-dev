from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os

from ament_index_python.packages import get_package_share_directory

def generate_launch_description():

    # Path to PSM URDF (xacro)
    dvrk_model_path = get_package_share_directory('dvrk_model')
    urdf_file = os.path.join(dvrk_model_path, 'urdf', 'dvrk_psm.urdf')

    # Robot state publisher - loads URDF to TF tree
    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': open(urdf_file).read()}]
    )

    # Joint state publisher (not needed if using Gazebo)
    jsp_node = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher'
    )

    # RViz2 with DVRK config
    rviz_config = os.path.join(
        dvrk_model_path,
        'rviz',
        'dvrk_psm.rviz'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config]
    )

    return LaunchDescription([
        rsp_node,
        jsp_node,
        rviz_node
    ])
