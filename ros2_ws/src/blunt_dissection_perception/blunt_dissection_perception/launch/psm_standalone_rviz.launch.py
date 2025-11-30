from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration
import os


def generate_launch_description():

    dvrk_model = get_package_share_directory('dvrk_model')

    # Select SI PSM1 URDF xacro
    psm1_xacro = os.path.join(
        dvrk_model,
        'urdf',
        'Si',
        'PSM1.urdf.xacro'
    )

    # Use ROS2’s built-in Xacro Command() to generate robot_description
    robot_description = Command(['xacro ', psm1_xacro])

    rsp_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen'
    )

    jsp_node = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        output='screen'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        output='screen'
    )

    return LaunchDescription([
        rsp_node,
        jsp_node,
        rviz_node
    ])
