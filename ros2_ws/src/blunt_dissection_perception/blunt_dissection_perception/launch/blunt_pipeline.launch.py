from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration


def generate_launch_description():

    # --- TF: camera -> robot ---
    static_tf_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_to_robot_tf',
        arguments=[
            '0.20', '0.00', '0.30',      # translation
            '0', '0', '0', '1',          # quaternion
            'robot_base_link',           # parent
            'camera_color_optical_frame' # child
        ]
    )

    # --- RealSense ---
    align_depth = DeclareLaunchArgument(
        'align_depth',
        default_value='true',
        description='Align depth to RGB frame'
    )

    realsense_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='realsense2_camera',
        output='screen',
        parameters=[{
            'align_depth': LaunchConfiguration('align_depth'),
            'enable_sync': True,
            'initial_reset': True,
        }],
    )

    # --- U-Net segmentation ---
    unet_node = Node(
        package='blunt_dissection_perception',
        executable='rgbd_unet_node',
        name='rgbd_unet_node',
        output='screen'
    )

    # --- 3D target extraction ---
    target_node = Node(
        package='blunt_dissection_perception',
        executable='blunt_3d_target_node',
        name='blunt_3d_target_node',
        output='screen'
    )

    # --- RViz marker for target visualization ---
    marker_node = Node(
        package='blunt_dissection_perception',
        executable='target_marker_node',
        name='target_marker_node',
        output='screen'
    )

    # --- FINAL Autonomy Node (FSM + IK + motion) ---
    motion_node = Node(
        package='blunt_dissection_perception',
        executable='blunt_dissection_motion_node',
        name='blunt_dissection_motion_node',
        output='screen'
    )


    return LaunchDescription([
        align_depth,
        realsense_node,
        unet_node,
        target_node,
        marker_node,
        static_tf_node,
        motion_node
    ])
