from setuptools import setup, find_packages

package_name = 'blunt_dissection_perception'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', [
            'blunt_dissection_perception/models/best_unet_rgbd.pth'
        ]),
        ('share/' + package_name + '/launch', [
            'blunt_dissection_perception/launch/blunt_pipeline.launch.py',
                'blunt_dissection_perception/launch/psm_standalone_rviz.launch.py',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='you@example.com',
    description='RGBD U-Net inference node for blunt dissection segmentation',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'rgbd_unet_node = blunt_dissection_perception.rgbd_unet_node:main',
            'blunt_3d_target_node = blunt_dissection_perception.blunt_3d_target_node:main',
            'target_marker_node = blunt_dissection_perception.target_marker_node:main',
            'blunt_dissection_controller_node = blunt_dissection_perception.blunt_dissection_controller_node:main',
            'blunt_dissection_motion_node = blunt_dissection_perception.blunt_dissection_motion_node:main',
        ],
    },
)
