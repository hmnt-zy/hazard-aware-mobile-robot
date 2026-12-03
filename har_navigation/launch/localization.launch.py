from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    # 1. Launch Configurations
    use_sim_time = LaunchConfiguration('use_sim_time')
    params_file = LaunchConfiguration('params_file')
    map_file = LaunchConfiguration('map')
    autostart = LaunchConfiguration('autostart')
    use_composition = LaunchConfiguration('use_composition')
    log_level = LaunchConfiguration('log_level')

    # 2. Declare Launch Arguments
    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation (Gazebo) clock if true'
    )

    declare_param_file_cmd = DeclareLaunchArgument(
        'params_file',
        default_value='nav2_params.yaml',
        description='Parameter file name inside har_navigation/config'
    )

    declare_map_file_cmd = DeclareLaunchArgument(
        'map',
        default_value=PathJoinSubstitution([
            FindPackageShare('har_slam'),
            'maps',
            'map1.yaml'
        ]),
        description='Full path to map yaml file to load'
    )

    declare_autostart_cmd = DeclareLaunchArgument(
        'autostart',
        default_value='true',
        description='Automatically startup the nav2 stack'
    )

    declare_use_composition_cmd = DeclareLaunchArgument(
        'use_composition',
        default_value='True',
        description='Use composed bringup if True'
    )

    declare_log_level_cmd = DeclareLaunchArgument(
        'log_level',
        default_value='info',
        description='Log level for nav2_container'
    )

    # 3. Construct parameter path and rewrite types for composition
    params_file_path = PathJoinSubstitution([
        FindPackageShare('har_navigation'),
        'config',
        params_file
    ])

    configured_params = RewrittenYaml(
        source_file=params_file_path,
        root_key='',
        param_rewrites={
            'use_sim_time': use_sim_time,
            'autostart': autostart,
        },
        convert_types=True,
    )

    # 4. Component Container (only runs when use_composition is True)
    nav2_container = Node(
        condition=IfCondition(use_composition),
        name='nav2_container',
        package='rclcpp_components',
        executable='component_container_isolated',
        parameters=[configured_params, {'autostart': autostart}],
        arguments=['--ros-args', '--log-level', log_level],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
        output='screen',
    )

    # 5. Include Nav2 Localization (swap 'localization_launch.py' with
    #    'navigation_launch.py' or 'bringup_launch.py' as needed)
    localization_launch_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('nav2_bringup'),
                'launch',
                'localization_launch.py'
            ])
        ]),
        launch_arguments={
            'map': map_file,
            'params_file': params_file_path,
            'use_sim_time': use_sim_time,
            'autostart': autostart,
            'use_composition': use_composition,
            'container_name': 'nav2_container',
        }.items(),
    )

    # 6. Return LaunchDescription
    return LaunchDescription([
        declare_use_sim_time_cmd,
        declare_param_file_cmd,
        declare_map_file_cmd,
        declare_autostart_cmd,
        declare_use_composition_cmd,
        declare_log_level_cmd,
        nav2_container,
        localization_launch_cmd,
    ])