Dataset “philos_2020_11_06_stationary_passed_by_launch”

MIT Sea Grant Marine Autonomy Dataset Project

1. Overview This dataset was collected on 2020/11/06 on the vessel R/V Philos in the
sailing basin of the Charles River, Boston, MA. Skies were clear. Philos is at rest and is
passed by a small launch. Duration of the dataset is approximately 00:01:40 (epoch
1604682358 to 1604682459.)

2.  Highlights and comments on the dataset
    - This dataset captures occurrence of Philos being passed by a launch with no other
    vessels in the test area
    - Includes good radar, lidar, IMU, and video throughout. Note that radar and lidar
    signals are clipped when launch is very close by. Radar returns from the wake are
    visible.
    - Good left, center, and right video acquired at 12 fps and left and right infrared at 30
    fps

3. Vessel Platform R/V Philos is a 25 ft, 500 HP “Outrage” Boston Whaler specially
outfitted for robotic perception research.
4. Sensor Suite See Datasets_appendix.pdf for a description of each sensor.
5. Dataset Layout
    - *_camera and *_ir folders hold individual .jpg images from video and ir cameras
    - RADRAW0 holds rendered radar return data and include maximum, nominal, and ½
    nominal range rings
    - The videos folder contains .mp4 files generated from individual ir, video, and radar
    images
    - The section.bag file is a ROS bag file that contains all parameter and sensor data,
    including raw lidar returns and radar data in pointcloud form. See
    Datasets_appendix.pdf for a description of the typical topics in this bag file.

6. Philos summary of messages in each Rosbag
- Source, Type, ROS Message, ROS Topic, Max Frequency (Hz)
Radar, 3D Scan, sensor_msgs/PointCloud2, /broadband_radar/channel_0/pointcloud, 0.8
Lidar, 3D Scan, sensor_msgs/PointCloud2, /velodyne_points, 10
Infrared Camera, 0.3 MP Image, sensor_msgs/Image, /right_ir/rotated/image_raw /left_ir/rotated/image_raw, 30 30
IMU: XSENS, IMU, sensor_msgs/Imu, /imu/data, 55
IMU: SBG, IMU, sensor_msgs/Imu, /imu/data/enu /imu/data/ned, 28
IMU/GPS Time IMU/GPS Time sensor_msgs/TimeReference /imu/time_ref 55
GPS: XSENS 3D GPS sensor_msgs/NavSatFix /filter/gnss 55
GPS: SBG 3D GPS sensor_msgs/NavSatFix /sensor/gps/fix 67

7. Philos Sensor Specs
- Sensor, Model, Horizontal FOV, Scan/Frame Rate, Sensor Data Type
Infrared Camera, FLIR ADK 0.3 MP, ~75°, 30 Hz, Image
Lidar, Velodyne VLP-16 (R/V Philos) Velodyne HDL-32(REx 4),360°, 10 Hz, Point Cloud
Radar, Simrad Broadband 4G, 360°, 0.8, Hz Point Cloud
INS/GNSS SGB Systems Ellipse-D
XSENS MTI-670
67 Hz
55 Hz
IMU/GPS