#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
import numpy as np

class PurePursuit(Node):
    def __init__(self):
        super().__init__('pure_pursuit_node')
        self.odom_sub = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom_callback, 10)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.waypoints = np.array([[i, 0.0] for i in range(100)])
        self.lookahead_distance = 2.0
        self.wheelbase = 0.32
        self.max_steering = 0.418879

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = np.arctan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y**2 + q.z**2))
        car_pos = np.array([x, y])
        distances = np.linalg.norm(self.waypoints - car_pos, axis=1)
        goal_idx = np.argmax(distances > self.lookahead_distance)
        goal_point = self.waypoints[goal_idx]
        dx = goal_point[0] - x
        dy = goal_point[1] - y
        local_x = np.cos(-yaw)*dx - np.sin(-yaw)*dy
        local_y = np.sin(-yaw)*dx + np.cos(-yaw)*dy
        if local_x == 0:
            curvature = 0.0
        else:
            curvature = 2*local_y / (local_x**2 + local_y**2)
        steering_angle = np.arctan(self.wheelbase*curvature)
        steering_angle = np.clip(steering_angle, -self.max_steering, self.max_steering)
        drive_msg = AckermannDriveStamped()
        drive_msg.drive.steering_angle = float(steering_angle)
        drive_msg.drive.speed = 1.5
        self.drive_pub.publish(drive_msg)

def main(args=None):
    rclpy.init(args=args)
    node = PurePursuit()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
