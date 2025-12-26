"""
Hardware Controller for CNS Vacuum Robot
Interface for Raspberry Pi GPIO and sensor management
"""

import RPi.GPIO as GPIO
import time
import numpy as np
import cv2
import threading
import queue
from typing import Dict, List, Optional, Callable
import serial
import smbus
import logging
from dataclasses import dataclass
from cns_architecture import SensoryInput, MotorOutput

logger = logging.getLogger(__name__)

@dataclass
class GPIOConfig:
    """GPIO pin configurations"""
    # Motor control pins
    left_motor_pwm: int = 18
    left_motor_dir1: int = 17
    left_motor_dir2: int = 27
    right_motor_pwm: int = 13
    right_motor_dir1: int = 19
    right_motor_dir2: int = 26
    
    # Vacuum control pins
    vacuum_pwm: int = 22
    vacuum_relay: int = 23
    
    # Mop control pins
    pump_relay: int = 24
    mop_servo: int = 25
    
    # Sensor pins
    ultrasonic_trig: List[int] = None
    ultrasonic_echo: List[int] = None
    battery_voltage: int = 4
    
    # LEDs and indicators
    status_led: int = 5
    cleaning_led: int = 6
    charging_led: int = 12

class HardwareController:
    """Main hardware controller for the vacuum robot"""
    
    def __init__(self, config: GPIOConfig = None):
        self.config = config or GPIOConfig()
        self.is_running = False
        self.sensor_queue = queue.Queue()
        self.camera = None
        self.lidar_serial = None
        self.imu_bus = None
        
        # Initialize GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        
        self._setup_gpio()
        self._initialize_sensors()
        
        # Threading flags
        self.sensor_thread_running = False
        self.motor_thread_running = False
        
    def _setup_gpio(self):
        """Setup GPIO pins"""
        # Motor pins
        GPIO.setup(self.config.left_motor_pwm, GPIO.OUT)
        GPIO.setup(self.config.left_motor_dir1, GPIO.OUT)
        GPIO.setup(self.config.left_motor_dir2, GPIO.OUT)
        GPIO.setup(self.config.right_motor_pwm, GPIO.OUT)
        GPIO.setup(self.config.right_motor_dir1, GPIO.OUT)
        GPIO.setup(self.config.right_motor_dir2, GPIO.OUT)
        
        # Vacuum pins
        GPIO.setup(self.config.vacuum_pwm, GPIO.OUT)
        GPIO.setup(self.config.vacuum_relay, GPIO.OUT)
        
        # Mop pins
        GPIO.setup(self.config.pump_relay, GPIO.OUT)
        GPIO.setup(self.config.mop_servo, GPIO.OUT)
        
        # Ultrasonic sensor pins
        if self.config.ultrasonic_trig and self.config.ultrasonic_echo:
            for trig, echo in zip(self.config.ultrasonic_trig, self.config.ultrasonic_echo):
                GPIO.setup(trig, GPIO.OUT)
                GPIO.setup(echo, GPIO.IN)
        
        # Battery monitoring
        GPIO.setup(self.config.battery_voltage, GPIO.IN)
        
        # LEDs
        GPIO.setup(self.config.status_led, GPIO.OUT)
        GPIO.setup(self.config.cleaning_led, GPIO.OUT)
        GPIO.setup(self.config.charging_led, GPIO.OUT)
        
        # Initialize PWM
        self.left_motor_pwm_obj = GPIO.PWM(self.config.left_motor_pwm, 1000)
        self.right_motor_pwm_obj = GPIO.PWM(self.config.right_motor_pwm, 1000)
        self.vacuum_pwm_obj = GPIO.PWM(self.config.vacuum_pwm, 1000)
        
        self.left_motor_pwm_obj.start(0)
        self.right_motor_pwm_obj.start(0)
        self.vacuum_pwm_obj.start(0)
        
        logger.info("GPIO setup completed")
    
    def _initialize_sensors(self):
        """Initialize all sensors"""
        try:
            # Initialize camera
            self.camera = cv2.VideoCapture(0)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            logger.info("Camera initialized")
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
        
        try:
            # Initialize LIDAR (RPLIDAR)
            self.lidar_serial = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
            logger.info("LIDAR initialized")
        except Exception as e:
            logger.error(f"LIDAR initialization failed: {e}")
        
        try:
            # Initialize IMU (MPU-6050)
            self.imu_bus = smbus.SMBus(1)
            self.mpu_address = 0x68
            
            # Wake up MPU-6050
            self.imu_bus.write_byte_data(self.mpu_address, 0x6B, 0)
            logger.info("IMU initialized")
        except Exception as e:
            logger.error(f"IMU initialization failed: {e}")
    
    def start(self):
        """Start hardware controller"""
        self.is_running = True
        self.sensor_thread_running = True
        self.motor_thread_running = True
        
        # Start sensor reading thread
        self.sensor_thread = threading.Thread(target=self._sensor_loop)
        self.sensor_thread.daemon = True
        self.sensor_thread.start()
        
        # Set status LED
        GPIO.output(self.config.status_led, GPIO.HIGH)
        
        logger.info("Hardware controller started")
    
    def stop(self):
        """Stop hardware controller"""
        self.is_running = False
        self.sensor_thread_running = False
        self.motor_thread_running = False
        
        # Stop all motors
        self._stop_all_motors()
        
        # Turn off LEDs
        GPIO.output(self.config.status_led, GPIO.LOW)
        GPIO.output(self.config.cleaning_led, GPIO.LOW)
        GPIO.output(self.config.charging_led, GPIO.LOW)
        
        # Cleanup GPIO
        GPIO.cleanup()
        
        # Release camera
        if self.camera:
            self.camera.release()
        
        # Close serial connections
        if self.lidar_serial:
            self.lidar_serial.close()
        
        logger.info("Hardware controller stopped")
    
    def execute_motor_commands(self, motor_output: MotorOutput):
        """Execute motor control commands"""
        # Left wheel control
        if motor_output.left_wheel_speed > 0:
            GPIO.output(self.config.left_motor_dir1, GPIO.HIGH)
            GPIO.output(self.config.left_motor_dir2, GPIO.LOW)
        else:
            GPIO.output(self.config.left_motor_dir1, GPIO.LOW)
            GPIO.output(self.config.left_motor_dir2, GPIO.HIGH)
        
        left_duty = abs(motor_output.left_wheel_speed) * 100
        self.left_motor_pwm_obj.ChangeDutyCycle(min(left_duty, 100))
        
        # Right wheel control
        if motor_output.right_wheel_speed > 0:
            GPIO.output(self.config.right_motor_dir1, GPIO.HIGH)
            GPIO.output(self.config.right_motor_dir2, GPIO.LOW)
        else:
            GPIO.output(self.config.right_motor_dir1, GPIO.LOW)
            GPIO.output(self.config.right_motor_dir2, GPIO.HIGH)
        
        right_duty = abs(motor_output.right_wheel_speed) * 100
        self.right_motor_pwm_obj.ChangeDutyCycle(min(right_duty, 100))
        
        # Vacuum control
        if motor_output.vacuum_power > 0:
            GPIO.output(self.config.vacuum_relay, GPIO.HIGH)
            vacuum_duty = motor_output.vacuum_power
            self.vacuum_pwm_obj.ChangeDutyCycle(min(vacuum_duty, 100))
            GPIO.output(self.config.cleaning_led, GPIO.HIGH)
        else:
            GPIO.output(self.config.vacuum_relay, GPIO.LOW)
            self.vacuum_pwm_obj.ChangeDutyCycle(0)
            GPIO.output(self.config.cleaning_led, GPIO.LOW)
        
        # Mop control
        if motor_output.mop_active:
            GPIO.output(self.config.pump_relay, GPIO.HIGH)
            # Add servo control for mop deployment
            GPIO.output(self.config.mop_servo, GPIO.HIGH)
        else:
            GPIO.output(self.config.pump_relay, GPIO.LOW)
            GPIO.output(self.config.mop_servo, GPIO.LOW)
    
    def _stop_all_motors(self):
        """Stop all motors"""
        self.left_motor_pwm_obj.ChangeDutyCycle(0)
        self.right_motor_pwm_obj.ChangeDutyCycle(0)
        self.vacuum_pwm_obj.ChangeDutyCycle(0)
        
        GPIO.output(self.config.left_motor_dir1, GPIO.LOW)
        GPIO.output(self.config.left_motor_dir2, GPIO.LOW)
        GPIO.output(self.config.right_motor_dir1, GPIO.LOW)
        GPIO.output(self.config.right_motor_dir2, GPIO.LOW)
        GPIO.output(self.config.vacuum_relay, GPIO.LOW)
        GPIO.output(self.config.pump_relay, GPIO.LOW)
    
    def _sensor_loop(self):
        """Continuous sensor reading loop"""
        while self.sensor_thread_running:
            try:
                sensory_data = self._read_sensors()
                if sensory_data:
                    self.sensor_queue.put(sensory_data)
                time.sleep(0.1)  # 10 Hz sensor update
            except Exception as e:
                logger.error(f"Sensor reading error: {e}")
                time.sleep(1)
    
    def _read_sensors(self) -> Optional[SensoryInput]:
        """Read all sensors and return sensory input"""
        try:
            # Read LIDAR data
            lidar_data = self._read_lidar()
            
            # Read camera data
            camera_image = self._read_camera()
            
            # Read ultrasonic sensors
            ultrasonic_distances = self._read_ultrasonic()
            
            # Read IMU data
            imu_data = self._read_imu()
            
            # Read battery level
            battery_level = self._read_battery()
            
            return SensoryInput(
                lidar_data=lidar_data,
                camera_image=camera_image,
                ultrasonic_distances=ultrasonic_distances,
                imu_data=imu_data,
                battery_level=battery_level,
                timestamp=time.time()
            )
            
        except Exception as e:
            logger.error(f"Sensor reading failed: {e}")
            return None
    
    def _read_lidar(self) -> np.ndarray:
        """Read LIDAR scan data"""
        try:
            if self.lidar_serial:
                # Read data from RPLIDAR
                raw_data = self.lidar_serial.read(100)
                if raw_data:
                    # Parse LIDAR data (simplified)
                    scan_data = np.zeros(360)
                    # Actual parsing would depend on RPLIDAR protocol
                    for i in range(0, min(len(raw_data), 360)):
                        scan_data[i] = float(raw_data[i]) / 255.0 * 5.0  # Convert to meters
                    return scan_data
        except Exception as e:
            logger.error(f"LIDAR reading error: {e}")
        
        return np.zeros(360)
    
    def _read_camera(self) -> np.ndarray:
        """Read camera frame"""
        try:
            if self.camera and self.camera.isOpened():
                ret, frame = self.camera.read()
                if ret:
                    return frame
        except Exception as e:
            logger.error(f"Camera reading error: {e}")
        
        # Return blank image if camera fails
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def _read_ultrasonic(self) -> List[float]:
        """Read ultrasonic sensor distances"""
        distances = []
        
        if self.config.ultrasonic_trig and self.config.ultrasonic_echo:
            for trig, echo in zip(self.config.ultrasonic_trig, self.config.ultrasonic_echo):
                try:
                    # Send pulse
                    GPIO.output(trig, GPIO.HIGH)
                    time.sleep(0.00001)
                    GPIO.output(trig, GPIO.LOW)
                    
                    # Measure echo
                    start_time = time.time()
                    timeout = start_time + 0.04  # 40ms timeout
                    
                    while GPIO.input(echo) == 0 and time.time() < timeout:
                        pulse_start = time.time()
                    
                    while GPIO.input(echo) == 1 and time.time() < timeout:
                        pulse_end = time.time()
                    
                    if pulse_end and pulse_start:
                        pulse_duration = pulse_end - pulse_start
                        distance = pulse_duration * 17150  # Convert to cm
                        distances.append(min(distance, 400))  # Cap at 4m
                    else:
                        distances.append(400)  # Max distance on timeout
                        
                except Exception as e:
                    logger.error(f"Ultrasonic reading error: {e}")
                    distances.append(400)
        
        return distances
    
    def _read_imu(self) -> Dict[str, float]:
        """Read IMU data (MPU-6050)"""
        try:
            if self.imu_bus:
                # Read accelerometer data
                accel_x = self._read_mpu_register(0x3B)
                accel_y = self._read_mpu_register(0x3D)
                accel_z = self._read_mpu_register(0x3F)
                
                # Read gyroscope data
                gyro_x = self._read_mpu_register(0x43)
                gyro_y = self._read_mpu_register(0x45)
                gyro_z = self._read_mpu_register(0x47)
                
                return {
                    'accel_x': accel_x,
                    'accel_y': accel_y,
                    'accel_z': accel_z,
                    'gyro_x': gyro_x,
                    'gyro_y': gyro_y,
                    'gyro_z': gyro_z
                }
        except Exception as e:
            logger.error(f"IMU reading error: {e}")
        
        return {
            'accel_x': 0.0, 'accel_y': 0.0, 'accel_z': 0.0,
            'gyro_x': 0.0, 'gyro_y': 0.0, 'gyro_z': 0.0
        }
    
    def _read_mpu_register(self, register: int) -> float:
        """Read 16-bit register from MPU-6050"""
        high = self.imu_bus.read_byte_data(self.mpu_address, register)
        low = self.imu_bus.read_byte_data(self.mpu_address, register + 1)
        value = (high << 8) + low
        
        if value > 32768:
            value -= 65536
        
        return value / 16384.0  # Convert to g (accelerometer) or degrees/s (gyroscope)
    
    def _read_battery(self) -> float:
        """Read battery voltage level"""
        try:
            # Read analog battery voltage (assuming ADC connected)
            # This is a simplified implementation
            raw_value = GPIO.input(self.config.battery_voltage)
            # Convert ADC reading to voltage (example conversion)
            voltage = (raw_value / 1023.0) * 3.3 * 4  # Assuming voltage divider
            return min(voltage / 12.6, 1.0)  # Normalize to 0-1 (assuming 12.6V max)
        except Exception as e:
            logger.error(f"Battery reading error: {e}")
            return 1.0
    
    def get_sensory_data(self) -> Optional[SensoryInput]:
        """Get latest sensory data from queue"""
        try:
            return self.sensor_queue.get_nowait()
        except queue.Empty:
            return None
    
    def set_charging_led(self, is_charging: bool):
        """Set charging LED status"""
        GPIO.output(self.config.charging_led, GPIO.HIGH if is_charging else GPIO.LOW)
    
    def emergency_stop(self):
        """Emergency stop all motors"""
        logger.warning("EMERGENCY STOP ACTIVATED")
        self._stop_all_motors()
        self.is_running = False

class NavigationSystem:
    """Navigation and mapping system"""
    
    def __init__(self, hardware_controller: HardwareController):
        self.hardware = hardware_controller
        self.current_position = np.array([0.0, 0.0])
        self.current_heading = 0.0
        self.occupancy_grid = np.zeros((1000, 1000))  # 1000x1000 grid
        self.waypoints = []
        self.current_waypoint_index = 0
        
    def update_position(self, motor_output: MotorOutput, dt: float):
        """Update robot position based on motor output"""
        # Simple odometry (would need wheel encoders for accuracy)
        wheel_base = 0.3  # Distance between wheels in meters
        wheel_radius = 0.05  # Wheel radius in meters
        
        # Calculate linear and angular velocities
        left_velocity = motor_output.left_wheel_speed * wheel_radius
        right_velocity = motor_output.right_wheel_speed * wheel_radius
        
        linear_velocity = (left_velocity + right_velocity) / 2
        angular_velocity = (right_velocity - left_velocity) / wheel_base
        
        # Update position
        self.current_heading += angular_velocity * dt
        self.current_position[0] += linear_velocity * np.cos(self.current_heading) * dt
        self.current_position[1] += linear_velocity * np.sin(self.current_heading) * dt
        
        # Update occupancy grid
        self._update_occupancy_grid()
    
    def _update_occupancy_grid(self):
        """Update occupancy grid based on sensor data"""
        sensory_data = self.hardware.get_sensory_data()
        if sensory_data:
            # Convert position to grid coordinates
            grid_x = int(self.current_position[0] * 10) + 500
            grid_y = int(self.current_position[1] * 10) + 500
            
            if 0 <= grid_x < 1000 and 0 <= grid_y < 1000:
                # Mark current position as free space
                self.occupancy_grid[grid_y, grid_x] = 1
                
                # Mark obstacles from LIDAR
                for angle, distance in enumerate(sensory_data.lidar_data):
                    if distance < 3.0:  # 3 meter range
                        obstacle_x = int(grid_x + distance * 10 * np.cos(np.radians(angle) + np.degrees(self.current_heading)))
                        obstacle_y = int(grid_y + distance * 10 * np.sin(np.radians(angle) + np.degrees(self.current_heading)))
                        
                        if 0 <= obstacle_x < 1000 and 0 <= obstacle_y < 1000:
                            self.occupancy_grid[obstacle_y, obstacle_x] = 2
    
    def plan_path(self, goal_position: np.ndarray) -> List[np.ndarray]:
        """Plan path to goal position using A* algorithm"""
        # Simplified path planning
        start = self.current_position
        goal = goal_position
        
        # For now, return straight line path
        # In production, implement A* or RRT*
        num_points = 20
        path = []
        
        for i in range(num_points + 1):
            t = i / num_points
            point = start + t * (goal - start)
            path.append(point)
        
        return path
    
    def get_distance_to_goal(self, goal_position: np.ndarray) -> float:
        """Get distance to goal position"""
        return np.linalg.norm(self.current_position - goal_position)
    
    def is_at_goal(self, goal_position: np.ndarray, threshold: float = 0.1) -> bool:
        """Check if robot is at goal position"""
        return self.get_distance_to_goal(goal_position) < threshold

if __name__ == "__main__":
    # Test hardware controller
    config = GPIOConfig()
    config.ultrasonic_trig = [20, 21, 16, 12]
    config.ultrasonic_echo = [21, 16, 12, 20]
    
    hardware = HardwareController(config)
    
    try:
        hardware.start()
        logger.info("Hardware controller test started")
        
        # Test sensor reading
        for i in range(10):
            sensory_data = hardware.get_sensory_data()
            if sensory_data:
                print(f"Sensor reading {i}: Battery={sensory_data.battery_level:.2f}")
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("Test interrupted")
    finally:
        hardware.stop()