"""
Main CNS Vacuum Robot Controller
Integration of all systems: CNS, Hardware, Voice Assistant, Navigation
"""

import time
import threading
import logging
import signal
import sys
import numpy as np
from typing import Dict, Optional
import json
import os

from cns_architecture import CognitiveNeuralSchema, SensoryInput, MotorOutput, CognitiveState
from hardware_controller import HardwareController, NavigationSystem
from voice_assistant import VoiceAssistant, CommandIntent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vacuum_robot.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class VacuumRobot:
    """Main vacuum robot controller integrating all subsystems"""
    
    def __init__(self):
        self.is_running = False
        self.shutdown_requested = False
        
        # Initialize subsystems
        self.cns = CognitiveNeuralSchema()
        self.hardware = HardwareController()
        self.navigation = NavigationSystem(self.hardware)
        self.voice_assistant = VoiceAssistant()
        
        # Robot state
        self.current_position = np.array([0.0, 0.0])
        self.current_mode = "idle"
        self.cleaning_active = False
        self.battery_threshold = 0.2  # 20% battery threshold
        self.last_sensory_update = 0
        self.sensory_update_interval = 0.1  # 10 Hz
        
        # Cleaning strategy
        self.cleaning_pattern = "spiral"  # spiral, systematic, random
        self.covered_areas = set()
        self.current_cleaning_area = None
        self.cleaning_waypoints = []
        
        # Statistics
        self.start_time = time.time()
        self.cleaning_time = 0
        self.distance_traveled = 0
        self.obstacles_avoided = 0
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info("Vacuum Robot initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, initiating shutdown...")
        self.shutdown_requested = True
        self.stop()
    
    def start(self):
        """Start the vacuum robot"""
        logger.info("Starting vacuum robot systems...")
        
        # Start hardware
        self.hardware.start()
        
        # Start voice assistant
        self.voice_assistant.start_listening()
        
        # Set running flag
        self.is_running = True
        
        # Start main control loop
        self.control_thread = threading.Thread(target=self._main_control_loop)
        self.control_thread.daemon = True
        self.control_thread.start()
        
        # Start voice command processing
        self.voice_thread = threading.Thread(target=self._voice_command_loop)
        self.voice_thread.daemon = True
        self.voice_thread.start()
        
        # Greeting
        self.voice_assistant.speak("Hello! I'm your intelligent cleaning robot. Ready to make your home spotless!")
        
        logger.info("Vacuum robot started successfully")
    
    def stop(self):
        """Stop the vacuum robot"""
        logger.info("Stopping vacuum robot...")
        
        self.is_running = False
        
        # Stop cleaning
        self._stop_cleaning()
        
        # Stop hardware
        if hasattr(self, 'hardware'):
            self.hardware.stop()
        
        # Stop voice assistant
        if hasattr(self, 'voice_assistant'):
            self.voice_assistant.stop_listening()
        
        # Save final statistics
        self._save_statistics()
        
        logger.info("Vacuum robot stopped")
    
    def _main_control_loop(self):
        """Main control loop running at 10 Hz"""
        last_time = time.time()
        
        while self.is_running and not self.shutdown_requested:
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time
            
            try:
                # Get sensory data
                sensory_data = self.hardware.get_sensory_data()
                if sensory_data and (current_time - self.last_sensory_update > self.sensory_update_interval):
                    self.last_sensory_update = current_time
                    
                    # Process sensory data through CNS
                    perception = self.cns.process_sensory_input(sensory_data)
                    
                    # Check battery level
                    if sensory_data.battery_level < self.battery_threshold:
                        self._handle_low_battery()
                        continue
                    
                    # Select action based on cognitive state
                    motor_output = self.cns.select_action(perception, self.cns.get_cognitive_state())
                    
                    # Execute motor commands
                    self.hardware.execute_motor_commands(motor_output)
                    
                    # Update navigation
                    self.navigation.update_position(motor_output, dt)
                    
                    # Update cleaning behavior
                    if self.cleaning_active:
                        self._update_cleaning_behavior(motor_output, sensory_data)
                    
                    # Update statistics
                    self._update_statistics(motor_output, dt)
                    
                    # Update CNS memory
                    reward = self._calculate_reward(sensory_data, motor_output)
                    self.cns.update_memory(perception, motor_output, reward)
                
                # Small delay to maintain 10 Hz
                time.sleep(0.05)
                
            except Exception as e:
                logger.error(f"Control loop error: {e}")
                time.sleep(1)
    
    def _voice_command_loop(self):
        """Process voice commands"""
        while self.is_running and not self.shutdown_requested:
            try:
                command = self.voice_assistant.get_next_command()
                if command:
                    self._process_voice_command(command)
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Voice command processing error: {e}")
                time.sleep(1)
    
    def _process_voice_command(self, command):
        """Process voice command from assistant"""
        logger.info(f"Processing voice command: {command.intent.value}")
        
        if command.intent == CommandIntent.START_CLEANING:
            self._start_cleaning(command.parameters)
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.STOP_CLEANING:
            self._stop_cleaning()
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.GO_HOME:
            self._go_home()
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.SPOT_CLEAN:
            self._spot_clean(command.parameters)
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.SCHEDULE_CLEAN:
            self._schedule_cleaning(command.parameters)
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.CHECK_BATTERY:
            self._report_battery_status()
        
        elif command.intent == CommandIntent.STATUS_REPORT:
            self._report_status()
        
        elif command.intent == CommandIntent.CHANGE_MODE:
            self._change_mode(command.parameters)
            self.voice_assistant.acknowledge_command(command)
        
        elif command.intent == CommandIntent.UNKNOWN:
            self.voice_assistant.speak("I didn't understand that command. You can ask me what I can do for help.")
    
    def _start_cleaning(self, parameters: Dict = None):
        """Start cleaning operation"""
        if self.cleaning_active:
            logger.info("Cleaning already active")
            return
        
        self.cleaning_active = True
        self.cleaning_time = 0
        self.current_mode = "cleaning"
        
        # Determine cleaning pattern
        if parameters and "pattern" in parameters:
            self.cleaning_pattern = parameters["pattern"]
        
        # Generate initial cleaning waypoints
        self._generate_cleaning_path()
        
        logger.info(f"Started cleaning with pattern: {self.cleaning_pattern}")
    
    def _stop_cleaning(self):
        """Stop cleaning operation"""
        if not self.cleaning_active:
            return
        
        self.cleaning_active = False
        self.current_mode = "idle"
        
        # Stop motors
        motor_output = MotorOutput(0, 0, 0, False, 0)
        self.hardware.execute_motor_commands(motor_output)
        
        logger.info("Cleaning stopped")
    
    def _go_home(self):
        """Navigate back to charging station"""
        self.current_mode = "returning_home"
        
        # This would implement path planning to charging station
        # For now, just announce intent
        self.voice_assistant.speak("Navigating back to charging station.")
        
        # In full implementation, this would use navigation system to find home
        self._stop_cleaning()
    
    def _spot_clean(self, parameters: Dict):
        """Perform spot cleaning at current location"""
        location = parameters.get("location", "current")
        
        self.current_mode = "spot_cleaning"
        self.cleaning_active = True
        self.cleaning_pattern = "spiral"
        
        logger.info(f"Starting spot cleaning at {location}")
    
    def _schedule_cleaning(self, parameters: Dict):
        """Schedule future cleaning"""
        # Extract time and frequency from parameters
        time_str = parameters.get("time", "not specified")
        frequency = parameters.get("frequency", "once")
        
        # This would implement scheduling logic
        self.voice_assistant.speak(f"Cleaning scheduled for {time_str}, repeating {frequency}.")
        
        logger.info(f"Scheduled cleaning: {time_str}, {frequency}")
    
    def _report_battery_status(self):
        """Report current battery status"""
        sensory_data = self.hardware.get_sensory_data()
        if sensory_data:
            battery_percent = int(sensory_data.battery_level * 100)
            self.voice_assistant.speak(f"My battery is at {battery_percent}%.")
            
            if battery_percent < 20:
                self.voice_assistant.speak("I should return to charge soon.")
    
    def _report_status(self):
        """Report current robot status"""
        runtime = time.time() - self.start_time
        hours = int(runtime // 3600)
        minutes = int((runtime % 3600) // 60)
        
        sensory_data = self.hardware.get_sensory_data()
        battery_percent = int(sensory_data.battery_level * 100) if sensory_data else 0
        
        status_msg = (f"I am currently {self.current_mode}. "
                     f"Battery at {battery_percent}%. "
                     f"Running for {hours} hours and {minutes} minutes. "
                     f"Distance traveled: {self.distance_traveled:.1f} meters.")
        
        self.voice_assistant.speak(status_msg)
    
    def _change_mode(self, parameters: Dict):
        """Change robot operating mode"""
        mode = parameters.get("mode", "normal")
        power_adjustment = parameters.get("power_adjustment")
        
        if mode in ["turbo", "eco", "quiet", "normal"]:
            self.current_mode = mode
            self.voice_assistant.speak(f"Switched to {mode} mode.")
        
        # This would adjust motor power levels accordingly
        logger.info(f"Changed mode to: {mode}")
    
    def _generate_cleaning_path(self):
        """Generate cleaning path based on pattern"""
        current_pos = self.navigation.current_position
        
        if self.cleaning_pattern == "spiral":
            # Generate spiral path
            self.cleaning_waypoints = self._generate_spiral_path(current_pos, radius=5.0)
        
        elif self.cleaning_pattern == "systematic":
            # Generate systematic back-and-forth pattern
            self.cleaning_waypoints = self._generate_systematic_path(current_pos, area=(10, 10))
        
        elif self.cleaning_pattern == "random":
            # Generate random exploration points
            self.cleaning_waypoints = self._generate_random_path(current_pos, num_points=20)
        
        logger.info(f"Generated {len(self.cleaning_waypoints)} cleaning waypoints")
    
    def _generate_spiral_path(self, center: np.ndarray, radius: float) -> list:
        """Generate spiral cleaning path"""
        waypoints = []
        num_turns = 5
        points_per_turn = 20
        
        for i in range(num_turns * points_per_turn):
            angle = (i / points_per_turn) * 2 * np.pi
            r = (i / (num_turns * points_per_turn)) * radius
            
            x = center[0] + r * np.cos(angle)
            y = center[1] + r * np.sin(angle)
            
            waypoints.append(np.array([x, y]))
        
        return waypoints
    
    def _generate_systematic_path(self, start: np.ndarray, area: tuple) -> list:
        """Generate systematic back-and-forth cleaning path"""
        width, height = area
        waypoints = []
        y_spacing = 0.5  # 50cm spacing between passes
        
        # Move in horizontal strips
        for i in range(int(height / y_spacing)):
            y = start[1] + i * y_spacing
            
            if i % 2 == 0:  # Left to right
                waypoints.append(np.array([start[0], y]))
                waypoints.append(np.array([start[0] + width, y]))
            else:  # Right to left
                waypoints.append(np.array([start[0] + width, y]))
                waypoints.append(np.array([start[0], y]))
        
        return waypoints
    
    def _generate_random_path(self, start: np.ndarray, num_points: int) -> list:
        """Generate random exploration path"""
        waypoints = []
        
        for _ in range(num_points):
            # Random point within 5m radius
            angle = np.random.uniform(0, 2 * np.pi)
            distance = np.random.uniform(1, 5)
            
            x = start[0] + distance * np.cos(angle)
            y = start[1] + distance * np.sin(angle)
            
            waypoints.append(np.array([x, y]))
        
        return waypoints
    
    def _update_cleaning_behavior(self, motor_output: MotorOutput, sensory_data: SensoryInput):
        """Update cleaning behavior based on current state"""
        if not self.cleaning_active or not self.cleaning_waypoints:
            return
        
        current_pos = self.navigation.current_position
        
        # Check if reached current waypoint
        if self.cleaning_waypoints:
            target = self.cleaning_waypoints[0]
            distance = np.linalg.norm(current_pos - target)
            
            if distance < 0.2:  # Within 20cm of waypoint
                self.cleaning_waypoints.pop(0)
                logger.info(f"Reached waypoint, {len(self.cleaning_waypoints)} remaining")
                
                if not self.cleaning_waypoints:
                    # Finished cleaning
                    self.voice_assistant.speak("Cleaning completed!")
                    self._stop_cleaning()
                    return
        
        # Navigate to current waypoint
        if self.cleaning_waypoints:
            target = self.cleaning_waypoints[0]
            direction = target - current_pos
            
            if np.linalg.norm(direction) > 0.1:
                direction = direction / np.linalg.norm(direction)
                
                # Calculate wheel speeds for direction
                target_heading = np.arctan2(direction[1], direction[0])
                heading_error = target_heading - self.navigation.current_heading
                
                # Simple proportional control
                base_speed = 0.3
                turn_speed = heading_error * 0.5
                
                motor_output.left_wheel_speed = base_speed - turn_speed
                motor_output.right_wheel_speed = base_speed + turn_speed
                motor_output.vacuum_power = 80 if self.current_mode == "turbo" else 60
                motor_output.mop_active = True
                motor_output.brush_speed = 100
    
    def _handle_low_battery(self):
        """Handle low battery situation"""
        logger.warning("Low battery detected, returning home")
        self.voice_assistant.speak("Battery is low. Returning to charging station.")
        
        # Stop cleaning and go home
        self._stop_cleaning()
        self._go_home()
    
    def _calculate_reward(self, sensory_data: SensoryInput, motor_output: MotorOutput) -> float:
        """Calculate reward for CNS learning"""
        reward = 0.0
        
        # Reward for cleaning progress
        if self.cleaning_active:
            if motor_output.vacuum_power > 0:
                reward += 0.1  # Reward for active cleaning
            
            # Reward for covering new areas
            current_area = (int(self.navigation.current_position[0] * 10), 
                          int(self.navigation.current_position[1] * 10))
            if current_area not in self.covered_areas:
                self.covered_areas.add(current_area)
                reward += 0.5
        
        # Penalty for obstacles
        min_distance = min(sensory_data.ultrasonic_distances) if sensory_data.ultrasonic_distances else 1.0
        if min_distance < 0.3:  # Too close to obstacle
            reward -= 0.2
            self.obstacles_avoided += 1
        
        # Penalty for low battery
        if sensory_data.battery_level < 0.3:
            reward -= 0.1
        
        return reward
    
    def _update_statistics(self, motor_output: MotorOutput, dt: float):
        """Update robot statistics"""
        if self.cleaning_active:
            self.cleaning_time += dt
        
        # Update distance traveled (simplified)
        avg_speed = (abs(motor_output.left_wheel_speed) + abs(motor_output.right_wheel_speed)) / 2
        self.distance_traveled += avg_speed * dt
    
    def _save_statistics(self):
        """Save robot statistics to file"""
        stats = {
            "total_runtime": time.time() - self.start_time,
            "cleaning_time": self.cleaning_time,
            "distance_traveled": self.distance_traveled,
            "obstacles_avoided": self.obstacles_avoided,
            "areas_covered": len(self.covered_areas),
            "timestamp": time.time()
        }
        
        try:
            with open("robot_statistics.json", "w") as f:
                json.dump(stats, f, indent=2)
            logger.info("Statistics saved")
        except Exception as e:
            logger.error(f"Failed to save statistics: {e}")
    
    def get_status(self) -> Dict:
        """Get current robot status"""
        return {
            "mode": self.current_mode,
            "cleaning_active": self.cleaning_active,
            "cognitive_state": self.cns.get_cognitive_state().value,
            "position": self.navigation.current_position.tolist(),
            "heading": float(self.navigation.current_heading),
            "statistics": {
                "runtime": time.time() - self.start_time,
                "cleaning_time": self.cleaning_time,
                "distance": self.distance_traveled,
                "obstacles": self.obstacles_avoided
            }
        }

def main():
    """Main entry point"""
    robot = VacuumRobot()
    
    try:
        robot.start()
        
        # Keep main thread alive
        while robot.is_running and not robot.shutdown_requested:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error(f"Main loop error: {e}")
    finally:
        robot.stop()
        logger.info("Robot shutdown complete")

if __name__ == "__main__":
    main()