"""
Cognitive Neural Schema (CNS) Architecture for Vacuum Robot
Advanced AI system for autonomous learning and decision making
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import torch
import torch.nn as nn
import cv2
import time
import json
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CognitiveState(Enum):
    """Cognitive states for the robot"""
    IDLE = "idle"
    EXPLORING = "exploring"
    CLEANING = "cleaning"
    AVOIDING = "avoiding"
    LEARNING = "learning"
    CHARGING = "charging"

@dataclass
class SensoryInput:
    """Structured sensory input data"""
    lidar_data: np.ndarray
    camera_image: np.ndarray
    ultrasonic_distances: List[float]
    imu_data: Dict[str, float]
    battery_level: float
    timestamp: float

@dataclass
class MotorOutput:
    """Motor control outputs"""
    left_wheel_speed: float
    right_wheel_speed: float
    vacuum_power: int
    mop_active: bool
    brush_speed: int

class CognitiveNeuralSchema:
    """
    Core CNS implementation combining neural networks with cognitive architecture
    """
    
    def __init__(self, config_path: str = "cns_config.json"):
        self.config = self._load_config(config_path)
        self.cognitive_state = CognitiveState.IDLE
        self.memory_bank = {}
        self.experience_buffer = []
        self.spatial_map = np.zeros((500, 500))
        self.attention_weights = np.ones(10) / 10
        
        # Initialize neural networks
        self.perception_network = self._build_perception_network()
        self.action_network = self._build_action_network()
        self.memory_network = self._build_memory_network()
        self.attention_network = self._build_attention_network()
        
        # Learning parameters
        self.learning_rate = 0.001
        self.exploration_rate = 0.1
        self.discount_factor = 0.95
        
        logger.info("CNS initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load CNS configuration"""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Default CNS configuration"""
        return {
            "input_dimensions": {
                "lidar": 360,
                "camera": [64, 64, 3],
                "ultrasonic": 4,
                "imu": 6
            },
            "hidden_layers": [256, 128, 64],
            "output_dimensions": 7,
            "memory_size": 10000,
            "attention_heads": 8
        }
    
    def _build_perception_network(self) -> tf.keras.Model:
        """Build perception processing network"""
        # LIDAR processing branch
        lidar_input = layers.Input(shape=(360,), name='lidar_input')
        lidar_dense = layers.Dense(128, activation='relu')(lidar_input)
        lidar_dense = layers.Dense(64, activation='relu')(lidar_dense)
        
        # Camera processing branch
        camera_input = layers.Input(shape=(64, 64, 3), name='camera_input')
        camera_conv1 = layers.Conv2D(32, (3, 3), activation='relu')(camera_input)
        camera_pool1 = layers.MaxPooling2D((2, 2))(camera_conv1)
        camera_conv2 = layers.Conv2D(64, (3, 3), activation='relu')(camera_pool1)
        camera_pool2 = layers.MaxPooling2D((2, 2))(camera_conv2)
        camera_flat = layers.Flatten()(camera_pool2)
        camera_dense = layers.Dense(64, activation='relu')(camera_flat)
        
        # Sensor fusion
        ultrasonic_input = layers.Input(shape=(4,), name='ultrasonic_input')
        imu_input = layers.Input(shape=(6,), name='imu_input')
        battery_input = layers.Input(shape=(1,), name='battery_input')
        
        # Concatenate all inputs
        concatenated = layers.Concatenate()([
            lidar_dense, camera_dense, ultrasonic_input, 
            imu_input, battery_input
        ])
        
        # Processing layers
        dense1 = layers.Dense(256, activation='relu')(concatenated)
        dense2 = layers.Dense(128, activation='relu')(dense1)
        output = layers.Dense(64, activation='relu', name='perception_output')(dense2)
        
        model = tf.keras.Model(
            inputs=[lidar_input, camera_input, ultrasonic_input, imu_input, battery_input],
            outputs=output
        )
        
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def _build_action_network(self) -> tf.keras.Model:
        """Build action selection network"""
        input_layer = layers.Input(shape=(64,), name='perception_input')
        state_input = layers.Input(shape=(len(CognitiveState)), name='state_input')
        
        # Concatenate perception with cognitive state
        concatenated = layers.Concatenate()([input_layer, state_input])
        
        dense1 = layers.Dense(128, activation='relu')(concatenated)
        dense2 = layers.Dense(64, activation='relu')(dense1)
        
        # Output layers for different actions
        wheel_output = layers.Dense(2, activation='tanh', name='wheel_speeds')(dense2)
        vacuum_output = layers.Dense(1, activation='sigmoid', name='vacuum_power')(dense2)
        mop_output = layers.Dense(1, activation='sigmoid', name='mop_active')(dense2)
        brush_output = layers.Dense(1, activation='sigmoid', name='brush_speed')(dense2)
        state_output = layers.Dense(len(CognitiveState), activation='softmax', name='cognitive_state')(dense2)
        
        model = tf.keras.Model(
            inputs=[input_layer, state_input],
            outputs=[wheel_output, vacuum_output, mop_output, brush_output, state_output]
        )
        
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def _build_memory_network(self) -> tf.keras.Model:
        """Build episodic memory network"""
        input_layer = layers.Input(shape=(64,), name='memory_input')
        
        # LSTM for temporal memory
        lstm1 = layers.LSTM(128, return_sequences=True)(input_layer)
        lstm2 = layers.LSTM(64)(lstm1)
        
        # Memory retrieval
        dense1 = layers.Dense(128, activation='relu')(lstm2)
        output = layers.Dense(64, activation='relu', name='memory_output')(dense1)
        
        model = tf.keras.Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def _build_attention_network(self) -> tf.keras.Model:
        """Build attention mechanism network"""
        input_layer = layers.Input(shape=(64,), name='attention_input')
        
        # Multi-head attention simulation
        attention_dense1 = layers.Dense(128, activation='relu')(input_layer)
        attention_dense2 = layers.Dense(64, activation='softmax')(attention_dense1)
        
        output = layers.Multiply()([input_layer, attention_dense2])
        
        model = tf.keras.Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def process_sensory_input(self, sensory_data: SensoryInput) -> np.ndarray:
        """Process and fuse sensory input using perception network"""
        # Preprocess camera image
        processed_image = cv2.resize(sensory_data.camera_image, (64, 64))
        processed_image = processed_image.astype(np.float32) / 255.0
        
        # Process through perception network
        perception_output = self.perception_network.predict([
            np.array([sensory_data.lidar_data]),
            np.array([processed_image]),
            np.array([sensory_data.ultrasonic_distances]),
            np.array([list(sensory_data.imu_data.values())]),
            np.array([[sensory_data.battery_level]])
        ], verbose=0)
        
        return perception_output[0]
    
    def select_action(self, perception: np.ndarray, cognitive_state: CognitiveState) -> MotorOutput:
        """Select action based on perception and cognitive state"""
        # Convert cognitive state to one-hot encoding
        state_encoding = np.zeros(len(CognitiveState))
        state_encoding[list(CognitiveState).index(cognitive_state)] = 1
        
        # Apply attention mechanism
        attended_perception = self.attention_network.predict(
            np.array([perception]), verbose=0
        )[0]
        
        # Get action predictions
        predictions = self.action_network.predict([
            np.array([attended_perception]),
            np.array([state_encoding])
        ], verbose=0)
        
        # Extract motor outputs
        wheel_speeds = predictions[0][0]
        vacuum_power = int(predictions[1][0][0] * 100)
        mop_active = predictions[2][0][0] > 0.5
        brush_speed = int(predictions[3][0][0] * 100)
        
        # Update cognitive state if necessary
        new_state_probs = predictions[4][0]
        new_state_idx = np.argmax(new_state_probs)
        new_cognitive_state = list(CognitiveState)[new_state_idx]
        
        if new_cognitive_state != cognitive_state:
            self.cognitive_state = new_cognitive_state
            logger.info(f"Cognitive state changed to: {new_cognitive_state}")
        
        return MotorOutput(
            left_wheel_speed=float(wheel_speeds[0]),
            right_wheel_speed=float(wheel_speeds[1]),
            vacuum_power=vacuum_power,
            mop_active=mop_active,
            brush_speed=brush_speed
        )
    
    def update_memory(self, perception: np.ndarray, action: MotorOutput, reward: float):
        """Update episodic memory with new experience"""
        experience = {
            'perception': perception.tolist(),
            'action': {
                'left_wheel_speed': action.left_wheel_speed,
                'right_wheel_speed': action.right_wheel_speed,
                'vacuum_power': action.vacuum_power,
                'mop_active': action.mop_active,
                'brush_speed': action.brush_speed
            },
            'reward': reward,
            'timestamp': time.time(),
            'cognitive_state': self.cognitive_state.value
        }
        
        self.experience_buffer.append(experience)
        
        # Keep buffer size manageable
        if len(self.experience_buffer) > self.config['memory_size']:
            self.experience_buffer.pop(0)
        
        # Periodic learning from experience
        if len(self.experience_buffer) % 100 == 0:
            self._learn_from_experience()
    
    def _learn_from_experience(self):
        """Learn from accumulated experience"""
        if len(self.experience_buffer) < 10:
            return
        
        logger.info("Learning from experience...")
        
        # Sample random batch from experience buffer
        batch_size = min(32, len(self.experience_buffer))
        batch_indices = np.random.choice(len(self.experience_buffer), batch_size, replace=False)
        
        for idx in batch_indices:
            experience = self.experience_buffer[idx]
            perception = np.array(experience['perception'])
            
            # Update memory network
            memory_output = self.memory_network.predict(
                np.array([perception]), verbose=0
            )
            
            # Store in memory bank
            memory_key = f"memory_{int(time.time())}_{idx}"
            self.memory_bank[memory_key] = {
                'perception': perception.tolist(),
                'memory_encoding': memory_output[0].tolist(),
                'experience': experience
            }
    
    def update_spatial_map(self, position: Tuple[float, float], obstacle_data: np.ndarray):
        """Update internal spatial map"""
        x, y = int(position[0] * 10), int(position[1] * 10)  # Scale to map resolution
        
        if 0 <= x < 500 and 0 <= y < 500:
            # Mark current position
            self.spatial_map[y, x] = 1
            
            # Mark obstacles from LIDAR
            for angle, distance in enumerate(obstacle_data):
                if distance < 2.0:  # Obstacle within 2 meters
                    obstacle_x = int(x + distance * 10 * np.cos(np.radians(angle)))
                    obstacle_y = int(y + distance * 10 * np.sin(np.radians(angle)))
                    
                    if 0 <= obstacle_x < 500 and 0 <= obstacle_y < 500:
                        self.spatial_map[obstacle_y, obstacle_x] = 2
    
    def get_cognitive_state(self) -> CognitiveState:
        """Get current cognitive state"""
        return self.cognitive_state
    
    def save_model(self, filepath: str):
        """Save CNS model weights"""
        self.perception_network.save_weights(f"{filepath}_perception.h5")
        self.action_network.save_weights(f"{filepath}_action.h5")
        self.memory_network.save_weights(f"{filepath}_memory.h5")
        self.attention_network.save_weights(f"{filepath}_attention.h5")
        
        # Save memory bank
        with open(f"{filepath}_memory.json", 'w') as f:
            json.dump(self.memory_bank, f)
        
        logger.info(f"CNS model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load CNS model weights"""
        try:
            self.perception_network.load_weights(f"{filepath}_perception.h5")
            self.action_network.load_weights(f"{filepath}_action.h5")
            self.memory_network.load_weights(f"{filepath}_memory.h5")
            self.attention_network.load_weights(f"{filepath}_attention.h5")
            
            # Load memory bank
            with open(f"{filepath}_memory.json", 'r') as f:
                self.memory_bank = json.load(f)
            
            logger.info(f"CNS model loaded from {filepath}")
        except FileNotFoundError:
            logger.warning(f"No pre-trained model found at {filepath}")

if __name__ == "__main__":
    # Initialize CNS
    cns = CognitiveNeuralSchema()
    
    # Example usage
    logger.info("CNS Vacuum Robot System Initialized")
    logger.info("Ready for integration with hardware controllers")