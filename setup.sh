#!/bin/bash

# CNS Vacuum Robot Setup Script
# Automated installation for Raspberry Pi

echo "Setting up CNS Vacuum Robot Environment..."

# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install system dependencies
sudo apt-get install -y python3-pip python3-dev
sudo apt-get install -y portaudio19-dev python3-pyaudio
sudo apt-get install -y espeak ffmpeg
sudo apt-get install -y i2c-tools
sudo apt-get install -y git

# Enable I2C and Serial interfaces
sudo raspi-config nonint do_i2c 0
sudo raspi-config nonint do_serial 0

# Create virtual environment
python3 -m venv vacuum_robot_env
source vacuum_robot_env/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install Python dependencies
pip install -r requirements.txt

# Install additional system packages for camera
sudo apt-get install -y libcamera-apps

# Create systemd service file
sudo tee /etc/systemd/system/vacuum-robot.service > /dev/null <<EOF
[Unit]
Description=CNS Vacuum Robot Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=$(pwd)
Environment=PATH=$(pwd)/vacuum_robot_env/bin
ExecStart=$(pwd)/vacuum_robot_env/bin/python main_robot.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Enable and start service
sudo systemctl daemon-reload
sudo systemctl enable vacuum-robot.service

# Create configuration files
echo "Creating configuration files..."

# CNS Configuration
cat > cns_config.json <<EOF
{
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
EOF

# Voice Configuration
cat > voice_config.json <<EOF
{
    "language": "en-US",
    "wake_word": "robot",
    "confidence_threshold": 0.7,
    "timeout": 5,
    "phrase_timeout": 3,
    "tts_rate": 150,
    "tts_volume": 0.8
}
EOF

# Hardware Configuration
cat > hardware_config.json <<EOF
{
    "gpio": {
        "left_motor_pwm": 18,
        "left_motor_dir1": 17,
        "left_motor_dir2": 27,
        "right_motor_pwm": 13,
        "right_motor_dir1": 19,
        "right_motor_dir2": 26,
        "vacuum_pwm": 22,
        "vacuum_relay": 23,
        "pump_relay": 24,
        "mop_servo": 25,
        "ultrasonic_trig": [20, 21, 16, 12],
        "ultrasonic_echo": [21, 16, 12, 20],
        "battery_voltage": 4,
        "status_led": 5,
        "cleaning_led": 6,
        "charging_led": 12
    },
    "sensors": {
        "lidar_port": "/dev/ttyUSB0",
        "lidar_baud": 115200,
        "camera_device": 0,
        "imu_address": "0x68",
        "battery_adc_channel": 0
    }
}
EOF

# Set permissions
chmod +x setup.sh
chmod 755 *.py

# Add user to audio group for microphone access
sudo usermod -a -G audio pi

echo "Setup complete!"
echo "Reboot the system to enable all interfaces: sudo reboot"
echo "Start the robot manually: source vacuum_robot_env/bin/activate && python main_robot.py"
echo "Or use the service: sudo systemctl start vacuum-robot"