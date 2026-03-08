👁️‍🗨️ AI Blind Assistant
Intelligent Navigation System for Visually Impaired People

An AI-powered assistive system that helps visually impaired individuals navigate their surroundings safely using computer vision, object detection, and voice feedback.

The system detects obstacles and important objects in real-time and provides audio guidance to improve independence and safety.

🌍 Problem Statement

Visually impaired individuals face many challenges while navigating environments independently.

Common problems include:

Difficulty detecting obstacles

Risk of collisions

Lack of real-time environmental awareness

Dependence on others for navigation

Traditional assistive tools such as white canes provide limited information about surroundings.

💡 Solution

The AI Blind Assistant uses computer vision and artificial intelligence to detect objects in real-time and provide voice guidance to users.

The system works using a camera connected to a mini-computer that analyzes the environment and informs the user through audio output.

Example alerts:

“Person ahead”

“Obstacle on the left”

“Car approaching”

“Step detected”

This improves safety and independence for visually impaired individuals.

🧠 Key Features

✔ Real-time object detection in multilingual
✔ Voice guidance for navigation
✔ Obstacle detection
✔ Portable hardware device
✔ Low-cost assistive technology
✔ Easy to use interface

🏗️ System Architecture
Camera
   ↓
Raspberry Pi
   ↓
AI Object Detection Model
   ↓
Object Identification
   ↓
Text-to-Speech Conversion
   ↓
Audio Output to User


⚙️ Hardware Components

Raspberry Pi

Camera Module

Ultrasonic Sensor

Speaker / Earphones

Battery / Power Bank


💻 Software Stack

Programming Language

Python

Libraries and Frameworks

OpenCV

YOLOv8

NumPy

Text-to-Speech (gTTS or pyttsx3)

Development Tools

VS Code

Raspberry Pi OS

🖥️ Current Demo Setup (Laptop)
Laptop / Desktop (Ubuntu Linux)
├── Webcam  (USB or built-in)
├── Microphone  (built-in or USB)
├── Speakers / Headphones
└── Browser → http://localhost:5000

🍓 Target Hardware Setup (Raspberry Pi)
Raspberry Pi 4 / 5
├── Pi Camera Module v3  ← mounted on chest strap or lanyard
├── USB Microphone       ← collar clip or lapel
├── Earphone             ← 3.5mm audio jack
├── GPIO Push Button     ← wrist band or pocket
├── Power Bank           ← belt or bag
└── Self Hotspot         ← Pi creates its own WiFi network

📁 Project Structure
blind-assistant/
│
├── server.py              ← Main backend (Flask + YOLO-World + TTS + STT)
├── index.html             ← Web frontend UI
├── README.md              ← This file
│
├── pi_setup/              ← Raspberry Pi scripts (Coming Soon)
│   ├── install.sh         ← One-click Pi setup script
│   ├── autostart.sh       ← Auto-launch on boot
│   ├── gpio_button.py     ← Physical button trigger handler
│   └── config.yaml        ← Hardware configuration file
│
└── models/                ← AI models (auto-downloaded on first run)
    └── yolov8s-worldv2.pt ← YOLO-World detection model (~100MB)

📸 Example Output

Detected objects may include:

Person

Car

Chair

Door

Stairs

Voice output example:

"Person detected in front"

🚀 Future Improvements

GPS navigation integration

Smart glasses integration

Mobile app connectivity

Edge AI optimization

Multi-language voice support

🌱 Impact

This project supports inclusive technology and accessibility by helping visually impaired individuals navigate safely without constant assistance.

It promotes:

Independence

Safety

Accessibility

Smart assistive technology

Check this out project in https://youtu.be/_KO74FWE7_8
