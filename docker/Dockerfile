FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------
# BASE SYSTEM TOOLS
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y \
    locales \
    lsb-release \
    curl \
    wget \
    gnupg2 \
    git \
    software-properties-common \
    build-essential \
    cmake \
    sudo \
    nano \
    net-tools \
    iputils-ping \
    libssl-dev \
    libusb-1.0-0-dev \
    libglfw3-dev \
    libx11-dev \
    x11-apps

RUN locale-gen en_US en_US.UTF-8
ENV LANG en_US.UTF-8
ENV LC_ALL en_US.UTF-8

# Add universe repo
RUN add-apt-repository universe

# ---------------------------------------------------------
# ADD ROS2 APT KEYS & SOURCES
# ---------------------------------------------------------
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | apt-key add -
RUN echo "deb http://packages.ros.org/ros2/ubuntu jammy main" \
    > /etc/apt/sources.list.d/ros2.list

RUN apt-get update

# ---------------------------------------------------------
# INSTALL ROS2 HUMBLE DESKTOP + GAZEBO + REALSENSE
# ---------------------------------------------------------
RUN apt-get install -y \
    ros-humble-desktop \
    ros-humble-cv-bridge \
    ros-humble-vision-msgs \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-realsense2-camera

# ---------------------------------------------------------
# INSTALL ROS BUILD TOOLS (colcon, rosdep, vcstool)
# ---------------------------------------------------------
RUN apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-vcstool

# Initialize rosdep
RUN rosdep init || true
RUN rosdep update

# ---------------------------------------------------------
# PYTHON / PYTORCH / SEGMENTATION LIBS
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y \
    python3-setuptools \
    python3-wheel

ENV PIP_BREAK_SYSTEM_PACKAGES=1

RUN pip3 install --upgrade pip

# PyTorch CUDA 11.8 (stabil, recommended)
RUN pip3 install \
  torch==2.3.1+cu118 \
  torchvision==0.18.1+cu118 \
  torchaudio==2.3.1+cu118 \
  --index-url https://download.pytorch.org/whl/cu118

RUN pip3 install \
    segmentation-models-pytorch \
    opencv-python \
    numpy

# ---------------------------------------------------------
# CREATE WORKSPACE
# ---------------------------------------------------------
RUN mkdir -p /workspace/ros2_ws/src
WORKDIR /workspace/ros2_ws
