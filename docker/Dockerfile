ARG ROS_DISTRO=humble
FROM osrf/ros:${ROS_DISTRO}-desktop


ARG USER=ros
USER root
# Tell docker we want to use bash instead of sh in general
SHELL ["/bin/bash", "-c"]

# Create and configure a new user
RUN apt update --fix-missing && apt upgrade -y && apt clean
RUN apt install -y sudo
# Create user with no password and add to sudo group
RUN useradd -m ${USER} && \
    usermod -aG sudo ${USER} && \
    echo "${USER} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# User provided arguments
ARG HOST_GID=1000
ARG GIT_NAME=""
ARG GIT_EMAIL=""
ARG USE_SIMD=OFF
### Add the user to the current GID of the host to avoid permisson issues in volumes
ENV USER_GROUP=${USER}
RUN if [ "HOST_GID" != "1000"] ; \
    then groupadd --gid ${HOST_GID} host_group && \
    usermod ${USER} -g ${HOST_GID} && \ 
    usermod ${USER} -a -G ${USER_GROUP}; fi

# Install catkin tools
RUN apt update --fix-missing && apt upgrade -y && apt clean
RUN apt install -y \
    git \
    python3 \
    openssh-client \
    python3-pip \
    ros-${ROS_DISTRO}-ros2-control \
    ros-${ROS_DISTRO}-ros2-controllers \ 
    ros-${ROS_DISTRO}-moveit \ 
    ros-${ROS_DISTRO}-moveit-planners-chomp \ 
    ros-${ROS_DISTRO}-joint-state-publisher-gui \ 
    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    python3-rosdep \ 
    python3-bloom \
    # Needed for ruckig
    build-essential \
    cmake \
    python3.10-dev \
    # debug 
    ros-${ROS_DISTRO}-plotjuggler-ros \
    xdotool

RUN pip3 install --upgrade pip setuptools wheel packaging
RUN pip3 install numpy==1.23.5
RUN pip3 install pybullet pandas matplotlib prettytable ruckig pyserial minimalmodbus pynput

# Add Robotpkg repository for pinocchio
RUN echo "deb [arch=amd64] http://robotpkg.openrobots.org/packages/debian/pub $(lsb_release -cs) robotpkg" | sudo tee /etc/apt/sources.list.d/robotpkg.list
RUN curl http://robotpkg.openrobots.org/packages/debian/robotpkg.key | sudo apt-key add -
RUN sudo apt update -y && sudo apt install -qqy robotpkg-py310-pinocchio

# WORKDIR /home/${USER}
# Install CPP dependencies
# COPY ./dependencies/cpp_debs ./dependencies/cpp_debs
# WORKDIR /home/${USER}/dependencies/cpp_debs
# RUN chmod +x ./installation_script.sh 
# RUN ./installation_script.sh 


USER ${USER}

# # robotiq
# WORKDIR /home/${USER}/ros2_ws/src
# RUN git clone https://gitioc.upc.edu/ros2tutorials/robotiq_85_gripper.git

# Copy working folder inside docker
WORKDIR /home/${USER}/ros2_ws/src
COPY ../throw_flip_demo ./throw_flip_demo
COPY ../throw_flip_demo_interfaces ./throw_flip_demo_interfaces
# COPY ./neura_robot_description ./neura_robot_description
# COPY ./moveit_maira7m ./moveit_maira7m
# COPY ./neura_service ./neura_service
# COPY ./neura_driver ./neura_driver
# COPY ./robot_description ./robot_description
# COPY ./neura_throwing ./neura_throwing

# Ensure correct ownership of the workspace
USER root
RUN chown -R ${USER}:${USER} /home/${USER}
USER ${USER}

# # Build the workspace and source the devel/setup.bash
# WORKDIR /home/${USER}/ros2_ws
RUN rosdep update
RUN rosdep install --from-paths /home/${USER}/ros2_ws/src --ignore-src -r -y


ENV PYTHONPATH "${PYTHONPATH}:/opt/openrobots/lib/python3.10/site-packages/"
    
RUN cd /home/${USER}/ros2_ws && \
    source /opt/ros/${ROS_DISTRO}/setup.bash && \
    colcon build && \
    source install/setup.bash

# #-------------------------------------------------------------------------------

RUN echo "cd /home/${USER}/ros2_ws && \
source /opt/ros/${ROS_DISTRO}/setup.bash&& \
source install/setup.bash"  >> ${HOME}/.bashrc ;


USER ${USER}
CMD [ "bash" ]
