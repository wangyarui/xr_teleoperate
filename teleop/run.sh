#!/bin/bash

python teleop_hand_and_arm.py \
    --display-mode=immersive \
    --input-mode=controller \
    --arm=G1_29 \
    --ee=brainco \
    --img-server-ip=192.168.50.102 \
    --bypass-dds
