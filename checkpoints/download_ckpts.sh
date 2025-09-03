#!/bin/bash

# Download SAM 2.1 checkpoints
echo "Downloading SAM 2.1 checkpoints..."

wget -O sam2.1_hiera_tiny.pt "https://github.com/facebookresearch/sam2/releases/download/v1.0/sam2.1_hiera_tiny.pt"
wget -O sam2.1_hiera_small.pt "https://github.com/facebookresearch/sam2/releases/download/v1.0/sam2.1_hiera_small.pt"
wget -O sam2.1_hiera_base_plus.pt "https://github.com/facebookresearch/sam2/releases/download/v1.0/sam2.1_hiera_base_plus.pt"
wget -O sam2.1_hiera_large.pt "https://github.com/facebookresearch/sam2/releases/download/v1.0/sam2.1_hiera_large.pt"

echo "Download complete!"
