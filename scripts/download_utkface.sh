#!/bin/bash
# Script to download UTKFace dataset
# Note: This relies on a public direct link. If it fails, please download manually.

DATA_DIR="data/UTKFace"
mkdir -p $DATA_DIR

echo "Please download the UTKFace dataset manually if this script fails."
echo "Visit: https://susanqq.github.io/UTKFace/"
echo "For this repo, we expect images in $DATA_DIR with format: age_gender_race_date.jpg"

# Download from Hugging Face mirror
wget -O data/UTKFace.tar.gz https://huggingface.co/datasets/py97/UTKFace-Cropped/resolve/main/UTKFace.tar.gz
tar -xzf data/UTKFace.tar.gz -C data/
rm data/UTKFace.tar.gz
