# Modern Face Recognition with Deep Learning

This repository demonstrates a modern pipeline for face recognition, based on Adam Geitgey’s article *“Machine Learning is Fun! Part 4: Modern Face Recognition with Deep Learning”*.

## Overview

The system consists of four stages:

1. **Face Detection**  
   Detects faces in images using HOG (Histogram of Oriented Gradients) via `dlib`.

2. **Face Alignment**  
   Locates facial landmarks (e.g., eyes, nose, mouth) and applies affine transformations to standardize the face orientation.

3. **Face Embedding**  
   Extracts a fixed-length (128-dimensional) feature vector from each face using a pretrained deep neural network (OpenFace / `face_recognition`).

4. **Classification**  
   Classifies an unknown face by comparing its embedding with known embeddings using a classifier (e.g., SVM).

## Quick Start

```bash
# Clone repo
git clone https://github.com/your-username/modern-face-recognition.git
cd modern-face-recognition

# Install required dependencies
pip install -r requirements.txt
# (e.g., face_recognition, dlib, numpy, scikit-learn, etc.)

# Run the detection + recognition example
python examples/recognize.py --known-dir images/known --unknown image.jpg
