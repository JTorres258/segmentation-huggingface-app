# Base Image with CUDA, CuDNN, and TensorRT Support
FROM nvcr.io/nvidia/pytorch:23.10-py3

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Working Directory
WORKDIR /app

# Install system dependencies for OpenCV and builds
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Strict Virtual Environment Setup (PEP 668 compliance)
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Upgrade pip inside the venv
RUN pip install --upgrade pip

# Copy Requirements and Install
COPY requirements.txt .
RUN pip install -r requirements.txt

# Pre-load YOLO11 models (Downloads during build to allow offline usage)
# We run a small script to trigger the download of the model weight file
RUN python3 -c "from ultralytics import YOLO; YOLO('yolo11n-seg.pt')"

# Copy Application Code
COPY . .

# Expose Port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
