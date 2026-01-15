# YOLO11 Real-Time Instance Segmentation (TensorRT + Docker)

This application performs real-time instance segmentation using YOLO11. It supports dynamic switching between CPU and GPU (CUDA) and offers automatic TensorRT optimization (FP32, FP16, INT8) via a web interface.

## Prerequisites

*   Docker (with NVIDIA Container Toolkit)
*   NVIDIA Driver
*   Python 3.8+ (for local run)
*   Webcam

## Project Structure

*   `app.py`: FastAPI backend.
*   `model_manager.py`: Handles model logic and TensorRT export.
*   `templates/index.html`: Web UI.
*   `Dockerfile`: Build definition.

## Quick Start (Docker)

This is the recommended way to run the application to ensure all CUDA libraries and TensorRT versions are compatible.

1.  **Build the Image**
    ```bash
    docker build -t yolo11-seg-app .
    ```

2.  **Run with GPU Support**
    We need to pass the webcam and GPU to the container.
    *   `--gpus all`: Enables GPU.
    *   `--device /dev/video0`: Passes the webcam (check your device path, on Linux).
    *   **Note for Windows (WSL2)**: Passing USB webcams to WSL2 requires `usbipd`. If that is too complex, you may run the core logic locally (see below) or use a video file source modification.

    ```bash
    docker run --gpus all -it -p 8000:8000 --device /dev/video0 yolo11-seg-app
    ```

3.  **Access App**
    Open [http://localhost:8000](http://localhost:8000)

## Running Locally

1.  **Setup Virtual Environment**
    ```bash
    ./setup.sh
    # OR manual:
    python -m venv .venv
    source .venv/Scripts/activate # Windows
    pip install -r requirements.txt
    ```

2.  **Run App**
    ```bash
    uvicorn app:app --host 0.0.0.0 --port 8000
    ```

## Usage

1.  The video stream should appear automatically.
2.  Use the **Device** dropdown to switch to GPU.
3.  When GPU is selected, choose a **TensorRT Precision** (e.g., FP16).
4.  Click **Apply Settings**.
    *   *First time*: The app will trigger an export (converting PyTorch to TensorRT). This may take 1-2 minutes.
    *   *Subsequent times*: It loads the cached `.engine` file instantly.