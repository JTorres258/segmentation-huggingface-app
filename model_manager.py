import os
import cv2
import torch
from ultralytics import YOLO

class ModelManager:
    def __init__(self, model_name='yolo11n-seg.pt'):
        self.base_model_name = model_name
        self.current_model = None
        self.device = 'cpu'
        self.quantization = None # None (PyTorch), 'fp32', 'fp16', 'int8'
        
        # Load default CPU model initially
        self.load_model(device='cpu')

    def load_model(self, device='cpu', quantization=None):
        """
        Load the model based on device and quantization preferences.
        If TensorRT engine is requested but missing, export it first.
        """
        print(f"Loading model: device={device}, quantization={quantization}")
        self.device = device
        self.quantization = quantization
        
        try:
            if device == 'cpu':
                # Standard PyTorch model on CPU
                self.current_model = YOLO(self.base_model_name)
                self.current_model.to('cpu')
            
            elif device == 'cuda':
                if quantization is None:
                    # Standard PyTorch model on GPU
                    self.current_model = YOLO(self.base_model_name)
                    self.current_model.to('cuda')
                else:
                    # TensorRT Engine
                    engine_path = self._get_engine_path(quantization)
                    
                    if not os.path.exists(engine_path):
                        print(f"Engine {engine_path} not found. Starting export...")
                        self._export_engine(quantization)
                    
                    # Load the exported engine
                    # Ultralytics loads engines by passing the .engine file path
                    self.current_model = YOLO(engine_path)
            
            print(f"Successfully loaded model for {device} {quantization}")
            return True, "Model loaded successfully."

        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to CPU if something fails
            self.current_model = YOLO(self.base_model_name)
            self.current_model.to('cpu')
            self.device = 'cpu'
            self.quantization = None
            return False, f"Error: {str(e)}"

    def _get_engine_path(self, quantization):
        """Construct the expected .engine filename based on quantization."""
        base = os.path.splitext(self.base_model_name)[0]
        # Ultralytics naming convention:
        # standard export: {model}.engine
        # But we need to distinguish precisions. 
        # Actually, Ultralytics export generates filenames like 'yolo11n-seg.engine'.
        # If we want multiple versions, we might need to simplify or rename them, 
        # but Ultralytics export command handles 'int8' and 'half' arguments.
        # It usually outputs to the same dir. 
        # Let's rely on Ultralytics default naming or rename if we need collision avoidance.
        # For simplicity in this demo, we assume the user manages or we just use the default.
        # However, to support switching, we should probably rename them after export 
        # OR just use the distinct names if Ultralytics supports them.
        # 
        # Looking at Ultralytics docs: 
        # half=True -> .engine (FP16)
        # int8=True -> .engine (INT8)
        # They often overwrite if names collide. 
        # We will wrap logic: rename file after export to keep them distinct.
        
        return f"{base}_{quantization}.engine"

    def _export_engine(self, quantization):
        """
        Export the model to TensorRT engine with specified quantization.
        """
        # Load fresh PyTorch model for export
        model = YOLO(self.base_model_name)
        
        args = {
            'format': 'engine',
            'device': 0,
            'verbose': True
        }

        if quantization == 'fp16':
            args['half'] = True
        elif quantization == 'int8':
            args['int8'] = True
            args['data'] = 'coco8-seg.yaml' # Use a small dataset for calibration
        
        # Determine the name Ultralytics will produce
        # Ideally we check the return of export()
        exported_path = model.export(**args)
        
        # Rename to our convention to avoid overwrites and allow switching
        target_path = self._get_engine_path(quantization)
        
        # exported_path might be a string path or list. Usually string.
        if exported_path and isinstance(exported_path, str) and os.path.exists(exported_path):
            # If the name is already what we want (unlikely if we define custom names), skip
            if os.path.abspath(exported_path) != os.path.abspath(target_path):
                if os.path.exists(target_path):
                    os.remove(target_path)
                os.rename(exported_path, target_path)
                print(f"Renamed export to {target_path}")
        
    def predict(self, frame):
        """
        Run inference on the frame and return the annotated frame.
        """
        if self.current_model is None:
            return frame

        # Inference
        results = self.current_model(frame, verbose=False)
        
        # Plot results on the frame
        annotated_frame = results[0].plot()
        return annotated_frame
