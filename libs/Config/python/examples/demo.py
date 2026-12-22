import os
import sys

# Setup path for demo
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../src'))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import BaseConfig, ConfigLoader

class DemoConfig(BaseConfig):
    DUMMY1, DUMMY2 = 0, 1
    
    def __init__(self):
        super().__init__()
        self.backend_env_key = "DEMO_BACKEND"
        self.default_backend = self.DUMMY1
        self.backend = self.DUMMY1
        self.config_dir = "configs"
        
        self.str_to_enum = {"dummy1": self.DUMMY1, "dummy2": self.DUMMY2}
        self.enum_to_str = {self.DUMMY1: "dummy1", self.DUMMY2: "dummy2"}
        
        self.required_keys = ["model_path"]
        self.params = {
            "confidence_threshold": "0.5",
            "iou_threshold": "0.4"
        }

def run_demo():
    print("--- Config Library Python Demo ---")
    config = DemoConfig()
    
    # Simulate environment variable override (should be lowercased automatically)
    os.environ["DEMO_BACKEND"] = "DUMMY2"
    
    print(f"Default backend: {config.get_default_backend_name()}")
    
    # Attempt to load (will fallback to env or default if files missing)
    ConfigLoader.load(config)
    
    print(f"Selected backend: {config.get_backend_name()}")
    print(f"Parameters: {config.params}")
    print(f"Extra Parameters: {config.extra_params}")

if __name__ == "__main__":
    run_demo()
