import os
import sys
import pytest
from unittest.mock import patch

# Setup path for testing
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../src'))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import BaseConfig, ConfigLoader

class MockConfig(BaseConfig):
    VAL1, VAL2 = 0, 1
    def __init__(self):
        super().__init__()
        self.str_to_enum = {"val1": self.VAL1, "val2": self.VAL2}
        self.enum_to_str = {self.VAL1: "val1", self.VAL2: "val2"}
        self.backend_env_key = "TEST_BACKEND"
        self.default_backend = self.VAL1
        self.backend = self.VAL1
        self.params = {"dummy_key": "default_val"}
        self.config_dir = "/tmp"

def test_default_values():
    config = MockConfig()
    assert config.params["dummy_key"] == "default_val"

def test_backend_selection():
    config = MockConfig()
    
    os.environ["TEST_BACKEND"] = "val2"
    ConfigLoader.load(config)
    assert config.backend == MockConfig.VAL2
    del os.environ["TEST_BACKEND"]

    os.environ["TEST_BACKEND"] = "VAL1"
    ConfigLoader.load(config)
    assert config.backend == MockConfig.VAL1
    del os.environ["TEST_BACKEND"]
        
def test_backend_lowercasing():
    config = MockConfig()
    os.environ["TEST_BACKEND"] = "Val2"
    ConfigLoader.load(config)
    assert config.backend == MockConfig.VAL2
    del os.environ["TEST_BACKEND"]
