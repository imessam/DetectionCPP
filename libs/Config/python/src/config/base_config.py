from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any

class BaseConfig(ABC):
    """
    Abstract base configuration class for modules.
    
    Attributes:
        backend (int): The current backend identifier.
        default_backend (int): The default backend identifier.
        backend_env_key (str): Environment variable key to override the backend.
        config_dir (str): Directory where configuration files are located.
        str_to_enum (Dict[str, int]): Mapping from string names to backend values.
        enum_to_str (Dict[int, str]): Mapping from backend values to string names.
        required_keys (List[str]): List of keys that must be present in the config.
        params (Dict[str, str]): Map of optional parameters and their default values.
        extra_params (Dict[str, str]): Map to store additional configuration parameters.
    """
    
    def __init__(self):
        self.backend: int = 0
        self.default_backend: int = 0
        self.backend_env_key: str = ""
        self.config_dir: str = ""
        self.str_to_enum: Dict[str, int] = {}
        self.enum_to_str: Dict[int, str] = {}
        self.required_keys: List[str] = []
        self.params: Dict[str, str] = {}
        self.extra_params: Dict[str, str] = {}

    def get_backend_name(self, backend: Optional[int] = None) -> str:
        """Gets the string representation of a backend.
        
        If backend is None, returns the name of the current backend.
        If a specific backend id is provided (including a sentinel for 'none'),
        returns its name.
        """
        if backend is None:
            target = self.backend
        else:
            target = backend
        return self.enum_to_str.get(target, "")

    def get_default_backend_name(self) -> str:
        """Gets the string representation of the default backend."""
        return self.enum_to_str.get(self.default_backend, "")

    def set_backend(self, name: str):
        """Sets the current backend using its string representation."""
        if name in self.str_to_enum:
            self.backend = self.str_to_enum[name]
        else:
            self.backend = self.default_backend

    def set_backend_by_id(self, backend: int):
        """Sets the current backend using its integer representation."""
        if backend in self.enum_to_str:
            self.backend = backend
        else:
            self.backend = self.default_backend
