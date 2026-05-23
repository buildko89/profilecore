import pandas as pd
from typing import Dict, Any, List

class ProfileCoreContext:
    """
    Stores data and logs throughout the analysis pipeline.
    """
    def __init__(self, workspace_dir: str = "workspace"):
        self.workspace_dir = workspace_dir
        self.data: Dict[str, pd.DataFrame] = {}
        self.artifacts: Dict[str, Any] = {}
        self.warnings: List[str] = []
        self.settings: Dict[str, Any] = {}
        self.outputs: Dict[str, List[str]] = {}
        self.logs: List[str] = []
        
    def set_data(self, key: str, df: pd.DataFrame):
        self.data[key] = df
        
    def get_data(self, key: str) -> pd.DataFrame:
        return self.data.get(key)

    def set_artifact(self, key: str, value: Any):
        self.artifacts[key] = value

    def get_artifact(self, key: str, default: Any = None) -> Any:
        return self.artifacts.get(key, default)

    def add_warning(self, message: str):
        self.warnings.append(message)
        self.add_log(f"WARNING: {message}")

    def get_warnings(self) -> List[str]:
        return self.warnings

    def set_setting(self, key: str, value: Any):
        self.settings[key] = value

    def add_output(self, kind: str, path: str):
        self.outputs.setdefault(kind, []).append(path)
    
    def add_log(self, message: str):
        self.logs.append(message)
        print(message)
    
    def get_logs(self) -> List[str]:
        return self.logs
