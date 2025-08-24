from pathlib import Path
from typing import Union

def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists, creating it if necessary. Returns Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
