from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Set

import pandas as pd


@dataclass
class DatasetBundle:
    """Kontener przekazywany między loaderem, potokiem cech i silnikiem ML."""

    name: str
    df: pd.DataFrame
    horizon: int = 28
    metadata: Dict[str, Any] = field(default_factory=dict)
    _present_cols: Set[str] = field(default_factory=set)
