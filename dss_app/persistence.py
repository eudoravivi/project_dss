"""
Trwałość modeli i automatyczna aktualizacja (retraining).

`ModelStore` zapisuje (joblib) najlepszy estymator oraz metadane potoku (hiperparametry
wszystkich modeli ML, konfigurację, listę cech, metryki). Ponowne trenowanie
(`PipelineConfig.retrain=True`) wczytuje ostatnie hiperparametry i pomija kosztowne
strojenie Optuna — model jest szybko uczony od nowa na świeżych danych.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib


def _default_root() -> Path:
    return Path(os.environ.get("DSS_MODEL_STORE", Path.home() / ".demand_dss" / "models"))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "dataset"


def _json_safe(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and getattr(obj, "shape", None) == ():
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class ModelStore:
    """Prosty rejestr modeli: katalog per zbiór danych, wskaźnik `latest.json`."""

    def __init__(self, root: Optional[str] = None) -> None:
        self.root = Path(root) if root else _default_root()

    def _dir(self, label: str) -> Path:
        d = self.root / _slug(label)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(
        self,
        label: str,
        estimators: Dict[str, Any],
        meta: Dict[str, Any],
    ) -> Path:
        d = self._dir(label)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_file = d / f"model_{stamp}.joblib"
        joblib.dump({"estimators": estimators}, model_file, compress=3)

        meta_out = dict(_json_safe(meta))
        meta_out["created_at"] = datetime.now().isoformat(timespec="seconds")
        meta_out["model_file"] = model_file.name
        (d / f"meta_{stamp}.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (d / "latest.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Rotacja: zachowaj 5 ostatnich wersji
        versions = sorted(d.glob("model_*.joblib"))
        for old in versions[:-5]:
            old.unlink(missing_ok=True)
            (d / old.name.replace("model_", "meta_").replace(".joblib", ".json")).unlink(missing_ok=True)
        return model_file

    def load_latest_meta(self, label: str) -> Optional[Dict[str, Any]]:
        f = self._dir(label) / "latest.json"
        if not f.is_file():
            return None
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def load_latest_estimators(self, label: str) -> Optional[Dict[str, Any]]:
        meta = self.load_latest_meta(label)
        if not meta:
            return None
        f = self._dir(label) / str(meta.get("model_file", ""))
        if not f.is_file():
            return None
        return joblib.load(f).get("estimators")
