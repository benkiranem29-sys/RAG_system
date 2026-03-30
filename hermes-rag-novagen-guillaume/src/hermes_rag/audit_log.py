from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class AuditLogConfig:
    path: str = "audit/events.jsonl"
    hash_path: str = "audit/last_hash.txt"


class ImmutableAuditLogger:
    def __init__(self, cfg: AuditLogConfig):
        self.cfg = cfg
        os.makedirs(os.path.dirname(cfg.path), exist_ok=True)

    def _read_prev_hash(self) -> str:
        if not os.path.exists(self.cfg.hash_path):
            return "0" * 64
        with open(self.cfg.hash_path, 'r', encoding='utf-8') as f:
            return f.read().strip() or "0" * 64

    def _write_prev_hash(self, value: str) -> None:
        with open(self.cfg.hash_path, 'w', encoding='utf-8') as f:
            f.write(value)

    def append_event(self, event: Dict[str, Any]) -> str:
        prev_hash = self._read_prev_hash()
        event = dict(event)
        event.setdefault("ts_unix", time.time())
        event["prev_hash"] = prev_hash
        canonical = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        event_hash = hashlib.sha256((prev_hash + canonical).encode('utf-8')).hexdigest()
        record = {"hash": event_hash, "event": event}
        with open(self.cfg.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._write_prev_hash(event_hash)
        return event_hash
