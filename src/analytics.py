from typing import List, Optional
import pandas as pd

from src.tracker import TableEvent, TableState


class TableAnalytics:
    def __init__(self) -> None:
        self._df: Optional[pd.DataFrame] = None

    def build(self, events: List[TableEvent]) -> pd.DataFrame:
        self._df = pd.DataFrame([
            {
                "frame": e.frame_number,
                "timestamp_sec": round(e.timestamp_sec, 3),
                "state": e.state.name,
            }
            for e in events
        ])
        return self._df

    def compute_avg_wait_time(self) -> Optional[float]:
        if self._df is None or self._df.empty:
            return None
        empty_ts = self._df[self._df["state"] == TableState.EMPTY.name]["timestamp_sec"].tolist()
        approach_ts = self._df[self._df["state"] == TableState.APPROACH.name]["timestamp_sec"].tolist()
        waits = [
            next((a - e for a in approach_ts if a > e), None)
            for e in empty_ts
        ]
        waits = [w for w in waits if w is not None]
        return round(sum(waits) / len(waits), 2) if waits else None

    def save_report(self, path: str) -> None:
        avg = self.compute_avg_wait_time()
        with open(path, "w") as f:
            f.write("=== Table Analytics Report ===\n")
            f.write(f"Total events: {len(self._df) if self._df is not None else 0}\n")
            if avg is not None:
                f.write(f"Avg wait time (empty → approach): {avg:.2f} sec\n")
            else:
                f.write("Not enough data for wait time.\n")
            if self._df is not None and not self._df.empty:
                f.write("\nEvent log:\n")
                f.write(self._df.to_string(index=False))
