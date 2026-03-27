from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional

from config import TrackerConfig


class TableState(Enum):
    EMPTY = auto()
    OCCUPIED = auto()
    APPROACH = auto()


@dataclass
class TableEvent:
    state: TableState
    timestamp_sec: float
    frame_number: int


class TableStateTracker:
    def __init__(self, cfg: TrackerConfig):
        self._cfg = cfg
        self._state = TableState.EMPTY
        self._empty_counter = 0
        self._occupied_counter = 0
        self._events: List[TableEvent] = []

    @property
    def current_state(self) -> TableState:
        return self._state

    @property
    def events(self) -> List[TableEvent]:
        return list(self._events)

    def update(self, person_present: bool, frame_number: int, ts: float) -> Optional[TableEvent]:
        self._update_counters(person_present)
        new_state = self._resolve(person_present)
        if new_state == self._state:
            return None
        event = TableEvent(state=new_state, timestamp_sec=ts, frame_number=frame_number)
        self._events.append(event)
        self._state = new_state
        return event

    def _update_counters(self, person_present: bool) -> None:
        if person_present:
            self._empty_counter = 0
            self._occupied_counter += 1
        else:
            self._occupied_counter = 0
            self._empty_counter += 1

    def _resolve(self, person_present: bool) -> TableState:
        if person_present and self._occupied_counter >= self._cfg.occupied_frames_to_confirm:
            return TableState.APPROACH if self._state == TableState.EMPTY else TableState.OCCUPIED
        if not person_present and self._empty_counter >= self._cfg.empty_frames_to_confirm:
            return TableState.EMPTY
        return self._state
