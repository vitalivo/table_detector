import pytest
from config import TrackerConfig
from src.tracker import TableStateTracker, TableState


@pytest.fixture
def tracker():
    cfg = TrackerConfig(empty_frames_to_confirm=3, occupied_frames_to_confirm=2)
    return TableStateTracker(cfg)


def test_initial_state_is_empty(tracker):
    assert tracker.current_state == TableState.EMPTY


def test_person_triggers_approach_from_empty(tracker):
    for i in range(2):
        event = tracker.update(True, i, float(i))
    assert tracker.current_state == TableState.APPROACH


def test_sustained_person_becomes_occupied(tracker):
    tracker.update(True, 0, 0.0)
    tracker.update(True, 1, 1.0)
    tracker.update(True, 2, 2.0)
    assert tracker.current_state == TableState.OCCUPIED


def test_person_leaves_becomes_empty(tracker):
    for i in range(2):
        tracker.update(True, i, float(i))
    for i in range(3):
        event = tracker.update(False, i + 2, float(i + 2))
    assert tracker.current_state == TableState.EMPTY


def test_events_are_recorded(tracker):
    for i in range(2):
        tracker.update(True, i, float(i))
    assert len(tracker.events) >= 1


def test_no_duplicate_state_events(tracker):
    tracker.update(False, 0, 0.0)
    tracker.update(False, 1, 1.0)
    assert len(tracker.events) == 0


def test_approach_emitted_once_then_occupied(tracker):
    for i in range(5):
        tracker.update(True, i, float(i))
    states = [e.state for e in tracker.events]
    assert TableState.APPROACH in states
    assert states.index(TableState.APPROACH) < states.index(TableState.OCCUPIED) \
        if TableState.OCCUPIED in states else True
