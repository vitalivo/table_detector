import pytest
from src.tracker import TableEvent, TableState
from src.analytics import TableAnalytics


@pytest.fixture
def analytics():
    return TableAnalytics()


def _make_event(state: TableState, ts: float, frame: int = 0) -> TableEvent:
    return TableEvent(state=state, timestamp_sec=ts, frame_number=frame)


def test_build_returns_dataframe(analytics):
    events = [
        _make_event(TableState.EMPTY, 0.0),
        _make_event(TableState.APPROACH, 5.0),
    ]
    df = analytics.build(events)
    assert len(df) == 2
    assert "state" in df.columns
    assert "timestamp_sec" in df.columns


def test_avg_wait_time_computed_correctly(analytics):
    events = [
        _make_event(TableState.EMPTY, 0.0),
        _make_event(TableState.APPROACH, 10.0),
        _make_event(TableState.EMPTY, 20.0),
        _make_event(TableState.APPROACH, 25.0),
    ]
    analytics.build(events)
    avg = analytics.compute_avg_wait_time()
    assert avg == pytest.approx(7.5, rel=1e-2)


def test_no_wait_time_without_approach(analytics):
    events = [_make_event(TableState.EMPTY, 0.0)]
    analytics.build(events)
    assert analytics.compute_avg_wait_time() is None


def test_empty_events_returns_none(analytics):
    analytics.build([])
    assert analytics.compute_avg_wait_time() is None


def test_report_saved(analytics, tmp_path):
    events = [
        _make_event(TableState.EMPTY, 0.0),
        _make_event(TableState.APPROACH, 8.0),
    ]
    analytics.build(events)
    path = str(tmp_path / "report.txt")
    analytics.save_report(path)
    content = open(path).read()
    assert "Avg wait time" in content
    assert "8.00" in content
