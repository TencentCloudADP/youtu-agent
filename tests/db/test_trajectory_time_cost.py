from types import SimpleNamespace

from utu.agents.common import TaskRecorder
from utu.db.trajectory_model import TrajectoryModel


def test_from_task_recorder_records_elapsed_time(monkeypatch):
    monkeypatch.setattr("utu.db.trajectory_model.time.monotonic", lambda: 15.0)
    recorder = TaskRecorder(task="hello", trace_id="trace-1")
    recorder._started_at = 10.0
    recorder.final_output = "done"

    trajectory = TrajectoryModel.from_task_recorder(recorder)

    assert trajectory.time_cost == 5.0
    assert trajectory.d_input == "hello"
    assert trajectory.d_output == "done"


def test_from_task_recorder_without_start_leaves_time_cost_empty():
    recorder = SimpleNamespace(
        trace_id="trace-2",
        task="hello",
        input="",
        final_output="done",
        trajectories=[],
    )

    trajectory = TrajectoryModel.from_task_recorder(recorder)

    assert trajectory.time_cost is None


def test_task_recorder_start_is_not_exported():
    recorder = TaskRecorder(task="hello")
    assert "_started_at" not in recorder.to_dict()
    assert isinstance(recorder._started_at, float)
