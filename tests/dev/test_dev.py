"""Tests for lair.dev (development helpers)."""

import pytest

from lair.dev import Timer, public_attrs


class _Sample:
    def __init__(self):
        self.visible = 1
        self._hidden = 2

    def method(self):
        return None

    def _private_method(self):
        return None


def test_public_attrs_excludes_underscored():
    attrs = public_attrs(_Sample())
    assert "visible" in attrs
    assert "method" in attrs
    assert "_hidden" not in attrs
    assert "_private_method" not in attrs
    assert not any(a.startswith("_") for a in attrs)


def test_public_attrs_returns_list():
    assert isinstance(public_attrs(object()), list)


class TestTimer:
    def test_context_manager_returns_timer(self):
        with Timer(logger=None) as t:
            assert isinstance(t, Timer)

    def test_stop_without_start_raises(self):
        timer = Timer(logger=None)
        with pytest.raises(Timer.TimerError):
            timer.stop()

    def test_double_start_raises(self):
        timer = Timer(logger=None)
        timer.start()
        with pytest.raises(Timer.TimerError):
            timer.start()

    def test_logger_gets_the_formatted_elapsed_time(self):
        messages = []
        with Timer(text="took {:.1f} s", logger=messages.append) as t:
            pass
        assert t._start_time is None  # stopped on exit
        assert len(messages) == 1
        assert messages[0].startswith("took ") and messages[0].endswith(" s")
        assert float(messages[0].split()[1]) >= 0.0

    def test_elapsed_is_nonnegative(self):
        timer = Timer(logger=None)
        timer.start()
        assert timer.stop() >= 0.0


class TestTimerAccumulation:
    def test_named_timer_accumulates(self):
        Timer(name="acc", logger=None).reset_timers()
        with Timer(name="acc", logger=None):
            pass
        assert "acc" in Timer.timers
        assert Timer.timers["acc"] >= 0.0

    def test_existing_timer_survives_reset(self):
        t = Timer(name="survivor", logger=None)
        t.reset_timers()
        with t:  # used to raise KeyError: the name was gone from the new dict
            pass
        assert Timer.timers["survivor"] >= 0.0
