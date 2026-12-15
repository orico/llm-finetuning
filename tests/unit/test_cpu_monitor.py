from ftbench.governor.resources import CpuMonitor, Reading


def reading(time: float, cpu: float) -> Reading:
    return Reading(
        time=time, wall_time=time, cpu_percent=cpu, memory_free_bytes=1, disk_free_bytes=1
    )


def test_average_covers_only_the_window_and_over_limit_time_is_remembered() -> None:
    monitor = CpuMonitor(window_s=10, limit_percent=80)

    assert monitor.snapshot(reading(0, 90)).cpu_over_limit_since == 0
    assert monitor.snapshot(reading(5, 90)).cpu_over_limit_since == 0
    calm = monitor.snapshot(reading(20, 10))
    assert calm.cpu_percent == 10
    assert calm.cpu_over_limit_since is None
