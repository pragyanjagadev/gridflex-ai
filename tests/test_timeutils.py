from datetime import date

from gridflex.timeutils import default_origin_for, delivery_day_intervals, local_hours


def test_normal_day_has_24_intervals():
    assert len(delivery_day_intervals(date(2024, 11, 12))) == 24


def test_dst_spring_forward_has_23():
    idx = delivery_day_intervals(date(2025, 3, 30))
    assert len(idx) == 23
    assert local_hours(idx) == list(range(23))


def test_dst_fall_back_has_25():
    assert len(delivery_day_intervals(date(2024, 10, 27))) == 25


def test_intervals_are_utc_and_start_at_local_midnight():
    idx = delivery_day_intervals(date(2024, 7, 1))
    assert str(idx.tz) == "UTC"
    assert idx[0].tz_convert("Europe/Berlin").hour == 0


def test_origin_example_lead_times_14_to_37():
    # DR §4.1: Monday 10:00 -> Tuesday 00:00..23:00 => leads 14..37 h
    origin = default_origin_for(date(2024, 11, 12))  # Tue delivery, Mon origin
    idx = delivery_day_intervals(date(2024, 11, 12))
    leads = [(t - origin).total_seconds() / 3600 for t in idx]
    assert leads[0] == 14 and leads[-1] == 37
