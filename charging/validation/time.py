from datetime import date, timedelta

from charging.data.source import TEST_FROM, VALID_FROM, local_midnight


def split(sessions):
    return {
        "train": [s for s in sessions if s.date < VALID_FROM and s.departure <= local_midnight(VALID_FROM)],
        "validation": [
            s
            for s in sessions
            if VALID_FROM <= s.date < TEST_FROM and s.departure <= local_midnight(TEST_FROM)
        ],
        "test": [s for s in sessions if s.date >= TEST_FROM],
    }


def horizon_dates(start, end, size=7):
    while start < end:
        stop = min(start + timedelta(days=size), end)
        yield start, stop
        start = stop


def months(rows):
    starts = sorted({date(s.date.year, s.date.month, 1) for s in rows})
    for start in starts:
        yield start, [s for s in rows if (s.date.year, s.date.month) == (start.year, start.month)]


def available_before(sessions, start):
    cutoff = local_midnight(start)
    return [session for session in sessions if session.date < start and session.departure <= cutoff]
