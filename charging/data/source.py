"""Read a pinned public ACN-Data export without retaining user identifiers."""

import json
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import numpy as np

SOURCE = (
    "https://raw.githubusercontent.com/rbalachandar/EV-Charging-Station-Anomaly-Detection/"
    "61bae32f500af09f2088ae6d463e995dae8b184a/data/acndata_sessions.json"
)
DIGEST = "6166e698486e0a3183f1ef3f6112b3885fd6f879aba74415d2a456bb07bc347f"
LOCAL = ZoneInfo("America/Los_Angeles")
VALID_FROM = date(2020, 1, 1)
TEST_FROM = date(2021, 1, 1)
START = date(2019, 1, 2)
END = date(2021, 9, 14)


def local_midnight(day):
    return datetime.combine(day, datetime.min.time(), LOCAL).timestamp() / 3600


@dataclass(frozen=True)
class Session:
    arrival: float
    departure: float
    date: date
    hour: float
    weekday: int
    energy: float
    declared_hours: float
    declared_energy: float
    fast_charge: bool = False

    @property
    def duration(self):
        return self.departure - self.arrival


def read_data(path):
    if not path.exists():
        with urlopen(SOURCE, timeout=45) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected ACN snapshot checksum")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected ACN snapshot checksum")
    unique = {}
    items = json.loads(raw)["_items"]
    for row in items:
        arrival = parsedate_to_datetime(row["connectionTime"])
        departure = parsedate_to_datetime(row["disconnectTime"])
        energy = float(row["kWhDelivered"])
        if departure <= arrival or not np.isfinite(energy) or energy < 0:
            continue
        declarations = []
        for declaration in row.get("userInputs") or []:
            modified = parsedate_to_datetime(declaration["modifiedAt"])
            requested = parsedate_to_datetime(declaration["requestedDeparture"])
            if modified <= arrival < requested:
                declarations.append(
                    (
                        modified,
                        (requested - arrival).total_seconds() / 3600,
                        float(declaration["kWhRequested"]),
                    )
                )
        _, declared_hours, declared_energy = max(declarations, default=(None, -1.0, -1.0))
        local = arrival.astimezone(LOCAL)
        unique[row["sessionID"]] = Session(
            arrival.timestamp() / 3600,
            departure.timestamp() / 3600,
            local.date(),
            local.hour + local.minute / 60 + local.second / 3600,
            local.weekday(),
            energy,
            declared_hours,
            declared_energy,
            row["stationID"] == "2-39-81-4550",
        )
    return sorted(unique.values(), key=lambda row: row.arrival), len(items)
