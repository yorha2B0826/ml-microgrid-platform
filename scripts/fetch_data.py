"""Fetch and verify the pinned Caltech export."""

from charging.config import RAW_DATA
from charging.data.source import read_data


def main():
    sessions, raw = read_data(RAW_DATA)
    print(f"Verified {raw:,} source records and {len(sessions):,} valid sessions at {RAW_DATA}")


if __name__ == "__main__":
    main()
