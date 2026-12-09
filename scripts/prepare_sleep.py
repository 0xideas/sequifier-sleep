"""Convert the verified Sleep-EDF 1.0.0 hypnograms to Sequifier events."""
import csv
import math
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "sleep-edfx-1.0.0"
STAGES = {
    "Sleep stage W": "Wake",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}


def stage_updates(path):
    data = path.read_bytes()
    header_size = int(data[184:192])
    previous_end = 0
    last_stage = None
    last_update = None
    for annotation in data[header_size:].split(b"\x00"):
        if not annotation:
            continue
        timing, *labels = annotation.decode("ascii").split("\x14")
        for label in filter(None, labels):
            start, duration = map(int, timing.split("\x15"))
            end = start + duration
            if start < previous_end or start % 30 or duration % 30:
                raise ValueError(f"Unexpected epoch timing in {path}: {timing!r}")
            previous_end = end
            if label in {"Movement time", "Sleep stage ?"}:
                continue
            stage = STAGES[label]
            if duration and stage != last_stage:
                elapsed = 0 if last_update is None else start - last_update
                yield stage, elapsed
                last_stage = stage
                last_update = start


def main():
    recordings = sorted(RAW.glob("*/*-Hypnogram.edf"))
    if len(recordings) != 197:
        raise ValueError(f"Expected 197 hypnograms, found {len(recordings)}")
    output = DATA / "events.csv"
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sequenceId", "itemPosition", "stage", "timeDelta"])
        for sequence_id, path in enumerate(recordings):
            for position, (stage, elapsed) in enumerate(stage_updates(path)):
                writer.writerow([sequence_id, position, stage, math.log1p(elapsed)])
    temporary.replace(output)


if __name__ == "__main__":
    main()
