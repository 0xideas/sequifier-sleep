"""Plot saved Sequifier sleep forecasts. Run: python scripts/visualise_trajectories.py MODEL"""
import argparse
import math
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
KEY = ["sequenceId", "itemPosition"]
ROWS = {"actual": "Annotated", "one": "One step", "greedy": "Greedy rollout", "sample": "Sampled rollout"}
COLORS = {"Wake": "#DCAA56", "N1": "#9CB6C9", "N2": "#468AA4", "N3": "#354C77", "REM": "#B56A93", "[other]": "#878787"}


def read_events(pattern, name, position="targetItemPosition", *, part_prefix=None):
    if part_prefix is None:
        files = sorted(glob(str(pattern)))
    else:
        directory = Path(pattern)
        pattern = directory / f"{part_prefix}*.csv"
        # All three forecast types share a directory. Only the part number may follow the prefix.
        files = sorted(p for p in directory.glob(pattern.name) if p.stem[len(part_prefix):].isdigit())
    if not files:
        raise ValueError(f"Missing {ROWS[name]} data: {pattern}")
    columns = ["sequenceId", position, "stage", "timeDelta"]
    df = pd.concat([pd.read_csv(f, usecols=columns) for f in files], ignore_index=True)
    df = df.rename(columns={position: "itemPosition", "stage": name})
    df[name + "_s"] = df.pop("timeDelta")
    if df.empty or df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"{ROWS[name]} needs unique recording and target positions: {pattern}")
    return df


def load(args):
    directory = OUTPUTS / "predictions" / args.model
    def forecast(override, name, prefix):
        if override:
            return read_events(override, name)
        return read_events(directory, name, part_prefix=prefix)

    one = forecast(args.one_step, "one", "part-")
    greedy = forecast(args.greedy, "greedy", "part-000-autoregressive-part-")
    sampled = forecast(args.sampled, "sample", "part-000-autoregressive-sampled-part-")
    ids = set(greedy.sequenceId)
    if set(sampled.sequenceId) != ids:
        # Older exports encoded 64 draws per recording; retain the first draw.
        sampled = sampled.loc[sampled.sequenceId % 64 == 0].copy()
        sampled["sequenceId"] //= 64
    if set(one.sequenceId) != ids or set(sampled.sequenceId) != ids:
        raise ValueError("The three forecast types must cover the same recordings.")

    truth = read_events(ROOT / "data/events.csv", "actual", "itemPosition")
    eligible = greedy.merge(truth, on=KEY, validate="one_to_one")
    aligned = eligible.merge(sampled, on=KEY, how="left", validate="one_to_one")
    if aligned["sample"].isna().any():
        raise ValueError("Sampled rollout is missing annotated targets covered by the greedy rollout.")
    df = aligned.merge(one, on=KEY, validate="one_to_one").sort_values(KEY)
    if set(df.sequenceId) != ids:
        raise ValueError("A recording has no matching annotated and forecast positions.")
    seconds = df[[key + "_s" for key in ROWS]].to_numpy()
    if not np.isfinite(seconds).all() or (df["actual_s"] < 0).any():
        raise ValueError("Plotted intervals must be finite and observed durations must be nonnegative.")
    forecast_seconds = ["one_s", "greedy_s", "sample_s"]
    df[forecast_seconds] = df[forecast_seconds].clip(lower=0)
    if not df[list(ROWS)].isin(list(COLORS)).all().all():
        raise ValueError("Unrecognized sleep stage in matched data.")
    return df, len(eligible)


def render(df, eligible_count, model, timed, path):
    groups = df.groupby("sequenceId", sort=True)
    duration_columns = [key + "_s" for key in ROWS]
    longest = groups[duration_columns].sum().to_numpy().max() / 3600 if timed else groups.size().max()
    unit = 10 ** math.floor(math.log10(max(longest, 1) / 8))
    tick = next(n * unit for n in (1, 2, 5, 10) if n * unit >= longest / 8)
    if not timed:
        tick = max(1, tick)
    limit = max(tick, math.ceil(longest / tick) * tick)
    left, span, top, block = 525, 2850, 320, 194
    image = Image.new("RGB", (left + span + 180, top + len(groups) * block + 50), "#FBFAF5")
    draw = ImageDraw.Draw(image)
    fonts = {n: ImageFont.load_default(size=n) for n in (25, 30, 34, 60)}

    def label(x, y, text, size=30, anchor="lm"):
        draw.text((x, y), text, font=fonts[size], fill="#172F39", anchor=anchor)

    axis = "Summed waits for plotted events (hours)" if timed else "Plotted events"
    label(45, 54, f"{model} trajectories by {'elapsed time' if timed else 'event order'}", 60)
    caption = "Width shows the wait until the stage entered at the right edge." if timed else "Each box shows one stage change."
    label(48, 125, f"{caption}  Sampled rollout uses one trajectory per recording.")
    label(48, 170, f"{len(groups)} recordings  ·  {len(df):,} of {eligible_count:,} annotated rollout positions have all three forecasts.")
    x = 48
    for stage, color in COLORS.items():
        if stage == "[other]" and not df[list(ROWS)].eq(stage).any().any():
            continue
        draw.rectangle((x, 209, x + 24, 233), fill=color)
        label(x + 33, 221, stage)
        x += 73 + round(draw.textlength(stage, font=fonts[30]))
    label(left + span, 221, axis, anchor="rm")
    for i in range(round(limit / tick) + 1):
        x = left + round(span * i * tick / limit)
        label(x, top - 42, f"{i * tick:g}", 25, "mm")
        draw.line((x, top - 22, x, top + len(groups) * block - 15), fill="#D6DED7", width=2)

    recordings = sorted((ROOT / "data/sleep-edfx-1.0.0").glob("*/*-Hypnogram.edf"))
    for i, (seq, group) in enumerate(groups):
        y = top + block * i
        name = recordings[seq].name.split("-")[0] if 0 <= seq < len(recordings) else f"Sequence {seq}"
        label(48, y + 24, name, 34)
        label(48, y + 71, f"{len(group)} events", 25)
        draw.line((45, y - 10, left + span, y - 10), fill="#D6DED7", width=2)
        for j, (key, title) in enumerate(ROWS.items()):
            row_y = y + 44 * j
            widths = group[key + "_s"].to_numpy() / 3600 if timed else np.ones(len(group))
            edges = left + np.rint(np.r_[0, np.cumsum(widths)] * span / limit).astype(int)
            label(left - 20, row_y + 15, title, 30, "rm")
            for a, b, stage in zip(edges[:-1], edges[1:], group[key]):
                if b > a:
                    draw.rectangle((a, row_y, b - 1, row_y + 31), fill=COLORS[stage])
            if timed:
                hours, minutes = divmod(round(widths.sum() * 60), 60)
                label(edges[-1] + 8, row_y + 15, f"{hours}h {minutes:02}m", 25)
    image.save(path, quality=95, subsampling=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Model name used in the inference output paths")
    for flag in ("one-step", "greedy", "sampled"):
        parser.add_argument("--" + flag, help="Override the saved CSV file or quoted glob for this forecast")
    args = parser.parse_args()
    if not args.model or args.model in {".", ".."} or Path(args.model).name != args.model:
        parser.error("Provide a model name without a directory.")
    try:
        df, count = load(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    folder = OUTPUTS / "visualisations" / args.model
    folder.mkdir(parents=True, exist_ok=True)
    for timed, suffix in [(False, "-equal"), (True, "")]:
        path = folder / f"{args.model}-trajectories{suffix}.jpg"
        render(df, count, args.model, timed, path)
        print(path)


if __name__ == "__main__":
    main()
