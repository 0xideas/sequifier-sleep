# Modelling sleep phases with sequifier

The task is to model **sleep stage transitions and how long each period lasts** from overnight human sleep recordings. It's a nice problem for getting a feel for sequifier because each event mixes a category (which sleep stage was entered) and a continuous number (how many seconds had passed since the previous transition), and you can go from raw files to trained Transformer forecasts and trajectory plots in just a few commands.

## The idea in 30 seconds

Polysomnography annotations in the [Sleep-EDF Expanded dataset (v1.0.0)](https://physionet.org/content/sleep-edfx/1.0.0/) label sleep in 30-second epochs across five stages (`Wake`, `N1`, `N2`, `N3`, `REM`). `Wake` is self explanatory, `N1`, `N2` and `N3` refer to light, medium and deep sleep, respectively, and `REM` stands for "rapid eye movement", a phase of sleep often associated with dreaming.

For this project, we represent consecutive identical epochs as **stage-change events**:

```csv
sequenceId,itemPosition,stage,timeDelta
0,0,Wake,0
0,1,N1,30630
0,2,N2,120
0,3,N3,390
```

- `stage`: the sleep stage entered at this transition
- `timeDelta`: seconds elapsed since the previous stage transition — i.e., the duration of the preceding sleep period (`0` at the start of a recording).

Across 197 recordings, we have 25,327 event records. Our model reads the last 24 transitions and predicts the next `(stage, timeDelta)` pair.

We can infer the resulting model in three different ways: 1 step at a time (`infer.yaml`), autoregressively while always taking the value with the maxium probability (`infer-autoregressive.yaml`) or sampling from the probability distribution for the sleep stage (`infer-autoregressive-sampled.yaml`). These three inference modes allow us to visualise different ways of using a model.

## Project layout

```text
configs/
  preprocess.yaml
  train.yaml
  infer.yaml
  infer-autoregressive.yaml
  infer-autoregressive-sampled.yaml
data/
  events.csv
scripts/
  visualise_trajectories.py         # plots ground truth vs. all three forecast modes
```

## 1. Setup

Install sequifier (Python 3.10+):

```bash
pip install sequifier
```

If you also want to render the trajectory plots at the end, install the plotting dependencies:

```bash
pip install numpy pandas pillow
```

## 2. Preprocess

```bash
sequifier preprocess --config-path configs/preprocess.yaml
```

A few things [`configs/preprocess.yaml`](configs/preprocess.yaml) is doing for us:

- **`split_method: between_sequence`** (`0.8 / 0.1 / 0.1`): keeps whole nights together so a recording never leaks across train (162 nights), validation (20 nights), and test (15 nights).
- **`categorical_columns: [stage]` & `real_columns: [timeDelta]`**: maps stage names to integer IDs and standardizes `timeDelta` using training-split statistics.
- **`window_length: 25` & `max_target_offset: 1`**: slices overlapping windows of 24 context events + 1 next-step target (`window_stride: 1`), writing `data/events-split{0,1,2}.csv` and updating [`configs/metadata_configs/events.json`](configs/metadata_configs/events.json).

## 3. Train

```bash
sequifier train --config-path configs/train.yaml
```

[`configs/train.yaml`](configs/train.yaml) showcases sequifier 4.0's modular layout:

- **`model`**: a tiny 1-layer causal Transformer (`context_length: 24`, `model_dim: 15`, `num_heads: 3`, `hidden_dim: 74`). Under `interfaces.series`, `stage` gets 10 embedding dimensions and `timeDelta` gets 5, and a linear decoder predicts both columns 1 step ahead.
- **`datasets`**: points `events` at the preprocessed CSVs via `configs/metadata_configs/events.json`.
- **`phases.fit` & `plan: [fit]`**: runs 100 epochs of supervised training with `OneCycleLR`, combining `CrossEntropyLoss` for `stage` and `MSELoss` for `timeDelta`, while evaluating on `events.validation` each epoch.

When training finishes, the exported model lives at `models/sleep.pt` (with logs under `logs/sleep/` and checkpoints under `checkpoints/sleep/`).

## 4. Forecast

Now let's run three flavours of inference on the 15 held-out test recordings:

```bash
# 1. One-step ahead (always conditioned on true history)
sequifier infer --config-path configs/infer.yaml

# 2. Greedy autoregressive rollout (142 steps from a 24-event seed)
sequifier infer --config-path configs/infer-autoregressive.yaml

# 3. Sampled autoregressive rollout (samples `stage` instead of taking argmax)
sequifier infer --config-path configs/infer-autoregressive-sampled.yaml
```

Why run all three?

- **One-step** checks next-event accuracy when the model sees real history up to step *t*.
- **Greedy rollout** feeds the model's own predictions back into its 24-step context for up to 142 steps (the length of the longest test night after its seed). It shows what happens when small errors compound and argmax gets conservative.
- **Sampled rollout** adds `sample_from_distribution_columns: [stage]` so each step draws a stage from the model's predicted probabilities rather than always picking the single most likely next stage.

All predictions are written to `outputs/predictions/sleep/`.

## 6. Visualise the trajectories

```bash
python scripts/visualise_trajectories.py sleep
```

This writes two comparison charts to `outputs/visualisations/sleep/`:

- `sleep-trajectories.jpg` — **by elapsed time**: each segment's width is the predicted (or observed) wait `timeDelta` until the next stage change, showing how well rollouts match realistic night durations.
- `sleep-trajectories-equal.jpg` — **by event order**: equal-width boxes per transition, making it easy to spot differences in stage diversity (for example, greedy rollouts settling into repetitive `N2`/`N3` loops vs. sampled rollouts keeping `Wake` and `REM` transitions alive).

The one trained on my laptop looks like this: 

<p align="center">
  <img src="./media/sleep-trajectories-equal.jpg" alt="Sequifier" width="100%">
</p>

