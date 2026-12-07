# Active visual tracking with a mobile pan/tilt camera

ECE 5240 final project. A holonomic ground robot carries the midterm pinhole camera. A target-state EKF drives a feedback gimbal and a short-horizon base planner. A periodic scan and a stationary feedback gimbal provide two comparisons.

The individual report is [`main.tex`](main.tex), compiled as [`main.pdf`](main.pdf). In Overleaf, set `main.tex` as the main file. It reads the figures in `results/`.

[Technical report (PDF)](main.pdf) · [LaTeX](main.tex) · [Tracking video (MP4)](tracking.mp4) · [Animated comparison (GIF)](tracking.gif) · [All 72 trials](results/trials.csv)

![Paired replay of three policies](tracking.gif)

## Reproduce

Use Python 3.11+ in a virtual environment. From the repository root run:

```sh
python -m pip install -r requirements.txt
python simulate.py
python verify.py
python figures.py
python build_report.py
```

`build_report.py` runs `pdflatex` on `main.tex` twice. The figures use DejaVu Sans. `verify.py` recomputes the 72 trials and checks the rounded values quoted in the report.

## Data and experiment

Each trial has 156 measurements, 0.2 s apart. Within a seed, all policies receive the same potential image noise at each time step. The scenarios vary target motion and occlusion. Each condition uses seeds 0 through 7. The nine seed-0 traces include pose, measurement availability, measured image-plane coordinates (metres), estimate, true position and error. Missing measurements are NaN. The aggregate table reports all-time ground-plane RMSE, availability, longest consecutive missed-sample duration and base travel.

`tracking.mp4` is the turning trial (seed 0) at 8 frames per second, encoded with H.264 and yuv420p, the same export used for the midterm video. `tracking.gif` shows every second observation of that trial. The blue cross is the filter estimate, including predictions during gaps. The colored line connects the robot and target; the short green tick is the camera heading. The report frame of this trial is at 24.0 s, after the fixed sight line has met the box.

## Provenance

`camera.py` preserves the [midterm sensor](https://github.com/SxLiu9/MidtermProject/blob/main/ptcamera/model.py), Git blob 55c373b6da67bbd46e1be85db762816a2cd269ed. The final project adds the mobile platform, causal estimator, constrained viewpoint selection, paired comparisons, derivative verification and the report.
