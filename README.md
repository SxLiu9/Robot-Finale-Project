# Active visual tracking with a mobile pan/tilt camera

ECE 5240 final project. A holonomic ground robot carries the midterm pinhole camera. A target-state EKF drives a feedback gimbal and a short-horizon base planner. A periodic scan and a stationary feedback gimbal provide two comparisons.

[Technical report (PDF)](report.pdf) · [Editable LaTeX](report.tex) · [Animated comparison (GIF)](tracking.gif) · [All 72 trials](results/trials.csv)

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

The figures use Arial or DejaVu Sans when available. The PDF preview and LaTeX source are generated from the same report sections and CSV results. To independently typeset the editable version, run `pdflatex report.tex` at the repository root. The source includes two PNG figures from results/. Edit the personal author line and review the analysis for the individual submission.

## Data and experiment

Each trial has 156 measurements, 0.2 s apart. Within a seed, all policies receive the same potential image noise at each time step. The scenarios vary target motion and occlusion. Each condition uses seeds 0 through 7. The nine seed-0 traces include pose, measurement availability, measured image-plane coordinates (metres), estimate, true position and error. Missing measurements are NaN. The aggregate table reports all-time ground-plane RMSE, availability, longest consecutive missed-sample duration and base travel.

The replay shows every second observation of the turning case (seed 0), accelerated for viewing. The blue cross is the filter estimate, including predictions during gaps. The colored line connects the robot and target; the short green tick is the camera heading.

## Provenance

`camera.py` preserves the [midterm sensor](https://github.com/SxLiu9/MidtermProject/blob/main/ptcamera/model.py), Git blob 55c373b6da67bbd46e1be85db762816a2cd269ed. The final project adds the mobile platform, causal estimator, constrained viewpoint selection, paired comparisons, derivative verification and presentation.
