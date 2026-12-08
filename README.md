# Robot Trajectory Optimization with Deep Learning (2-Link Arm)

This project replaces a slow numerical trajectory optimizer with a learned surrogate model. It plans
minimum-acceleration joint trajectories for a 2-link planar arm with SciPy SLSQP, then trains a PyTorch
MLP to predict the same trajectories directly from the start and end joint angles.

| Method | Time per trajectory | Error |
|---|---|---|
| SciPy SLSQP (ground truth) | 1.20 s (mean) | - |
| PyTorch MLP | 0.44 ms | MSE < 0.01 rad² |

That is about **2700× faster**. The project won 1st prize at the IIT Kanpur AME Winter Project final
evaluation by Prof. Abhishek Sarkar.

## How it works

1. **Optimize** (`Generate_dataset.py`): Each trajectory has 50 waypoints over 2 s. SLSQP minimizes the
   sum of squared finite-difference accelerations, with the endpoints fixed by equality constraints.
   The script samples 500 random start and end configurations in [-π, π].
2. **Learn** (`Train_model.py`): An MLP (4 → 128 → 256 → 256 → 100) maps `[q_start, q_end]` to all
   50 × 2 joint angles. It uses an 80/20 train/test split, saves `trajectory_net.pth` and plots
   `training_curve.png`.
3. **Compare** (`App.py`): A Streamlit dashboard shows the optimized and learned trajectories side by
   side, in joint space and in Cartesian space.

## Run it

```bash
pip install -r requirements.txt
python Generate_dataset.py      # writes X.npy, Y.npy (500 samples, about 10 min)
python Train_model.py           # writes trajectory_net.pth and training_curve.png
streamlit run App.py            # opens the dashboard
```

## Background

`Assignment1.md` to `Assignment4.md` record how the project was built: forward kinematics, joint-space
trajectory generation, numerical optimization, and then the learning-based predictor.

## Links

- [Presentation](https://prezi.com/view/Pb28tPowAxFLpLFGDpJC/?referral_token=YUKzzDlnB3FN)
