# Neuroblastoma Focused Ultrasound (FUS) Simulation

A 3D pediatric neuroblastoma digital twin generator and k-Wave focused ultrasound (FUS) acoustic targetability simulation.

![Organic 3D Digital Twin](Organic_Digital_Twin_Final.png)

![k-Wave 3D Targetability Result](kWave_Targetability_Result.png)

## Repository Contents

- `generate_twin.py` — Segments anatomy and tumor regions from `image.png`, constructs a 3D digital twin (`128 × 128 × 256`, `2.5 mm` voxel spacing), and exports CT DICOM slices (`Pediatric_Neuroblastoma_DICOM/`) plus `kwave_digital_twin.mat`.
- `Wave_sim.m` — Runs a 3D continuous-wave FUS simulation (`100 kHz`, `0.5 MPa`, `64 × 64 × 64` tumor ROI) in MATLAB using k-Wave, prints quantitative targetability metrics to `metrics_summary.txt`, and saves the 3D propagation and `-6 dB` focal zone animation to `Neuroblastoma_3D_Continuous_Wave.mp4`.
- `Interactive_Digital_Twin.fig` — Saved MATLAB 3D figure of the digital twin.

## Prerequisites

- **Python 3** with `numpy`, `opencv-python`, `pydicom`, and `scipy`
- **MATLAB** with the **[k-Wave Toolbox](http://www.k-wave.org/)** installed separately and added to your MATLAB path (the toolbox and large generated `.mat`/`.mp4`/DICOM files are excluded via `.gitignore`)

## How to Run

### 1. Generate the 3D Digital Twin (Python)

Install the Python dependencies and run `generate_twin.py` from the repository root (requires `image.png`):

```bash
pip install numpy opencv-python pydicom scipy
python generate_twin.py
```

This generates:
- `Pediatric_Neuroblastoma_DICOM/slice_000.dcm` … `slice_255.dcm`
- `kwave_digital_twin.mat`

### 2. Run the 3D FUS Simulation (MATLAB + k-Wave)

1. Ensure the **k-Wave Toolbox** is installed separately and on your MATLAB path:
   ```matlab
   addpath(genpath('path/to/k-Wave'));
   ```
2. Run the simulation in MATLAB (loads `kwave_digital_twin_highres.mat` if present, otherwise falls back to `kwave_digital_twin.mat`):
   ```matlab
   Wave_sim
   ```

This runs `kspaceFirstOrder3D`, prints and saves quantitative targetability metrics (`metrics_summary.txt`), visualizes the 3D continuous-wave propagation and `-6 dB` therapeutic focal zone, and writes `Neuroblastoma_3D_Continuous_Wave.mp4`.
