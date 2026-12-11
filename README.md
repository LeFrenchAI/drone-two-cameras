# What happens when a drone loses one of its two cameras

> **Companion code and audited ~3 MB ONNX weights for the AMT42 write-up (`/eoir-int8/`).**
> **[Download SHA-256 Verified ONNX Weights (`v1.0-weights`) ->](https://github.com/FrenchToken/drone-two-cameras/releases/tag/v1.0-weights)**

A 48-hour weekend side project (~$3 on one cloud NVIDIA L4 Spot GPU) testing what happens when a drone's color or heat camera bricks mid-flight, and what silently breaks when you shrink the detector down to 3 MB (8-bit) across **8,980 aerial image pairs** and **43,850 seasonal thermal frames**.

<p align="center">
  <img src="assets/hero-summary.png" alt="DroneVehicle 8,980-pair benchmark and silent Static INT8 failure audit" width="100%">
</p>

## TL;DR: the scores first

Many drones carry two cameras to spot vehicles on the ground: a normal color camera (**EO**, electro-optical, like your phone) and a heat camera (**IR**, long-wave infrared, which sees warm engines in pitch darkness). To fit on a small onboard chip, neural networks are shrunk from 32-bit decimal weights (**FP32**) down to 8-bit whole numbers (**Static INT8**, about 3.4x smaller on disk).

The trap is silence: two valid 8-bit exports of the exact same detector both run with zero errors while differing by **45+ accuracy points** (**70.7% vs. 25.4%** clean AP50 on DroneVehicle).

- **What worked:** Starting from the open-source `YOLO26n` detector (`2.5M` parameters), we trained two baselines (thermal-only and simple 4-channel color+thermal stacking) plus a compact **gated fusion** model (`+59K` parameters that blend color and thermal features per image). On `8,980` aerial test pairs (`159,616` vehicles), gated fusion reaches **67.3%** average accuracy across 5 camera conditions in FP32 and **66.0%** in our best 8-bit export (`2.81 MiB`, with a split caveat disclosed below). In FP32 (and recalibrated 8-bit), it beats simple 4-channel fusion across all 6 conditions and survives synthetic thermal washout (`47.4%` vs. `0.0%` for thermal-only), while standard balanced 8-bit roughly ties (`64.9%` vs. `65.0%`).
- **What silently broke:** A misconfigured per-tensor 8-bit export (`2.70 MiB`) ran cleanly with zero errors and collapsed to **25.4%** clean AP50 (`-46.0` pts vs. FP32). Calibrating 8-bit ranges on daytime frames alone looked fine in daylight (`71.5%`) while quietly losing **2.5 points** at night. Hashing every `.onnx` file with SHA-256 also caught ONNX Runtime writing byte-identical files for MinMax and Entropy calibration.
- **What failed and was killed openly:** A pre-registered hypothesis that labeling just **1% of frames** (where FP32 and 8-bit disagree most) could estimate seasonal 8-bit loss within `+/-1.0` point **failed on both datasets** (`38.7%` to `50.7%` miss rate on seasonal thermal video; `21.1%` to `50.3%` on DroneVehicle). At `5%` (exploratory only), disagreement sampling cuts RMSE by `58%` to `77%` vs. random video clips, though it still crosses the `5%` miss bar on broken exports.
- **What is not measured:** Real drone hardware (Jetson Orin TensorRT latency, watts, and thermal throttling). All camera faults here are synthetic.

> **Plain-English metrics:** **AP50** runs from `0%` to `100%` (100% means every vehicle is found with a box covering at least half of the real vehicle and zero false alarms). **5-Condition Avg** is the plain mean of Clean, Pitch Dark, 12 px Shift, Color Dead, and Thermal Washout.

## Quickstart (30-second verification)

Download all five SHA-256 verified ONNX binaries from Release `v1.0-weights`, check their hashes, and run a local CPU smoke test in one command:

```bash
pip install numpy onnxruntime
python scripts/verify_onnx.py --download
```

- **Input tensor:** `images [1, 4, 512, 640]` `float32` in `[0, 1]` (`[R, G, B, Thermal]`)
- **Output tensor:** `preds [1, 9, 6720]` (`[cx, cy, w, h]` + 5 DroneVehicle class scores: `car, freight_car, truck, bus, van`)

---

## Why I built this (and how Gemini 4 Neon + human steering worked)

This weekend project started out of pure curiosity about **Harmattan AI**. At the start, I knew nothing about drones, thermal vision, or onboard chips. Exploring the domain with **Gemini 4 Neon**, I learned that autonomous drones looking for ground vehicles pair **two cameras** side by side (a regular color camera like a phone and a heat camera that sees warm engines in pitch darkness), and that in the field one camera can go dark, wash out, or fail ("brick"). That led to the real question: *what happens when one camera bricks mid-flight, and what silently breaks when you shrink the detector down to a ~3 MB 8-bit file to fit on a tiny onboard chip?*

Normally, jumping into a new vision/quantization domain means spending a week buried in dataset loaders, box converters, and export plumbing before testing a single idea. Building with Gemini 4 Neon shifted the work into an ideation-and-steering symbiosis: reading nine 2024 to 2026 papers together, collecting hypotheses, and steering Neon to build the training, 10-variant INT8 export, and 43,850-frame evaluation loops on ~$3 of cloud GPU.

That is not an argument for "put AI agents everywhere." Fast loops make false confidence even faster, so human steering mattered at three real moments:

- **Cutting dead ends before coding:** Our literature pass killed two already-published ideas right away (RGB-to-thermal distillation and claiming novelty on a camera-quality gate).
- **Auditing a "green" prototype:** A manual audit of the early 4,000-image laptop run caught uneven training schedules, an FP32 lead mistakenly credited to 8-bit, and ONNX Runtime silently emitting **byte-identical graphs** for MinMax and Entropy calibration (same SHA-256 hash).
- **Locking kill rules and stripping overclaims:** Pre-registered pass/kill thresholds killed our `1%` ("100x fewer labels") seasonal audit openly on both datasets, and post-run adversarial audits caught the `val_1469` vs. `train` split confound on our best recalibrated 8-bit file.

With those guardrails locked, the study focused on two concrete questions:

1. **Dual-camera edge resilience in 8-bit:** Can a `~2.8 MiB` Static 8-bit detector shift between color and thermal when one camera degrades, and which calibration choices silently break it?
2. **100x cheaper seasonal audits:** When thermal imagery drifts across seasons, can we estimate true 8-bit loss within `+/-1.0` point by labeling only **1%** of frames where FP32 and 8-bit disagree most?

---

## Datasets & models

Both datasets are public and store **8-bit preprocessed images** (not raw 14-bit thermal sensor streams):

- **DroneVehicle (VisDrone):** `28,439` co-registered aerial color + thermal pairs looking down at five ground-vehicle classes (`17,990` train, `1,469` val, `8,980` test containing `159,616` vehicles). Rotated boxes were converted to upright boxes at `640x512`. Alongside natural **Clean**, **Day**, and **Pitch Dark** splits, we added three deterministic synthetic faults: **Color Dead** (RGB set to zeros), **Thermal Washout** (IR replaced with flat gray `128` + Gaussian noise `sigma=4`), and **12 px Shift** (`12x6 px` RGB shift).
- **LTDv2 (WACV 2026):** `43,850` thermal validation frames across `401` clips filmed over 8 months (January to August) at Aalborg harbor with weather logs. Here we trained nothing and started directly from the authors' published `YOLOv8s` checkpoint (`best.pt`, reproduced to `<0.0001` parity).

All three DroneVehicle models were trained by us from the same `YOLO26n` backbone (`~2.5M` params, 15 epochs, seed `20261202`):

| Role | Model | Architecture & Size | Purpose |
|---|---|---|---|
| **Control 1** | `YOLO26n` Thermal-Only | Standard `YOLO26n` (`2.51M` params, `9.18 MiB` FP32) fed thermal only | Baseline for thermal alone: strong at night, drops to `0%` if thermal washes out |
| **Control 2** | `YOLO26n` Simple 4-Channel | Same backbone (`2.51M` params, `9.18 MiB` FP32 / `2.74 MiB` 8-bit), layer 0 widened to `[R,G,B,IR]`, no gate | Simplest possible dual-camera fusion |
| **Proposed** | `YOLO26n` + Gated Fusion | Same backbone + two tiny stems, local alignment block, learned mixing gate (`+59K` params; `9.40 MiB` FP32 / `2.81 MiB` 8-bit), distilled from a 12-epoch `YOLO26s` teacher | Weights color vs. thermal features per image when one camera degrades |

> **Why published DroneVehicle SOTA is not in this table:** Papers like C2Former, TSFADet, and InfraNet (`~74%` to `82%` clean AP50) use heavy 40M to 150M+ FP32 server backbones, evaluate rotated boxes (OBB), and report clean frames only with no fault tests or 8-bit quantization. Comparing them directly to a `2.81 MiB` upright-box edge model would mix different tasks. On LTDv2, we do start directly from the official published WACV 2026 checkpoint.

---

## Results

### 1. DroneVehicle test split (`8,980` pairs, AP50 %)

| Model & Precision | Size | Clean | Day | Pitch Dark | 12 px Shift | Color Dead | Thermal Washout | **5-Cond. Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Thermal-Only *(Control, FP32)* | 9.18 MiB | **71.9%** | 66.3% | **75.9%** | **71.9%** | **71.9%** | 0.0% | 58.3% |
| Simple 4-Channel *(Control, FP32)* | 9.18 MiB | 70.4% | 66.6% | 74.1% | 69.1% | 67.4% | 48.4% | 65.9% |
| Simple 4-Channel *(Control, 8-bit balanced, 106/106)* | 2.74 MiB | 69.8% | 66.1% | 73.2% | 68.7% | 66.9% | 46.5% | 65.0% |
| **Gated Fusion** *(Proposed, FP32)* | **9.40 MiB** | **71.4%** | **67.3%** | **74.9%** | **70.0%** | **68.8%** | **51.2%** | **67.3%** |
| **Gated Fusion** *(8-bit disagreement recalib, 117/117, val-256)* | **2.81 MiB** | **70.7%** | **66.9%** | **74.1%** | **69.5%** | **68.3%** | **47.4%** | **66.0%** |
| Gated Fusion *(8-bit day-only, train-256)* | 2.81 MiB | 70.5% | 66.8% | 74.0% | 69.1% | 67.8% | 44.2% | 65.1% |
| Gated Fusion *(8-bit balanced day+night, train-256)* | 2.81 MiB | 70.4% | 66.5% | 73.9% | 69.1% | 68.0% | 43.0% | 64.9% |
| Gated Fusion *(Broken per-tensor 8-bit, 0 errors)* | 2.70 MiB | **25.4%** | **15.1%** | **30.3%** | N/A | N/A | N/A | N/A |

Read the trade-off honestly: when thermal is intact, **Thermal-Only still leads slightly** (`71.9%` clean, `75.9%` dark). Adding color slightly dilutes pure thermal accuracy on clean frames, but **Gated Fusion** beats **Simple 4-Channel** across all 6 conditions in FP32 and survives synthetic thermal washout (`51.2%` FP32 / `47.4%` recalibrated 8-bit vs. `0.0%`). With standard balanced calibration, the two 8-bit models roughly tie (`64.9%` vs. `65.0%`).

<p align="center">
  <img src="assets/real-detections.png" alt="Real ONNX detections under daytime synthetic thermal washout on 00450.jpg" width="100%">
</p>

### 2. Static INT8 ablation & SHA-256 catch (`val_1469`)

We exported 10 controlled 8-bit variants of our gated model and hashed every binary with SHA-256. Hashing caught ONNX Runtime silently emitting byte-identical files for MinMax and Entropy calibration. On `val_1469`, day-only calibration looked normal in daylight (`71.5%`) while dropping `-2.5` points at night. Disagreement recalibration won all 6 test regimes (`66.0%` avg), with two caveats disclosed in the Limitations section below.

<p align="center">
  <img src="assets/int8-ablation.png" alt="10-variant Static INT8 audit on DroneVehicle val_1469 and real pitch-dark detections on 00089.jpg" width="100%">
</p>

### 3. Seasonal drift & why the 1% audit hypothesis was killed (`LTDv2`)

On the published WACV 2026 `YOLOv8s` checkpoint (`43,850` frames, 8 months), monthly AP50 swings **21.7 points** between May (`33.8%`) and August (`55.5%`). Standard 8-bit (`42.5 -> 11.0 MiB`) drops `-2.95` pts balanced score; broken per-tensor 8-bit drops `-6.61` pts (up to `-9.8` pts in January).

- **Pre-registered verdict at `1%` labels (`438` frames, 1,000 draws): KILL on both datasets.** Our planned disagreement sampler missed the `+/-1.0` pt bar in **38.7%** of draws on standard 8-bit and **50.7%** on broken 8-bit (DroneVehicle 1%: `21.1%` / `25.0%` pooled, `49.3%` / `50.3%` balanced).
- **Exploratory `5%` budget (`2,192` frames):** Not a pre-registered pass. Planned month-stratified sampling still misses `9.1%` (standard) and `16.3%` (broken). Unstratified disagreement sampling reaches `4.6%` miss rate on standard 8-bit (95% CI `[3.5%, 6.1%]`) and `12.5%` on broken 8-bit, while cutting RMSE by `58%` to `77%` versus random clips.

<p align="center">
  <img src="assets/ltdv2-audit.png" alt="WACV 2026 LTDv2 8-month seasonal drift and 1,000-draw label-budget kill chart" width="100%">
</p>

---

## Honest limitations

This was a fast 48-hour side project built with limited compute (~$3 cloud GPU) and time, not a lab breakthrough or production flight system.

- **No target edge silicon measured:** `2.81 MiB` is an ONNX file size on disk. Speed was only measured on a cloud NVIDIA L4 (`6.74` to `8.48 ms/img`) and CPU (`68.0 ms`, bs=1). End-to-end **Jetson Orin TensorRT latency, power draw (W), and thermal throttling are not measured**.
- **Synthetic faults are not flight failures:** Black RGB, flat gray `128 + noise` IR, and a fixed `12x6 px` translation do not test frozen last-good-frame lockups, lens frost, local sun glare, NUC banding, or depth-dependent 3D gimbal parallax.
- **Gate weight is not a health probability:** Supervised on synthetic faults, it measures feature blending rather than calibrated hardware-health confidence.
- **Narrow scope:** 8-bit preprocessed ground-vehicle images scored one frame at a time. No raw 14-bit LWIR with live AGC pumping, no small airborne targets, and no tracker.
- **Disclosed experimental confounds:** `1,500` of the `8,980` test pairs were scored once in the early local prototype (zero test labels were ever used for training or calibration). Disagreement recalibration drew its `256` unlabeled frames from `val_1469` rather than `train` (selection rule and source split changed together), and all DroneVehicle models use a single seed (`20261202`) with upright boxes rather than rotated boxes.

---

## Audited ONNX weights (`v1.0-weights`)

| Filename | Model & Calibration Source | File Size | 8-Bit Layers | SHA-256 (first 16) |
|---|---|---:|---:|---|
| [`GateEOIR_full__selfrepair256_minmax.onnx`](https://github.com/FrenchToken/drone-two-cameras/releases/download/v1.0-weights/GateEOIR_full__selfrepair256_minmax.onnx) | **Gated Fusion (disagreement recalib 8-bit, 256 val, 66.0% avg)** | **2.81 MiB** | **117 / 117** | `4f656f4a86b6d8c5` |
| [`GateEOIR_full_FP32.onnx`](https://github.com/FrenchToken/drone-two-cameras/releases/download/v1.0-weights/GateEOIR_full_FP32.onnx) | Gated Fusion (FP32 reference, 67.3% avg) | 9.40 MiB | 0 / 117 | `9aa8c812d125967e` |
| [`GateEOIR_full__strat256_minmax.onnx`](https://github.com/FrenchToken/drone-two-cameras/releases/download/v1.0-weights/GateEOIR_full__strat256_minmax.onnx) | Gated Fusion (balanced day+night 8-bit, 256 train, 64.9% avg) | 2.81 MiB | 117 / 117 | `2432d038fa40875c` |
| [`GateEOIR_full__day256_minmax.onnx`](https://github.com/FrenchToken/drone-two-cameras/releases/download/v1.0-weights/GateEOIR_full__day256_minmax.onnx) | Gated Fusion (day-only 8-bit ablation, 256 train, 65.1% avg) | 2.81 MiB | 117 / 117 | `0af6f7cee93aa449` |
| [`B4_full__strat256_minmax.onnx`](https://github.com/FrenchToken/drone-two-cameras/releases/download/v1.0-weights/B4_full__strat256_minmax.onnx) | Simple 4-Channel Control (balanced 8-bit, 256 train, 65.0% avg) | 2.74 MiB | 106 / 106 | `d44c7c7a8952416d` |

## Repository structure

```text
drone-two-cameras/
├── assets/                          # 4 high-DPI figures rendered from primary JSONs
├── results/
│   ├── dv_test_8980_results.json    # Official 8,980-pair DroneVehicle test split (all regimes)
│   ├── dv_gatekeeper_90_results.json# 1% (90-label) DroneVehicle gatekeeper audit
│   ├── int8_study_GateEOIR_full.json# 10-variant Static INT8 ablation + SHA-256 hashes (Gated)
│   ├── int8_study_B4_full.json      # 10-variant Static INT8 ablation + SHA-256 hashes (4-Ch Control)
│   ├── weights.sha256               # Full SHA-256 manifest for the 5 released .onnx binaries
│   └── ltdv2/                       # WACV 2026 LTDv2 8-month & 1,000-draw Monte Carlo JSONs
├── scripts/
│   └── verify_onnx.py               # Download, SHA-256 check, and ONNX Runtime smoke test
└── src/
    ├── models.py                    # YOLO26n controls (B2, B4) & GateEOIRYOLO (+59K gate)
    ├── dataset.py                   # DroneVehicle EO+IR loader + deterministic synthetic faults
    ├── evaluator.py                 # COCO AP50 & 5-regime Operational Robustness scoring
    ├── quant_int8.py                # Static INT8 QDQ export, layer coverage & SHA-256 auditing
    ├── train.py                     # Local training & feature/logit distillation
    └── cloud_eval/
        ├── prepare_dv_full.py       # Official 17,990 / 1,469 / 8,980 DroneVehicle split prep
        ├── train_dv_cuda.py         # Full-split CUDA training (seed 20261202, 15 epochs)
        ├── dv_int8_controlled.py    # 10-variant Static INT8 matrix + offline disagreement recalib
        ├── dv_full_test_and_gatekeeper.py # Full 8,980 test sweep & 1% label-budget audit
        ├── ltdv2_export_and_infer.py# Official WACV 2026 YOLOv8s export & 43,850-frame inference
        └── ltdv2_gatekeeper_eval.py # 1,000-draw Horvitz-Thompson vs. clip/uniform baselines
```

## AI Transparency

This project and its 8-bit quantization audit were built in symbiosis with Gemini 4 Neon and coding agents under my steering (paper review, training loops, quantization sweeps, and evaluation scripts). All reported mAP50, OpRob, and LTDv2 drift numbers come directly from locked evaluation runs in this repository.

## License & datasets

- Code is released under the [MIT License](LICENSE).
- Public datasets only (not redistributed here): **DroneVehicle** (VisDrone) and **LTDv2** (WACV 2026 Thermal Object Detection Benchmark).
