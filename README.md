<div align="center">

# Self-Driving Car in Simulation

### Lane segmentation, traffic-sign recognition and PID steering in a closed loop

**Phan Van Hoang Anh**<br><sub>Ho Chi Minh City University of Technology and Education (HCMUTE)</sub>

<p>
<img src="https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch: deep learning">
<img src="https://img.shields.io/badge/OpenCV-vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV: vision">
<img src="https://img.shields.io/badge/Segmentation-U--Net%20%2B%20DeepLabV3-1F78B4?style=flat-square" alt="Segmentation: U-Net + DeepLabV3">
<img src="https://img.shields.io/badge/Detection-YOLOv5-00A3A3?style=flat-square" alt="Detection: YOLOv5">
</p>

</div>

---

## TL;DR

A vision-only driving agent. It receives camera images from a simulator, finds the road, reads the traffic signs and sends back steering and speed.

## Method

```mermaid
flowchart LR
  SIM[Simulator] -- "image, speed, angle" --> SEG[Lane segmentation<br/>U-Net / DeepLabV3]
  SIM --> DET[YOLOv5<br/>sign detection]
  DET --> CLS[CNN sign classifier]
  SEG --> MID[Lane center<br/>at several rows]
  MID --> PID[PID steering]
  CLS --> DEC[Turn decision]
  DEC --> PID
  PID -- "angle, speed" --> SIM
```

1. **Segment** the drivable lane from a 160 × 80 crop of the road.
2. **Locate** the lane center on several image rows and compute the lateral error.
3. **Recognize** signs in seven classes: straight, left, right, no left, no right, no straight and unknown. A vote over recent frames suppresses false readings.
4. **Steer** with a PID controller limited to ± 25°.

## What is inside

| Folder | Content |
|---|---|
| `Car_Unet/` | U-Net lane following |
| `Car_Deeplabv3/` | DeepLabV3 lane following with sign handling |
| `Deeplab_v3/` | DeepLabV3 training code and dataset |
| `UTE_Autonomous_2022-main/` | Full agent for the UTE Autonomous 2022 competition, labeled *Top 2* by its authors |
| `Map_car/` | Map utilities |

## Quick start

The repository contains tens of thousands of images, so a shallow clone is recommended:

```bash
git clone --depth 1 https://github.com/hoanganhidi0822/Self-Driving-Car-Simulation.git
cd Self-Driving-Car-Simulation/Car_Unet
pip install -r requirements.txt
python client.py
```

Start the simulator first. The U-Net client connects to `127.0.0.1:54321`. Update the checkpoint paths, which are absolute Windows paths. Weights for the competition agent are linked in its [README](UTE_Autonomous_2022-main/README.md). The simulator itself is not included.

## Related

Training data: [Road-Segmentation-Dataset](https://github.com/hoanganhidi0822/Road-Segmentation-Dataset).

---

<div align="center"><sub>Maintained by <a href="https://github.com/hoanganhidi0822">Phan Van Hoang Anh</a> · Questions and bug reports are welcome in Issues.</sub></div>
