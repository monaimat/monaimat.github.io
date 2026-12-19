# AI-Based Multimodal Fire Detection (Graduation Project)

A fire detector that fuses a camera-based model with a sensor time-series model, running entirely on an NVIDIA Jetson Orin.

![System diagram](diagram.svg)

**Team:** Mohammad Alnaimat, Ahmad AbuMailish · **Supervisor:** Prof. Ala Khalifeh

## Project structure

```
main.py                   live loop: camera + sensors -> fusion -> alarm
camera/webcam.py          OpenCV webcam capture
sensors/sensor_reader.py  reads "temperature,humidity,mq2" lines from the ESP32 over serial
models/
  mobilenet_model.py      MobileNetV3 Small, single fire output
  attention_model.py      causal transformer encoder over sensor windows
fusion/late_fusion.py     weighted average of the two probabilities
losses.py                 time-weighted early-detection loss
training/
  train_visual.py         transfer learning: frozen backbone -> optional full fine-tune
  train_sensor.py         session-level split, train-only normalisation, early stopping
tools/
  prepare_dataset.py      70/15/15 fire / no_fire split from raw image folders
  sort_yolo_dataset.py    converts a YOLO detection dataset into fire / no_fire
  add_negatives.py        adds your own webcam "hard negatives" to the dataset
utils/config.py           shared settings (device, ports, window size, fusion weights, threshold)
visual_weights.pt         trained vision model
sensor_weights.pt         trained sensor model
sensor_norm.json          mean/std of the training sensor data (needed by main.py)
results/                  evaluation charts
```

## How the live system works (`main.py`)

1. Grab a webcam frame and the latest ESP32 reading.
2. Keep the last `WINDOW_SIZE` (30) readings in a rolling window, normalised with the **same mean/std saved during training** (`sensor_norm.json`).
3. Sensor model → P(fire | sensors); vision model → P(fire | frame).
4. Fuse them with a weighted average (`VISUAL_WEIGHT` 0.65, `SENSOR_WEIGHT` 0.35).
5. Report **FIRE** only after the fused score has been above `FIRE_THRESHOLD` (0.7) for **5 consecutive frames**, so a single spike can't trigger an alarm.

## Quick start

Run everything from this folder.

```bash
pip install torch torchvision opencv-python pandas numpy pyserial

# vision data + training
python tools/prepare_dataset.py --fire /raw/fire --nofire /raw/non_fire --out dataset
python tools/add_negatives.py --src /path/to/my_negatives --data dataset   # optional
python -m training.train_visual --data dataset --finetune

# sensor training (CSV columns: session, label, temperature, humidity, mq2)
python -m training.train_sensor --csv sensor_data.csv   # also writes sensor_norm.json

# live detection (Jetson, ESP32 on serial, webcam attached)
python main.py   # ESC to quit
```

## Sensor branch results (test set)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Causal attention | 0.67 | 0.80 | 0.72 | 0.76 |
| LSTM | 0.64 | 0.77 | 0.72 | 0.74 |
| Threshold baseline | 0.77 | 0.80 | 0.90 | 0.85 |

With 13 recording sessions (3 for testing), a tuned threshold rule still beats the learned models. More data is the main next step.

![Attention weights](results/attention_heatmap.png)
