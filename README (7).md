# Temperature-Controlled Smart Fan (ESP32)

An ESP32 reads temperature and humidity from a DHT22 and drives a DC fan through an H-bridge. The fan speed follows the temperature automatically. It also hosts a web dashboard with live readings, graphs and manual controls.

![System diagram](diagram.svg)

*The ESP32 reads the DHT22 on GPIO 4 and drives the fan through the H-bridge (PWM on ENA). It also serves a live dashboard to any browser on the same Wi-Fi.*

## Wiring

| ESP32 | Connects to |
|---|---|
| GPIO 4 | DHT22 DATA |
| 3.3V / GND | DHT22 VCC / GND |
| GPIO 5 (PWM) | H-bridge ENA |
| GPIO 6 (HIGH) | H-bridge IN2 |
| GPIO 7 (LOW) | H-bridge IN1 |

H-bridge 12V/GND go to a 12 V supply, and OUT1/OUT2 go to the fan.

## Auto mode

| Temperature | Fan |
|---|---|
| < 25 °C | off |
| 25–30 °C | 67% |
| 30–35 °C | 86% |
| ≥ 35 °C | 100% |

## Upload

1. Arduino IDE with the **ESP32 board package (v3.x)**. The code uses `ledcAttach`.
2. Install the **DHT sensor library** (Adafruit).
3. Set `ssid` and `password` in `smart_fan.ino`.
4. Upload, open the Serial Monitor at 115200 baud, and browse to the IP address it prints.

Web routes: `/` (dashboard), `/auto`, `/on`, `/off`, `/slider?value=0-255`.
