#include <WiFi.h>
#include <WebServer.h>
#include <DHT.h>

// Put your Wi-Fi network here before uploading
const char* ssid = "YOUR_WIFI_NAME";
const char* password = "YOUR_WIFI_PASSWORD";

DHT dht(4, DHT22);
WebServer server(80);

float temperature = 0;
float humidity = 0;
int fanSpeed = 0;

String tempHistory = "";
String humHistory = "";
String labels = "";
int points = 0;
int counter = 0;   // x-axis label for the graphs


bool manualMode = false;
bool manualFanOn = false;

void handleRoot() {

  int fanPercent = map(fanSpeed, 0, 255, 0, 100);

  String html = R"m(
<!DOCTYPE html>
<html>

<head>

<meta http-equiv="refresh" content="3">

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<title>Mohammad AlNaimat Smart Fan</title>

<style>

body{
  font-family: Arial, sans-serif;
  text-align:center;
  background:#f4f4f4;
  padding:20px;
}

h1{
  color:#333;
}

.card{
  background:white;
  padding:20px;
  margin:20px auto;
  width:350px;
  border-radius:15px;
  box-shadow:0 0 10px rgba(0,0,0,0.1);
}

button{
  padding:15px 25px;
  margin:10px;
  font-size:16px;
  border:none;
  border-radius:10px;
  cursor:pointer;
}

.auto{
  background:#3498db;
  color:white;
}

.on{
  background:#2ecc71;
  color:white;
}

.off{
  background:#e74c3c;
  color:white;
}

.slider{
  width:80%;
}

.footer{
  margin-top:30px;
  font-size:18px;
  color:#555;
}

.mode{
  font-size:18px;
  font-weight:bold;
  margin-bottom:10px;
}

</style>

</head>

<body>

<h1>Temperature Controlled Fan Monitoring System</h1>

<div class="card">
<h2>Temperature</h2>
<p>)m";

  html += String(temperature);
  html += R"m( &deg;C</p>
</div>

<div class="card">
<h2>Humidity</h2>
<p>)m";

  html += String(humidity);
  html += R"m( %</p>
</div>

<div class="card">
<h2>Fan Speed</h2>
<p>)m";

  html += String(fanPercent);
  html += R"m(%</p>
</div>

<div class="card">

<h2>Fan Control</h2>

<div class="mode">
Current Mode: )m";

 String modeText;

if (manualMode == false) {
  modeText = "AUTO";
}
else if (manualFanOn == true) {
  modeText = "MANUAL ON";
}
else {
  modeText = "MANUAL OFF";
}

html += modeText;

  html += R"m(
</div>

<a href="/auto">
<button class="auto">AUTO MODE</button>
</a>

<a href="/on">
<button class="on">FAN ON</button>
</a>

<a href="/off">
<button class="off">FAN OFF</button>
</a>

<h3>Fan Speed Slider</h3>

<form action="/slider" method="GET">

<input type="range"
min="0"
max="255"
name="value"
value=")m";

  html += String(fanSpeed);

  html += R"m("
class="slider">

<br><br>

<input type="submit" value="SET SPEED">

</form>

</div>

<div class="card">
<h2>Temperature Graph</h2>
<canvas id="tempChart"></canvas>
</div>

<div class="card">
<h2>Humidity Graph</h2>
<canvas id="humChart"></canvas>
</div>

<div class="footer">
Created by Mohammad Naimat
</div>

<script>

const labels = [)m";

  html += labels;

  html += R"m(];

const tempData = [)m";

  html += tempHistory;

  html += R"m(];

const humData = [)m";

  html += humHistory;

  html += R"m(];

new Chart(document.getElementById('tempChart'), {
  type: 'line',
  data: {
    labels: labels,
    datasets: [{
      label: 'Temperature (°C)',
      data: tempData,
      borderWidth: 2
    }]
  }
});

new Chart(document.getElementById('humChart'), {
  type: 'line',
  data: {
    labels: labels,
    datasets: [{
      label: 'Humidity (%)',
      data: humData,
      borderWidth: 2
    }]
  }
});

</script>

</body>
</html>
)m";

  server.send(200, "text/html", html);
}

void handleAuto() {
  manualMode = false;
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleOn() {
  manualMode = true;
  manualFanOn = true;
  fanSpeed = 255;

  server.sendHeader("Location", "/");
  server.send(303);
}

void handleOff() {
  manualMode = true;
  manualFanOn = false;
  fanSpeed = 0;

  server.sendHeader("Location", "/");
  server.send(303);
}

void handleSlider() {

  if (server.hasArg("value")) {  
String sliderValue = server.arg("value");
fanSpeed = sliderValue.toInt();
    manualMode = true;
  }

  server.sendHeader("Location", "/");
  server.send(303);
}

void setup() {

  Serial.begin(115200);

  dht.begin();

  pinMode(6, OUTPUT);
  pinMode(7, OUTPUT);

  digitalWrite(6, HIGH);
  digitalWrite(7, LOW);

  ledcAttach(5, 5000, 8);

  WiFi.begin(ssid, password);

  Serial.print("Connecting to WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("\nConnected!");
  Serial.print("ESP32 IP Address: ");
  Serial.println(WiFi.localIP());

  server.on("/", handleRoot);
  server.on("/auto", handleAuto);
  server.on("/on", handleOn);
  server.on("/off", handleOff);
  server.on("/slider", handleSlider);

  server.begin();

  Serial.println("web on");
}

void loop() {

  temperature = dht.readTemperature();
  humidity = dht.readHumidity();

  if (!manualMode) {

    if (temperature < 25) {
      fanSpeed = 0;
    }
    else if (temperature < 30) {
      fanSpeed = 170;
    }
    else if (temperature < 35) {
      fanSpeed = 220;
    }
    else {
      fanSpeed = 255;
    }
  }

  ledcWrite(5, fanSpeed);

  labels += "'" + String(counter) + "',";
  tempHistory += String(temperature) + ",";
  humHistory += String(humidity) + ",";

  points++;
  counter++;

  // keep only the last ~15 readings on the graphs
  if (points > 15) {
    labels = "";
    tempHistory = "";
    humHistory = "";
    points = 0;
    counter = 0;
  }

  server.handleClient();

  delay(2000);
}