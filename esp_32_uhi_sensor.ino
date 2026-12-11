// ESP32 + DHT22 -> posts readings to the FastAPI server (POST /api/sensor)
// Wiring: DHT22 VCC->3.3V, GND->GND, DATA->GPIO4 (10k resistor between DATA and 3.3V)
// Libraries: "DHT sensor library" + "Adafruit Unified Sensor"
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* API_URL   = "http://192.168.1.10:8000/api/sensor";  // laptop IP running uvicorn
#define DHTPIN 4
DHT dht(DHTPIN, DHT22);

void setup() {
  Serial.begin(115200);
  dht.begin();
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println("\nWiFi connected");
}

void loop() {
  float t = dht.readTemperature(), h = dht.readHumidity();
  if (!isnan(t) && !isnan(h) && WiFi.status() == WL_CONNECTED) {
    String body = "{\"device_id\":\"esp32-01\",\"temp\":" + String(t, 1) +
                  ",\"hum\":" + String(h, 0) +
                  ",\"feels\":" + String(dht.computeHeatIndex(t, h, false), 1) + "}";
    HTTPClient http;
    http.begin(API_URL);
    http.addHeader("Content-Type", "application/json");
    Serial.println(http.POST(body));   // 200 = success
    http.end();
  }
  delay(5000);
}