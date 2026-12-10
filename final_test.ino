#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>

// Wi-Fi Credentials - Change these to match your local router
const char* ssid = "POCO M2";
const char* password = "vaishuii";

// API Endpoint Target URL56
const char* api_url = "https://aislyntech.com/Api/10-update.php";

// Sensor Pin Assignments
const int EMG_PIN = 34;
const int VIB_PIN = 4;

// LCD Configuration
LiquidCrystal_I2C lcd(0x27, 16, 2);  

// MPU6050 Registers
const uint8_t MPU_ADDR = 0x68;
const uint8_t PWR_MGMT_1 = 0x6B;
const uint8_t ACCEL_XOUT = 0x3B;
const uint8_t GYRO_XOUT = 0x43;

// Global variables for non-blocking timers and filtering
int lastValidEmg = 0;
unsigned long lastLcdMillis = 0;
unsigned long lastApiMillis = 0;

const unsigned long LCD_UPDATE_INTERVAL = 200; // Update display every 200ms
const unsigned long API_UPDATE_INTERVAL = 1000; // Send payload data every 1s (1000ms)

// Replicated Python 'read_word(reg)' function logic
float read_word(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  uint16_t high = Wire.available() ? Wire.read() : 0;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg + 1);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  uint16_t low = Wire.available() ? Wire.read() : 0;

  uint16_t value = (high << 8) + low;

  int16_t signed_value;
  if (value > 32768) {
    signed_value = value - 65536;
  } else {
    signed_value = value;
  }
  return (float)signed_value;
}

void read_accel(float &ax, float &ay, float &az) {
  ax = read_word(ACCEL_XOUT) / 16384.0;
  ay = read_word(ACCEL_XOUT + 2) / 16384.0;
  az = read_word(ACCEL_XOUT + 4) / 16384.0;
}

void read_gyro(float &gx, float &gy, float &gz) {
  gx = read_word(GYRO_XOUT) / 131.0;
  gy = read_word(GYRO_XOUT + 2) / 131.0;
  gz = read_word(GYRO_XOUT + 4) / 131.0;
}

void setup() {
  Serial.begin(115200);

  // Configure Hardware Pins
  pinMode(VIB_PIN, INPUT);
  analogReadResolution(12);       // 0-4095 range
  analogSetAttenuation(ADC_11db); // 0-3.3V range

  // Initialize shared I2C Bus
  Wire.begin(21, 22); 
  Wire.setClock(100000); 
  
  lcd.init();
  lcd.backlight();
  lcd.clear();
  lcd.print("Connecting WiFi");

  // Connect to Wi-Fi Network
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi Connected!");
  lcd.clear();
  lcd.print("System Init...");
  
  // Wake up MPU6050
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(PWR_MGMT_1);
  Wire.write(0);
  Wire.endTransmission();
  
  delay(500); 
  lcd.clear();
}

void loop() {
  // 1. Gather Motion Dynamics (Fast)
  float ax, ay, az;
  float gx, gy, gz;
  read_accel(ax, ay, az);
  read_gyro(gx, gy, gz);

  // 2. Gather Vibration State (Fast)
  int vibValue = digitalRead(VIB_PIN);

  // 3. Gather Muscle Signalling (Fast - 10ms window catches spikes!)
  int rawEmgValue = analogRead(EMG_PIN);
  if (rawEmgValue >= 200 && rawEmgValue <= 800) {
    lastValidEmg = rawEmgValue;
  }

  // 4. Print to Serial Monitor at full speed for the ML pipeline
  Serial.print("AX:");   Serial.print(ax, 2);
  Serial.print(" AY:");   Serial.print(ay, 2);
  Serial.print(" AZ:");   Serial.print(az, 2);
  Serial.print(" | GX:"); Serial.print(gx, 2);
  Serial.print(" GY:"); Serial.print(gy, 2);
  Serial.print(" GZ:"); Serial.print(gz, 2);
  Serial.print(" | VIB:"); Serial.print(vibValue);
  Serial.print(" | EMG:"); Serial.println(lastValidEmg);

  // 5. Output to LCD using a non-blocking timer (Every 200ms)
  if (millis() - lastLcdMillis >= LCD_UPDATE_INTERVAL) {
    lastLcdMillis = millis();

    lcd.setCursor(0, 0);
    lcd.print("EMG:");
    lcd.print(lastValidEmg);
    lcd.print("    "); 
    lcd.setCursor(9, 0);
    lcd.print("VIB:");
    lcd.print(vibValue);

    lcd.setCursor(0, 1);
    lcd.print("A:");
    lcd.print(ax, 2);
    lcd.print("     "); 
    lcd.setCursor(8, 1);
    lcd.print("G:");
    lcd.print(gx, 2);
    lcd.print("     ");
  }

  // 6. Transmit Payload Data to the Cloud API via HTTP GET (Every 1 Second)
  if (millis() - lastApiMillis >= API_UPDATE_INTERVAL) {
    lastApiMillis = millis();

    if (WiFi.status() == WL_CONNECTED) {
      WiFiClientSecure client;
      client.setInsecure(); // Permits HTTPS connections without saving local root certs
      
      HTTPClient http;
      
      // FIX: Construct the full URL string containing the parameters directly, exactly like requests.get(url, params=...)
      String fullRequestUrl = String(api_url) 
                            + "?emg=" + String(lastValidEmg)
                            + "&vibration=" + String(vibValue)
                            + "&ax=" + String(ax, 2)
                            + "&ay=" + String(ay, 2)
                            + "&az=" + String(az, 2)
                            + "&gx=" + String(gx, 2)
                            + "&gy=" + String(gy, 2)
                            + "&gz=" + String(gz, 2)
                            + "&prediction=Normal"; // Sending "Normal" placeholder string matching requirements

      // Initialize communication using the parameter-heavy GET string
      http.begin(client, fullRequestUrl);

      // Execute an HTTP GET request (Matching the Pi's logic)
      int httpResponseCode = http.GET();

      // Output transaction code to terminal stream
      if (httpResponseCode > 0) {
        Serial.print("API Sync Code: ");
        Serial.println(httpResponseCode); // Should now print 200 OK!
      } else {
        Serial.print("API Sync Error: ");
        Serial.println(http.errorToString(httpResponseCode).c_str());
      }
      
      http.end(); // Clean up transaction memory allocations
    } else {
      Serial.println("API Sync Skipped: Wi-Fi Disconnected");
    }
  }

  delay(10); // Your stable 10ms loop interval preserved
}