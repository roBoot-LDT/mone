// Тест энкодера JGA25-370 на Arduino Uno.
// Считает отсчеты в режиме x4 (оба фронта A и B), печатает в монитор порта (115200).
// Команды в мониторе порта: r - сбросить счетчик.
//
// Подключение (мотор M1/M2 НЕ подключать):
//   VCC энкодера -> 5V, GND -> GND, C1 (A) -> D2, C2 (B) -> D3
//
// Передаточное: поверни выходной вал рукой ровно на N оборотов,
//   передаточное = отсчеты / (N * 44), где 44 = 11 импульсов x 4 фронта.

const uint8_t PIN_A = 2;  // INT0
const uint8_t PIN_B = 3;  // INT1
const int CPR_MOTOR = 44; // отсчетов на оборот вала мотора (до редуктора)

volatile long count = 0;
volatile uint8_t prevState = 0;
volatile unsigned long badSteps = 0;  // пропущенные состояния: если растет - слишком быстро или помехи

// Таблица переходов квадратуры: индекс = (prev << 2) | curr
const int8_t QDEC[16] = {0, -1, +1, 0,  +1, 0, 0, -1,  -1, 0, 0, +1,  0, +1, -1, 0};

void onEdge() {
  // D2 и D3 - биты 2 и 3 порта D, читаем оба сразу
  uint8_t curr = (PIND >> 2) & 0x03;
  uint8_t idx = (prevState << 2) | curr;
  int8_t step = QDEC[idx];
  if (step == 0 && curr != prevState) badSteps++;
  count += step;
  prevState = curr;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_A, INPUT_PULLUP);
  pinMode(PIN_B, INPUT_PULLUP);
  prevState = (PIND >> 2) & 0x03;
  attachInterrupt(digitalPinToInterrupt(PIN_A), onEdge, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_B), onEdge, CHANGE);
  Serial.println(F("Тест энкодера. r - сброс. Колонки: отсчеты | обороты мотора | A B | сбои"));
}

void loop() {
  if (Serial.available() && Serial.read() == 'r') {
    noInterrupts(); count = 0; badSteps = 0; interrupts();
    Serial.println(F("--- сброс ---"));
  }

  static long last = 1;
  static unsigned long lastPrint = 0;
  noInterrupts(); long c = count; unsigned long bad = badSteps; interrupts();

  if (c != last && millis() - lastPrint >= 100) {
    Serial.print(c);
    Serial.print(F(" | "));
    Serial.print((float)c / CPR_MOTOR, 2);
    Serial.print(F(" | "));
    Serial.print(digitalRead(PIN_A));
    Serial.print(' ');
    Serial.print(digitalRead(PIN_B));
    Serial.print(F(" | "));
    Serial.println(bad);
    last = c;
    lastPrint = millis();
  }
}
