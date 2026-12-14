
// Sensors on A0, A1, A2, A3. Streams "v1,v2,v3,v4" once per sample
// at 1 kHz (0-1023 ADC counts)
// Wiring (each sensor): VCC -> 5V, GND -> GND, signal (OUT) -> A0 / A1 / A2 / A3

// baud rate is 230400, make sure python scripts match

const int N_CH = 4;
const int PINS[N_CH] = {A0, A1, A2, A3};
const unsigned long PERIOD_US = 1000;   // 1000 us = 1 kHz sample rate
unsigned long nextTime;

// The Arduino has one ADC shared by all analog pins. After switching pins the
// first reading can be contaminated by the previous channel, so read twice
// and keep the second one.
int readSettled(int pin) {
  analogRead(pin);
  return analogRead(pin);
}

void setup() {
  Serial.begin(230400);
#if defined(ADCSRA)
  // Speed up the ADC (16 MHz / 32 instead of / 128). 8 reads per sample at the
  // default speed take about 0.9 ms, which is too close to the 1 ms sample period.
  ADCSRA = (ADCSRA & ~0x07) | 0x05;
#endif
  nextTime = micros();
}

void loop() {
  // wait for the next sample tick
  while ((long)(micros() - nextTime) < 0) {}
  nextTime += PERIOD_US;

  // read all channels first so they are sampled close together in time
  int v[N_CH];
  for (int i = 0; i < N_CH; i++) {
    v[i] = readSettled(PINS[i]);
  }

  // then send one line: v1,v2,v3,v4
  for (int i = 0; i < N_CH; i++) {
    Serial.print(v[i]);
    if (i < N_CH - 1) Serial.print(',');
  }
  Serial.println();
}