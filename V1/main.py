import sys
import select
from machine import Pin, ADC
from array import array
import time

# --- Settings ---
CHUNK = 100             # samples captured before each burst of data goes to the PC
PULSE_HALF = 5000        # samples the pin stays HIGH / LOW (square wave half-period)
VREF = 3.3              # Pico ADC reference voltage

pulse_pin = Pin(15, Pin.OUT)   # GP15 sends the pulses
adc = ADC(26)                  # GP26 (ADC0) measures them (jumper wire between them)
pulse_pin.value(0)

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)


def stream():
    """Sample forever, sending chunks to the PC, until the PC sends STOP."""
    n = 0
    state = 0
    total_us = 0                      # running time since streaming began
    last = time.ticks_us()
    print("START")

    while True:
        times = [0] * CHUNK
        raw = array("H", [0] * CHUNK)

        for i in range(CHUNK):
            if n % PULSE_HALF == 0:   # flip the pulse pin -> continuous square wave
                state ^= 1
                pulse_pin.value(state)
            n += 1
            raw[i] = adc.read_u16()
            now = time.ticks_us()
            total_us += time.ticks_diff(now, last)
            last = now
            times[i] = total_us

        for i in range(CHUNK):
            print("{},{:.4f}".format(times[i], raw[i] * VREF / 65535))

        # Between chunks, check whether the PC asked us to stop
        if poll.poll(0):
            if "STOP" in sys.stdin.readline():
                break

    pulse_pin.value(0)
    print("END")


# Wait for the PC to send "GO", then stream until "STOP"
while True:
    line = sys.stdin.readline()
    if line.strip() == "GO":
        stream()