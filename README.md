

# Raspberry Pi Pico Oscilloscope

An independent engineering project focused on developing a low-cost, computer-connected oscilloscope using the Raspberry Pi Pico. The project has progressed through three hardware and software iterations, each introducing improvements in signal acquisition, input capabilities, and measurement functionality.

## Project Overview

The goal of this project is to develop an affordable oscilloscope capable of capturing electrical signals and displaying them through custom PC software.

The system uses a Raspberry Pi Pico for analog-to-digital conversion (ADC) and a computer for waveform visualization, data processing, and signal measurements.

Each version explores a different approach to signal generation, acquisition, and input conditioning.

## Development History

### V1 – Basic Oscilloscope Prototype

V1 is a simple proof-of-concept oscilloscope designed to demonstrate basic signal generation and waveform acquisition.

- Powered directly through the Pico's USB connection.
- Uses the Pico's PWM-based signal generation to produce a test waveform.
- Reads the generated signal directly through the Pico's ADC.
- Uses Python software to receive and visualize the acquired waveform.

This version established the basic connection between signal generation, ADC sampling, and PC-based waveform visualization.

### V2 – Improved Acquisition and Voltage Input

V2 introduced an external voltage divider circuit, allowing the oscilloscope to measure external signals independently of the Pico's own signal generation.

**Key improvements:**

- Designed for measuring input signals up to 20 V.
- External voltage divider for input signal conditioning.
- Operates using an input signal and ground connection.
- Hardware-paced ADC sampling.
- Direct Memory Access (DMA) using alternating DMA channels.
- Block-based sample buffering and USB data transmission.
- Binary communication protocol with packet validation and error detection.
- Python-based PC software for real-time waveform visualization.
- Automated voltage, frequency, and period measurements.
- Interactive graph controls, including zoom, pan, pause, and sample inspection.
- Optional CSV data logging.

**Configured acquisition rate:** 25,000 samples per second by default.

The firmware supports configurable acquisition rates between 1,000 and 100,000 samples per second. Additional testing is needed to establish verified performance across the full range.

### V3 – Dual-Channel Oscilloscope

V3 introduces a redesigned analog input circuit and expanded acquisition capabilities. The circuit design and hardware assembly are complete, but the system has not yet undergone testing.

**Planned specifications and improvements:**

- Two independent measurement channels.
- Designed measurement range of up to 50 V.
- Input protection designed with a theoretical tolerance target of approximately 100 V. This has not been validated, and safe operation at this voltage cannot be claimed before testing.
- DPDT switches for selecting AC or DC coupling.
- Updated input signal conditioning.
- Hardware-timed ADC acquisition.

**Theoretical acquisition performance:**

- Target sampling rate similar to V2's configured rate.
- Theoretical maximum of approximately 250,000 samples per second per channel.
- Actual performance will depend on USB data-transfer bandwidth, firmware, and PC-side data handling.

These specifications are preliminary design estimates and have not been verified through testing.

## Technologies & Tools

- **Hardware:** Raspberry Pi Pico, ADC, DMA, analog circuitry, voltage dividers.
- **Programming:** C, Python, MicroPython.
- **PC Software:** NumPy, Matplotlib, PySerial.
- **Development Environment:** Visual Studio Code, Raspberry Pi Pico SDK.
- **Communication:** USB serial communication and custom binary packet protocol.
- **Testing Equipment:** Oscilloscope, function generator, and bench power supply.

## Future Development

- Complete V3 electrical testing and validation.
- Verify input protection and measurement accuracy.
- Measure actual acquisition performance across both channels.
- Improve waveform visualization and measurement functionality.
- Develop a compact enclosure.
- Explore additional instrumentation features, including a function generator and data logger.

## Project Status

V1 and V2 established the core acquisition and visualization system, with V2 introducing substantially improved sampling and data handling.

V3 hardware assembly is complete, but electrical performance, input protection, and acquisition specifications remain unverified. Planned capabilities are distinguished from tested results throughout this documentation.
