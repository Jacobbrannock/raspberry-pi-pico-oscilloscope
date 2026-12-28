import time

import numpy as np
import serial
import serial.tools.list_ports
import matplotlib.pyplot as plt

FILENAME = "waveform.csv"
MAX_POINTS = 20000       # max points actually drawn (keeps the plot fast on long runs)
REDRAW_EVERY = 0.1       # seconds between plot refreshes

# --- Voltage conversion (done here on the PC now) ---
VREF = 3.3
DIVIDER = (10000 + 3333) / 3333    # 10k on top, three 10k in parallel on the bottom -> 4.0
GAIN = .98328                          # calibration: adjust after comparing with a multimeter
OFFSET = -.0108                        # calibration: volts added at the end

MARKER = b"\xaa\x55\xaa\x55"


def find_pico():
    # Raspberry Pi's USB vendor ID is 0x2E8A
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2E8A:
            return p.device
    raise SystemExit("Couldn't find the Pico. Is it plugged in (and Thonny closed)?")


def decimate(t, v, max_pts):
    """Shrink long captures for drawing without losing peaks: keep the min and max of each bucket."""
    n = len(t)
    if n <= max_pts:
        return t, v
    buckets = max_pts // 2
    size = n // buckets
    vv = v[: buckets * size].reshape(buckets, size)
    base = np.arange(buckets) * size
    idx = np.sort(np.stack([vv.argmin(axis=1) + base, vv.argmax(axis=1) + base], axis=1), axis=1).ravel()
    idx = np.append(idx, n - 1)          # always include the newest sample
    return t[idx], v[idx]


port = find_pico()
print("Using", port, "- close the plot window (or press Ctrl+C) to stop")

try:
    ser = serial.Serial(port, 115200, timeout=0.05)
except serial.SerialException as e:
    raise SystemExit(
        "Couldn't open {}: {}\nAnother program (like Thonny) is probably using the port. Close it and try again.".format(port, e)
    )

out = open(FILENAME, "w")

# Every sample from the whole run is kept (numpy arrays that grow as needed)
cap = 100000
t_all = np.empty(cap)
v_all = np.empty(cap)
n = 0
prev_u32 = None          # last raw 32-bit timestamp from the Pico (for unwrapping)
last_us = 0              # running time in microseconds since the first sample

plt.ion()
fig, ax = plt.subplots()
(line,) = ax.plot([], [], drawstyle="steps-post")
ax.set_ylim(-0.2, 11)
ax.set_title("Raspberry Pi Pico Voltage Meter - waiting for data...")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Voltage (V)")
ax.grid(True)

start = time.time()
last_go = 0
last_draw = 0
shown = 0
warned = False
buf = b""

try:
    ser.reset_input_buffer()
    while plt.fignum_exists(fig.number):
        # Until data arrives, keep asking the Pico to start (it ignores extra GOs)
        if n == 0 and time.time() - last_go > 1:
            ser.write(b"GO\n")
            last_go = time.time()

        buf += ser.read(ser.in_waiting or 1)

        # Pull every complete frame out of the buffer
        while True:
            idx = buf.find(MARKER)
            if idx == -1:
                # No frame start yet. Anything older than a possible partial marker is junk/text from the Pico.
                junk, buf = buf[:-5], buf[-5:]
                text = junk.decode(errors="ignore").strip()
                if n == 0 and text and shown < 10:
                    print("Pico says:", text[:200])
                    shown += 1
                break

            if idx > 0:
                text = buf[:idx].decode(errors="ignore").strip()
                if n == 0 and text and shown < 10:
                    print("Pico says:", text[:200])
                    shown += 1
                buf = buf[idx:]

            if len(buf) < 6:
                break
            count = int.from_bytes(buf[4:6], "little")
            if count == 0 or count > 5000:        # nonsense header, skip this marker
                buf = buf[1:]
                continue
            frame_len = 6 + count * 6
            if len(buf) < frame_len:
                break                              # wait for the rest of the frame

            ts = np.frombuffer(buf, dtype="<u4", count=count, offset=6)
            raw = np.frombuffer(buf, dtype="<u2", count=count, offset=6 + count * 4)
            buf = buf[frame_len:]

            # Unwrap the 32-bit timestamps into a continuous time axis
            if prev_u32 is None:
                prev_u32 = ts[0]
            d = np.diff(np.concatenate(([prev_u32], ts))).astype(np.int64)
            t_us = last_us + np.cumsum(d)
            prev_u32 = ts[-1]
            last_us = int(t_us[-1])

            volts = raw.astype(np.float64) * VREF / 65535 * DIVIDER * GAIN + OFFSET

            out.write("".join("{},{:.4f}\n".format(int(a), b) for a, b in zip(t_us, volts)))

            k = count
            while n + k > cap:            # grow the arrays when full
                cap *= 2
                t_all = np.resize(t_all, cap)
                v_all = np.resize(v_all, cap)
            t_all[n:n + k] = t_us / 1000000
            v_all[n:n + k] = volts
            n += k

        if n == 0 and not warned and time.time() - start > 3:
            warned = True
            print("No data from the Pico after 3 seconds. Is main.py saved on it as main.py? Try unplugging and replugging it.")
            ax.set_title("No data from the Pico - check main.py is saved on it, then replug")
            fig.canvas.draw_idle()

        if n and time.time() - last_draw > REDRAW_EVERY:
            t_draw, v_draw = decimate(t_all[:n], v_all[:n], MAX_POINTS)
            line.set_data(t_draw, v_draw)
            ax.set_xlim(0, max(t_all[n - 1], 1e-6))   # start at the origin, grow to the latest sample
            ax.set_title(
                "Raspberry Pi Pico Voltage Meter  |  {:.1f} s  |  {} samples  |  latest {:.2f} V".format(
                    t_all[n - 1], n, v_all[n - 1]
                )
            )
            out.flush()
            fig.canvas.draw_idle()
            last_draw = time.time()

        plt.pause(0.001)                  # keeps the window responsive every loop, even with no data
except KeyboardInterrupt:
    pass
finally:
    try:
        ser.write(b"STOP\n")    # tell the Pico to stop streaming
    except Exception:
        pass
    ser.close()
    out.close()

print("Stopped. Saved", n, "samples to", FILENAME)