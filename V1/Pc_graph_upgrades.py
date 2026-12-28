"""Raspberry Pi Pico voltage meter / oscilloscope (PC side).

Controls
  Space or Pause button     freeze / resume the display (capture keeps running)
  Mouse wheel on graph      zoom time around the cursor
  Shift + wheel, or wheel
  over the voltage axis     zoom voltage
  Left-click and drag       pan
  R or Reset button         full view, following new data again
Measurements are calculated from every captured sample in the visible time range.
"""
import time

import numpy as np
import serial
import serial.tools.list_ports
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

FILENAME = "waveform.csv"
MAX_POINTS = 20000       # max points actually drawn (keeps the plot fast on long runs)
REDRAW_EVERY = 0.1       # seconds between plot refreshes while live
MEASURE_EVERY = 0.3      # seconds between measurement updates while live

# --- Voltage conversion (done here on the PC now) ---
VREF = 3.3
DIVIDER = (10000 + 3333) / 3333    # 10k on top, three 10k in parallel on the bottom -> 4.0
GAIN = .98328                          # calibration: adjust after comparing with a multimeter
OFFSET = -.0108                        # calibration: volts added at the end

MARKER = b"\xaa\x55\xaa\x55"

# --- Display and frequency detection ---
Y_DEFAULT = (-0.2, 11)
MIN_VPP_FOR_FREQ = 0.2   # volts; smaller signals are treated as noise / DC
GAP_FACTOR = 5           # a time step this many times the typical one is a gap in the data
MIN_SAMPLES_PER_PERIOD = 5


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
    size = -(-n // (max_pts // 2 - 1))   # round up so the number of buckets stays in budget
    full = n // size
    vv = v[: full * size].reshape(full, size)
    base = np.arange(full) * size
    idx = [vv.argmin(axis=1) + base, vv.argmax(axis=1) + base, [0, n - 1]]
    if full * size < n:                  # the leftover samples form one last bucket
        tail = v[full * size:]
        idx.append([full * size + tail.argmin(), full * size + tail.argmax()])
    idx = np.unique(np.concatenate(idx))  # sorted, no duplicates
    return t[idx], v[idx]


def find_period(t, v, typical_dt):
    """Average period from rising mid-level crossings with hysteresis. Returns (seconds, cycles) or None."""
    if len(v) < 10:
        return None
    low, high = np.percentile(v, [1, 99])     # ignore rare spikes
    amp = high - low
    if amp < MIN_VPP_FOR_FREQ:
        return None
    mid = (high + low) / 2
    hyst = 0.15 * amp

    # +1 = clearly high, -1 = clearly low; samples in between don't change the state
    state = np.zeros(len(v), dtype=np.int8)
    state[v >= mid + hyst] = 1
    state[v <= mid - hyst] = -1
    known = np.flatnonzero(state)
    rising = known[1:][(state[known[:-1]] == -1) & (state[known[1:]] == 1)]
    if len(rising) < 2:
        return None

    # Interpolate the exact time each rising edge passed the mid level
    below = np.flatnonzero(v < mid)
    i = below[np.searchsorted(below, rising) - 1]
    cross = t[i] + (mid - v[i]) / (v[i + 1] - v[i]) * (t[i + 1] - t[i])

    periods = np.diff(cross)

    # Throw away periods that span a gap in the data (cycles could be missing there)
    gaps = np.concatenate(([0], np.cumsum(np.diff(t) > GAP_FACTOR * typical_dt)))
    clean = gaps[i[1:] + 1] == gaps[i[:-1]]
    periods = periods[clean]
    if len(periods) == 0:
        return None

    med = np.median(periods)
    good = periods[np.abs(periods - med) <= 0.2 * med]
    if len(good) < 0.7 * len(periods):        # not a steady repeating signal
        return None
    period = good.mean()
    if period < MIN_SAMPLES_PER_PERIOD * typical_dt:
        return None
    return period, len(good)


def measure(t, v):
    """Measurements on original (not decimated) samples. t is in seconds."""
    if len(v) == 0:
        return None
    if len(v) > 1:
        dt = np.diff(t)
        positive = dt[dt > 0]
        typical = np.median(positive) if len(positive) else 1e-6
        # Weight each sample by how long it lasted, without letting gaps dominate
        w = np.append(np.minimum(dt, GAP_FACTOR * typical), typical)
    else:
        typical, w = 1e-6, np.ones(1)
    vmax, vmin = v.max(), v.min()
    vavg = np.average(v, weights=w)
    vrms = np.sqrt(np.average(v * v, weights=w))
    return {"vmax": vmax, "vmin": vmin, "vpp": vmax - vmin, "vavg": vavg, "vrms": vrms,
            "cycle": find_period(t, v, typical), "count": len(v)}


def format_measurements(m):
    if m is None:
        return "No samples\nin view"
    if m["cycle"]:
        period, cycles = m["cycle"]
        f = 1 / period
        freq = "{:.3f} kHz".format(f / 1000) if f >= 1000 else "{:.3f} Hz".format(f)
        if period < 1e-3:
            per = "{:.2f} us".format(period * 1e6)
        elif period < 1:
            per = "{:.3f} ms".format(period * 1e3)
        else:
            per = "{:.4f} s".format(period)
    else:
        freq, per, cycles = "--", "--", 0
    return ("Vmax  {vmax:7.3f} V\nVmin  {vmin:7.3f} V\nVpp   {vpp:7.3f} V\n"
            "Vavg  {vavg:7.3f} V\nVrms  {vrms:7.3f} V\n\n".format(**m)
            + "Freq    {}\nPeriod  {}\nCycles  {}\n\n".format(freq, per, cycles)
            + "Samples {}".format(m["count"]))


class ScopeView:
    """The window: holds the captured samples, draws them, and handles the controls."""

    def __init__(self):
        self.cap = 100000
        self.t_all = np.empty(self.cap)
        self.v_all = np.empty(self.cap)
        self.n = 0
        self.frozen_n = None     # number of samples shown while paused
        self.follow = True       # x-axis grows with new data
        self.drag = None
        self.dirty = False       # view changed by the user, redraw soon
        self.setting_limits = False
        self.last_draw = 0
        self.last_measure = 0
        self.measure_cost = 0    # seconds the last measurement took

        # Free up keys that Matplotlib would otherwise use itself
        for name, key in (("keymap.home", "r"),):
            if key in plt.rcParams[name]:
                plt.rcParams[name].remove(key)

        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.fig.subplots_adjust(left=0.07, right=0.76, bottom=0.12, top=0.92)
        (self.line,) = self.ax.plot([], [], drawstyle="steps-post")
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(*Y_DEFAULT)
        self.ax.set_title("Raspberry Pi Pico Voltage Meter - waiting for data...")
        self.ax.set_xlabel("Time (seconds)")
        self.ax.set_ylabel("Voltage (V)")
        self.ax.grid(True)

        self.panel = self.fig.text(0.78, 0.90, "", va="top", family="monospace", fontsize=10)
        self.pause_button = Button(self.fig.add_axes([0.78, 0.22, 0.2, 0.07]), "Pause (space)")
        self.reset_button = Button(self.fig.add_axes([0.78, 0.12, 0.2, 0.07]), "Reset zoom (R)")
        self.pause_button.on_clicked(self.toggle_pause)
        self.reset_button.on_clicked(self.reset_view)

        c = self.fig.canvas.mpl_connect
        c("scroll_event", self.on_scroll)
        c("button_press_event", self.on_press)
        c("button_release_event", self.on_release)
        c("motion_notify_event", self.on_motion)
        c("key_press_event", self.on_key)
        c("resize_event", lambda event: setattr(self, "dirty", True))
        # Also catches zoom/pan done with Matplotlib's own toolbar
        self.ax.callbacks.connect("xlim_changed", self.on_limits_changed)
        self.ax.callbacks.connect("ylim_changed", self.on_limits_changed)

    # ----- data -----
    def append(self, t_s, volts):
        k = len(volts)
        while self.n + k > self.cap:            # grow the arrays when full
            self.cap *= 2
            self.t_all = np.resize(self.t_all, self.cap)
            self.v_all = np.resize(self.v_all, self.cap)
        self.t_all[self.n:self.n + k] = t_s
        self.v_all[self.n:self.n + k] = volts
        self.n += k

    # ----- controls -----
    def toggle_pause(self, event=None):
        self.frozen_n = self.n if self.frozen_n is None else None
        self.pause_button.label.set_text("Pause (space)" if self.frozen_n is None else "Resume (space)")
        self.dirty = True

    def reset_view(self, event=None):
        self.follow = True
        self.drag = None
        self.set_limits(ylim=Y_DEFAULT)
        self.dirty = True

    def set_limits(self, xlim=None, ylim=None):
        self.setting_limits = True
        if xlim is not None:
            self.ax.set_xlim(*xlim)
        if ylim is not None:
            self.ax.set_ylim(*ylim)
        self.setting_limits = False

    def on_limits_changed(self, ax):
        if not self.setting_limits:
            self.follow = False
            self.dirty = True

    def on_key(self, event):
        if event.key == " ":
            self.toggle_pause()
        elif event.key in ("r", "R"):
            self.reset_view()

    def on_scroll(self, event):
        box = self.ax.bbox
        over_y_axis = event.x < box.x0 and box.y0 <= event.y <= box.y1
        if event.inaxes is not self.ax and not over_y_axis:
            return
        factor = 0.8 ** event.step              # wheel up = zoom in
        x, y = self.ax.transData.inverted().transform((event.x, event.y))
        self.follow = False
        if over_y_axis or (event.key and "shift" in event.key):
            lo, hi = self.ax.get_ylim()
            if 0.01 <= (hi - lo) * factor <= 100:
                self.set_limits(ylim=(y - (y - lo) * factor, y + (hi - y) * factor))
        else:
            lo, hi = self.ax.get_xlim()
            if 20e-6 <= (hi - lo) * factor <= 1e6:
                self.set_limits(xlim=(x - (x - lo) * factor, x + (hi - x) * factor))
        self.dirty = True

    def on_press(self, event):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.button != 1 or event.inaxes is not self.ax or (toolbar and toolbar.mode):
            return
        self.drag = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim())

    def on_motion(self, event):
        if self.drag is None:
            return
        x0, y0, (left, right), (bottom, top) = self.drag
        if event.x == x0 and event.y == y0:
            return
        dx = (event.x - x0) * (right - left) / self.ax.bbox.width
        dy = (event.y - y0) * (top - bottom) / self.ax.bbox.height
        self.follow = False
        self.set_limits((left - dx, right - dx), (bottom - dy, top - dy))
        self.dirty = True

    def on_release(self, event):
        self.drag = None

    # ----- drawing -----
    def update(self):
        """Call often from the main loop; redraws only when needed."""
        now = time.time()
        paused = self.frozen_n is not None
        wait = 0.03 if self.dirty else REDRAW_EVERY
        if now - self.last_draw < wait or not (self.dirty or (self.n and not paused)):
            return
        end = self.frozen_n if paused else self.n
        if end == 0:
            return
        t, v = self.t_all[:end], self.v_all[:end]

        if self.follow:
            self.set_limits(xlim=(0, max(t[-1], 1e-6)))
        left, right = self.ax.get_xlim()

        # Always slice the ORIGINAL arrays first, then decimate only what is visible
        i0, i1 = np.searchsorted(t, left, "left"), np.searchsorted(t, right, "right")
        a, b = max(i0 - 1, 0), min(i1 + 1, end)    # one extra each side so the trace reaches the edges
        self.line.set_data(*decimate(t[a:b], v[a:b], MAX_POINTS))

        if self.dirty or now - self.last_measure >= max(MEASURE_EVERY, 10 * self.measure_cost):
            self.panel.set_text(format_measurements(measure(t[i0:i1], v[i0:i1])))
            self.last_measure = time.time()
            self.measure_cost = self.last_measure - now

        self.ax.set_title(
            "{}  |  {:.1f} s  |  {} samples  |  latest {:.2f} V".format(
                "PAUSED (still recording)" if paused else "Pico Voltage Meter",
                t[-1], end, v[-1]
            )
        )
        self.dirty = False
        self.last_draw = now
        self.fig.canvas.draw_idle()


def main():
    port = find_pico()
    print("Using", port, "- close the plot window (or press Ctrl+C) to stop")

    try:
        ser = serial.Serial(port, 115200, timeout=0.05)
    except serial.SerialException as e:
        raise SystemExit(
            "Couldn't open {}: {}\nAnother program (like Thonny) is probably using the port. Close it and try again.".format(port, e)
        )

    out = open(FILENAME, "w")
    plt.ion()
    view = ScopeView()
    fig = view.fig
    plt.show()

    prev_u32 = None          # last raw 32-bit timestamp from the Pico (for unwrapping)
    last_us = 0              # running time in microseconds since the first sample
    start = time.time()
    last_go = 0
    last_flush = 0
    shown = 0
    warned = False
    buf = b""

    try:
        ser.reset_input_buffer()
        while plt.fignum_exists(fig.number):
            # Until data arrives, keep asking the Pico to start (it ignores extra GOs)
            if view.n == 0 and time.time() - last_go > 1:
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
                    if view.n == 0 and text and shown < 10:
                        print("Pico says:", text[:200])
                        shown += 1
                    break

                if idx > 0:
                    text = buf[:idx].decode(errors="ignore").strip()
                    if view.n == 0 and text and shown < 10:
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

                # Unwrap the 32-bit timestamps into a continuous time axis.
                # uint32 subtraction wraps around correctly when the Pico's counter rolls over.
                if prev_u32 is None:
                    prev_u32 = ts[0]
                prev = np.concatenate((np.array([prev_u32], dtype=np.uint32), ts[:-1]))
                t_us = last_us + np.cumsum((ts - prev).astype(np.int64))
                prev_u32 = ts[-1]
                last_us = int(t_us[-1])

                volts = raw.astype(np.float64) * VREF / 65535 * DIVIDER * GAIN + OFFSET

                out.write("".join("{},{:.4f}\n".format(int(a), b) for a, b in zip(t_us, volts)))
                view.append(t_us / 1000000, volts)

            if view.n == 0 and not warned and time.time() - start > 3:
                warned = True
                print("No data from the Pico after 3 seconds. Is main.py saved on it as main.py? Try unplugging and replugging it.")
                view.ax.set_title("No data from the Pico - check main.py is saved on it, then replug")
                fig.canvas.draw_idle()

            view.update()
            if time.time() - last_flush > 0.5:
                out.flush()
                last_flush = time.time()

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

    print("Stopped. Saved", view.n, "samples to", FILENAME)


if __name__ == "__main__":
    main()