"""Raspberry Pi Pico oscilloscope (PC side) for the pico_scope firmware.

Usage:   py scope.py [--rate 25000] [--port COM5] [--no-csv]

Controls
  Space or Pause button     freeze / resume the display (capture keeps running)
  Mouse wheel on graph      zoom time around the cursor
  Shift + wheel, or wheel
  over the voltage axis     zoom voltage
  Left-click and drag       pan
  R or Reset button         full view, following new data again
  Mouse over the graph      cursor snaps to the sample nearest in time and shows it
"""
import argparse
import queue
import threading
import time

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

import scope_protocol as sp
from scope_protocol import BLOCK_SAMPLES, SCALE, OFFSET

MAX_POINTS = 20000       # max points actually drawn
REDRAW_EVERY = 0.1       # seconds between plot refreshes while live
MEASURE_EVERY = 0.3      # seconds between measurement updates while live
RAW_LIMIT = 500_000      # wider views are drawn from per-block min/max
FREQ_LIMIT = 1_000_000   # frequency uses at most this many samples (newest in view)
MISSING = 0xFFFF         # marks samples that never arrived

# --- Display and frequency detection ---
Y_DEFAULT = (-0.2, 11)
MIN_VPP_FOR_FREQ = 0.2
GAP_FACTOR = 5
MIN_SAMPLES_PER_PERIOD = 5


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


class Store:
    """All samples as raw 16-bit values (2 bytes each), one row per 1024-sample block.
    Sample number i was taken at i / rate seconds. Lost blocks stay marked MISSING."""

    CHUNK = 1024                        # blocks per memory chunk (2 MB)

    def __init__(self):
        self.chunks = []
        self.stats = np.empty((1024, 5))    # per block: min, max, sum, sum of squares, count
        self.blocks = 0
        self.rate = None

    @property
    def n(self):
        return self.blocks * BLOCK_SAMPLES

    def _row(self, b):
        return self.chunks[b // self.CHUNK][b % self.CHUNK]

    def add(self, seq, samples, rate):
        self.rate = rate
        while len(self.chunks) * self.CHUNK <= seq:
            self.chunks.append(np.full((self.CHUNK, BLOCK_SAMPLES), MISSING, np.uint16))
        while len(self.stats) <= seq:
            self.stats = np.resize(self.stats, (2 * len(self.stats), 5))
        self.stats[self.blocks:seq] = (np.inf, -np.inf, 0, 0, 0)      # lost blocks
        v = (samples & 0x0FFF).astype(np.float64)
        v[samples >= 0x8000] = np.nan                                 # ADC conversion error
        self._row(seq)[:] = np.where(np.isnan(v), MISSING, samples & 0x0FFF)
        good = v[~np.isnan(v)]
        self.stats[seq] = ((good.min(), good.max(), good.sum(), (good * good).sum(), len(good))
                           if len(good) else (np.inf, -np.inf, 0, 0, 0))
        self.blocks = seq + 1

    def raw(self, a, b):
        """Samples a..b-1 as an array of raw values."""
        if b <= a:
            return np.empty(0, np.uint16)
        parts = [self._row(k) for k in range(a // BLOCK_SAMPLES, (b - 1) // BLOCK_SAMPLES + 1)]
        start = a - a // BLOCK_SAMPLES * BLOCK_SAMPLES
        return np.concatenate(parts)[start:start + b - a]

    def volts(self, a, b):
        """(time in s, volts) for samples a..b-1; missing samples are NaN volts."""
        r = self.raw(a, b)
        v = r * SCALE + OFFSET
        v[r == MISSING] = np.nan
        return np.arange(a, b) / self.rate, v

    def envelope(self, a, b):
        """Min/max line for a very wide view, built from the block summaries."""
        k0, k1 = a // BLOCK_SAMPLES, -(-b // BLOCK_SAMPLES)
        s = self.stats[k0:k1]
        group = max(1, -(-len(s) // (MAX_POINTS // 2)))
        edges = np.arange(0, len(s), group)
        lo = np.minimum.reduceat(s[:, 0], edges) * SCALE + OFFSET
        hi = np.maximum.reduceat(s[:, 1], edges) * SCALE + OFFSET
        lo[~np.isfinite(lo)] = np.nan
        hi[~np.isfinite(hi)] = np.nan
        t = (k0 + edges) * BLOCK_SAMPLES / self.rate
        return np.repeat(t, 2), np.column_stack((lo, hi)).ravel()

    def measure(self, a, b):
        """Voltage measurements use EVERY received sample in a..b-1."""
        count, total, square, lo, hi = 0, 0.0, 0.0, np.inf, -np.inf

        def add_raw(x, y):
            nonlocal count, total, square, lo, hi
            r = self.raw(x, y)
            r = r[r != MISSING].astype(np.float64)
            if len(r):
                count += len(r)
                total += r.sum()
                square += (r * r).sum()
                lo, hi = min(lo, r.min()), max(hi, r.max())

        k0, k1 = -(-a // BLOCK_SAMPLES), b // BLOCK_SAMPLES     # whole blocks inside
        if k1 > k0:
            add_raw(a, k0 * BLOCK_SAMPLES)
            add_raw(k1 * BLOCK_SAMPLES, b)
            s = self.stats[k0:k1]
            count += int(s[:, 4].sum())
            total += s[:, 2].sum()
            square += s[:, 3].sum()
            lo, hi = min(lo, s[:, 0].min()), max(hi, s[:, 1].max())
        else:
            add_raw(a, b)
        if count == 0:
            return None
        mean, mean_sq = total / count, square / count
        vmax, vmin = hi * SCALE + OFFSET, lo * SCALE + OFFSET
        vrms = np.sqrt(max(SCALE**2 * mean_sq + 2 * SCALE * OFFSET * mean + OFFSET**2, 0))
        t, v = self.volts(max(a, b - FREQ_LIMIT), b)
        ok = ~np.isnan(v)
        return {"vmax": vmax, "vmin": vmin, "vpp": vmax - vmin, "vavg": mean * SCALE + OFFSET,
                "vrms": vrms, "cycle": find_period(t[ok], v[ok], 1 / self.rate), "count": count}


class Receiver(threading.Thread):
    """Reads USB in its own thread, so slow plotting never stops the reading."""

    def __init__(self, ser, rate):
        super().__init__(daemon=True)
        self.ser = ser
        self.requested_rate = rate
        self.to_plot = queue.Queue()
        self.to_csv = None
        self.stop_requested = threading.Event()
        self.error = None
        self.parser = None
        self.last_packet = time.time()

    def run(self):
        try:
            self.parser = sp.Parser(sp.start_stream(self.ser, self.requested_rate))
            got_data = False
            last_go = time.time()
            stop_sent = None
            while not self.parser.ended:
                for p in self.parser.feed(self.ser.read(max(self.ser.in_waiting, 1))):
                    got_data = True
                    self.last_packet = time.time()
                    if p.type == sp.TYPE_DATA:
                        self.to_plot.put(p)
                        if self.to_csv:
                            self.to_csv.put(p)
                now = time.time()
                if self.stop_requested.is_set():
                    if stop_sent is None:
                        self.ser.write(b"STOP\n")
                        stop_sent = now
                    elif now - stop_sent > 5:
                        self.error = "Pico did not confirm STOP; the end of the recording may be missing"
                        break
                elif not got_data and now - last_go > 2:
                    self.parser = sp.Parser(sp.start_stream(self.ser, self.requested_rate))
                    last_go = now
        except (serial.SerialException, OSError) as e:
            self.error = "USB connection lost: {}".format(e)


class CsvWriter(threading.Thread):
    """Writes time_us, volts, raw. Falls behind safely: data waits in memory."""

    def __init__(self, filename):
        super().__init__(daemon=True)
        self.filename = filename
        self.queue = queue.Queue()
        self.error = None
        self.lookup = ["{:.4f},{}\n".format(r * SCALE + OFFSET, r) for r in range(4096)]

    def run(self):
        try:
            with open(self.filename, "w") as out:
                out.write("time_us,volts,raw\n")
                last_flush = time.time()
                while True:
                    p = self.queue.get()
                    if p is None:
                        return
                    step = 1e6 / p.rate
                    lookup, first = self.lookup, p.first_sample
                    out.write("".join(
                        "%.3f,%s" % ((first + i) * step, lookup[r])
                        for i, r in enumerate(p.samples.tolist()) if r < 4096))
                    if time.time() - last_flush > 1:
                        out.flush()
                        last_flush = time.time()
        except OSError as e:
            self.error = "CSV write failed: {}".format(e)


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
    """The window: draws the captured samples and handles the controls."""

    def __init__(self, store):
        self.store = store
        self.frozen_n = None
        self.follow = True
        self.drag = None
        self.dirty = False
        self.setting_limits = False
        self.last_draw = 0
        self.last_measure = 0
        self.measure_cost = 0
        self.status = ""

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

        # Snap-to-waveform cursor: vertical line, dot on the sample, and a readout
        self.mouse_x = None      # mouse position in pixels while over the graph
        self.cursor_line = self.ax.axvline(0, color="gray", lw=0.8, animated=True, visible=False)
        (self.cursor_dot,) = self.ax.plot([0], [0], "o", color="red", ms=6, animated=True, visible=False)
        self.cursor_text = self.ax.text(0.01, 0.98, "", transform=self.ax.transAxes, va="top",
                                        family="monospace", fontsize=9, animated=True, visible=False,
                                        bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"))
        self.background = None   # picture of the graph without the cursor
        self.ax.format_coord = self.format_coord      # replaces the toolbar's x, y readout
        self.fig.canvas.mpl_connect("draw_event", self.on_draw)

        c = self.fig.canvas.mpl_connect
        c("figure_leave_event", self.on_leave)
        c("scroll_event", self.on_scroll)
        c("button_press_event", self.on_press)
        c("button_release_event", self.on_release)
        c("motion_notify_event", self.on_motion)
        c("key_press_event", self.on_key)
        c("resize_event", lambda event: setattr(self, "dirty", True))
        # Also catches zoom/pan done with Matplotlib's own toolbar
        self.ax.callbacks.connect("xlim_changed", self.on_limits_changed)
        self.ax.callbacks.connect("ylim_changed", self.on_limits_changed)

    # ----- controls -----
    def toggle_pause(self, event=None):
        self.frozen_n = self.store.n if self.frozen_n is None else None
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
        was_over = self.mouse_x is not None
        self.mouse_x = event.x if event.inaxes is self.ax else None
        if self.drag is None and (was_over or self.mouse_x is not None):
            self.blit_cursor()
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

    # ----- cursor -----
    def on_leave(self, event):
        self.mouse_x = None
        self.blit_cursor()

    def sample_at(self, x):
        """(time, volts) of the captured sample nearest to time x; volts is NaN if lost."""
        s = self.store
        end = self.frozen_n if self.frozen_n is not None else s.n
        if not end:
            return None
        i = int(np.clip(round(x * s.rate), 0, end - 1))
        raw = s.raw(i, i + 1)[0]
        return i / s.rate, np.nan if raw == MISSING else raw * SCALE + OFFSET

    def format_coord(self, x, y):
        """Toolbar readout: the waveform voltage at the mouse time, not the mouse height."""
        point = self.sample_at(x)
        if point is None:
            return ""
        t, v = point
        return "t = {:.6f} s   {}".format(t, "no data" if np.isnan(v) else "V = {:.3f} V".format(v))

    def place_cursor(self):
        """Put the cursor on the captured sample closest in time to the mouse."""
        point = None
        if self.mouse_x is not None and self.drag is None:
            x = self.ax.transData.inverted().transform((self.mouse_x, 0))[0]
            point = self.sample_at(x)         # real sample, not the thinned-out plot data
        show = point is not None and np.isfinite(point[1])       # hidden over lost data
        if show:
            t, v = point
            self.cursor_line.set_xdata([t, t])
            self.cursor_dot.set_data([t], [v])
            self.cursor_text.set_text("t = {:.6f} s\nV = {:.3f} V".format(t, v))
        for artist in (self.cursor_line, self.cursor_dot, self.cursor_text):
            artist.set_visible(show)

    def paint_cursor(self):
        self.place_cursor()
        for artist in (self.cursor_line, self.cursor_dot, self.cursor_text):
            self.ax.draw_artist(artist)

    def blit_cursor(self):
        """Repaint only the cursor, which is much faster than redrawing the figure."""
        if self.background is None:
            return
        self.fig.canvas.restore_region(self.background)
        self.paint_cursor()
        self.fig.canvas.blit(self.ax.bbox)

    def on_draw(self, event):
        """After every full redraw: save the clean graph, then put the cursor back."""
        if self.fig.canvas.is_saving():
            return
        self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)
        self.paint_cursor()      # the view or data may have moved under the mouse

    # ----- drawing -----
    def update(self):
        """Call often from the main loop; redraws only when needed."""
        now = time.time()
        paused = self.frozen_n is not None
        wait = 0.03 if self.dirty else REDRAW_EVERY
        s = self.store
        if now - self.last_draw < wait or not (self.dirty or (s.n and not paused)):
            return
        end = self.frozen_n if paused else s.n
        if not end:
            return
        rate = s.rate
        if self.follow:
            self.set_limits(xlim=(0, end / rate))
        left, right = self.ax.get_xlim()
        i0 = int(np.clip(np.ceil(left * rate), 0, end))
        i1 = int(np.clip(np.floor(right * rate) + 1, i0, end))
        a, b = max(i0 - 1, 0), min(i1 + 1, end)

        if b - a > RAW_LIMIT:
            self.line.set_data(*s.envelope(a, b))
        else:
            t, v = s.volts(a, b)
            if len(v) > MAX_POINTS:
                # NaN gaps must survive decimation, so use -1000 V as a stand-in
                td, vd = decimate(t, np.nan_to_num(v, nan=-1000.0), MAX_POINTS)
                vd = np.where(vd < -999, np.nan, vd)
                self.line.set_data(td, vd)
            else:
                self.line.set_data(t, v)

        if self.dirty or now - self.last_measure >= max(MEASURE_EVERY, 10 * self.measure_cost):
            text = format_measurements(s.measure(i0, i1) if i1 > i0 else None)
            if i1 - i0 > FREQ_LIMIT:
                text += "\n(freq: newest {}\nsamples in view)".format(FREQ_LIMIT)
            self.panel.set_text(text)
            self.last_measure = time.time()
            self.measure_cost = self.last_measure - now

        self.ax.set_title("{}  |  {:.1f} s  |  {:.0f} S/s  |  {}".format(
            "PAUSED (still recording)" if paused else "Pico Oscilloscope",
            end / rate, rate, self.status or "no errors"), fontsize=10)
        self.dirty = False
        self.last_draw = now
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=25000, help="samples per second, 1000-100000")
    ap.add_argument("--port")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()
    if not 1000 <= args.rate <= 100000:
        ap.error("--rate must be between 1000 and 100000")

    ser = sp.open_pico(args.port)
    print("Using", ser.port, "- close the plot window (or press Ctrl+C) to stop")
    store = Store()
    rx = Receiver(ser, args.rate)
    writer = None
    if not args.no_csv:
        writer = CsvWriter(time.strftime("waveform_%Y%m%d_%H%M%S.csv"))
        rx.to_csv = writer.queue
        writer.start()

    plt.ion()
    view = ScopeView(store)
    plt.show()
    rx.start()
    reported = []

    def drain(limit=200):
        for _ in range(limit):
            try:
                p = rx.to_plot.get_nowait()
            except queue.Empty:
                return
            store.add(p.seq, p.samples, p.rate)

    try:
        while plt.fignum_exists(view.fig.number):
            drain()
            problems = rx.parser.problems() if rx.parser else []
            if rx.error:
                problems.append(rx.error)
            if writer and writer.error:
                problems.append(writer.error)
            if rx.is_alive() and time.time() - rx.last_packet > 3:
                problems.append("NO DATA for 3 s")
            if problems != reported:
                reported = problems
                if problems:
                    print("WARNING:", "; ".join(problems))
                view.status = "; ".join(problems)
                view.dirty = True
            view.update()
            plt.pause(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop_requested.set()
        rx.join(8)
        ser.close()
        if writer:
            writer.queue.put(None)
            print("Finishing CSV...")
            writer.join()
        drain(10**9)

    problems = (rx.parser.problems() if rx.parser else []) + [
        e for e in (rx.error, writer.error if writer else None) if e]
    summary = "Captured {:.1f} s ({} sample slots). {}".format(
        store.n / store.rate if store.rate else 0, store.n,
        "; ".join(problems) or "No losses or errors detected.")
    print(summary)
    if writer:
        print("Saved to", writer.filename)
        with open(writer.filename[:-4] + "_log.txt", "w") as f:
            f.write("requested rate: {}\nactual rate: {}\n{}\n".format(args.rate, store.rate, summary))


if __name__ == "__main__":
    main()
