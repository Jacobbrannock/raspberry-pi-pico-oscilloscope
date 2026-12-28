"""Headless acquisition test.

  py verify.py --seconds 60                  rate and loss check
  py verify.py --seconds 45 --stall 30       deliberately stop reading: MUST report losses
  py verify.py --rate 50000 --seconds 900    15 minute endurance test
"""
import argparse
import time

import numpy as np

import scope_protocol as sp


def run(ser, rate, seconds, stall=0.0):
    parser = sp.Parser(sp.start_stream(ser, rate))
    arrivals, device, errors, received = [], [], 0, 0
    lo, hi = 4095, 0
    signal = []
    began = time.perf_counter()
    stalled = stop_sent = False
    while not parser.ended:
        now = time.perf_counter()
        if stall and not stalled and now - began > 5:
            print("Not reading for", stall, "s ...")
            time.sleep(stall)
            stalled = True
        if not stop_sent and now - began > seconds:
            ser.write(b"STOP\n")
            stop_sent = now
        if stop_sent and now - stop_sent > 8:
            print("No END packet from the Pico")
            break
        if not received and now - began > 5:
            raise SystemExit("No data. Is the pico_scope firmware flashed?")
        for p in parser.feed(ser.read(max(ser.in_waiting, 1))):
            if p.type != sp.TYPE_DATA:
                continue
            received += len(p.samples)
            last = p.first_sample + len(p.samples)
            arrivals.append((time.perf_counter(), last))
            device.append((p.end_us / 1e6, last))
            actual = p.rate
            errors += int((p.samples >= 0x8000).sum())
            v = p.samples & 0x0FFF
            lo, hi = min(lo, int(v.min())), max(hi, int(v.max()))
            if len(signal) < 100:
                signal.append(v)
    return parser, arrivals, device, errors, received, (lo, hi), signal, actual


def slope(pairs):
    """Samples per second from a straight-line fit, ignoring the first second."""
    a = np.array(pairs)
    a = a[a[:, 0] > a[0, 0] + 1]
    return np.polyfit(a[:, 0], a[:, 1], 1)[0] if len(a) > 10 else float("nan")


def signal_frequency(blocks, rate):
    """Rough frequency of a steady test signal, from rising crossings of the middle."""
    v = np.concatenate(blocks).astype(float)
    mid, amp = (v.max() + v.min()) / 2, v.max() - v.min()
    if amp < 100:
        return None
    state = np.where(v > mid + 0.15 * amp, 1, np.where(v < mid - 0.15 * amp, -1, 0))
    known = np.flatnonzero(state)
    rising = known[1:][(state[known[:-1]] == -1) & (state[known[1:]] == 1)]
    if len(rising) < 3:
        return None
    return (len(rising) - 1) * rate / (rising[-1] - rising[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=25000)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--stall", type=float, default=0)
    ap.add_argument("--port")
    args = ap.parse_args()
    ser = sp.open_pico(args.port)
    parser, arrivals, device, errors, received, (lo, hi), signal, rate = run(
        ser, args.rate, args.seconds, args.stall)
    ser.close()

    print("\nConfigured rate      {:.3f} S/s".format(rate))
    print("Samples received     {}  ({:.1f} s)".format(received, received / rate))
    if not args.stall:
        print("Rate by PC clock     {:.1f} S/s".format(slope(arrivals)))
        print("Rate by Pico timer   {:.1f} S/s".format(slope(device)))
    print("Raw min / max        {} / {}".format(lo, hi))
    f = signal_frequency(signal, rate)
    print("Input signal         {}".format("{:.3f} Hz".format(f) if f else "none detected"))
    print("Blocks lost          {}".format(parser.lost_blocks))
    print("Dropped on Pico      {}".format(parser.pico_dropped))
    print("CRC errors           {}".format(parser.crc_errors))
    print("Bytes skipped        {}".format(parser.skipped_bytes))
    print("ADC error samples    {}".format(errors))
    print("Flags                {:#x}".format(parser.flags))
    bad = parser.problems() or not parser.ended
    print("RESULT:", "PROBLEMS: " + "; ".join(parser.problems()) if bad else "PASS - no gaps")


if __name__ == "__main__":
    main()
