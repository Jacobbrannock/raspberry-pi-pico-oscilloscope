"""Packet format shared by scope.py and verify.py. Must match firmware/main.c."""
import random
import struct
import zlib

import numpy as np
import serial
import serial.tools.list_ports

MAGIC = b"\xa5\x5a\xc3\x3c"
HEADER = struct.Struct("<4sBBHIIQQIIHH")     # 44 bytes
BLOCK_SAMPLES = 1024
ADC_CLOCK_HZ = 48_000_000
TYPE_DATA, TYPE_END = 0, 1
FLAG_ADC_OVERFLOW, FLAG_DMA_LATE, FLAG_DROPPED = 1, 2, 4

# --- Voltage conversion ---
VREF = 3.3
DIVIDER = (10000 + 3333) / 3333    # 10k on top, three 10k in parallel on the bottom -> 4.0
GAIN = 0.98328                     # calibration: re-check against a multimeter
OFFSET = -0.0108                   # volts added at the end
SCALE = VREF / 4095 * DIVIDER * GAIN      # volts = raw * SCALE + OFFSET


class Packet:
    def __init__(self, fields, samples):
        (_, _, self.type, self.flags, self.stream_id, self.seq, self.first_sample,
         self.end_us, self.cycles, self.dropped, _, _) = fields
        self.samples = samples                 # uint16: bits 0-11 value, bit 15 ADC error
        self.rate = ADC_CLOCK_HZ / self.cycles


class Parser:
    """Turns a byte stream into checked packets; resynchronises after damage."""

    def __init__(self, stream_id):
        self.stream_id = stream_id
        self.buf = bytearray()
        self.next_seq = 0
        self.lost_blocks = 0        # missing for any reason
        self.crc_errors = 0
        self.skipped_bytes = 0
        self.pico_dropped = 0       # discarded on the Pico (PC too slow)
        self.flags = 0
        self.ended = False

    def _skip(self, n):
        self.skipped_bytes += n
        del self.buf[:n]

    def feed(self, data):
        self.buf += data
        packets = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                self._skip(max(len(self.buf) - 3, 0))   # keep a possible partial marker
                break
            if i:
                self._skip(i)
            if len(self.buf) < HEADER.size:
                break
            f = HEADER.unpack_from(self.buf)
            version, kind, cycles, count = f[1], f[2], f[8], f[10]
            expected = {TYPE_DATA: BLOCK_SAMPLES, TYPE_END: 0}.get(kind)
            if version != 1 or count != expected or cycles < 96:
                self._skip(1)
                continue
            size = HEADER.size + count * 2 + 4
            if len(self.buf) < size:
                break
            body = bytes(self.buf[:size - 4])
            if zlib.crc32(body) != int.from_bytes(self.buf[size - 4:size], "little"):
                self.crc_errors += 1
                self._skip(1)       # search again from the next byte
                continue
            del self.buf[:size]
            p = Packet(f, np.frombuffer(body, "<u2", count, HEADER.size))
            if p.stream_id != self.stream_id or self.ended or p.seq < self.next_seq:
                continue            # left over from an earlier run, or a duplicate
            self.lost_blocks += p.seq - self.next_seq
            self.next_seq = p.seq + (p.type == TYPE_DATA)
            self.pico_dropped = p.dropped
            self.flags |= p.flags
            self.ended = p.type == TYPE_END
            packets.append(p)
        return packets

    def problems(self):
        out = []
        if self.lost_blocks:
            out.append("LOST {} samples ({} dropped by Pico)".format(
                self.lost_blocks * BLOCK_SAMPLES, self.pico_dropped * BLOCK_SAMPLES))
        if self.crc_errors:
            out.append("CRC errors: {}".format(self.crc_errors))
        if self.flags & FLAG_ADC_OVERFLOW:
            out.append("ADC FIFO OVERFLOW")
        if self.flags & FLAG_DMA_LATE:
            out.append("DMA LATE - acquisition stopped")
        return out


def find_pico():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2E8A:
            return p.device
    raise SystemExit("Couldn't find the Pico. Is it plugged in, running pico_scope, "
                     "and is Thonny closed?")


def open_pico(port=None):
    port = port or find_pico()
    try:
        ser = serial.Serial(port, 115200, timeout=0.05, write_timeout=2)
    except serial.SerialException as e:
        raise SystemExit("Couldn't open {}: {}\nClose other programs using the port.".format(port, e))
    if hasattr(ser, "set_buffer_size"):              # Windows only
        ser.set_buffer_size(rx_size=1 << 20)
    return ser


def start_stream(ser, rate):
    """Tell the Pico to start; returns the id that this run's packets will carry."""
    stream_id = random.getrandbits(31) or 1
    ser.write(b"STOP\n")
    ser.reset_input_buffer()
    ser.write("START {} {}\n".format(rate, stream_id).encode())
    return stream_id
