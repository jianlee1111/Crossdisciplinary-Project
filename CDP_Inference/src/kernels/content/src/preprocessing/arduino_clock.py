"""Conservative uint32 micros() rollover handling for temperature and content.
Raw files never change. A corrected processed clock is accompanied by its exact
original string in arduino_time_us_raw, on every row of a wrapped stream.
"""
MODULUS = 2**32
RAW_CLOCK_COLUMN = 'arduino_time_us_raw'
SUPPORTED = frozenset(('temperature', 'content'))

class ArduinoClock:
    def __init__(self):
        self.previous = None
        self.previous_ms = None
        self.wraps = 0

    def feed(self, raw, pc_ms):
        if not 0 <= raw < MODULUS:
            raise ValueError('Arduino raw timestamp outside uint32')
        if self.previous is not None:
            if pc_ms < self.previous_ms:
                raise ValueError('PC timestamp reversed')
            if raw <= self.previous:
                # Must cross the actual uint32 boundary, not merely go backwards.
                # Confirm elapsed time against the independent recorded PC clock.
                elapsed = MODULUS - self.previous + raw
                host_us = (pc_ms - self.previous_ms) * 1000
                if not (self.previous >= MODULUS - 1_000_000 and raw < 1_000_000
                        and 0 < elapsed <= 1_000_000
                        and abs(elapsed - host_us) <= 100_000):
                    raise ValueError('Duplicate/backward Arduino timestamp, not a supported rollover')
                self.wraps += 1
        self.previous, self.previous_ms = raw, pc_ms
        return raw + self.wraps * MODULUS


def normalize_rows(rows):
    """Return validated copies and wrap count; no change to non-wrapped rows."""
    clock = ArduinoClock()
    if any(RAW_CLOCK_COLUMN in r for r in rows):
        raise ValueError('Unexpected derived raw clock column in original CSV')
    stamps = [clock.feed(int(r['arduino_time_us']), int(r['time_ms'])) for r in rows]
    out = [dict(r) for r in rows]
    if clock.wraps:
        for row, stamp in zip(out, stamps):
            row[RAW_CLOCK_COLUMN] = row['arduino_time_us']
            row['arduino_time_us'] = str(stamp)
    return out, clock.wraps
