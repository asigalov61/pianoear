"""Peter Billam MIDI.py I/O and frame-aligned, pedal-aware piano features."""

import math
from pathlib import Path

import numpy as np

if __package__:
    from . import MIDI
    
else:
    import MIDI

KEYS, SUB, PEDALS = 88, 4, (64, 66, 67)
HZ = 100
WIDTH = 4 * KEYS + len(PEDALS)
FEATURES = SUB * WIDTH


def read_midi(path):
    """Read a format 0/1 PPQ file into ordered 100 Hz events and timing metadata.

    Events are (step, kind, channel, key_or_cc, value). Piano keys are indexed
    from A0 = 0. The duration in seconds includes the end of the longest track.
    Always retain pedal events here so either roll representation can use them.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd" or int.from_bytes(raw[8:10], "big") not in (0, 1):
        raise ValueError(f"Expected a format 0 or 1 MIDI file: {path}")
    ppq, *tracks = MIDI.midi2opus(raw)
    if not 0 < ppq < 32768 or len(tracks) != int.from_bytes(raw[10:12], "big"):
        raise ValueError(f"Invalid MIDI tracks or unsupported SMPTE timing: {path}")
    # Merge absolute ticks first. One tempo map must govern every track.
    events = []
    for track in tracks:
        tick = 0
        for e in track:
            tick += e[1]
            events.append((tick, e))
    events.sort(key=lambda pair: pair[0])
    tempo, last_tick, us_ticks = 500000, 0, 0
    notes, ignored, out = 0, 0, []
    for tick, e in events:
        us_ticks += (tick - last_tick) * tempo
        last_tick = tick
        typ = e[0]
        if typ == "set_tempo":
            tempo = int(e[2])
            if tempo <= 0:
                raise ValueError("Invalid tempo")
            continue
        if typ not in ("note_on", "note_off", "control_change") or e[2] == 9:
            continue
        channel, number, value = e[2:5]
        if typ == "control_change":
            if number not in PEDALS and number not in (120, 121, 123):
                continue
            kind = "cc"
        else:
            if not 21 <= number <= 108:
                ignored += int(typ == "note_on" and value > 0)
                continue
            number -= 21
            kind = "on" if typ == "note_on" and value else "off"
            notes += int(kind == "on")
        step = us_ticks * HZ // (ppq * 1_000_000)
        out.append((step, kind, channel, number, value))
    if notes == 0:
        raise ValueError(f"No non-drum piano keys (21..108) in {path}")
    duration = max(us_ticks / (ppq * 1_000_000), 1 / HZ)
    if not math.isfinite(duration):
        raise ValueError("Non-finite MIDI duration")
    return out, {"notes": notes, "outside_88": ignored, "midi_seconds": duration}


def resolve_pedals(m):
    """Fold pedal holds into key durations in a copy of a packed [frames, FEATURES] roll.

    The sounding bank already models shared sustain and sostenuto. Move releases
    to the first silent slice or the next strike of that key. Preserve short taps
    whose attack and release share a slice. CC67 changes timbre only. All three
    CC columns are zeroed in each subframe to preserve the checkpoint layout.

    Pass a full piece or include one preceding frame when slicing mid-piece so
    the first transition is visible. Read-only, memory-mapped inputs are safe.
    """
    if m.ndim != 2 or m.shape[1] != FEATURES or m.dtype != np.uint8:
        raise ValueError("Expected a packed uint8 piano roll with shape [frames, FEATURES]")
    result = m.copy()
    slices = result.reshape(-1, WIDTH)
    strike = slices[:, KEYS : 2 * KEYS] > 0
    sounding = slices[:, 3 * KEYS : 4 * KEYS]
    silent = sounding == 0
    release = strike & silent
    release[1:] |= ~silent[:-1] & (silent[1:] | strike[1:])
    slices[:, :KEYS] = sounding
    slices[:, 2 * KEYS : 3 * KEYS] = release * np.uint8(127)
    slices[:, 4 * KEYS :] = 0
    return result


def make_roll(events, frames, end_seconds, *, pedals=True):
    """Pack MIDI events into a uint8 array of shape [frames, 1420] at 25 Hz.

    Each frame contains four 10 ms slices. With pedals=True each slice contains
    physical keys, attacks, releases, sounding keys and continuous CC64/66/67.
    Set pedals=False to represent holds as longer notes and clear the CCs.
    end_seconds is the original MIDI duration, excluding any audio release tail.
    """
    roll = _pedal_roll(events, frames, end_seconds)
    return roll if pedals else resolve_pedals(roll)


def _pedal_roll(events, frames, end_seconds):
    """Pack four 10 ms slices into each EAR token. Values remain uint8 in cache.

    Slice = physical keys | attacks | releases | sounding keys | CC64,66,67.
    Keys are combined across channels on a single piano, with shared pedals.
    """
    n = frames * SUB
    if n <= 0:
        raise ValueError("Empty performance")
    roll = np.zeros((n, WIDTH), np.uint8)
    held = np.zeros((16, KEYS), np.uint8)
    down = np.zeros(KEYS, np.uint8)
    sounding = np.zeros_like(down)
    captured = np.zeros(KEYS, bool)
    pedals = np.zeros(3, np.uint8)
    pos = 0

    def fill(stop):
        nonlocal pos
        if stop > pos:
            roll[pos:stop, :KEYS] = down
            roll[pos:stop, 3 * KEYS : 4 * KEYS] = sounding
            roll[pos:stop, 4 * KEYS :] = pedals
            pos = stop

    for t, kind, ch, k, v in events:
        if t >= n:
            break
        fill(t)
        if kind == "on":
            held[ch, k] = v
            down[k] = held[:, k].max()
            sounding[k] = v
            roll[t, KEYS + k] = max(v, roll[t, KEYS + k])
        elif kind == "off":
            held[ch, k] = 0
            down[k] = held[:, k].max()
            roll[t, 2 * KEYS + k] = 127
            if down[k]:
                sounding[k] = down[k]
            elif pedals[0] < 64 and not captured[k]:
                sounding[k] = 0
        else:
            if k in PEDALS:
                idx = PEDALS.index(k)
                if k == 66:
                    if pedals[1] < 64 <= v:
                        captured[:] = down > 0
                    elif v < 64:
                        captured.fill(False)
                pedals[idx] = v
            elif k == 121:
                pedals.fill(0)
                captured.fill(False)
            else:
                held[ch] = 0
                down[:] = held.max(axis=0)
                if k == 120:
                    sounding[:] = down
            if pedals[0] < 64:
                sounding[(down == 0) & ~captured] = 0
    # Reset stuck keys and pedals after end-of-track for the release tail.
    fill(min(n, math.ceil(end_seconds * HZ)))
    return roll.reshape(frames, FEATURES)


def attacks(m):
    """Return peak attack velocities per 40 ms frame and piano key, shape [frames, 88]."""
    return m.reshape(-1, SUB, WIDTH)[:, :, KEYS : 2 * KEYS].max(axis=1)
