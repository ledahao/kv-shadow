"""Bounded JSONL decoder. Reuse only an exact, validated string sequence.

The standard library parses the envelope and general JSON. An exact known
sequence and a strictly checked fixed-width hash suffix can be collapsed
to a single literal before decoding.
No decisions, health records or per-request fields are memoized.
"""
import json
import math
import re
import struct
import time
from dataclasses import dataclass, field

PAGE = 512
# Different leading bytes prove inequality. Equal leading bytes always
# require a second, full-key check. No short keys enter the index.
FORMATS = {b"": "12s52x", b'","': "3x12s52x", b'", "': "4x12s52x"}
PAGES = {sep: struct.Struct(fmt * PAGE) for sep, fmt in FORMATS.items()}
MAX_LINE = 2 << 20
MAX_HASHES = 16384
HEX_TABLE = bytes.maketrans(b"0123456789abcdef", b"0"*16)
SCOPE = re.compile(rb'"scope"[ \t\r\n]*:[ \t\r\n]*"([a-f0-9]{64})"')
VECTOR = re.compile(rb'"(hashes_hex|hashes)"[ \t\r\n]*:[ \t\r\n]*(\[[ \t\r\n]*)?"')


def load_scanner(path):
    """Load only an explicitly selected, locally built scanner."""
    import ctypes
    scan = ctypes.CDLL(str(path)).kv_wire_scan_v1
    scan.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t)
    scan.restype = ctypes.c_int
    for sep in FORMATS:
        width = 64 + len(sep)
        for second, expected in ((b"f"*64, 1), (b"a"*64, 0), (b"X"*64, -1)):
            raw = b"!" + b"a"*64 + sep + second + b"!"
            if any(scan(raw, len(raw), 1, len(raw)-1, width, n) != expected for n in (0, 1)):
                raise ValueError("incompatible wire scanner")
    return scan


@dataclass
class Sequence:
    stamp: int
    hashes: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    hex: bytearray = field(default_factory=bytearray)
    array: bytearray = field(default_factory=bytearray)
    dense: bytearray = field(default_factory=bytearray)
    verified: dict = field(default_factory=dict)
    replayed: int = 0
    replay_start: int = 0

    def replay(self, parent, values, now):
        """Renew syntax only when every key was compared again, in order."""
        if not parent:
            self.replayed, self.replay_start = 0, now
        pos = self.replayed
        # In block-major order other ranks can repeat the last segment
        # before we see the next one. Never advance or extend time on it.
        start = pos - len(values)
        if (parent and start > 0 and self.hashes[start-1] == parent
                and self.hashes[start:pos] == values):
            return
        end = pos + len(values)
        if ((parent and (not pos or self.hashes[pos-1] != parent))
                or self.hashes[pos:end] != values):
            self.replayed = 0
        elif end == len(self.hashes):
            self.stamp = self.replay_start
            self.replayed = 0
        else:
            self.replayed = end

    def attest(self, index, ns, step):
        """Bind an exact projection to a complete rank run at ingestion.

        Index replaces the run identity on invalidation. Never retain the run
        object here: an unbounded set of evicted rows must not stay alive.
        """
        info = index.runs.get(ns)
        if not info:
            self.verified.pop(ns, None)
            return
        run = info[0]
        token, pos = self.verified.get(ns, (None, 0))
        if token != index.run_ids[ns]:
            pos = 0
        stop = min(len(run), len(self.hashes)//step)
        if stop > pos and run[pos:stop] == self.hashes[(pos+1)*step-1:stop*step:step]:
            if stop == len(run) and stop < len(self.hashes)//step:
                stop = index.extend_run(ns, self.hashes, step)
            self.verified[ns] = index.run_ids[ns], stop

    def fresh(self, now):
        return 0 <= now - self.stamp < 90000

    def extend(self, values):
        self.replayed = 0
        if self.hashes:
            self.array.extend(b'", "')
            self.dense.extend(b'","')
        self.hashes.extend(values)
        self.seen.update(values)
        self.hex.extend("".join(values).encode("ascii"))
        self.array.extend('", "'.join(values).encode("ascii"))
        self.dense.extend('","'.join(values).encode("ascii"))

    def vector(self, name, spaced):
        if name == "hashes_hex":
            return self.hex, 64
        if spaced:
            return self.array, 68
        return self.dense, 67


@dataclass(frozen=True, slots=True)
class Prefix:
    """Internal parser result. Never accepted as a client-provided mapping."""
    sequence: Sequence
    count: int
    tail: "list | LiteralTail"

    def __len__(self):
        return self.count + len(self.tail)

    def __getitem__(self, index):
        # Hybrid lookup usually needs only a few boundary hashes. Do not
        # concatenate a 128K prefix just to read those positions.
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step < 0:
                return [self[i] for i in range(start, stop, step)]
            head = self.sequence.hashes[start:min(stop, self.count):step]
            if stop > self.count:
                offset = start + len(head)*step - self.count
                head.extend(self.tail[offset:stop-self.count:step])
            return head
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < self.count:
            return self.sequence.hashes[index]
        return self.tail[index-self.count]


def flat_object(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate field")
    return out


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def parse(raw):
    return json.loads(raw, object_pairs_hook=flat_object, parse_constant=finite, parse_float=finite)


@dataclass(frozen=True, slots=True, init=False)
class LiteralTail:
    """Validate all digits, but decode only keys visited by the index."""
    raw: bytes = field(repr=False)
    start: int
    length: int
    sep: bytes
    scanned: bool

    def __init__(self, raw, start, stop, sep, count, scanner=None):
        # The first hash in an array has no leading delimiter. Every
        # subsequent hash, including the first one on a new page, does.
        width = 64 + len(sep)
        begin = start if not count else start + len(sep)
        length, rem = divmod(stop-begin+len(sep), width)
        if rem or not 0 < length <= MAX_HASHES:
            raise ValueError("invalid literal length")
        if raw[start:begin] != (b"" if not count else sep):
            raise ValueError("invalid separator")
        # Check every literal, including duplicates across the split.
        first = begin - count*width
        scanned = scanner is not None and scanner(raw, len(raw), first, stop, width, count) == 1
        if not scanned:
            template = (b"0"*64 + sep) * PAGE
            for pos in range(begin, stop, len(template)):
                page = raw[pos:min(pos+len(template), stop)]
                if page.translate(HEX_TABLE) != template[:len(page)]:
                    raise ValueError("not a canonical tail")
        object.__setattr__(self, "scanned", scanned)
        object.__setattr__(self, "raw", raw)
        object.__setattr__(self, "start", begin)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "sep", sep)

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(self.length))]
        if key < 0:
            key += self.length
        if not 0 <= key < self.length:
            raise IndexError(key)
        pos = self.start + key*(64+len(self.sep))
        return self.raw[pos:pos+64].decode("ascii")

    def unique(self, sequence, count):
        if self.scanned or self.length*4 >= count and self._distinct_starts(sequence, count):
            return True
        # Resolve any ambiguity exactly. The old, discarded part of the
        # branch can reappear, so compare only with the retained prefix.
        distinct = set(self)
        return len(distinct) == self.length and (
            not count or sequence.seen.isdisjoint(distinct) or distinct.isdisjoint(sequence.hashes[:count]))

    def _distinct_starts(self, sequence, count):
        distinct = {self.raw[self.start:self.start+12]}
        cursor = self.start+64
        for pos in range(1, self.length, PAGE):
            size = min(PAGE, self.length-pos)
            fmt = PAGES[self.sep] if size == PAGE else struct.Struct(FORMATS[self.sep] * size)
            distinct.update(fmt.unpack_from(self.raw, cursor))
            cursor += fmt.size
        if len(distinct) != len(self):
            return False
        for pos in range(0, count, PAGE):
            size = min(PAGE, count-pos)
            fmt = PAGES[b""] if size == PAGE else struct.Struct(FORMATS[b""] * size)
            if not distinct.isdisjoint(fmt.unpack_from(sequence.hex, pos*64)):
                return False
        return True


def canonical_tail(raw, end, width, count, scanner):
    """Recognize only canonical JSON arrays or a packed string of 64-digit hashes.

    A translation per page checks every digit, quote and separator. Escapes,
    mixed spacing and any other syntax go through the general JSON decoder.
    The closing quote and any array terminator are left for that decoder.
    """
    # The canonical alphabet contains no ']'. A single-byte search avoids
    # testing every quote in a large suffix for an end-of-array delimiter.
    if width == 64:
        stop = raw.find(b'"', end)
        sep = b""
    else:
        stop = raw.find(b']', end) - 1
        sep = b'", "' if width == 68 else b'","'
    if stop < end or raw[stop:stop+1] != b'"':
        return None
    length, rem = divmod(stop-end + (0 if count else len(sep)), width)
    if rem or length + count > MAX_HASHES or length < (PAGE//2 if scanner is not None else PAGE):
        return None
    try:
        return stop, LiteralTail(raw, end, stop, sep, count, scanner)
    except ValueError:
        return None


def decode(raw, sequences, *, scanner=None):
    """Decode a UTF-8 JSON line, reusing canonical syntax if possible."""
    if len(raw) > MAX_LINE:
        raise ValueError("oversize JSON record")
    if not isinstance(raw, bytes) or len(raw) < PAGE*64:
        return parse(raw)
    # JSON objects are unordered. Probe either side of the long vector,
    # then recheck scope and shape against the decoded object.
    header = raw[:4096]
    envelope = header + b"\x00" + raw[-4096:]
    binding = SCOPE.search(envelope)
    if not binding:
        return parse(raw)
    scope = binding[1].decode("ascii")
    prior = sequences.get(scope)
    if prior and not prior.fresh(int(time.time()*1000)):
        # An expired syntax entry is not proof of a single byte. Re-scan
        # the complete vector just as we would for a never-seen scope.
        prior = None
    field = VECTOR.search(header)
    if not field or (field[1] == b"hashes") != bool(field[2]):
        return parse(raw)
    name = field[1].decode("ascii")
    # Do not rewrite a tag inside a string, nested object or array.
    preamble = header[:field.start()]
    if (any(ch in preamble for ch in (b"\\", b"[", b"}"))
            or preamble.count(b"{") != 1):
        return parse(raw)
    begin = field.end()
    # Array separators do not depend on whitespace around object colons.
    # Probe the first delimiter, then check every byte of every reused page.
    spaced = raw.startswith(b'", "', begin+64)
    if prior:
        packed, width = prior.vector(name, spaced)
    else:
        packed, width = b"", 64 if name == "hashes_hex" else 68 if spaced else 67
    view = memoryview(packed)
    count = 0
    # Compare all bytes, including quotes and delimiters, in bounded pages.
    while prior and count < len(prior.hashes):
        stop = min(count+PAGE, len(prior.hashes))
        lo = count*width - (width-64 if count else 0)
        hi = stop*width - (width-64)
        if not raw.startswith(view[lo:hi], begin+lo):
            # A fork seldom lands on a page boundary. Find the longest
            # exact run of complete literals inside this one failed page.
            # Compare every byte of each accepted interval (including the
            # separator). Equal endpoints cannot certify the middle.
            while stop - count > 1:
                mid = (count + stop) // 2
                end = mid*width - (width-64)
                if raw.startswith(view[lo:end], begin+lo):
                    count, lo = mid, end
                else:
                    stop = mid
            break
        count = stop
    end = begin + (count*width - (width-64) if count else 0)
    if count and name == "hashes" and raw[end:end+1] != b'"':
        return parse(raw)
    literal_tail = None
    minimum = PAGE//2 if scanner is not None else PAGE
    if len(raw)-end >= minimum*width - (width-64):
        literals = canonical_tail(raw, end, width, count, scanner)
        if literals is not None:
            end, literal_tail = literals
    if not count and literal_tail is None:
        return parse(raw)
    # Keep the closing quote and every following byte. In particular, a
    # trailing comma or an extra element cannot disappear during decoding.
    event = parse(raw[:begin] + raw[end:])
    if not isinstance(event, dict) or event.get("op") != "predict" or event.get("scope") != scope:
        return parse(raw)
    if "hashes" in event and "hashes_hex" in event:
        raise ValueError("conflicting vectors")
    if name == "hashes":
        tail = event[name]
        if (not isinstance(tail, list) or not tail or tail[0] != ""
                or (literal_tail is not None and len(tail) != 1)):
            return parse(raw)
        tail = tail[1:] if literal_tail is None else literal_tail
    else:
        suffix = event.pop(name)
        if not isinstance(suffix, str) or len(suffix) % 64:
            raise ValueError("invalid hex suffix")
        if literal_tail is not None:
            if suffix:
                return parse(raw)
            tail = literal_tail
        else:
            tail = [suffix[i:i+64] for i in range(0, len(suffix), 64)]
    if len(tail)+count > MAX_HASHES:
        raise ValueError("too many hashes")
    event["hashes"] = Prefix(prior, count, tail) if prior else tail
    return event
