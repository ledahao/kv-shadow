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
PACKED_PAGE = struct.Struct("64s" * PAGE)
MAX_LINE = 2 << 20
MAX_HASHES = 16384
HEX_TABLE = bytes.maketrans(b"0123456789abcdef", b"0"*16)
SCOPE = re.compile(rb'"scope"[ \t\r\n]*:[ \t\r\n]*"([a-f0-9]{64})"')
VECTOR = re.compile(rb'"(hashes_hex|hashes)"[ \t\r\n]*:[ \t\r\n]*(\[[ \t\r\n]*)?"')


@dataclass
class Sequence:
    stamp: int
    hashes: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    hex: bytearray = field(default_factory=bytearray)
    array: bytearray = field(default_factory=bytearray)
    dense: bytearray = field(default_factory=bytearray)
    verified: dict = field(default_factory=dict)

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
    tail: list | tuple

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


class LiteralTail(tuple):
    """Immutable tail checked against the exact byte grammar below."""

    __slots__ = ()

    def __new__(cls, data, sep):
        if sep not in (b'", "', b'","', b"") or not isinstance(data, bytes):
            raise ValueError("invalid literal format")
        length, rem = divmod(len(data), 64 + len(sep))
        if rem or length > MAX_HASHES:
            raise ValueError("not a canonical tail")
        # Keep both the check pattern and temporary decoding buffer within
        # one page, even for a nearly complete 128K fork.
        template = (sep + b"0"*64) * PAGE
        delimiter = sep.decode("ascii")
        values = []
        for pos in range(0, len(data), len(template)):
            page = data[pos:pos+len(template)]
            if page.translate(HEX_TABLE) != template[:len(page)]:
                raise ValueError("not a canonical tail")
            if sep:
                values.extend(page.decode("ascii").split(delimiter)[1:])
            elif len(page) == PACKED_PAGE.size:
                # Fixed-size unpack avoids constructing a distinct format
                # or slicing the original string in Python for each hash.
                values.extend(map(bytes.decode, PACKED_PAGE.unpack(page)))
            else:
                partial = page.decode("ascii")
                values.extend(partial[i:i+64] for i in range(0, len(partial), 64))
        return super().__new__(cls, values)


def canonical_tail(raw, end, width, remaining):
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
    if stop < end + PAGE*width or raw[stop:stop+1] != b'"':
        return None
    length, rem = divmod(stop-end, width)
    if rem or length > remaining:
        return None
    try:
        return stop, LiteralTail(raw[end:stop], sep)
    except ValueError:
        return None


def decode(raw, sequences):
    """Decode a UTF-8 JSON line, reusing canonical syntax if possible."""
    if len(raw) > MAX_LINE:
        raise ValueError("oversize JSON record")
    if not isinstance(raw, bytes) or len(raw) < PAGE*64 or not sequences:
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
    if not prior or not prior.fresh(int(time.time()*1000)):
        return parse(raw)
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
    packed, width = prior.vector(name, raw.startswith(b'", "', begin+64))
    view = memoryview(packed)
    count = 0
    # Compare all bytes, including quotes and delimiters, in bounded pages.
    while count < len(prior.hashes):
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
    if not count:
        return parse(raw)
    end = begin + count*width - (width-64)
    if name == "hashes" and raw[end:end+1] != b'"':
        return parse(raw)
    literal_tail = None
    if len(raw)-end >= PAGE*width:
        literals = canonical_tail(raw, end, width, MAX_HASHES-count)
        if literals is not None:
            end, literal_tail = literals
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
    event["hashes"] = Prefix(prior, count, tail)
    return event
