"""Offline Linux worker. Interpret the pinned preview layout as data only.

No pickle.load, torch.load, global resolution, constructors or callbacks.
The only output is JSON with base64 numeric buffers, verified by the caller.
"""

import base64
import io
import json
import math
import pickletools
import re
import struct
import sys
from pathlib import Path

GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch.storage", "_load_from_bytes"),
    ("collections", "OrderedDict"),
}


class Record:
    __slots__ = ("args", "state", "tag")

    def __init__(self, tag, args):
        self.tag = tag
        self.args = args
        self.state = None


def parse(stream):
    """Decode only the opcodes required by the two protocol-4 previews."""
    stack = []
    memo = []
    marks = []
    for op, x, _ in pickletools.genops(stream):
        code = op.name
        if code == "PROTO" and x == 4 or code == "FRAME":
            continue
        if code in (
            "BININT",
            "BININT1",
            "BININT2",
            "SHORT_BINUNICODE",
            "BINBYTES",
            "SHORT_BINBYTES",
            "NONE",
        ):
            stack.append(x)
        elif code in ("NEWTRUE", "NEWFALSE"):
            stack.append(code == "NEWTRUE")
        elif code == "MEMOIZE":
            memo.append(stack[-1])
        elif code in ("BINGET", "LONG_BINGET"):
            stack.append(memo[x])
        elif code == "EMPTY_DICT":
            stack.append({})
        elif code == "EMPTY_LIST":
            stack.append([])
        elif code == "EMPTY_TUPLE":
            stack.append(())
        elif code == "MARK":
            marks.append(len(stack))
        elif code in ("SETITEMS", "APPENDS", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"):
            start = len(stack) - int(code[-1]) if code[-1].isdigit() else marks.pop()
            values = stack[start:]
            del stack[start:]
            if code == "SETITEMS":
                target = stack[-1]
                for key, value in zip(values[::2], values[1::2], strict=True):
                    if type(key) not in (str, int) or key in target:
                        raise ValueError("invalid key")
                    target[key] = value
            elif code == "APPENDS":
                stack[-1].extend(values)
            else:
                stack.append(tuple(values))
        elif code == "STACK_GLOBAL":
            name = stack.pop()
            tag = (stack.pop(), name)
            if tag not in GLOBALS:
                raise ValueError("unknown symbol")
            stack.append(tag)
        elif code == "REDUCE":
            args = stack.pop()
            tag = stack.pop()
            if tag not in GLOBALS or not isinstance(args, tuple):
                raise ValueError("invalid record")
            stack.append(Record(tag, args))
        elif code == "BUILD":
            state = stack.pop()
            record = stack[-1]
            if not isinstance(record, Record) or record.state is not None:
                raise ValueError("invalid state")
            record.state = state
        elif code == "STOP" and len(stack) == 1 and not marks and not stream.read(1):
            return stack[0]
        else:
            raise ValueError(code)
    raise ValueError("incomplete preview")


def tensor(record, shape):
    storage, offset, dims, stride, grad, hooks = record.args
    if (
        record.tag != ("torch._utils", "_rebuild_tensor_v2")
        or offset != 0
        or dims != shape
        or stride != tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        or grad
        or hooks.tag != ("collections", "OrderedDict")
        or storage.tag != ("torch.storage", "_load_from_bytes")
    ):
        raise ValueError("tensor layout")
    (blob,) = storage.args
    # Nested legacy CPU storage is never interpreted. Match the float storage
    # descriptor, repeated storage key, element count and exact payload length.
    count = math.prod(shape)
    prefix = blob[: -4 * count]
    pattern = (
        rb"ctorch\nFloatStorage\nq\x01X(.\x00\x00\x00)([0-9]+)q\x02X\x03\x00\x00\x00cpuq\x03K"
        + re.escape(bytes([count]))
        + rb"Ntq\x04Q\.\x80\x02\]q\x00X\1\2q\x01a\."
        + re.escape(struct.pack("<Q", count))
        + rb"\Z"
    )
    match = re.search(pattern, prefix, re.DOTALL)
    if (
        not match
        or len(match[2]) != match[1][0]
        or b"little_endianq\x02\x88" not in prefix
    ):
        raise ValueError("unsupported storage")
    return blob[-4 * count :]


def matrix(record, shape):
    version, dims, dtype, fortran, blob = record.state
    if (
        record.tag != ("numpy.core.multiarray", "_reconstruct")
        or version != 1
        or dims != shape
        or dtype.tag != ("numpy", "dtype")
        or dtype.args[0] != "f8"
        or dtype.state[1] != "<"
        or fortran
        or len(blob) != 8 * math.prod(shape)
    ):
        raise ValueError("matrix layout")
    return blob


def buffers(data):
    ids = data["mocap_frame_id_list"]
    images = data["frame_id_list"]
    mano = data["raw_mano"]
    if set(mano) != set(ids):
        raise ValueError("MANO IDs")
    output = {}
    for hand in ("lh", "rh"):
        for field, shape in (
            ("pose_coeffs", (1, 16, 4)),
            ("tsl", (1, 3)),
            ("betas", (1, 10)),
        ):
            key = hand + "__" + field
            output[key] = b"".join(tensor(mano[i][key], shape) for i in ids)
    cameras = sorted(data["cam_def"])
    for key, size in (("cam_intr", 3), ("cam_extr", 4)):
        output[key] = b"".join(
            matrix(data[key][data["cam_def"][cam]][i], (size, size))
            for cam in cameras
            for i in images
        )
    return {
        "ids": ids,
        "images": images,
        "cameras": cameras,
        "names": [data["cam_def"][c] for c in cameras],
        "buffers": {k: base64.b64encode(v).decode("ascii") for k, v in output.items()},
    }


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from oakink2_ids import isolate

    isolate()
    print(json.dumps(buffers(parse(io.BytesIO(sys.stdin.buffer.read(25_000_001))))))
