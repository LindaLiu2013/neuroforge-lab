"""No source files needed. Use numeric fixtures and inert opcode streams."""

import base64
import io

import numpy as np
import pytest

from tufe.robotics.adapters.oakink2_numeric import Record, parse, tensor
from tufe.robotics.experiments.oakink_extract import decode, hierarchy


def test_instance_groups():
    tree = {"root": ["body"], "body": ["part"], "part": []}
    flags = {k: {"is_instance": k == "root"} for k in tree}
    assert hierarchy(tree, ["root"], flags) == dict.fromkeys(tree, "root")
    with pytest.raises(ValueError, match="ambiguous"):
        hierarchy({**tree, "root": ["body", "part"]}, ["root"], flags)
    with pytest.raises(ValueError, match="cycle"):
        hierarchy({**tree, "root": [], "part": ["body"]}, ["root"], flags)
    with pytest.raises(ValueError, match="inconsistent"):
        hierarchy(tree, ["body"], flags)


def test_static_parser_rejects_unexpected_symbols_and_opcodes():
    assert parse(io.BytesIO(b"\x80\x04K\x03.")) == 3
    with pytest.raises(ValueError, match="unknown symbol"):
        parse(io.BytesIO(b"\x80\x04\x8c\x03xyz\x8c\x03abc\x93."))
    with pytest.raises(ValueError, match="GLOBAL"):
        parse(io.BytesIO(b"cxyz\nabc\n."))
    with pytest.raises(ValueError, match="storage"):
        tensor(
            Record(
                ("torch._utils", "_rebuild_tensor_v2"),
                (
                    Record(("torch.storage", "_load_from_bytes"), (b"junk",)),
                    0,
                    (1, 3),
                    (3, 1),
                    False,
                    Record(("collections", "OrderedDict"), ()),
                ),
            ),
            (1, 3),
        )


def test_frame_join_and_quality():
    def enc(x):
        return base64.b64encode(x.tobytes()).decode()

    arrays = {
        "cam_intr": enc(np.tile(np.eye(3), (4, 1, 1, 1))),
        "cam_extr": enc(np.tile(np.eye(4), (4, 1, 1, 1))),
    }
    for h in ("lh", "rh"):
        for key, width in (("tsl", 3), ("betas", 10), ("pose_coeffs", 64)):
            x = np.zeros((2, width), dtype="<f4")
            if width == 64:
                x[:, ::4] = 1
            if h == "lh" and width == 3:
                x[0, 1] = np.nan
            arrays[h + "__" + key] = enc(x)
    ids = {"mocap_frame_id_list": [1, 5], "frame_id_list": [5]}
    packet = {
        "ids": [1, 5],
        "images": [5],
        "cameras": list("1234"),
        "names": list("abcd"),
        "buffers": arrays,
    }
    result = decode(packet, ids)
    assert result["image_rows"].tolist() == [1]
    assert result["lh_numeric_ok"].tolist() == [False, True]
    assert result["rh_numeric_ok"].all()
    assert "timestamps_ns" not in result and "lh_quality" not in result
    with pytest.raises(ValueError, match="frame IDs"):
        decode({**packet, "images": [4]}, ids)
    arrays["cam_extr"] = enc(np.tile(np.diag([-1.0, 1.0, 1.0, 1.0]), (4, 1, 1, 1)))
    with pytest.raises(ValueError, match="rotation"):
        decode(packet, ids)
