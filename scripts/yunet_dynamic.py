"""Makes YuNet's input size symbolic so ONNX Runtime accepts any (32-aligned) frame size.

The intermediate shape annotations from the 640x640 export are dropped too: CoreML trusts them
and fails on any other size.

Usage: uvx --with onnx python scripts/yunet_dynamic.py models/yunet_2023mar.onnx models/yunet_2023mar_dynamic.onnx
"""

import sys

import onnx


def main() -> None:
    model = onnx.load(sys.argv[1])
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].dim_param = "anchors"
    del model.graph.value_info[:]
    onnx.save(model, sys.argv[2])


if __name__ == "__main__":
    main()
