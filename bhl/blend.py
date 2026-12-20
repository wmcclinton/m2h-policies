#!/usr/bin/env python3
"""Average the weights of policies that were trained from one another (same network, same inputs).

    python bhl/blend.py --out policies/robust_blend/policy.onnx policies/robust_filter/policy.onnx policies/robust_calm/policy.onnx
"""
import argparse

import numpy as np
import onnx
from onnx import numpy_helper as nh

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("policies", nargs="+"); p.add_argument("--out", required=True); a = p.parse_args()
models = [onnx.load(f) for f in a.policies]; weights = [{i.name: nh.to_array(i) for i in m.graph.initializer} for m in models]
for i in models[0].graph.initializer: i.CopyFrom(nh.from_array(np.mean([w[i.name] for w in weights], 0).astype(np.float32), i.name))
onnx.checker.check_model(models[0]); onnx.save(models[0], a.out)
