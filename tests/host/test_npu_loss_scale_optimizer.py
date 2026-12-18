# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MOD_PATH = (
    ROOT / "tf_adapter/python/npu_bridge/estimator/npu/npu_loss_scale_optimizer.py"
)


class _DummyOpt:
    def __init__(self):
        self.received = []

    def apply_gradients(self, grads_and_vars, global_step=None, name=None):
        self.received.append(list(grads_and_vars))
        return "applied"


class _DummyLossScaleManager:
    def get_loss_scale(self):
        return 1.0

    def update_loss_scale(self, _finite_grads):
        return "updated_scale"


class _DummyBaseLossScaleOptimizer:
    def __init__(self, opt, loss_scale_manager):
        self._opt = opt
        self._loss_scale_manager = loss_scale_manager

    def apply_gradients(self, grads_and_vars, global_step=None, name=None):
        # Mirror TensorFlow 1.15 LossScaleOptimizer double traversal of grads_and_vars.
        _first_pass = [g for g, _ in grads_and_vars if g is not None]
        return self._opt.apply_gradients(
            grads_and_vars, global_step=global_step, name=name
        )


def _load_npu_loss_scale_optimizer(monkeypatch, inf_nan_enabled):
    def _pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

    tf_mod = _pkg("tensorflow")
    tf_mod.bool = bool
    tf_mod.float32 = float
    tf_mod.constant = lambda v, dtype=None: v
    tf_mod.name_scope = lambda _name: contextlib.nullcontext()
    tf_mod.equal = lambda _a, _b: True
    tf_mod.get_default_graph = lambda: types.SimpleNamespace(
        control_dependencies=lambda _deps: contextlib.nullcontext()
    )

    cf_ops = types.ModuleType("tensorflow.python.ops.control_flow_ops")
    cf_ops.cond = lambda _pred, true_fn, _false_fn: true_fn()
    cf_ops.group = lambda *args: args

    gen_cf_ops = types.ModuleType("tensorflow.python.ops.gen_control_flow_ops")
    gen_cf_ops.no_op = lambda: "no_op"

    math_ops = types.ModuleType("tensorflow.python.ops.math_ops")
    math_ops.reduce_all = lambda _x, name=None: True

    lso_mod = types.ModuleType(
        "tensorflow.contrib.mixed_precision.python.loss_scale_optimizer"
    )
    lso_mod.LossScaleOptimizer = _DummyBaseLossScaleOptimizer

    hccl_ops = types.ModuleType("npu_bridge.hccl.hccl_ops")
    hccl_ops.allreduce = lambda x, *_a, **_kw: x[0]

    lsm_mod = types.ModuleType("npu_bridge.estimator.npu.npu_loss_scale_manager")

    class FixedLossScaleManager:
        def get_enable_overflow_check(self):
            return False

    lsm_mod.FixedLossScaleManager = FixedLossScaleManager

    helper_mod = types.ModuleType("npu_bridge.helper.helper")
    helper_mod.get_gen_ops = lambda: types.SimpleNamespace(
        npu_get_float_status_v2=lambda: 0,
        npu_clear_float_status_v2=lambda: 0,
    )

    plugin_mod = types.ModuleType("npu_bridge.estimator.npu.npu_plugin")
    plugin_mod.is_inf_nan_enabled = lambda: inf_nan_enabled

    stubs = {
        "tensorflow": tf_mod,
        "tensorflow.python": _pkg("tensorflow.python"),
        "tensorflow.python.ops": _pkg("tensorflow.python.ops"),
        "tensorflow.python.ops.control_flow_ops": cf_ops,
        "tensorflow.python.ops.gen_control_flow_ops": gen_cf_ops,
        "tensorflow.python.ops.math_ops": math_ops,
        "tensorflow.contrib": _pkg("tensorflow.contrib"),
        "tensorflow.contrib.mixed_precision": _pkg(
            "tensorflow.contrib.mixed_precision"
        ),
        "tensorflow.contrib.mixed_precision.python": _pkg(
            "tensorflow.contrib.mixed_precision.python"
        ),
        "tensorflow.contrib.mixed_precision.python.loss_scale_optimizer": lso_mod,
        "npu_bridge": _pkg("npu_bridge"),
        "npu_bridge.hccl": _pkg("npu_bridge.hccl"),
        "npu_bridge.hccl.hccl_ops": hccl_ops,
        "npu_bridge.estimator": _pkg("npu_bridge.estimator"),
        "npu_bridge.estimator.npu": _pkg("npu_bridge.estimator.npu"),
        "npu_bridge.estimator.npu.npu_loss_scale_manager": lsm_mod,
        "npu_bridge.helper": _pkg("npu_bridge.helper"),
        "npu_bridge.helper.helper": helper_mod,
        "npu_bridge.estimator.npu.npu_plugin": plugin_mod,
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location(
        "test_target_npu_loss_scale_optimizer", MOD_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NPULossScaleOptimizer


@pytest.mark.parametrize("inf_nan_enabled", [False, True])
def test_apply_gradients_materializes_zip_and_sets_opt_name(
    monkeypatch, inf_nan_enabled
):
    opt_cls = _load_npu_loss_scale_optimizer(monkeypatch, inf_nan_enabled)
    inner = _DummyOpt()
    lso = opt_cls(inner, _DummyLossScaleManager())
    assert lso._name == "NPULossScaleOptimizer_DummyOpt"

    grads = ["g1", "g2"]
    vars_ = ["v1", "v2"]
    lso.apply_gradients(zip(grads, vars_))
    assert inner.received == [[("g1", "v1"), ("g2", "v2")]]
