# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 native RDMA session/event adapter emitted into the business AIV kernel."""

from pypto import pypto_core as core
from pypto._rdma_event import RDMA_EVENT_ABI
from pypto.pypto_core import ir


def uses_rdma(func: ir.Function) -> bool:
    """Recognize the engine constructor, including kernels without submissions."""

    class Finder(ir.IRVisitor):
        found = False

        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == ir.get_op("pld.system.make_session").name:
                self.found |= op.kwargs.get("engine", 0) == int(ir.CommEngine.RDMA)
            super().visit_call(op)

    finder = Finder()
    finder.visit_stmt(func.body)
    return finder.found


_COMMON = r"""
#include "backend/rdma/rdma_event_kernel.h"
static_assert(simpler::rdma::kEventAdapterAbi == __PYPTO_RDMA_EVENT_ABI__,
              "RDMA session/event helper ABI mismatch");
using PyptoRdmaScratch = pto::Tile<pto::TileType::Vec, uint8_t, 1, 512, pto::BLayout::RowMajor, -1, -1>;
extern "C" {
static __aicore__ simpler::rdma::TaskEvents pypto_rdma_task_events(__gm__ int64_t* args) {
  return simpler::rdma::task_events(args);
}
static __aicore__ simpler::rdma::Session pypto_rdma_make_session(
    simpler::rdma::TaskEvents& task, __gm__ int64_t* context, PyptoRdmaScratch scratch) {
  return simpler::rdma::make_session(task, context, scratch);
}
static __aicore__ bool pypto_rdma_wait(
    simpler::rdma::Event& event, simpler::rdma::Session& session, PyptoRdmaScratch scratch) {
  return simpler::rdma::wait(event, session);
}
static __aicore__ void pypto_rdma_defer(
    simpler::rdma::Event& event, simpler::rdma::Session& session, PyptoRdmaScratch scratch) {
  simpler::rdma::defer(event, session);
}
}
"""


def generate_rdma_adapter(*functions: ir.Function) -> str:
    """Render only dtype/direction adapters present in materialized RDMA kernels."""
    pairs: set[tuple[bool, core.DataType]] = set()

    class Finder(ir.IRVisitor):
        def visit_call(self, op: ir.Call) -> None:
            for name, put in (("pld.tile.put_async", True), ("pld.tile.get_async", False)):
                if op.op.name == ir.get_op(name).name and len(op.args) == 5:
                    tensor_type = op.args[0].type
                    assert isinstance(tensor_type, (ir.TensorType, ir.DistributedTensorType))
                    pairs.add((put, tensor_type.dtype))
            super().visit_call(op)

    for func in functions:
        Finder().visit_stmt(func.body)
    parts = [_COMMON.replace("__PYPTO_RDMA_EVENT_ABI__", str(RDMA_EVENT_ABI))]
    for put, dtype in sorted(pairs, key=lambda pair: (pair[0], str(pair[1]))):
        suffix = core.codegen.data_type_to_mlir(dtype)
        cpp = dtype.to_c_type_string()
        direction = "put" if put else "get"
        parts.append(f"""extern "C" {{
static __aicore__ simpler::rdma::Event pypto_rdma_{direction}_{suffix}(
    simpler::rdma::Session& session, PyptoRdmaScratch scratch,
    __gm__ int64_t* local_context, __gm__ int64_t* remote_context,
    __gm__ {cpp}* dst, __gm__ {cpp}* src, int64_t bytes, int64_t peer) {{
  return simpler::rdma::submit<{str(put).lower()}>(
      session, scratch, local_context, remote_context, dst, src, bytes, peer);
}}
}}""")
    return "\n".join(parts)
