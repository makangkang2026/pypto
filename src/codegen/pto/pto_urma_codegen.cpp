/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/ascend/ascend_urma_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::codegen {
namespace {

constexpr char kSessionRef[] = R"(!emitc.opaque<"pto::comm::AsyncSession&">)";

}  // namespace

void PTOCodegen::EmitUrmaMakeSession(const ir::CallPtr& op) {
  if (op->GetKwarg<int>("engine", 0) == static_cast<int>(ir::CommEngine::kRDMA)) {
    EmitRdmaMakeSession(op);
    return;
  }
  CHECK_SPAN(backend_->GetExtension<backend::AscendUrmaSpec>() != nullptr, op->span_)
      << "pld.system.make_session requires the A5 backend";
  const auto workspace = NewTemp();
  const std::string signature = "(!pto.ptr<i64>) -> !pto.ptr<i8, gm>";
  urma_adapter_signatures_["pypto_urma_workspace"] = signature;
  Emit(workspace + " = func.call @pypto_urma_workspace(" + GetExprAsCode(op->args_[0]) + ") : " + signature);
  const auto session = GetCurrentResultVar() ? GetCurrentResultTarget() : NewTemp();
  const auto ok = NewTemp();
  Emit(session + ", " + ok + " = pto.comm.build_urma_session workspace(" + workspace +
       " : !pto.ptr<i8, gm>) -> !pto.async_session<urma>, i1");
  urma_adapter_signatures_["pypto_urma_check_status"] = "(!pto.ptr<i64>, i1)";
  Emit("func.call @pypto_urma_check_status(" + GetDeferredCompletionRawArgsSSA() + ", " + ok +
       ") : (!pto.ptr<i64>, i1) -> ()");
  SetCurrentExprValue(session);
}

// Shared by both directions. pld.tile.get_async and pld.tile.put_async have the
// same op shape - result arity 2, tuple element 0 aliasing args_[0] and element 1
// carrying the event and session at args_[3]. The remote endpoint supplies
// the CommContext, and each direction names its own adapter.
void PTOCodegen::EmitUrmaTileTransfer(const ir::CallPtr& op, bool is_put) {
  if (op->args_.size() == 5) {
    EmitRdmaTransfer(op);
    return;
  }
  const auto dst = ir::AsVarLike(op->args_[0]);
  const auto src = ir::AsVarLike(op->args_[2]);
  const auto* kind = is_put ? "Gather PUT" : "Scatter GET";
  const auto* op_name = is_put ? "pld.tile.put_async" : "pld.tile.get_async";
  const auto* urma = backend_->GetExtension<backend::AscendUrmaSpec>();
  CHECK_SPAN(urma, op->span_) << op_name << " requires the A5 backend";
  INTERNAL_CHECK_SPAN(dst && src, op->span_)
      << "Internal error: " << kind << " endpoints must be materialized tensor variables";
  // The first tuple element borrows the submitted destination's view and storage.
  // The result var must be bound: an unbound transfer lowers to an EvalStmt, where
  // GetCurrentResultVar() is null, and a null key here is matched by any later
  // TupleGetItemExpr over a non-Var tuple, silently rebinding that result to this
  // destination.
  const auto result = GetCurrentResultVar();
  INTERNAL_CHECK_SPAN(result, op->span_)
      << "Internal error: " << kind << " must bind its result tuple before the destination alias is recorded";
  fs_.urma_transfer_destinations[result.get()] = dst;
  const auto type = ir::AsTensorTypeLike(dst->GetType());
  const auto bits = type->dtype_.GetBit();
  CHECK_SPAN(bits >= 8 && bits % 8 == 0, op->span_) << op_name << " requires byte-sized elements";
  constexpr int64_t kMaxBytes = int64_t{256} << 20;
  int64_t fixed_bytes = static_cast<int64_t>(bits / 8);
  std::vector<ir::ExprPtr> dynamic_dims;
  for (const auto& dim : type->shape_) {
    if (auto extent = ir::As<ir::ConstInt>(dim)) {
      CHECK_SPAN(extent->value_ > 0 && extent->value_ <= kMaxBytes / fixed_bytes, op->span_)
          << "URMA " << kind << " requires 1 byte through 256 MiB per request";
      fixed_bytes *= extent->value_;
    } else {
      dynamic_dims.push_back(dim);
    }
  }
  std::string bytes = GetOrEmitConstant(fixed_bytes, DataType::INT64);
  for (const auto& dim : dynamic_dims) {
    auto extent = EmitCastToI64(dim, GetExprAsCode(dim));
    auto product = NewTemp();
    if (is_put) {
      // Gather PUT validates fixed extents at compile time and forwards dynamic
      // sizes to Simpler, which owns the runtime request-capacity contract.
      Emit(product + " = arith.muli " + bytes + ", " + extent + " : i64");
    } else {
      // Scatter GET retains its saturating length so its adapter can report an
      // oversized dynamic request without allowing the byte count to wrap.
      auto limit = GetOrEmitConstant(kMaxBytes + 1, DataType::INT64);
      auto factor = NewTemp(), partial = NewTemp();
      Emit(factor + " = arith.minui " + extent + ", " + limit + " : i64");
      Emit(partial + " = arith.minui " + bytes + ", " + limit + " : i64");
      Emit(product + " = arith.muli " + partial + ", " + factor + " : i64");
    }
    bytes = product;
  }

  const auto peer = EmitCastToI64(op->args_[1], GetExprAsCode(op->args_[1]));
  const auto element = GetTypeString(type->dtype_);
  const std::string ptr = "!pto.ptr<" + element + ">";
  const auto suffix = element.rfind("!pto.", 0) == 0 ? element.substr(5) : element;
  const auto* adapter = is_put ? "pypto_urma_gather_put_" : "pypto_urma_scatter_get_";
  const auto name = adapter + suffix;
  const auto signature = std::string("(!pto.ptr<i64>, !pto.ptr<i64>, ") + kSessionRef + ", !pto.ptr<ui8>, " +
                         ptr + ", " + ptr + ", i64, i64)";
  urma_adapter_signatures_[name] = signature;
  const auto& params = fs_.current_function->params_;
  const auto scratch = std::find_if(params.begin(), params.end(), [](const auto& param) {
    return param->name_hint_ == backend::kUrmaScatterScratchParam;
  });
  // InjectGMPipeBuffer establishes both of these, not the user, so a failure here
  // is a compiler bug rather than bad input - notably a third transfer op left out
  // of that pass's matches lambda.
  INTERNAL_CHECK_SPAN(scratch != params.end(), op->span_)
      << "Internal error: URMA " << kind << " requires materialized GM descriptor scratch";
  const auto buffer = ir::AsTensorTypeLike((*scratch)->GetType());
  const auto extent =
      buffer && buffer->shape_.size() == 1 ? ir::As<ir::ConstInt>(buffer->shape_[0]) : nullptr;
  INTERNAL_CHECK_SPAN(
      extent && buffer->dtype_ == DataType::UINT8 && extent->value_ >= urma->scatter_scratch_bytes, op->span_)
      << "Internal error: URMA descriptor scratch must cover every physical sender";
  // PUT writes into the remote window through dst; GET reads the remote window
  // through src. Use the CommContext of the remote window.
  const auto* remote = is_put ? dst.get() : src.get();
  const auto comm_ctx = GetCommCtxSSAFor(remote);
  // Interpolating an empty context would emit a call with a missing operand and
  // fail downstream in PTOAS as an unrelated parse error.
  INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
      << "Internal error: " << kind << " has no CommContext bound to its window endpoint";
  const auto session = GetExprAsCode(op->args_[3]);
  // PTOAS lowers a native session in an external function signature by value.
  // Bind a C++ reference so the adapter shares the builder's mutable session.
  const auto session_ref = NewTemp();
  Emit(session_ref + " = builtin.unrealized_conversion_cast " + session + " : !pto.async_session<urma> to " +
       kSessionRef);
  Emit("func.call @" + name + "(" + GetDeferredCompletionRawArgsSSA() + ", " + comm_ctx + ", " + session_ref +
       ", " + GetTensorBasePtr(*scratch) + ", " + GetTensorBasePtr(dst) + ", " + GetTensorBasePtr(src) +
       ", " + bytes + ", " + peer + ") : " + signature + " -> ()");
}

void PTOCodegen::EmitUrmaScatterGet(const ir::CallPtr& op) { EmitUrmaTileTransfer(op, /*is_put=*/false); }

void PTOCodegen::EmitUrmaGatherPut(const ir::CallPtr& op) { EmitUrmaTileTransfer(op, /*is_put=*/true); }
namespace {
constexpr char kRdmaSession[] = R"(!emitc.opaque<"simpler::rdma::Session">)";
constexpr char kRdmaSessionRef[] = R"(!emitc.opaque<"simpler::rdma::Session&">)";
constexpr char kRdmaEvent[] = R"(!emitc.opaque<"simpler::rdma::Event">)";
constexpr char kRdmaEventRef[] = R"(!emitc.opaque<"simpler::rdma::Event&">)";
constexpr char kRdmaTask[] = R"(!emitc.opaque<"simpler::rdma::TaskEvents">)";
constexpr char kRdmaTaskRef[] = R"(!emitc.opaque<"simpler::rdma::TaskEvents&">)";
}  // namespace

void PTOCodegen::EmitRdmaMakeSession(const ir::CallPtr& op) {
  CHECK_SPAN(backend_->RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch == "a2a3",
             op->span_)
      << "RDMA event/session requires the A3 backend";
  INTERNAL_CHECK_SPAN(op->args_.size() == 2, op->span_) << "RDMA session requires planned UB scratch";
  if (fs_.rdma_task_state.empty()) {
    auto state = NewTemp();
    fs_.rdma_task_state = NewTemp();
    const auto sig = std::string("(!pto.ptr<i64>) -> ") + kRdmaTask;
    urma_adapter_signatures_["pypto_rdma_task_events"] = sig;
    const auto initial = NewTemp();
    fs_.constants_section << fs_.constants_indent << state
                          << R"( = "emitc.variable"() {value = #emitc.opaque<"">} : () -> )" << kRdmaTask
                          << "\n";
    fs_.constants_section << fs_.constants_indent << initial << " = func.call @pypto_rdma_task_events("
                          << GetDeferredCompletionRawArgsSSA() << ") : " << sig << "\n";
    fs_.constants_section << fs_.constants_indent << "\"emitc.assign\"(" << state << ", " << initial
                          << ") : (" << kRdmaTask << ", " << kRdmaTask << ") -> ()\n";
    fs_.constants_section << fs_.constants_indent << fs_.rdma_task_state
                          << " = builtin.unrealized_conversion_cast " << state << " : " << kRdmaTask << " to "
                          << kRdmaTaskRef << "\n";
  }
  const auto scratch = GetExprAsCode(op->args_[1]);
  const auto tile = ir::As<ir::TileType>(op->args_[1]->GetType());
  const auto type = GetTileBufTypeStringFromTileType(tile);
  const auto signature =
      std::string("(") + kRdmaTaskRef + ", !pto.ptr<i64>, " + type + ") -> " + kRdmaSession;
  urma_adapter_signatures_["pypto_rdma_make_session"] = signature;
  auto session = GetCurrentResultTarget();
  auto initial = NewTemp();
  Emit(session + R"( = "emitc.variable"() {value = #emitc.opaque<"">} : () -> )" + kRdmaSession);
  // External native helpers use numbered S/MTE events internally. Drain the
  // caller's pipelines before entering that synchronous control protocol.
  Emit("pto.barrier <PIPE_ALL>");
  Emit(initial + " = func.call @pypto_rdma_make_session(" + fs_.rdma_task_state + ", " +
       GetExprAsCode(op->args_[0]) + ", " + scratch + ") : " + signature);
  Emit("\"emitc.assign\"(" + session + ", " + initial + ") : (" + kRdmaSession + ", " + kRdmaSession +
       ") -> ()");
  SetCurrentExprValue(session);
}

void PTOCodegen::EmitRdmaTransfer(const ir::CallPtr& op) {
  INTERNAL_CHECK_SPAN(op->args_.size() == 5, op->span_) << "RDMA requires a materialized session and scratch";
  const auto dst = ir::AsVarLike(op->args_[0]), src = ir::AsVarLike(op->args_[2]);
  CHECK_SPAN(dst && src, op->span_) << "RDMA endpoints must be materialized GM views";
  const auto type = ir::AsTensorTypeLike(dst->GetType());
  CHECK_SPAN(
      ir::As<ir::DistributedTensorType>(dst->GetType()) && ir::As<ir::DistributedTensorType>(src->GetType()),
      op->span_)
      << "RDMA requires two registered DistributedTensor endpoints";
  CHECK_SPAN(type->dtype_.GetBit() >= 8 && type->dtype_.GetBit() % 8 == 0, op->span_)
      << "RDMA requires byte-addressable elements";
  int64_t static_bytes = static_cast<int64_t>(type->dtype_.GetByte());
  bool fully_static = true;
  for (const auto& dim : type->shape_) {
    const auto extent = ir::As<ir::ConstInt>(dim);
    if (!extent) {
      fully_static = false;
      continue;
    }
    CHECK_SPAN(extent->value_ > 0 && extent->value_ <= INT32_MAX / static_bytes, op->span_)
        << "RDMA request must have a positive byte count no greater than INT32_MAX";
    static_bytes *= extent->value_;
  }
  CHECK_SPAN(!fully_static || static_bytes % 64 == 0, op->span_)
      << "RDMA request byte count must be 64-byte aligned";
  CHECK_SPAN(!GetCommCtxSSAFor(dst.get()).empty() && !GetCommCtxSSAFor(src.get()).empty(), op->span_)
      << "RDMA endpoints require registered communication contexts";
  auto bytes = GetOrEmitConstant(static_cast<int64_t>(type->dtype_.GetByte()), DataType::INT64);
  for (const auto& dim : type->shape_) {
    auto extent = EmitCastToI64(dim, GetExprAsCode(dim));
    auto limit = GetOrEmitConstant(int64_t{INT32_MAX} + 1, DataType::INT64);
    auto bounded = NewTemp(), partial = NewTemp(), product = NewTemp();
    Emit(bounded + " = arith.minui " + extent + ", " + limit + " : i64");
    Emit(partial + " = arith.minui " + bytes + ", " + limit + " : i64");
    Emit(product + " = arith.muli " + partial + ", " + bounded + " : i64");
    bytes = product;
  }
  auto session_ref = NewTemp();
  Emit(session_ref + " = builtin.unrealized_conversion_cast " + GetExprAsCode(op->args_[3]) + " : " +
       kRdmaSession + " to " + kRdmaSessionRef);
  const auto scratch_type = GetTileBufTypeStringFromTileType(ir::As<ir::TileType>(op->args_[4]->GetType()));
  const auto element = GetTypeString(type->dtype_);
  CHECK_SPAN(element.rfind("!pto.", 0) != 0 && element != "i1", op->span_)
      << "RDMA requires byte-addressable elements";
  const std::string ptr = "!pto.ptr<" + element + ">";
  const auto name =
      std::string("pypto_rdma_") + (ir::IsOp(op, "pld.tile.put_async") ? "put_" : "get_") + element;
  const auto signature = std::string("(") + kRdmaSessionRef + ", " + scratch_type +
                         ", !pto.ptr<i64>, !pto.ptr<i64>, " + ptr + ", " + ptr + ", i64, i64) -> " +
                         kRdmaEvent;
  urma_adapter_signatures_[name] = signature;
  auto event = NewTemp();
  auto initial = NewTemp();
  Emit(event + R"( = "emitc.variable"() {value = #emitc.opaque<"">} : () -> )" + kRdmaEvent);
  Emit("pto.barrier <PIPE_ALL>");
  const auto local_ctx = GetCommCtxSSAFor(ir::IsOp(op, "pld.tile.put_async") ? src.get() : dst.get());
  const auto remote_ctx = GetCommCtxSSAFor(ir::IsOp(op, "pld.tile.put_async") ? dst.get() : src.get());
  Emit(initial + " = func.call @" + name + "(" + session_ref + ", " + GetExprAsCode(op->args_[4]) + ", " +
       local_ctx + ", " + remote_ctx + ", " + GetTensorBasePtr(dst) + ", " + GetTensorBasePtr(src) + ", " +
       bytes + ", " + EmitCastToI64(op->args_[1], GetExprAsCode(op->args_[1])) + ") : " + signature);
  Emit("\"emitc.assign\"(" + event + ", " + initial + ") : (" + kRdmaEvent + ", " + kRdmaEvent + ") -> ()");
  fs_.urma_transfer_destinations[GetCurrentResultVar().get()] = dst;
  fs_.rdma_events[GetCurrentResultVar().get()] = event;
}

void PTOCodegen::EmitRdmaCompletion(const ir::CallPtr& op) {
  if (op->args_.size() != 3) {
    CHECK_SPAN(!ir::IsOp(op, "pld.system.wait_event"), op->span_)
        << "wait_event requires a supported materialized native session";
    return;
  }
  auto event = NewTemp(), session = NewTemp();
  Emit(event + " = builtin.unrealized_conversion_cast " + GetExprAsCode(op->args_[0]) + " : " + kRdmaEvent +
       " to " + kRdmaEventRef);
  Emit(session + " = builtin.unrealized_conversion_cast " + GetExprAsCode(op->args_[1]) + " : " +
       kRdmaSession + " to " + kRdmaSessionRef);
  const auto scratch_type = GetTileBufTypeStringFromTileType(ir::As<ir::TileType>(op->args_[2]->GetType()));
  const bool wait = ir::IsOp(op, "pld.system.wait_event");
  const auto name = wait ? "pypto_rdma_wait" : "pypto_rdma_defer";
  const auto signature =
      std::string("(") + kRdmaEventRef + ", " + kRdmaSessionRef + ", " + scratch_type + ")";
  urma_adapter_signatures_[name] = signature + (wait ? " -> i1" : "");
  const auto result = wait ? (GetCurrentResultVar() ? GetCurrentResultTarget() : NewTemp()) : "";
  Emit("pto.barrier <PIPE_ALL>");
  Emit((wait ? result + " = " : "") + "func.call @" + name + "(" + event + ", " + session + ", " +
       GetExprAsCode(op->args_[2]) + ") : " + signature + (wait ? " -> i1" : " -> ()"));
  if (wait) SetCurrentExprValue(result);
}
}  // namespace pypto::codegen
