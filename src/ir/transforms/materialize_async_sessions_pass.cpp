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

#include <cstddef>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/async_completion.h"

namespace pypto::ir {
namespace {

bool IsRdma(const CallPtr& call) {
  return call && call->GetKwarg<int>("engine", 0) == static_cast<int>(CommEngine::kRDMA);
}

// Scratch is an ordinary planned UB allocation. Threading it through every
// request and completion keeps it live for the entire native session lifetime.
class SessionMaterializer : public IRMutator {
 public:
  explicit SessionMaterializer(const FunctionPtr& func)
      : definitions_(func->body_), incore_(IsInCoreType(func->func_type_)) {}

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& body) override {
    auto outer = std::move(sessions_);
    sessions_.clear();
    auto result = IRMutator::VisitControlFlowBody(body);
    sessions_ = std::move(outer);
    return result;
  }

 private:
  // A view or the destination alias of an earlier PUT still has the same
  // workspace. Resolve only proven storage aliases; different formal windows
  // remain distinct when their domain identity is unknown at compile time.
  VarPtr WindowRoot(const ExprPtr& expr) {
    auto var = AsVarLike(expr);
    if (!var) return nullptr;
    auto [entry, inserted] = roots_.emplace(var.get(), var);
    if (!inserted) return entry->second;
    auto value = definitions_.Resolve(var).value;
    ExprPtr source;
    if (auto field = As<TupleGetItemExpr>(value)) {
      auto producer = As<Call>(definitions_.Resolve(field->tuple_).value);
      if (producer) {
        auto aliases = TupleResultAliasOperands(producer);
        if (field->index_ >= 0 && static_cast<std::size_t>(field->index_) < aliases.size()) {
          source = aliases[field->index_];
        }
      }
    } else if (auto call = As<Call>(value)) {
      if (IsOp(call, "tensor.view")) {
        source = call->args_[0];
      } else if (auto alias = ResultAliasedArgIndex(call)) {
        source = call->args_[*alias];
      }
    } else if (AsVarLike(expr) != AsVarLike(definitions_.Resolve(var).identity)) {
      source = definitions_.Resolve(var).identity;
    }
    if (auto root = WindowRoot(source)) entry->second = root;
    return entry->second;
  }

  VarPtr MakeScratch(const Span& span, std::vector<StmtPtr>& prefix) {
    auto shape = std::make_shared<MakeTuple>(
        std::vector<ExprPtr>{std::make_shared<ConstInt>(1, DataType::INT64, span),
                             std::make_shared<ConstInt>(512, DataType::INT64, span)},
        span);
    auto create = OpRegistry::GetInstance().Create(
        "tile.create", {shape}, {{"dtype", DataType::UINT8}, {"target_memory", MemorySpace::Vec}}, span);
    auto var = std::make_shared<Var>("rdma_scratch", create->GetType(), span);
    prefix.push_back(std::make_shared<AssignStmt>(var, create, span));
    return var;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override {
    auto call = As<Call>(stmt->value_);
    const bool tensor = IsOp(call, "pld.tensor.put_async_event") || IsOp(call, "pld.tensor.get_async_event");
    const bool builder = IsOp(call, "pld.system.make_session");
    if (!IsRdma(call) || (!tensor && !builder)) return IRMutator::VisitStmt_(stmt);
    CHECK_SPAN(incore_, call->span_) << call->op_->name_ << " with RDMA requires InCore execution";
    if (builder && call->args_.size() == 2) {
      scratch_[stmt->var_.get()] = AsVarLike(call->args_[1]);
      return stmt;
    }
    std::vector<StmtPtr> prefix;
    auto args = call->args_;
    if (builder) {
      auto scratch = MakeScratch(call->span_, prefix);
      scratch_[stmt->var_.get()] = scratch;
      args.push_back(scratch);
    } else {
      const bool put = IsOp(call, "pld.tensor.put_async_event");
      const auto& remote = args[put ? 0 : 2];
      CHECK_SPAN(As<DistributedTensorType>(args[put ? 2 : 0]->GetType()), call->span_)
          << "RDMA requires both endpoints in the same registered DEVICE domain";
      // A cache entry is usable only within the current straight-line region.
      // Dynamic peer is deliberately absent from the key.
      const auto key = WindowRoot(remote).get();
      CHECK_SPAN(key, call->span_) << "RDMA endpoints must be materialized GM views";
      auto found = sessions_.find(key);
      VarPtr session;
      if (found != sessions_.end()) {
        session = found->second;
      } else {
        auto query = OpRegistry::GetInstance().Create("pld.system.get_comm_ctx", {remote}, {}, call->span_);
        auto ctx = std::make_shared<Var>("rdma_ctx", query->GetType(), call->span_);
        prefix.push_back(std::make_shared<AssignStmt>(ctx, query, call->span_));
        auto scratch = MakeScratch(call->span_, prefix);
        auto make =
            OpRegistry::GetInstance().Create("pld.system.make_session", {ctx, scratch},
                                             {{"engine", static_cast<int>(CommEngine::kRDMA)}}, call->span_);
        session = std::make_shared<Var>("rdma_session", make->GetType(), call->span_);
        prefix.push_back(std::make_shared<AssignStmt>(session, make, call->span_));
        scratch_[session.get()] = scratch;
        sessions_[key] = session;
      }
      producer_sessions_[stmt->var_.get()] = session;
      args.push_back(session);
      args.push_back(scratch_.at(session.get()));
      call = OpRegistry::GetInstance().Create(put ? "pld.tile.put_async" : "pld.tile.get_async", args, {},
                                              call->span_);
      prefix.push_back(std::make_shared<AssignStmt>(stmt->var_, call, stmt->span_, stmt->leading_comments_));
      return SeqStmts::Flatten(std::move(prefix), stmt->span_);
    }
    auto updated =
        std::make_shared<Call>(call->op_, args, call->kwargs_, call->attrs_, call->GetType(), call->span_);
    prefix.push_back(std::make_shared<AssignStmt>(stmt->var_, updated, stmt->span_, stmt->leading_comments_));
    return SeqStmts::Flatten(std::move(prefix), stmt->span_);
  }

  ExprPtr VisitExpr_(const CallPtr& call) override {
    if (IsRdma(call) && (IsOp(call, "pld.system.make_session") || IsOp(call, "pld.tensor.put_async_event") ||
                         IsOp(call, "pld.tensor.get_async_event"))) {
      CHECK_SPAN(incore_, call->span_) << call->op_->name_ << " with RDMA requires InCore execution";
    }
    if (IsOp(call, "pld.tile.put_async") || IsOp(call, "pld.tile.get_async")) {
      auto session = definitions_.Resolve(call->args_[3]);
      auto builder = As<Call>(session.value);
      if (!IsRdma(builder)) return call;
      CHECK_SPAN(incore_, call->span_) << "RDMA submissions require InCore execution";
      if (call->args_.size() == 5) return call;
      auto args = call->args_;
      args.push_back(scratch_.at(AsVarLike(session.identity).get()));
      return OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
    }
    if (IsOp(call, "pld.system.wait_event") || IsOp(call, "pld.system.defer_wait_event")) {
      auto producer = definitions_.EventProducer(call->args_[0]);
      auto found = producer_sessions_.find(AsVarLike(producer.identity).get());
      ExprPtr session;
      if (found != producer_sessions_.end()) {
        CHECK_SPAN(call->args_.size() == 1, call->span_)
            << "Tensor RDMA events require the event-only completion form";
        session = found->second;
      } else if (auto submit = As<Call>(producer.value);
                 (IsOp(submit, "pld.tile.put_async") || IsOp(submit, "pld.tile.get_async")) &&
                 submit->args_.size() >= 4) {
        session = submit->args_[3];
      }
      if (!session) return call;
      const auto resolved = definitions_.Resolve(session);
      if (found == producer_sessions_.end() && call->args_.size() >= 2) {
        CHECK_SPAN(definitions_.Resolve(call->args_[1]).identity == resolved.identity, call->span_)
            << "RDMA completion requires the same session that submitted the request";
      }
      auto identity = AsVarLike(resolved.identity);
      if (!identity) identity = AsVarLike(session);
      auto scratch = scratch_.find(identity.get());
      if (scratch == scratch_.end() || call->args_.size() == 3) return call;
      return OpRegistry::GetInstance().Create(call->op_->name_, {call->args_[0], session, scratch->second},
                                              {}, call->span_);
    }
    return IRMutator::VisitExpr_(call);
  }

  template <typename T>
  StmtPtr Region(const T& stmt) {
    auto outer = std::move(sessions_);
    sessions_.clear();
    auto result = IRMutator::VisitStmt_(stmt);
    sessions_ = std::move(outer);
    return result;
  }
  StmtPtr VisitStmt_(const IfStmtPtr& stmt) override { return Region(stmt); }
  StmtPtr VisitStmt_(const ForStmtPtr& stmt) override { return Region(stmt); }
  StmtPtr VisitStmt_(const WhileStmtPtr& stmt) override { return Region(stmt); }
  AsyncHandleDefinitions definitions_;
  bool incore_;
  std::map<const Var*, VarPtr> sessions_, scratch_, producer_sessions_, roots_;
};
}  // namespace

FunctionPtr MaterializeAsyncSessions(const FunctionPtr& func) {
  if (!func || !func->body_) return func;
  auto body = SessionMaterializer(func).VisitStmt(func->body_);
  if (body == func->body_) return func;
  auto result = MutableCopy(func);
  result->body_ = body;
  return result;
}
}  // namespace pypto::ir
