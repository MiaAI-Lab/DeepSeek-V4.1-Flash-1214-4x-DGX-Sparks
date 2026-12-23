// Run-time refusal edits in the model (docs/refusal-edits.md): the variants' tables on this rank, each step's and
// each prefill call's rows, and the debug check (DSGB10_EDIT_CHECK=1). The kernels are kernels/edit.cu; the hooks
// are one line each where wo_b's and the shared expert's outputs are made (model.cu, prefill.cu, kernels/prefill.cu).
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "model/impl.h"

namespace model {

using namespace detail;
static_assert(dsk::kEditMaxSess == ops::kMaxSess && dsk::kEditSlots == ops::kOutSlots && dsk::kEditVars > kVars - 1,
              "kernels/edit.h's bounds");

void Model::Impl::load_edits(const std::string* paths) {
  if (!bound) die("edits: load_edits before bind");
  for (int v = 1; v < kVars; ++v) {
    if (paths[v].empty()) continue;
    ed.file[v] = read_edit_file(paths[v]);
    ed.loaded |= 1u << v;
  }
  ed.digest = 0;
  if (!edits_any()) return;
  static const char tag[] = "dsgb10 edits v1";
  uint64_t h = edit_fnv(tag, sizeof tag - 1);
  auto up = [&](const float* src, size_t n) {
    float* d = dalloc<float>(n);
    CUDA_CHECK(cudaMemcpy(d, src, n * 4, cudaMemcpyHostToDevice));
    ed.bufs.push_back(d);
    return d;
  };
  std::vector<uint8_t> w2((size_t)kDim * kInterTile), s2((size_t)kDim / 32 * (kInterTile / 32));
  for (int v = 1; v < kVars; ++v) {
    if (!(ed.loaded >> v & 1)) continue;
    const EditFile& f = ed.file[v];
    h = edit_fnv(&v, sizeof v, h);
    h = edit_fnv(&f.digest, sizeof f.digest, h);
    int n_attn = 0, n_sh = 0;
    if (f.kind == EditFile::kProj) {
      const float* dQ = up(f.Q.data(), f.Q.size());
      std::vector<float> P((size_t)kInterTile * f.k);
      for (int L = 0; L < kLayers; ++L) {
        for (int site = 0; site < 2; ++site) {
          if (!f.edits(L, site)) continue;
          dsk::EditSite& e = site ? ed.shexp[L] : ed.attn[L];
          e.kind[v] = dsk::kEditProj, e.k[v] = (int)f.k, e.s[v] = f.scale[(size_t)L * 2 + site], e.Q[v] = dQ;
          e.mask |= 1u << v;
          if (site) {  // this rank's W2^T Q, from the weights the kernels read
            const dsk::MoeWeights& m = lw[L].moe;
            CUDA_CHECK(cudaMemcpy(w2.data(), m.sh_w2, w2.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s2.data(), m.sh_s2, s2.size(), cudaMemcpyDeviceToHost));
            shared_w2_proj(w2.data(), s2.data(), f.Q.data(), (int)f.k, P.data());
            e.P[v] = up(P.data(), P.size());
          }
          ++(site ? n_sh : n_attn);
        }
      }
    } else {
      const float* dU = up(f.U.data(), f.U.size());
      const float* dV = up(f.V.data(), f.V.size());
      for (int L = 0; L < kLayers; ++L) {
        if (!f.edits(L, 0)) continue;
        dsk::EditSite& e = ed.attn[L];
        e.kind[v] = dsk::kEditRank1, e.k[v] = 1, e.s[v] = f.sigma[L];
        e.Q[v] = dU + (size_t)L * kDim, e.V[v] = dV + (size_t)L * f.in_dim;
        e.mask |= 1u << v;
        ++n_attn;
      }
    }
    for (int L = opt.first_layer; L < opt.n_layers; ++L) ed.sites[v] += f.edits(L, 0) + f.edits(L, 1);
    if (rank == 0)
      std::printf("edits: variant %s from %s: %s, %d wo_b and %d shared-expert sites, digest %016llx\n", variant_name(v),
                  f.path.c_str(), f.kind == EditFile::kProj ? "projection" : "rank-1", n_attn, n_sh,
                  (unsigned long long)f.digest);
  }
  ed.digest = h;
  const char* c = getenv("DSGB10_EDIT_CHECK");
  ed.check = c && atoi(c) != 0;
  if (ed.check) {
    ed.cnt = dalloc<uint32_t>((size_t)ops::kOutSlots * kMaxRows);
    ed.exp = dalloc<int32_t>((size_t)ops::kOutSlots * kMaxRows);
    ed.pf_cnt = dalloc<uint32_t>((size_t)kLayers * 2);
    if (ed.loaded >> kVarAblit & 1) {  // the shared expert's decode correction: its activations' values too
      ed.chk_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts));
      ed.chk = dalloc<uint32_t>((size_t)ops::kOutSlots * dsk::kEditHOut);
      ed.chk_h = halloc<uint32_t>((size_t)ops::kOutSlots * dsk::kEditHOut);
      CUDA_CHECK(cudaMemset(ed.chk, 0, (size_t)ops::kOutSlots * dsk::kEditHOut * 4));
    }
    ed.cnt_h = halloc<uint32_t>((size_t)ops::kOutSlots * kMaxRows);
    ed.exp_h = halloc<int32_t>((size_t)ops::kOutSlots * kMaxRows);
    for (auto& e : ed.ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaMemset(ed.exp, 0xff, (size_t)ops::kOutSlots * kMaxRows * 4));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank == 0) std::printf("edits: DSGB10_EDIT_CHECK=1: every step's and prefill chunk's corrections are counted\n");
  }
}

void Model::Impl::fill_edits(ops::StepIn& in, const int* sess_slot, int nsess) {
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const int s = sess_slot ? sess_slot[std::min(k, nsess - 1)] : cur_slot;
    in.edit_var[k] = s >= 0 && s < kMaxSlots ? slot_edit[s] : 0;
  }
}

dsk::EditRows Model::Impl::edit_step_rows(int row0) const {
  dsk::EditRows r;
  r.sess_var = in_d->edit_var, r.sess = in_d->sess, r.nrows = &in_d->rows, r.row0 = row0;
  if (ed.check) r.count = ed.cnt, r.step = &in_d->step;
  return r;
}

void Model::Impl::edit_attn_step(int L, int R) {
  const dsk::EditSite& e = ed.attn[L];
  if (!e.mask) return;
  // this rank's wo_b partial [R][kDim] from its input slice: columns [rank * kOPart, +kOPart), in oq / os
  dsk::edit_rows_bf16(part, kDim, R, e, edit_step_rows(), true, oq, os, kOPart, rank * kOPart, st);
}

void Model::Impl::edit_shared_step(int L, int r0, int m, const dsk::SharedH& h) {
  const dsk::EditSite& e = ed.shexp[L];
  if (!e.mask) return;
  dsk::edit_shared_h(ymoe + (size_t)r0 * kDim, m, h, e, edit_step_rows(r0), st);
  if (ed.chk)  // debug: h against the same activations from the prefill GEMM, every row (stock rows too)
    dsk::moe_shared_h_check(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, kExperts, lw[L].moe, ed.chk_ws, h,
                            edit_step_rows(r0), ed.chk, st);
}

const dsk::EditHook* Model::Impl::edit_shared_hook(int L, bool step) {
  static thread_local dsk::EditHook hook;
  const dsk::EditSite& e = ed.shexp[L];
  if (step) {
    if (!e.mask) return nullptr;
    hook.site = e, hook.rows = edit_step_rows();
    return &hook;
  }
  ed.pf_ffn[L] = true;  // the call runs layer L's MoE: the debug check expects its correction
  if (!pf_var || e.kind[pf_var] != dsk::kEditProj) return nullptr;
  hook.site = e;
  hook.site.site_count = ed.check ? ed.pf_cnt + (size_t)L * 2 + 1 : nullptr;
  hook.rows = dsk::EditRows{};
  hook.rows.var = pf_var;
  return &hook;
}

void Model::Impl::edit_expect_step() {
  if (ed.check) dsk::edit_expect(edit_step_rows(), ed.exp, st);
}

namespace {
uint64_t g_pend_step[ops::kOutSlots];
}

void Model::Impl::edit_check_launch(uint64_t n) {
  if (!ed.check) return;
  const int slot = (int)(n % ops::kOutSlots);
  if (ed.pending[slot]) edit_check_wait(g_pend_step[slot]);
  const size_t off = (size_t)slot * kMaxRows;
  CUDA_CHECK(cudaMemcpyAsync(ed.cnt_h + off, ed.cnt + off, kMaxRows * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(ed.exp_h + off, ed.exp + off, kMaxRows * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemsetAsync(ed.cnt + off, 0, kMaxRows * 4, st));
  CUDA_CHECK(cudaMemsetAsync(ed.exp + off, 0xff, kMaxRows * 4, st));
  if (ed.chk) {
    const size_t ho = (size_t)slot * dsk::kEditHOut;
    CUDA_CHECK(cudaMemcpyAsync(ed.chk_h + ho, ed.chk + ho, dsk::kEditHOut * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemsetAsync(ed.chk + ho, 0, dsk::kEditHOut * 4, st));
  }
  CUDA_CHECK(cudaEventRecord(ed.ev[slot], st));
  ed.pending[slot] = true;
  g_pend_step[slot] = n;
}

void Model::Impl::edit_check_wait(uint64_t n) {
  if (!ed.check) return;
  const int slot = (int)(n % ops::kOutSlots);
  if (!ed.pending[slot] || g_pend_step[slot] != n) return;
  CUDA_CHECK(cudaEventSynchronize(ed.ev[slot]));
  ed.pending[slot] = false;
  const uint32_t* c = ed.cnt_h + (size_t)slot * kMaxRows;
  const int32_t* e = ed.exp_h + (size_t)slot * kMaxRows;
  for (int r = 0; r < kMaxRows; ++r) {
    const int v = e[r];
    const uint32_t want = v > 0 && v < kVars ? (uint32_t)ed.sites[v] : 0;
    if (v >= kVars || c[r] != want)
      die("edits: check: rank %d step %llu row %d (variant %s): %u corrections, expected %u", rank, (unsigned long long)n,
          r, v < 0 ? "none (padding)" : variant_name(v), c[r], want);
    if (v >= 0) ++ed.rows;
  }
  if (ed.chk) {
    const uint32_t* k = ed.chk_h + (size_t)slot * dsk::kEditHOut;
    float dmax;
    std::memcpy(&dmax, &k[2], 4);
    if (k[1])
      die("edits: check: rank %d step %llu: %u of %u (row, layer) shared-expert activations differ from the prefill GEMM's "
          "(largest relative difference %.3g, tolerance %.2f): the decode correction reads the wrong h",
          rank, (unsigned long long)n, k[1], k[0], dmax, dsk::kEditHTol);
    ed.h_rows += k[0];
    if (k[0]) ed.h_max = std::max(ed.h_max, dmax);
  }
  ++ed.steps;
  if ((ed.steps & (ed.steps - 1)) == 0 && rank == 0) {
    std::printf("edits: check: %llu steps, %llu rows as expected", (unsigned long long)ed.steps, (unsigned long long)ed.rows);
    if (ed.chk)
      std::printf("; shared-expert activations: %llu (row, layer) pairs checked, largest relative difference %.4f",
                  (unsigned long long)ed.h_rows, ed.h_max);
    std::printf("\n");
  }
}

void Model::Impl::pf_edit_begin() {
  pf_var = slot_edit[cur_slot];
  std::fill(ed.pf_ffn, ed.pf_ffn + kLayers, false);
  if (ed.check && pf_var) CUDA_CHECK(cudaMemsetAsync(ed.pf_cnt, 0, (size_t)kLayers * 2 * 4, st));
}

void Model::Impl::pf_edit_end(int l0, int l1, bool replay, bool rows) {
  if (!ed.check || !pf_var) return;
  std::vector<uint32_t> c((size_t)kLayers * 2);
  CUDA_CHECK(cudaMemcpyAsync(c.data(), ed.pf_cnt, c.size() * 4, cudaMemcpyDeviceToHost, st));
  sync();
  const EditFile& f = ed.file[pf_var];
  for (int L = 0; L < kLayers; ++L) {
    const bool ran = (L >= l0 && L < l1) || (replay && L >= 20);
    // the attention's: on this rank's rows of the chunk (none: a rank with no rows may correct nothing)
    const uint32_t a = c[(size_t)L * 2], m = c[(size_t)L * 2 + 1];
    const bool want_a = ran && f.edits(L, 0), want_m = ed.pf_ffn[L] && f.edits(L, 1);
    if ((a > 0) != want_a && (a > 0 || rows))
      die("edits: check: rank %d prefill layer %d wo_b (variant %s): %u corrected rows, expected %s", rank, L,
          variant_name(pf_var), a, want_a ? "some" : "none");
    if ((m > 0) != want_m)
      die("edits: check: rank %d prefill layer %d shared expert (variant %s): %u corrected rows, expected %s", rank, L,
          variant_name(pf_var), m, want_m ? "some" : "none");
  }
}

void Model::Impl::pf_edit_wob(int L, int k, bf16* y, int rows, const uint8_t* xq, const uint8_t* xs) {
  if (!pf_var || rows <= 0 || ed.attn[L].kind[pf_var] != dsk::kEditRank1) return;
  dsk::EditSite e = ed.attn[L];
  e.site_count = ed.check ? ed.pf_cnt + (size_t)L * 2 : nullptr;
  dsk::EditRows r;
  r.var = pf_var;
  dsk::edit_rows_bf16(y, kDim, rows, e, r, false, xq, xs, kOPart, k * kOPart, st);
}

void Model::Impl::pf_edit_attn_out(int L, bf16* sub, int rows) {
  if (!pf_var || rows <= 0 || ed.attn[L].kind[pf_var] != dsk::kEditProj) return;
  dsk::EditSite e = ed.attn[L];
  e.site_count = ed.check ? ed.pf_cnt + (size_t)L * 2 : nullptr;
  dsk::EditRows r;
  r.var = pf_var;
  dsk::edit_rows_bf16(sub, kDim, rows, e, r, true, nullptr, nullptr, 0, 0, st);
}

// ---- Model ----------------------------------------------------------------------------------------

void Model::load_edits(const std::string* paths) { d_->load_edits(paths); }
uint32_t Model::edits_loaded() const { return d_->ed.loaded; }
uint64_t Model::edits_digest() const { return d_->ed.digest; }
int Model::edit_sites(int v) const { return v > 0 && v < kVars ? d_->ed.sites[v] : 0; }
void Model::set_slot_edits(const int32_t* v) {
  for (int s = 0; s < kMaxSlots; ++s) {
    if (v[s] < 0 || v[s] >= kVars || !(d_->ed.loaded >> v[s] & 1))
      die("edits: slot %d's variant %d (%s) is not loaded", s, v[s], variant_name(v[s]));
    d_->slot_edit[s] = v[s];
  }
}

}  // namespace model
