# [RFC reference] Tree-based speculative decoding for GDN/Mamba hybrids

Reference implementation for the RFC. **Not merge-ready, not a speedup PR** — see the honest
negative result below. AI-assisted (Claude); human reviews/defends end-to-end.

## What is here
- `ddtree.py` — torch-free core: best-first prefix-closed tree construction over a parallel-draft
  proposer's per-position top-k marginals (`build_ddtree`), `DDTreeHeap` wrapper, `ancestor_mask`.
- `tests/v1/spec_decode/test_ddtree.py` — torch-free unit tests (run in plain CI).
  Verified on host (no GPU/torch): root + prefix-closed admission order, **full top-1 spine
  present** (so tree acceptance >= linear acceptance), static node count (CUDA-graph shape),
  reflexive/root-reachable ancestor mask. 4/4 pass.

## Design (3 parts)
1. **DDTree construction** (here): a prefix-closed tree of <= node_budget nodes. The full-depth
   top-1 chain (the "spine") is always included, guaranteeing the linear top-1 path is a branch
   -> tree acceptance is never worse than linear. Spare budget goes to best-first (or selective,
   highest-uncertainty) rank>=1 branches. Padded to a static node count for CUDA-graph capture.
2. **Tree ancestor-mask attention** (model integration, GDN hybrid attention layers): each spec
   node attends to ALL context (gathered from the paged KV cache) + its tree ancestors, as one
   eager GQA SDPA. Reference (from qwen3_next `_tree_eager_attn`):

       anc = zeros(nq, nq, bool)              # ancestor mask over spec region
       for i in range(nq):
           j = i
           while j != -1: anc[i, j] = True; j = parent[j]
       mask = cat([ones(nq, ctx_len), anc], dim=1)   # full context + ancestors
       out = sdpa(Q, K, V, attn_mask=mask)            # GQA-aware

3. **Per-branch recurrent-state routing**: the GDN/SSM state slot is promoted along the ACCEPTED
   PATH of the tree (generalizing upstream `mamba_hybrid.num_accepted_tokens` from a chain to a
   tree path). This is the genuinely-novel infra ask: upstream hybrid spec decode is linear-only.

## Honest result (the reason this is an RFC, not a feature PR)
On Qwen3.6-35B-A3B (SM110a) tree spec did NOT beat linear DFlash end-to-end. Depth-dominated;
the tree-aware GDN recurrence is O(B^2 d) in branch count B, and that quadratic verification cost
eats the acceptance-length gain. Linear DFlash + typical (Medusa) acceptance was the better lever
(+11% in-proc; +26-28% prod @ T=0.3). A speedup-claiming PR would be false.

## Merge path (only if maintainers want the infra)
The reference is coupled to DFlash (parallel-draft marginals), which is not upstream. To merge,
the per-branch state-routing API would be decoupled from the drafter and made to work with an
upstream proposer (eagle/MTP), with the tree builder taking generic per-depth top-k marginals.
Filing as RFC first per vLLM AGENTS.md (no speedup claims without data; gauge design interest
before a large architectural PR).
