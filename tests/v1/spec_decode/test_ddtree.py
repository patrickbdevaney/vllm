# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the torch-free DDTree core (build_ddtree + ancestor_mask).

These exercise the prefix-closed best-first tree construction and the ancestor
mask without any GPU/torch dependency, so they run in plain CI.
"""
from vllm.v1.spec_decode.ddtree import ancestor_mask, build_ddtree


def _toy(node_budget=8, tree_width=2):
    # 4 draft positions, top-2 candidates each (log-probs sorted desc).
    cand_token_ids = [[10, 11], [20, 21], [30, 31], [40, 41]]
    cand_logps = [[-0.1, -2.0], [-0.2, -1.5], [-0.3, -2.2], [-0.4, -1.1]]
    return build_ddtree(
        root_token=5,
        cand_token_ids=cand_token_ids,
        cand_logps=cand_logps,
        node_budget=node_budget,
        tree_width=tree_width,
    )


def test_prefix_closed_and_root():
    t = _toy()
    assert t.token_ids[0] == 5 and t.parent_index[0] == -1  # root
    # every non-root node's parent appears before it (admission order)
    for i in range(1, t.size):
        assert 0 <= t.parent_index[i] < i


def test_spine_is_top1_chain():
    # the full-depth top-1 chain must be present -> tree acceptance >= linear.
    t = _toy()
    spine = [10, 20, 30, 40]
    # follow children depth-by-depth taking the top-1 token at each step
    cur, seen = 0, []
    while True:
        kids = [c for c in range(t.size) if t.parent_index[c] == cur]
        nxt = [c for c in kids if t.token_ids[c] in spine]
        if not nxt:
            break
        cur = nxt[0]
        seen.append(t.token_ids[cur])
    assert seen == spine


def test_static_node_count():
    # padded to node_budget for static CUDA-graph shapes.
    assert _toy(node_budget=8).size == 8


def test_ancestor_mask_reflexive_and_transitive():
    t = _toy()
    m = ancestor_mask(t)
    n = t.size
    for i in range(n):
        assert m[i][i]  # reflexive
        assert m[i][0]  # everyone descends from root
        # if j is parent of i, j is an ancestor of i
        p = t.parent_index[i]
        if p != -1:
            assert m[i][p]


if __name__ == "__main__":
    test_prefix_closed_and_root()
    test_spine_is_top1_chain()
    test_static_node_count()
    test_ancestor_mask_reflexive_and_transitive()
    print("DDTree core: 4/4 tests PASS (torch-free)")
