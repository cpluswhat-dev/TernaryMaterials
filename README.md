# TernaryMaterials

Public design disclosure, first published 2026-08-12.

Design for evaluating neural material MLPs with ternary ({-1, 0, +1}) weights
on GPU tensor-core paths. Primary path is Vulkan cooperative vector
(`VK_NV_cooperative_vector`) via Slang, with integer dot-product
(`VK_KHR_shader_integer_dot_product`, DP4A-style), scalar FP16, and a load-time
bake fallback tier for lower-tier hardware. Topics covered:
a packed 2-bit weight distribution format with per-output-channel absmean scales,
weight-only quantization (FP16 activations x low-bit integer weights),
W1.58A8-style integer evaluation with per-vector activation scales, load-time
conversion to vendor-optimal cooperative-vector matrix layouts, subgroup
material-coherence considerations, and bandwidth/cache-residency analysis for
consumer GPUs (current flagship class down to entry tier).

See [neural-materials-coopvec.md](neural-materials-coopvec.md) for the full
design document, including a multi-path Slang module sketch and host-side
conversion pseudocode.

This repository is a dated public disclosure of the technique. Revisions are
committed as the design evolves; each commit and release records the state of
the design at that date.

License: Apache-2.0 (see LICENSE). Copyright 2026 cpluswhat-dev.
