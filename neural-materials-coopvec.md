# Neural Material MLPs with Ternary Weights on Cooperative Vector

Status: design sketch, 2026-08-12. The Slang code below has **not** been compiled;
treat API names as "verify against your Slang version" (see section 8).

Context: game-engine neural materials. Vulkan + Slang engine, runtime targets are
consumer GPUs (current flagship class down to entry tier). DX12 is a possible later addition. Training happens offline using standard
ternary QAT machinery (per-output-channel absmean scaling, weights snapped to
{-1, 0, +1}, straight-through estimator).

## 1. Problem statement

Evaluate tiny material MLPs (2-4 hidden layers, <=64 wide) per pixel. At 4K output
with upscaling, shading happens at render res (~1440p = ~3.7M evals/frame; native
4K = 8.3M). At 60 fps that is 0.2-0.5B evals/sec. Compute is trivial (~3 TFLOP/s);
the regime is bandwidth- and residency-bound.

The bandwidth gap across the target range is the design driver (approximate):
flagship ~1.8 TB/s / 96 MB L2; high-end ~0.96 TB/s; mid-range ~0.67; entry
~0.45 / 32 MB L2.
Low-end support is therefore a bandwidth and cache-residency problem first.

## 2. Grounding facts (checked against primary sources)

- `VK_NV_cooperative_vector` mandated combos
  (VkCooperativeVectorPropertiesNV, docs.vulkan.org refpages):

  | inputType | inputInterpretation | matrixInterpretation | bias | result |
  |---|---|---|---|---|
  | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 |
  | UINT32 | SINT8_PACKED | SINT8 | SINT32 | SINT32 |
  | SINT8 | SINT8 | SINT8 | SINT32 | SINT32 |
  | FLOAT32 | SINT8 | SINT8 | SINT32 | SINT32 |
  | FLOAT16 | FLOAT_E4M3 | FLOAT_E4M3 | FLOAT16 | FLOAT16 |
  | FLOAT16 | FLOAT_E5M2 | FLOAT_E5M2 | FLOAT16 | FLOAT16 |

  Everything else (notably FP16-in x SINT8-matrix -> FP16-out, the ideal
  weight-only combo) is device-specific: query
  `vkGetPhysicalDeviceCooperativeVectorPropertiesNV`.
- Vulkan has no 2-bit or 4-bit component types. SINT8 or E4M3 is the floor for
  coopvec weight storage on Vulkan. (DX12 coopvec has packed SINT4/UINT4; that is
  a future option if a D3D12 backend ever lands.)
- Ternary in an 8-bit slot costs the same as FP8 at runtime. Ternary's runtime
  advantage exists only in a hand-rolled 2-bit unpack path (4x vs FP16 instead
  of 2x). Otherwise its value is distribution size and training pipeline reuse.
- Slang coopvec API (shader-slang.org blog, 2025-01-30; proposal
  docs/proposals/019-cooperative-vector.md): `CoopVec<T,N>`, `coopVecLoad`,
  `coopVecMatMul`, `coopVecMatMulAdd`, `CoopVecComponentType`,
  `CoopVecMatrixLayout`. Same source cross-compiles to SPIR-V
  (SPV_NV_cooperative_vector) and DXIL (DX12 cooperative vector).
- Documented caveat in the Slang cooperative-vector documentation: divergent
  matrices within a subgroup are supported but slow; the hardware shares matrix
  work across the subgroup. Material coherence per warp is a first-class
  scheduling concern.
- A proven pattern is shipping the same network twice from one Slang source:
  a coopvec path and a traditional shader-math path. That is the template for
  the tiered ladder below.

## 3. Master weight package (one format, three consumers)

Distribution/on-disk format is packed 2-bit ternary; every runtime path unpacks
at load. Per network:

```
Header:  layerCount, per-layer {inDim, outDim}
Per layer:
  weights: 2-bit packed, row-major [outDim][inDim], 4 values/byte.
           encoding 00 = 0, 01 = +1, 10 = -1 (11 reserved)
  scale:   fp16[outDim]   (per-output-channel absmean, from QAT)
  bias:    fp16[outDim]
```

First layer (after input encoding) and output head may stay fp16; store them as
separate fp16 blobs in the same package. These are the most
quantization-sensitive stages; excluding input and output layers from low-bit
quantization is standard practice.

## 4. Runtime paths

| Path | Define | Requirement | Weights in device memory | Notes |
|---|---|---|---|---|
| A | `NEURAL_MAT_COOPVEC_INT8` | VK_NV_cooperative_vector + FP16xSINT8->FP16 combo | SINT8, inferencing-optimal | primary path |
| A' | (variant) | VK_NV_cooperative_vector, mandated FLOAT32-as-SINT8 combo | SINT8 | SINT32 result, shader-side dequant |
| B | `NEURAL_MAT_COOPVEC_FP8` | VK_NV_cooperative_vector (mandated E4M3 combo) | E4M3 | quality fallback inside coopvec |
| C | `NEURAL_MAT_DOTPROD_INT8` | VK_KHR_shader_integer_dot_product | SINT8 row-major | W1.58A8; wide hardware support |
| D | (none) | none | SINT8 row-major | scalar fp16 reference; also CPU-runnable |
| E | bake | any | n/a | eval full network per texel at load, store final material maps as standard block-compressed textures; no network evaluation at runtime; low-end tier |

Path selection at device init; one Slang source, per-path `-D` define at compile
time. (Slang's `[require(capability)]` system is the more idiomatic mechanism;
pin the exact capability names for coopvec/integer-dot before switching.)

## 5. Slang module sketch

```slang
// neural_mat.slang — ternary neural-material MLP evaluation, multi-path.
// Compile with one of:
//   -DNEURAL_MAT_COOPVEC_INT8   VK_NV_cooperative_vector; FP16 acts x SINT8 W
//   -DNEURAL_MAT_COOPVEC_FP8    VK_NV_cooperative_vector; FP16 acts x E4M3 W
//   -DNEURAL_MAT_DOTPROD_INT8   VK_KHR_shader_integer_dot_product; W1.58A8
//   (none)                      scalar FP16 reference
//
// Coopvec API names follow Slang proposal 019 / stdlib. VERIFY against your
// Slang version before shipping (signatures, enum names, capability names).

static const int MAX_W = 64;   // max layer width for non-coopvec paths

struct Layer
{
    uint weightByteOffset;  // into gWeights (encoding is path-specific)
    uint biasByteOffset;    // into gAux, fp16[outDim]
    uint scaleByteOffset;   // into gAux, fp16[outDim], ternary absmean per channel
    uint inDim;
    uint outDim;
};

ByteAddressBuffer       gWeights;
ByteAddressBuffer       gAux;
StructuredBuffer<Layer> gLayers;

// ---------------------------------------------------------------- coopvec --
#if defined(NEURAL_MAT_COOPVEC_INT8) || defined(NEURAL_MAT_COOPVEC_FP8)

#if defined(NEURAL_MAT_COOPVEC_INT8)
static const CoopVecComponentType kWeightInterp = CoopVecComponentType::SignedInt8;
#else
static const CoopVecComponentType kWeightInterp = CoopVecComponentType::FloatE4M3;
#endif

// One hidden layer: y = scale * (x . W + b)
// Template params: input length N, output length M (verify order in stdlib).
CoopVec<float16_t, M> evalLayer<let N : int, let M : int>(
    CoopVec<float16_t, N> x, Layer l)
{
    let y = coopVecMatMulAdd<float16_t, N, M>(
        x, CoopVecComponentType::Float16,           // activation interpretation
        gWeights, l.weightByteOffset, kWeightInterp,
        gAux, l.biasByteOffset, CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal,
        /*transpose*/ false, /*matrixStride*/ 0);
    let s = coopVecLoad<M, float16_t>(gAux, l.scaleByteOffset);
    return y * s;   // per-channel ternary scale, fused with activation next
}
// Chaining: activation applied elementwise between layers. Verify which math
// overloads (max/tanh) the stdlib provides on CoopVec; worst case, index in a
// loop: for (int i = 0; i < M; i++) y[i] = max(y[i], 0);

// ------------------------------------------------------- int8 dot product --
#elif defined(NEURAL_MAT_DOTPROD_INT8)

int8_t  loadW    (Layer l, uint row, uint col) { return gWeights.Load<int8_t>   (l.weightByteOffset + row * l.inDim + col); }
float16_t loadBias (Layer l, uint row) { return gAux.Load<float16_t>(l.biasByteOffset  + row * 2); }
float16_t loadScale(Layer l, uint row) { return gAux.Load<float16_t>(l.scaleByteOffset + row * 2); }

void quantizeActs<let N : int>(in float16_t x[N], out int8_t q[N], out float16_t qScale)
{
    float16_t amax = 0.0;
    [ForceUnroll] for (int i = 0; i < N; i++) amax = max(amax, abs(x[i]));
    qScale = max(amax, 1e-6) / 127.0;
    [ForceUnroll] for (int i = 0; i < N; i++)
        q[i] = int8_t(clamp(int(round(x[i] / qScale)), -127, 127));
}

// y = (x_q . w_q) * qScale * wScale + b
void evalLayer<let N : int, let M : int>(in float16_t x[N], Layer l, out float16_t y[M])
{
    int8_t q[N]; float16_t qs;
    quantizeActs<N>(x, q, qs);
    [ForceUnroll] for (uint r = 0; r < M; r++)
    {
        int acc = 0;
        [ForceUnroll] for (uint i = 0; i < N; i++)
            acc += int(q[i]) * int(loadW(l, r, i));
        // With VK_KHR_shader_integer_dot_product, Slang can lower 8-bit dot
        // patterns to OpSDot/DP4A; loading weights as packed uint32 words and
        // unrolling by 4 helps. Verify generated SPIR-V.
        y[r] = float16_t(acc) * qs * loadScale(l, r) + loadBias(l, r);
    }
}

// ------------------------------------------------------------- scalar fp16 --
#else

int8_t  loadW    (Layer l, uint row, uint col) { return gWeights.Load<int8_t>   (l.weightByteOffset + row * l.inDim + col); }
float16_t loadBias (Layer l, uint row) { return gAux.Load<float16_t>(l.biasByteOffset  + row * 2); }
float16_t loadScale(Layer l, uint row) { return gAux.Load<float16_t>(l.scaleByteOffset + row * 2); }

void evalLayer<let N : int, let M : int>(in float16_t x[N], Layer l, out float16_t y[M])
{
    [ForceUnroll] for (uint r = 0; r < M; r++)
    {
        float acc = 0.0;
        [ForceUnroll] for (uint i = 0; i < N; i++)
            acc += float(x[i]) * float(loadW(l, r, i));
        y[r] = float16_t(acc * float(loadScale(l, r))) + loadBias(l, r);
    }
}
#endif

// Chaining example (non-coopvec paths), 3 hidden layers x 32 wide:
//   float16_t a[32], b[32];  // a = input encoding, filled by caller
//   evalLayer<32,32>(a, gLayers[0], b); reluInPlace(b);
//   evalLayer<32,32>(b, gLayers[1], a); reluInPlace(a);
//   evalLayer<32,32>(a, gLayers[2], b); reluInPlace(b);
//   // fp16 head (no ternary scale) evaluated separately by caller.
```

## 6. Host-side load-time conversion

```
pathSelect():
  if device has VK_NV_cooperative_vector:
      combos = vkGetPhysicalDeviceCooperativeVectorPropertiesNV()
      if (FLOAT16 in, SINT8 matrix, FLOAT16 out) in combos: path A
      else: path B                      # E4M3 combo is mandated
  elif device has VK_KHR_shader_integer_dot_product: path C
  else: path D (or bake tier E)

loadNetwork(pkg, path):
  for each layer:
      w8 = unpack2to8(pkg.weights)      # 256-entry LUT: byte -> 4 x int8
      if path A/B:
          src = row-major SINT8 (or E4M3-converted) host buffer
          query dst size via VkConvertCooperativeVectorMatrixInfoNV
          alloc device buffer; record layer.weightByteOffset
          vkConvertCooperativeVectorMatrixNV(src -> INFERENCING_OPTIMAL dst)
      else:
          upload w8 row-major; weightByteOffset = base + row * inDim
      upload bias fp16, scale fp16 into gAux
```

Engine must enable the corresponding device extensions/features and compile the
matching Slang path (`slangc neural_mat.slang -target spirv
-DNEURAL_MAT_COOPVEC_INT8 ...`; check required SPIR-V version/capability
declarations for the NV extension).

## 7. Performance checklist

- Warp material coherence: the documented subgroup-divergence cost makes this
  the top scheduling concern. Sort/cluster draws by material where possible.
- Eval count beats compression: shading at render res under upscaling,
  texture-space shading caches, distance LOD (full net near, baked far).
- Residency: ~4 KB SINT8 per 3-layer 32-wide material. Dozens fit in L1;
  watch L2 on 32 MB-class cards when material diversity is high.
- Measure with a GPU profiler: L1/L2 hit rates and DRAM bytes, not just ms.

## 8. Validation checklist (before trusting any of this)

- [ ] Compile all four paths with slangc (record version); fix API drift.
- [ ] Verify `coopVecMatMulAdd` signature and `CoopVecComponentType` /
      `CoopVecMatrixLayout` enum names against the stdlib reference.
- [ ] Dump `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` on a high-end
      and a low-end target card; confirm whether FP16xSINT8->FP16 exists or
      path A'/B is required.
- [ ] Correctness: path A/B/C outputs vs path D reference, rel. error < 1e-3.
- [ ] Microbench: paths x {1, 8, 64, 256 materials} x {coherent, random
      material per pixel} x {1440p, 4K}; capture GPU profiler counters.

## 9. Open questions

- Does FP16-in x SINT8-matrix -> FP16-out exist on current consumer GPUs?
- E4M3 vs SINT8 quality on real material data (E4M3 likely wins per byte).
- Is a manual 2-bit unpack kernel worth it vs SINT8 given L1 residency?
  (Only path that makes ternary cheaper than FP8 at runtime.)
- KHR cooperative vector status: would broaden Vulkan hardware support without
  a D3D12 backend.
