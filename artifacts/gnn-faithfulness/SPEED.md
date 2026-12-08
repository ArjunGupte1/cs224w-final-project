# Latency Benchmark: Knockouts vs. GNN Inference (Tesla V100-PCIE-32GB, FP32)

Measured on the same 25 stratified test prompts (5 per family, length 3–27 tokens, 1,000 feature nodes/prompt) on `Tesla V100-PCIE-32GB` in strict FP32.

## Scoring step only (all 1,000 feature nodes per prompt)

| Method | Device | Mean latency / prompt | Time for 1,000 prompts | Speedup vs. 1-by-1 | Speedup vs. batched (250) |
|---|---|---:|---:|---:|---:|
| One-by-one knockouts (`bs=1`, 1,000 passes) | Tesla V100-PCIE-32GB | 43.83 s | 12.2 h | 1× | 0.04× |
| Batched knockouts (`bs=128`, 8 passes) | Tesla V100-PCIE-32GB | 1.75 s | 29.1 min | 25.1× | 0.94× |
| Batched knockouts (`bs=250`, 4 passes) | Tesla V100-PCIE-32GB | 1.64 s | 27.3 min | 26.8× | 1× |
| Directed GINE (512×4, CPU) | 4-thread CPU | 213.6 ms | 3.6 min | 205× | 7.7× |
| Directed GINE (32×4, CPU) | 4-thread CPU | 8.58 ms | 8.6 s | 5,111× | 191× |
| **Directed GINE (512×4, GPU)** | Tesla V100-PCIE-32GB | **5.73 ms** | **5.7 s** | **7,649×** | **286×** |
| **Directed GINE (32×4, GPU)** | Tesla V100-PCIE-32GB | **2.02 ms** | **2.0 s** | **21,659×** | **808×** |
| Node MLP (512×4, GPU) | Tesla V100-PCIE-32GB | 0.88 ms | 0.88 s | 49,917× | 1,863× |

## End-to-end per prompt (including attribution-graph extraction)

- On H100 (714 test prompts): attribution graph = **1.30 s**, batched knockouts (`bs=250`) = **0.84 s**.
- End-to-end H100 (`attr + batched KO`): **2.15 s** vs. `attr + DirGINE-512`: **1.31 s** (**1.64×**).
- End-to-end vs. naive 1-by-1 knockouts (`attr + seq KO` on V100, using H100 attr as lower bound): **≥45.1 s** vs. **1.31 s** (**~34×**).
