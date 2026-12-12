# Section B

## Q1. Trainable parameter count
For a projection from n inputs to m outputs, A has rn entries and B has mr. The frozen matrix and biases contribute zero. Query width is 12 × 128 = 1,536. Key and value width is 2 × 128 = 256 each.

|Projection|Input → output|r(n+m) each|Contribution|
|---|---|---:|---:|
|q, o|1536 → 1536|24,576|49,152|
|k, v|1536 → 256|14,336|28,672|
|gate, up|1536 → 8960|83,968|167,936|
|down|8960 → 1536|83,968|83,968|

Per layer = 49,152 + 28,672 + 167,936 + 83,968 = **329,728**. Across 28 layers = 329,728 × 28 = **9,232,384**. This calculation uses the architecture in the question. Qwen3.5 has hybrid layers, so the runtime count can differ.

## Q2. Scaling
LoRA uses 16/8 = **2**. Rank-stabilized LoRA uses 16/√8 = **4√2 ≈ 5.657**.

## Q3. Attention
Assume independent, zero-mean, unit-variance coordinates in q and k. Each product has mean zero and second moment E[qᵢ²]E[kᵢ²] = 1. The 128 independent products have summed variance 128, so the dot product has standard deviation **√128 ≈ 11.314**. Dividing by √128 brings the standard deviation to one. This keeps large logits from saturating softmax and weakening gradients as head width grows. Unit variance alone would not establish independence.

## Q4. QLoRA
Frozen pretrained linear weights are stored in 4-bit blocks and dequantized for computation. Gradients update the low-rank A and B matrices in higher precision (typically FP16 or BF16 computation). Optimizers may keep FP32 trainable copies and states. NF4 (NormalFloat 4) maps four-bit indices to 16 levels designed for approximately normally distributed weights. Double quantization quantizes the per-block scale constants themselves to reduce storage overhead. This project uses ordinary LoRA with FP16 computation on T4.
