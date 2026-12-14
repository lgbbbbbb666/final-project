import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # The flattened last axis is cut into H contiguous blocks of 64 features,
        # so head h owns features [64h, 64h+64) of every token.
        x = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # Each head becomes an independent [L,64] matrix, so the later matmuls
        # treat the H heads as extra batch axes.
        return x.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # torch stores them concatenated as [Q | K | V] along the output axis.
        width = self.width
        q = qkv[..., :width]
        k = qkv[..., width:2 * width]
        v = qkv[..., 2 * width:]

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # This makes K's key axis adjacent to Q's query axis for the matmul below.
        k_transposed = k.transpose(0, 1, 3, 2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # Entry (i,j) is the dot product of query i with key j, i.e. its raw score.
        scores = q @ k_transposed / np.sqrt(self.head_dim)

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # Removing the row max keeps exp() in range while leaving the softmax ratio
        # unchanged, so no precision is lost.
        row_max = scores.max(axis=-1, keepdims=True)
        shifted = scores - row_max

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        exponentials = np.exp(shifted)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # Every query's coefficients now sum to one over the keys it may see.
        probabilities = exponentials / exponentials.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # Each output token is the convex mixture of the value vectors it attends to.
        attended = probabilities @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        attended = attended.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # Reshaping after the transpose restores the original head concatenation order.
        joined = attended.reshape(attended.shape[0], attended.shape[1], self.width)

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # Same [out,in] convention as the fused QKV projection.
        return joined @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # Pre-norm layout: the residual branch always carries the unnormalized x.
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        attention = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        x = x + attention

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        normalized = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # c_fc stores weights as [out,in], so the inputs go through weight.T.
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # c_proj is [D,4D]; transposing maps the 4D hidden width back to D=768/512.
        hidden = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        return x + hidden

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 224 = 7 patches * 32 pixels, so each spatial axis splits into "which
        # patch" and "which pixel inside that patch".
        batch = images.shape[0]
        grid = images.reshape(batch, 3, 7, 32, 7, 32)

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # After this permutation the two patch indices are adjacent and the three
        # channel/pixel axes stay in the channel-first order the conv weight expects.
        grid = grid.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # reshape reads the axes left to right, so patch (row, col) lands at index
        # 7*row + col, exactly the order of the learned positional embedding.
        return grid.reshape(batch, 7 * 7, 3 * 32 * 32)

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        # Every patch is an independent 3072-length row, so one matmul with the
        # ``[768,3072]`` conv weight equals applying a 32x32 stride-32 convolution.
        patches = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # CLS occupies token 0; the 49 patches follow at positions 1..49.
        tokens = np.concatenate([cls, patches], axis=1)

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # position is [50,768], shared by every image in the batch.
        return tokens + self.position

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        # ln_pre is applied once to the whole token sequence, not per block.
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # Images have no future tokens, so every layer keeps causal=False.
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # Only the CLS row is used; the 49 patch rows are dropped here.
        x = x[:, 0]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        x = self.post_norm(x) @ self.projection

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        lengths = np.sqrt((x * x).sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # Prevents division by zero for an all-zero vector.
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # The result lies on the unit sphere, so a dot product equals cosine similarity.
        return x / lengths
