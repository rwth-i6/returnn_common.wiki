RETURNN `SelfAttentionLayer` supports `key_shift` where you can pass the output of `RelativePositionalEncodingLayer`.
This was proposed in [Shawn et al, Self-Attention with Relative Position Representations, 2018](https://arxiv.org/abs/1803.02155)
and implemented in Tensor2Tensor, and RETURNN follows that implementation more or less.
The default is a trainable encoding matrix with clipping limit 16, i.e. the encoding matrix shape is $(2 \cdot \operatorname{clipping} + 1, n_{\textrm{out}})$.

In RETURNN-common, `nn.RelPosSelfAttention` and `nn.relative_positional_encoding` follow the paper
[Dai et al, Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context, 2019](https://arxiv.org/abs/1901.02860)
and the [original implementation](https://github.com/kimiyoung/transformer-xl/blob/master/tf/model.py#L42).

T5 method.

AliBI, from [Train short, test long](https://ofir.io/train_short_test_long.pdf).

ROPE, [RoFormer: Enhanced Transformer with Rotary Position Embedding, 2021](https://arxiv.org/abs/2104.09864).
