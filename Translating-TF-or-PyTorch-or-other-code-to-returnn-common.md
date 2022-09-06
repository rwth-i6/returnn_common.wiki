* `tf.shape(x)[axis]` -> `nn.length(x, axis=axis)` (where `axis` is `nn.Dim`) (but not necessarily returning a scalar) or `nn.dim_value(x, axis=axis)`

Also see [the small RETURNN migration guide](https://github.com/rwth-i6/returnn_common/blob/main/nn/Migration.md).
