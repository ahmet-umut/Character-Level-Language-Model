# Character-Level Language Model
A from-scratch character-level language model. Trained end-to-end in hand-written OpenCL half-precision kernels. With Python as the host glue. Manually derived gradients and manual reduction trees.

This is a language model with a context size of 1 tokens. In other words, the model's context is only the previous token. The tokenization essentially is raw characters. Model training and  using back-propagation written from scratch in OpenCL ([pyopencl](https://github.com/inducer/pyopencl "Python wrapper for OpenCL by github.com/inducer")).

The "model" here is a simple linear model taking n inputs and outputting n outputs. n here is the vocabulary size. The model also has a embedding rank.So, it first embeds the input to r (rank) dimensions then remapping to n dimensions. So it is essentially, char -> n (input vector) -> r (embedding) -> n -> activation function -> char.

As the activation function; I used [α-entmax](https://arxiv.org/abs/1905.05702 "Sparse Sequence-to-Sequence Models, 2019"), a generalization of softmax. And I also used α-entmax loss, which is usually bundled with it. I implemented its derivative (an estimation method) from [this paper](https://aclanthology.org/2022.findings-naacl.86.pdf "Speeding Up Entmax, 2022"). And thanks to all that, made α a variable (I eventually picked 1,5).

## Restrictions and Analysis
Since the context window is 1, the training test should not include any multiple pairs that start with the same character (token) and ends with different characters. Else, it is guaranteed to not converge.

In theory, any embedding rank>1 and the training data (just a single string) of the above rule is theoretically %100 learnable (memorization). But in practice, rank 2 versions are very likely to not success and stick around local minima before full memorization (global minimum). So practical min. acceptable rank is 3.

When rank=1, it can only learn 2 separate mappings, and theoretically cannot store more mappings. Embedding rank of 1 means compressing the input vector into a single dimension. And a circle in 1d consists of just 2 points. Those 2 points are essentially the 2 unit vectors (scale does not matter) the model can theoretically embed the input inside.

When rank=2, the embedding space becomes 2d. Since the scale does not matter, we can think of a unit circle with infinite points. And this means infinite possible mappings between n-n. So, with rank>1, we can map every character to every character. It happens, because, the linear transformation is actually n filters of size r, applied to a r-dimensional vector. And those filters can be defined to favor a specific unit vector against all other unit vectors, allowing for mapping. But rank=2 creates a gradient descent problem which strangles the loss space in a way that usually gets the model stuck around some local minimum.

## Future Work
This model can be improved by increasing the input and output dimensions and introducing tokenization.

## Self-Criticism
Even though I say it α-entmax is a generalization to softmax, the implementation of it actually does not favor values near 1 (α=1 is basically softmax.). So, tested min. acceptable α before precision problems start to arise is 1,004 (max. is 200).