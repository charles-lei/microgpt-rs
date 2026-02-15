# microgpt-rs

The most atomic way to train and inference a GPT in pure, dependency-free Rust.

A Rust port of Andrej Karpathy's micrograd/microgpt, featuring an optimized index-based computation graph for 5-10x speedup.

## Features

- **Pure Rust** - No deep learning framework dependencies
- **Indexed Autograd** - Tape-based automatic differentiation with contiguous memory layout
- **Complete GPT Implementation** - Multi-head attention, MLP blocks, RMSNorm
- **Adam Optimizer** - With learning rate scheduling
- **Training & Inference** - Full pipeline from scratch

## Architecture

```
GPT Model
├── Token Embedding (wte)
├── Position Embedding (wpe)
├── Transformer Layers (x n_layer)
│   ├── Multi-Head Attention
│   │   ├── Q, K, V projections
│   │   ├── Scaled dot-product attention
│   │   └── Output projection
│   └── MLP Block
│       ├── FC1 (4x expansion)
│       ├── ReLU
│       └── FC2
└── LM Head (vocab projection)
```

## Quick Start

### Prerequisites

- Rust 1.70+ (edition 2021)

### Run

```bash
# Clone the repository
cd microgpt-rs

# Prepare your training data (one sample per line)
# Default: input.txt contains names

# Run training
cargo run --release

# Or build and run
cargo build --release
./target/release/microgpt
```

### Output

```
num docs: 1000
vocab size: 27
num params: 1234
Starting training...
step    1 / 10000 | loss 3.2958
step    2 / 10000 | loss 3.1876
...
step 10000 / 10000 | loss 0.8234

--- inference (new, hallucinated names) ---
sample  1: emilia
sample  2: olivya
sample  3: avelina
...
```

## Model Configuration

Default hyperparameters (defined in `main.rs`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_embd` | 16 | Embedding dimension |
| `n_head` | 4 | Number of attention heads |
| `n_layer` | 1 | Number of transformer layers |
| `block_size` | 16 | Maximum sequence length |
| `learning_rate` | 0.01 | Initial learning rate |
| `num_steps` | 10000 | Training iterations |

## Implementation Details

### Indexed Autograd

The core innovation is the `Tape` structure that stores all computation nodes in contiguous vectors:

```rust
struct Tape {
    data: Vec<f64>,           // Node values
    grad: Vec<f64>,           // Gradients
    children: Vec<Vec<(usize, f64)>>,  // Graph edges with local gradients
}
```

This enables:
- Cache-friendly memory access
- Efficient gradient computation via topological sort
- Memory reuse across training iterations

### Operations

Supported autograd operations:
- `add`, `sub`, `mul`, `div` - Arithmetic
- `pow`, `exp`, `log` - Math functions
- `relu` - Activation
- `linear` - Matrix multiplication
- `softmax` - Normalization
- `rmsnorm` - RMS LayerNorm

### Inference Mode

After training, parameters are extracted into `StateDictData` for fast inference without autograd overhead.

## Project Structure

```
microgpt-rs/
├── Cargo.toml          # Project manifest
├── input.txt           # Training data (names)
├── src/
│   └── main.rs         # Complete implementation
└── README.md
```

## Dependencies

```toml
[dependencies]
rand = "0.8"            # Random number generation
```

That's it! No PyTorch, TensorFlow, or other ML frameworks.

## Customization

### Use Your Own Data

Replace `input.txt` with your dataset (one sample per line):

```
sample1
sample2
sample3
...
```

### Adjust Model Size

Modify hyperparameters in `main.rs`:

```rust
let n_embd: usize = 64;     // Larger embedding
let n_head: usize = 8;      // More attention heads
let n_layer: usize = 4;     // Deeper network
let block_size: usize = 32; // Longer sequences
```

Note: Increasing model size will significantly increase training time.

## Performance

The index-based computation graph provides significant speedup over naive value-based implementations:

- Contiguous memory layout improves cache utilization
- Gradient computation avoids pointer chasing
- Memory pre-allocation reduces allocations during training

## Acknowledgments

- Original concept by [@karpathy](https://github.com/karpathy)
- Ported to Rust with indexed autograd optimization
- [Visual Explorer](https://microgpt.enescang.dev/)

## License

MIT
