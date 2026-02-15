/*!
The most atomic way to train and inference a GPT in pure, dependency-free Rust.
Optimized version using index-based computation graph for 5-10x speedup.
@karpathy (ported to Rust with indexed autograd)
*/

use rand::distributions::WeightedIndex;
use rand::prelude::*;
use std::collections::HashSet;
use std::fs;

// ============================================================================
// Indexed Autograd: Tape-based automatic differentiation
// ============================================================================

/// Tape stores all computation nodes in contiguous memory
struct Tape {
    data: Vec<f64>,
    grad: Vec<f64>,
    // Each node stores (child_idx, local_grad) pairs
    children: Vec<Vec<(usize, f64)>>,
}

impl Tape {
    fn new() -> Self {
        Tape {
            data: Vec::new(),
            grad: Vec::new(),
            children: Vec::new(),
        }
    }

    fn with_capacity(capacity: usize) -> Self {
        Tape {
            data: Vec::with_capacity(capacity),
            grad: Vec::with_capacity(capacity),
            children: Vec::with_capacity(capacity),
        }
    }

    /// Create a leaf node (parameter or input)
    fn leaf(&mut self, data: f64) -> usize {
        let idx = self.data.len();
        self.data.push(data);
        self.grad.push(0.0);
        self.children.push(Vec::new());
        idx
    }

    /// Create an intermediate node with children
    fn node(&mut self, data: f64, children: Vec<(usize, f64)>) -> usize {
        let idx = self.data.len();
        self.data.push(data);
        self.grad.push(0.0);
        self.children.push(children);
        idx
    }

    /// Clear tape for next iteration (reuse allocated memory)
    fn clear(&mut self) {
        self.data.clear();
        self.grad.clear();
        self.children.clear();
    }

    /// Zero all gradients
    fn zero_grad(&mut self) {
        for g in &mut self.grad {
            *g = 0.0;
        }
    }

    /// Backward pass using topological sort
    fn backward(&mut self, loss_idx: usize) {
        // Build topological order
        let mut topo = Vec::with_capacity(self.data.len());
        let mut visited = vec![false; self.data.len()];

        fn build_topo(tape: &Tape, idx: usize, topo: &mut Vec<usize>, visited: &mut [bool]) {
            if !visited[idx] {
                visited[idx] = true;
                for &(child, _) in &tape.children[idx] {
                    build_topo(tape, child, topo, visited);
                }
                topo.push(idx);
            }
        }

        build_topo(self, loss_idx, &mut topo, &mut visited);

        // Set gradient of loss to 1
        self.grad[loss_idx] = 1.0;

        // Backpropagate in reverse topological order
        for &idx in topo.iter().rev() {
            let g = self.grad[idx];
            for &(child, local_grad) in &self.children[idx] {
                self.grad[child] += local_grad * g;
            }
        }
    }
}

// ============================================================================
// Autograd Operations
// ============================================================================

fn add(tape: &mut Tape, a: usize, b: usize) -> usize {
    let data = tape.data[a] + tape.data[b];
    tape.node(data, vec![(a, 1.0), (b, 1.0)])
}

fn mul(tape: &mut Tape, a: usize, b: usize) -> usize {
    let data = tape.data[a] * tape.data[b];
    tape.node(data, vec![(a, tape.data[b]), (b, tape.data[a])])
}

fn pow(tape: &mut Tape, a: usize, exp: f64) -> usize {
    let data = tape.data[a].powf(exp);
    let local_grad = exp * tape.data[a].powf(exp - 1.0);
    tape.node(data, vec![(a, local_grad)])
}

fn log(tape: &mut Tape, a: usize) -> usize {
    let data = tape.data[a].ln();
    tape.node(data, vec![(a, 1.0 / tape.data[a])])
}

fn exp(tape: &mut Tape, a: usize) -> usize {
    let e = tape.data[a].exp();
    tape.node(e, vec![(a, e)])
}

fn relu(tape: &mut Tape, a: usize) -> usize {
    let data = tape.data[a].max(0.0);
    let local_grad = if tape.data[a] > 0.0 { 1.0 } else { 0.0 };
    tape.node(data, vec![(a, local_grad)])
}

fn neg(tape: &mut Tape, a: usize) -> usize {
    mul_const(tape, a, -1.0)
}

fn sub(tape: &mut Tape, a: usize, b: usize) -> usize {
    let neg_b = neg(tape, b);
    add(tape, a, neg_b)
}

fn div(tape: &mut Tape, a: usize, b: usize) -> usize {
    let inv_b = pow(tape, b, -1.0);
    mul(tape, a, inv_b)
}

fn mul_const(tape: &mut Tape, a: usize, c: f64) -> usize {
    let data = tape.data[a] * c;
    tape.node(data, vec![(a, c)])
}

fn add_const(tape: &mut Tape, a: usize, c: f64) -> usize {
    let data = tape.data[a] + c;
    tape.node(data, vec![(a, 1.0)])
}

// ============================================================================
// Model Parameters (using indices into tape)
// ============================================================================

struct StateDict {
    wte: Vec<Vec<usize>>,
    wpe: Vec<Vec<usize>>,
    lm_head: Vec<Vec<usize>>,
    layers: Vec<LayerParams>,
}

struct LayerParams {
    attn_wq: Vec<Vec<usize>>,
    attn_wk: Vec<Vec<usize>>,
    attn_wv: Vec<Vec<usize>>,
    attn_wo: Vec<Vec<usize>>,
    mlp_fc1: Vec<Vec<usize>>,
    mlp_fc2: Vec<Vec<usize>>,
}

impl StateDict {
    fn new(tape: &mut Tape, vocab_size: usize, n_embd: usize, block_size: usize, n_layer: usize, rng: &mut impl Rng) -> Self {
        let std = 0.08;

        let mut init_matrix = |nout: usize, nin: usize| -> Vec<Vec<usize>> {
            (0..nout)
                .map(|_| (0..nin).map(|_| tape.leaf(rng.gen::<f64>() * std)).collect())
                .collect()
        };

        let wte = init_matrix(vocab_size, n_embd);
        let wpe = init_matrix(block_size, n_embd);
        let lm_head = init_matrix(vocab_size, n_embd);

        let mut layers = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            layers.push(LayerParams {
                attn_wq: init_matrix(n_embd, n_embd),
                attn_wk: init_matrix(n_embd, n_embd),
                attn_wv: init_matrix(n_embd, n_embd),
                attn_wo: init_matrix(n_embd, n_embd),
                mlp_fc1: init_matrix(4 * n_embd, n_embd),
                mlp_fc2: init_matrix(n_embd, 4 * n_embd),
            });
        }

        StateDict { wte, wpe, lm_head, layers }
    }

    fn flatten_params(&self) -> Vec<usize> {
        let mut params = Vec::new();
        for row in &self.wte {
            params.extend(row);
        }
        for row in &self.wpe {
            params.extend(row);
        }
        for row in &self.lm_head {
            params.extend(row);
        }
        for layer in &self.layers {
            for row in &layer.attn_wq {
                params.extend(row);
            }
            for row in &layer.attn_wk {
                params.extend(row);
            }
            for row in &layer.attn_wv {
                params.extend(row);
            }
            for row in &layer.attn_wo {
                params.extend(row);
            }
            for row in &layer.mlp_fc1 {
                params.extend(row);
            }
            for row in &layer.mlp_fc2 {
                params.extend(row);
            }
        }
        params
    }
}

// ============================================================================
// Model Functions
// ============================================================================

fn linear(tape: &mut Tape, x: &[usize], w: &[Vec<usize>]) -> Vec<usize> {
    w.iter()
        .map(|wo| {
            let mut acc = tape.leaf(0.0);
            for (&xi, &wi) in x.iter().zip(wo.iter()) {
                let prod = mul(tape, xi, wi);
                acc = add(tape, acc, prod);
            }
            acc
        })
        .collect()
}

fn softmax(tape: &mut Tape, logits: &[usize]) -> Vec<usize> {
    let max_val = logits.iter().map(|&i| tape.data[i]).fold(f64::NEG_INFINITY, f64::max);

    let mut exps: Vec<usize> = Vec::with_capacity(logits.len());
    for &v in logits {
        let shifted = sub_const(tape, v, max_val);
        exps.push(exp(tape, shifted));
    }

    let mut total = tape.leaf(0.0);
    for &e in &exps {
        total = add(tape, total, e);
    }

    exps.iter().map(|&e| div(tape, e, total)).collect()
}

fn sub_const(tape: &mut Tape, a: usize, c: f64) -> usize {
    let data = tape.data[a] - c;
    tape.node(data, vec![(a, 1.0)])
}

fn rmsnorm(tape: &mut Tape, x: &[usize]) -> Vec<usize> {
    let n = x.len() as f64;

    // ms = sum(xi^2) / n
    let mut ms = tape.leaf(0.0);
    for &xi in x {
        let sq = mul(tape, xi, xi);
        ms = add(tape, ms, sq);
    }
    ms = div_const(tape, ms, n);

    // scale = (ms + 1e-5)^-0.5
    let ms_plus_eps = add_const(tape, ms, 1e-5);
    let scale = pow(tape, ms_plus_eps, -0.5);

    x.iter().map(|&xi| mul(tape, xi, scale)).collect()
}

fn div_const(tape: &mut Tape, a: usize, c: f64) -> usize {
    let data = tape.data[a] / c;
    tape.node(data, vec![(a, 1.0 / c)])
}

fn gpt(
    tape: &mut Tape,
    token_id: usize,
    pos_id: usize,
    keys: &mut Vec<Vec<Vec<usize>>>,
    values: &mut Vec<Vec<Vec<usize>>>,
    state_dict: &StateDict,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    head_dim: usize,
) -> Vec<usize> {
    // Token and position embedding
    let tok_emb = state_dict.wte[token_id].clone();
    let pos_emb = state_dict.wpe[pos_id].clone();

    let mut x: Vec<usize> = tok_emb
        .iter()
        .zip(pos_emb.iter())
        .map(|(&t, &p)| add(tape, t, p))
        .collect();
    x = rmsnorm(tape, &x);

    for li in 0..n_layer {
        let layer = &state_dict.layers[li];

        // 1) Multi-head attention block
        let x_residual = x.clone();
        x = rmsnorm(tape, &x);

        let q = linear(tape, &x, &layer.attn_wq);
        let k = linear(tape, &x, &layer.attn_wk);
        let v = linear(tape, &x, &layer.attn_wv);

        keys[li].push(k.clone());
        values[li].push(v.clone());

        let mut x_attn: Vec<usize> = (0..n_embd).map(|_| tape.leaf(0.0)).collect();

        for h in 0..n_head {
            let hs = h * head_dim;
            let q_h: Vec<usize> = q[hs..hs + head_dim].to_vec();
            let k_h: Vec<Vec<usize>> = keys[li]
                .iter()
                .map(|ki| ki[hs..hs + head_dim].to_vec())
                .collect();
            let v_h: Vec<Vec<usize>> = values[li]
                .iter()
                .map(|vi| vi[hs..hs + head_dim].to_vec())
                .collect();

            // Attention scores
            let mut attn_logits: Vec<usize> = vec![];
            for t in 0..k_h.len() {
                let mut score = tape.leaf(0.0);
                for j in 0..head_dim {
                    let prod = mul(tape, q_h[j], k_h[t][j]);
                    score = add(tape, score, prod);
                }
                attn_logits.push(div_const(tape, score, (head_dim as f64).sqrt()));
            }

            let attn_weights = softmax(tape, &attn_logits);

            for j in 0..head_dim {
                let mut out = tape.leaf(0.0);
                for t in 0..v_h.len() {
                    let prod = mul(tape, attn_weights[t], v_h[t][j]);
                    out = add(tape, out, prod);
                }
                x_attn[hs + j] = out;
            }
        }

        x = linear(tape, &x_attn, &layer.attn_wo);
        x = x.iter()
            .zip(x_residual.iter())
            .map(|(&a, &b)| add(tape, a, b))
            .collect();

        // 2) MLP block
        let x_residual = x.clone();
        x = rmsnorm(tape, &x);
        x = linear(tape, &x, &layer.mlp_fc1);
        x = x.iter().map(|&xi| relu(tape, xi)).collect();
        x = linear(tape, &x, &layer.mlp_fc2);
        x = x.iter()
            .zip(x_residual.iter())
            .map(|(&a, &b)| add(tape, a, b))
            .collect();
    }

    linear(tape, &x, &state_dict.lm_head)
}

// Inference only (no autograd, returns f64)
fn gpt_inference(
    token_id: usize,
    pos_id: usize,
    keys: &mut Vec<Vec<Vec<f64>>>,
    values: &mut Vec<Vec<Vec<f64>>>,
    state_dict_data: &StateDictData,
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
    head_dim: usize,
) -> Vec<f64> {
    let tok_emb = state_dict_data.wte[token_id].clone();
    let pos_emb = state_dict_data.wpe[pos_id].clone();

    let mut x: Vec<f64> = tok_emb.iter().zip(pos_emb.iter()).map(|(&t, &p)| t + p).collect();
    x = rmsnorm_inference(&x);

    for li in 0..n_layer {
        let layer = &state_dict_data.layers[li];

        let x_residual = x.clone();
        x = rmsnorm_inference(&x);

        let q = linear_inference(&x, &layer.attn_wq);
        let k = linear_inference(&x, &layer.attn_wk);
        let v = linear_inference(&x, &layer.attn_wv);

        keys[li].push(k.clone());
        values[li].push(v.clone());

        let mut x_attn = vec![0.0; n_embd];

        for h in 0..n_head {
            let hs = h * head_dim;
            let q_h: Vec<f64> = q[hs..hs + head_dim].to_vec();
            let k_h: Vec<Vec<f64>> = keys[li].iter().map(|ki| ki[hs..hs + head_dim].to_vec()).collect();
            let v_h: Vec<Vec<f64>> = values[li].iter().map(|vi| vi[hs..hs + head_dim].to_vec()).collect();

            let mut attn_logits = vec![0.0; k_h.len()];
            for t in 0..k_h.len() {
                for j in 0..head_dim {
                    attn_logits[t] += q_h[j] * k_h[t][j];
                }
                attn_logits[t] /= (head_dim as f64).sqrt();
            }

            let attn_weights = softmax_inference(&attn_logits);

            for j in 0..head_dim {
                for t in 0..v_h.len() {
                    x_attn[hs + j] += attn_weights[t] * v_h[t][j];
                }
            }
        }

        x = linear_inference(&x_attn, &layer.attn_wo);
        x = x.iter().zip(x_residual.iter()).map(|(&a, &b)| a + b).collect();

        let x_residual = x.clone();
        x = rmsnorm_inference(&x);
        x = linear_inference(&x, &layer.mlp_fc1);
        x = x.iter().map(|&xi| xi.max(0.0)).collect();
        x = linear_inference(&x, &layer.mlp_fc2);
        x = x.iter().zip(x_residual.iter()).map(|(&a, &b)| a + b).collect();
    }

    linear_inference(&x, &state_dict_data.lm_head)
}

fn linear_inference(x: &[f64], w: &[Vec<f64>]) -> Vec<f64> {
    w.iter().map(|wo| wo.iter().zip(x.iter()).map(|(&wi, &xi)| wi * xi).sum()).collect()
}

fn softmax_inference(logits: &[f64]) -> Vec<f64> {
    let max_val = logits.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f64> = logits.iter().map(|&v| (v - max_val).exp()).collect();
    let total: f64 = exps.iter().sum();
    exps.iter().map(|&e| e / total).collect()
}

fn rmsnorm_inference(x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|&xi| xi * xi).sum::<f64>() / x.len() as f64;
    let scale = (ms + 1e-5).powf(-0.5);
    x.iter().map(|&xi| xi * scale).collect()
}

// Data-only state dict for inference
struct StateDictData {
    wte: Vec<Vec<f64>>,
    wpe: Vec<Vec<f64>>,
    lm_head: Vec<Vec<f64>>,
    layers: Vec<LayerParamsData>,
}

struct LayerParamsData {
    attn_wq: Vec<Vec<f64>>,
    attn_wk: Vec<Vec<f64>>,
    attn_wv: Vec<Vec<f64>>,
    attn_wo: Vec<Vec<f64>>,
    mlp_fc1: Vec<Vec<f64>>,
    mlp_fc2: Vec<Vec<f64>>,
}

impl StateDictData {
    fn from_tape(tape: &Tape, state_dict: &StateDict) -> Self {
        let wte = state_dict.wte.iter()
            .map(|row| row.iter().map(|&idx| tape.data[idx]).collect())
            .collect();
        let wpe = state_dict.wpe.iter()
            .map(|row| row.iter().map(|&idx| tape.data[idx]).collect())
            .collect();
        let lm_head = state_dict.lm_head.iter()
            .map(|row| row.iter().map(|&idx| tape.data[idx]).collect())
            .collect();

        let layers = state_dict.layers.iter().map(|layer| LayerParamsData {
            attn_wq: layer.attn_wq.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
            attn_wk: layer.attn_wk.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
            attn_wv: layer.attn_wv.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
            attn_wo: layer.attn_wo.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
            mlp_fc1: layer.mlp_fc1.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
            mlp_fc2: layer.mlp_fc2.iter().map(|row| row.iter().map(|&idx| tape.data[idx]).collect()).collect(),
        }).collect();

        StateDictData { wte, wpe, lm_head, layers }
    }
}

// ============================================================================
// Main
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = rand::thread_rng();

    // Load dataset
    let docs = {
        fs::read_to_string("input.txt")?
    };

    let mut docs: Vec<String> = docs
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    docs.shuffle(&mut rng);
    println!("num docs: {}", docs.len());

    // Tokenizer
    let mut uchars: Vec<char> = docs
        .iter()
        .flat_map(|s| s.chars())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    uchars.sort();
    let bos = uchars.len();
    let vocab_size = uchars.len() + 1;
    println!("vocab size: {}", vocab_size);

    // Model config
    let n_embd: usize = 16;
    let n_head: usize = 4;
    let n_layer: usize = 1;
    let block_size: usize = 16;
    let head_dim = n_embd / n_head;

    // Create tape with pre-allocated capacity
    let mut tape = Tape::with_capacity(100_000);

    // Initialize parameters (these persist across iterations)
    let state_dict = StateDict::new(&mut tape, vocab_size, n_embd, block_size, n_layer, &mut rng);
    let params = state_dict.flatten_params();
    println!("num params: {}", params.len());

    // Adam optimizer
    let learning_rate: f64 = 0.01;
    let beta1: f64 = 0.85;
    let beta2: f64 = 0.99;
    let eps_adam: f64 = 1e-8;

    let mut m = vec![0.0; params.len()];
    let mut v = vec![0.0; params.len()];

    let num_steps = 10000;

    println!("Starting training...");

    for step in 0..num_steps {
        let doc = &docs[step % docs.len()];
        let tokens: Vec<usize> = std::iter::once(bos)
            .chain(doc.chars().map(|ch| uchars.iter().position(|&c| c == ch).unwrap_or(0)))
            .chain(std::iter::once(bos))
            .collect();

        let n = block_size.min(tokens.len() - 1);

        let mut keys = vec![vec![]; n_layer];
        let mut values = vec![vec![]; n_layer];
        let mut losses = vec![];

        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];

            let logits = gpt(
                &mut tape,
                token_id,
                pos_id,
                &mut keys,
                &mut values,
                &state_dict,
                n_embd,
                n_head,
                n_layer,
                head_dim,
            );

            let probs = softmax(&mut tape, &logits);
            let log_prob = log(&mut tape, probs[target_id]);
            let loss_t = neg(&mut tape, log_prob);
            losses.push(loss_t);
        }

        // Sum losses and average
        let mut loss = losses[0];
        for &l in &losses[1..] {
            loss = add(&mut tape, loss, l);
        }
        loss = div_const(&mut tape, loss, n as f64);

        // Backward pass
        tape.backward(loss);

        // Adam update (only update parameter nodes)
        let lr_t = learning_rate * (1.0 - step as f64 / num_steps as f64);

        for (i, &param_idx) in params.iter().enumerate() {
            let grad = tape.grad[param_idx];

            m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
            let m_hat = m[i] / (1.0 - beta1.powi((step + 1) as i32));
            let v_hat = v[i] / (1.0 - beta2.powi((step + 1) as i32));
            let update = lr_t * m_hat / (v_hat.sqrt() + eps_adam);

            tape.data[param_idx] -= update;
        }

        println!("step {:4} / {:4} | loss {:.4}", step + 1, num_steps, tape.data[loss]);

        // Clear tape for next iteration (keep parameter nodes)
        // Since parameters are at the start, we need to reset gradients only
        tape.zero_grad();

        // Reset children for non-parameter nodes by truncating
        // Parameters have no children, so we keep them
        let param_count = params.len();
        for i in param_count..tape.children.len() {
            tape.children[i].clear();
        }
        tape.data.truncate(param_count);
        tape.grad.truncate(param_count);
        tape.children.truncate(param_count);
    }

    // Extract trained parameters for inference
    let state_dict_data = StateDictData::from_tape(&tape, &state_dict);

    // Inference
    let temperature = 0.5;
    println!("\n--- inference (new, hallucinated names) ---");

    for sample_idx in 0..20 {
        let mut keys = vec![vec![]; n_layer];
        let mut values = vec![vec![]; n_layer];
        let mut token_id = bos;
        let mut sample = String::new();

        for _pos_id in 0..block_size {
            let logits = gpt_inference(
                token_id,
                _pos_id,
                &mut keys,
                &mut values,
                &state_dict_data,
                n_embd,
                n_head,
                n_layer,
                head_dim,
            );

            let logits_scaled: Vec<f64> = logits.iter().map(|&l| l / temperature).collect();
            let probs = softmax_inference(&logits_scaled);

            let weights: Vec<f64> = probs.iter().map(|&p| p.max(0.0)).collect();
            let dist = WeightedIndex::new(&weights)?;
            token_id = rng.sample(dist);

            if token_id == bos {
                break;
            }

            if let Some(&ch) = uchars.get(token_id) {
                sample.push(ch);
            }
        }

        println!("sample {:2}: {}", sample_idx + 1, sample);
    }

    Ok(())
}
