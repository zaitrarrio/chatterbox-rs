//! Autoregressive sampling: temperature / top-p / min-p / top-k /
//! repetition penalty, classifier-free guidance, multinomial sampling.
//!
//! Order matches upstream `T3.inference` (English):
//! repetition-penalty → temperature → min-p → top-p → `torch.multinomial`.
//! CFG combine is `logits = cond + cfg * (cond - uncond)` (default 0.5).
//!
//! RNG is a small xorshift64 — deterministic given a seed, no `rand` dep
//! (lean wasm). The HiFT vocoder's source module has its own noise needs;
//! see `vocoder.rs`.

/// Deterministic xorshift64 RNG (also used by `Tensor::rand`).
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Uniform float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32
    }

    /// Standard normal via Box–Muller (vocoder noise).
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Sampling parameters (one row of logits).
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize, // 0 = disabled
    pub min_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.05,
            repetition_penalty: 1.2,
        }
    }
}

/// Apply repetition penalty in place (HF `RepetitionPenaltyLogitsProcessor`):
/// for each previously generated token, `logit /= penalty` if positive,
/// `logit *= penalty` if negative.
pub fn apply_repetition_penalty(logits: &mut [f32], generated: &[i64], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    for &tok in generated {
        if tok < 0 || tok as usize >= logits.len() {
            continue;
        }
        let l = &mut logits[tok as usize];
        if *l > 0.0 {
            *l /= penalty;
        } else {
            *l *= penalty;
        }
    }
}

/// Divide logits by temperature.
pub fn apply_temperature(logits: &mut [f32], temperature: f32) {
    if temperature <= 0.0 {
        return; // caller handles greedy
    }
    let inv = 1.0 / temperature;
    for l in logits.iter_mut() {
        *l *= inv;
    }
}

/// Zero out (set to -inf) logits whose probability is below `min_p * max_prob`.
/// Probabilities are computed from the current (post-temperature) logits.
pub fn apply_min_p(logits: &mut [f32], min_p: f32) {
    if min_p <= 0.0 {
        return;
    }
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    // Top probability after the max-shift is 1/sum; threshold is relative to it.
    let mut sum = 0.0f32;
    for &l in logits.iter() {
        sum += (l - max).exp();
    }
    for l in logits.iter_mut() {
        let p = (*l - max).exp() / sum;
        if p < min_p * (1.0 / sum) {
            // min_p is relative to the TOP probability, which is 1/sum
            // (the max logit has prob 1/sum after the max-shift).
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Keep the smallest set of top tokens whose cumulative probability ≥ top_p.
/// `logits` are modified in place (-inf outside the set).
pub fn apply_top_p(logits: &mut [f32], top_p: f32) {
    if top_p >= 1.0 {
        return;
    }
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let mut sum = 0.0f32;
    for &l in logits.iter() {
        sum += (l - max).exp();
    }
    let mut cum = 0.0f32;
    let mut keep = vec![false; logits.len()];
    for &i in &idx {
        let p = (logits[i] - max).exp() / sum;
        cum += p;
        keep[i] = true;
        if cum >= top_p {
            break;
        }
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if !keep[i] {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Keep only the top-k logits.
pub fn apply_top_k(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let keep: std::collections::HashSet<usize> = idx[..top_k].iter().copied().collect();
    for (i, l) in logits.iter_mut().enumerate() {
        if !keep.contains(&i) {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// Turbo logits pipeline (upstream `T3.inference_turbo`, `t3.py:393`):
/// temperature → top-k → top-p → repetition penalty — note the order
/// differs from the English path (repetition penalty LAST here, and
/// there is no min_p). Returns the sampled token id.
pub fn sample_token_turbo(
    logits: &[f32],
    generated: &[i64],
    params: SamplingParams,
    rng: &mut Rng,
) -> i64 {
    let mut l = logits.to_vec();
    if params.temperature > 0.0 && params.temperature != 1.0 {
        apply_temperature(&mut l, params.temperature);
    }
    apply_top_k(&mut l, params.top_k);
    apply_top_p(&mut l, params.top_p);
    apply_repetition_penalty(&mut l, generated, params.repetition_penalty);
    // Softmax + multinomial (temperature 0 still samples from raw logits,
    // matching HF: no TemperatureLogitsWarper is added for temp == 0).
    let max = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut probs: Vec<f32> = l.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut u = rng.next_f32();
    for (i, p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i as i64;
        }
    }
    (probs.len() - 1) as i64
}
/// Returns the sampled token id. `generated` is the history for the
/// repetition penalty (prompt + generated so far, upstream passes the full
/// generated sequence).
pub fn sample_token(
    logits: &[f32],
    generated: &[i64],
    params: SamplingParams,
    rng: &mut Rng,
) -> i64 {
    let mut l = logits.to_vec();
    apply_repetition_penalty(&mut l, generated, params.repetition_penalty);
    if params.temperature <= 0.0 {
        // Greedy.
        return l
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i as i64)
            .unwrap_or(0);
    }
    apply_temperature(&mut l, params.temperature);
    apply_min_p(&mut l, params.min_p);
    apply_top_p(&mut l, params.top_p);
    apply_top_k(&mut l, params.top_k);
    // Softmax + multinomial.
    let max = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut probs: Vec<f32> = l.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0; // degenerate — caller treats as EOS-adjacent fallback
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut u = rng.next_f32();
    for (i, p) in probs.iter().enumerate() {
        u -= p;
        if u <= 0.0 {
            return i as i64;
        }
    }
    (probs.len() - 1) as i64
}

/// CFG combine: `cond + cfg_weight * (cond - uncond)`.
pub fn cfg_combine(cond: &[f32], uncond: &[f32], cfg_weight: f32) -> Vec<f32> {
    debug_assert_eq!(cond.len(), uncond.len());
    cond.iter()
        .zip(uncond.iter())
        .map(|(c, u)| c + cfg_weight * (c - u))
        .collect()
}

/// Drop invalid speech tokens (upstream `drop_invalid_tokens`): keep ids < 6561.
pub fn drop_invalid_tokens(tokens: &[i64]) -> Vec<i64> {
    tokens
        .iter()
        .copied()
        .filter(|&t| t >= 0 && t < crate::config::SPEECH_VOCAB_SIZE as i64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let logits = vec![0.1, 5.0, 0.2];
        let mut rng = Rng::new(1);
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample_token(&logits, &[], params, &mut rng), 1);
    }

    #[test]
    fn repetition_penalty_suppresses() {
        let mut logits = vec![2.0, 2.0];
        apply_repetition_penalty(&mut logits, &[0], 2.0);
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], 2.0);
    }

    #[test]
    fn top_p_keeps_mass() {
        // probs ≈ [0.7, 0.2, 0.1]; top_p 0.75 keeps first two.
        let mut logits = vec![1.0, -0.25, -0.95];
        apply_top_p(&mut logits, 0.75);
        assert!(logits[2] == f32::NEG_INFINITY);
        assert!(logits[0] > f32::NEG_INFINITY && logits[1] > f32::NEG_INFINITY);
    }

    #[test]
    fn cfg_combine_math() {
        let c = cfg_combine(&[2.0, 0.0], &[1.0, 1.0], 0.5);
        assert_eq!(c, vec![2.5, -0.5]);
    }

    #[test]
    fn min_p_cuts_tail() {
        let mut logits = vec![3.0, 0.0, -5.0];
        apply_min_p(&mut logits, 0.05);
        // top prob ≈ e^3/(e^3+e^0+e^-5) ≈ 0.95; 0.05*0.95 ≈ 0.0476; p(0.0)≈0.047 < thresh → cut
        assert!(logits[2] == f32::NEG_INFINITY);
        assert!(logits[0] > f32::NEG_INFINITY);
    }

    #[test]
    fn sample_deterministic_with_seed() {
        let logits = vec![1.0, 2.0, 3.0, 0.5];
        let params = SamplingParams::default();
        let a = sample_token(&logits, &[], params, &mut Rng::new(7));
        let b = sample_token(&logits, &[], params, &mut Rng::new(7));
        assert_eq!(a, b);
    }
}
