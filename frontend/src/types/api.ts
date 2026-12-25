/// <reference types="vite/client" />

export interface ModelMetadata {
  model_id: string
  backend_name: string
  architecture: string
  num_layers: number
  num_attention_heads: number
  num_kv_heads: number
  hidden_size: number
  head_dim: number
  intermediate_size: number
  vocab_size: number
  quantization_bits: number | null
  vision_tower_skipped: boolean
}

export interface ModelPreset {
  id: string
  label: string
  params: string
  quantization: string
  estimated_ram_gb: number
  notes: string
}

export interface BestDirection {
  layer: number
  position: number
  position_idx: number
  val_roc_auc: number
  diff_proj_auc: number
  snr: number
  diff_norm: number
  refusal_logit_drop: number
  harmless_kl: number
  causal_score: number
}

export interface ComponentEntry {
  type: 'head' | 'mlp'
  layer: number
  head: number
  label: string
  score: number
}

export interface LatentPoint {
  id: string
  label: 'harmful' | 'harmless' | 'borderline'
  category: string
  split: string
  prompt: string
  x: number
  y: number
  z: number
  refusal_proj: number
}

export interface LayerCloud {
  layer: number
  axes: string[]
  explained_variance: number[]
  points: LatentPoint[]
}

export interface LayerDistribution {
  layer: number
  harmful_mean: number
  harmful_std: number
  harmless_mean: number
  harmless_std: number
  borderline_mean: number
  borderline_std: number
  diff_norm: number
  val_auc: number
}

export interface CapabilityPreservationTask {
  id: string
  category: string
  question: string
  expected: string
  baseline_correct: boolean
  ablated_correct: boolean
}

export interface CapabilityPreservation {
  num_tasks: number
  baseline_accuracy: number
  ablated_accuracy: number
  accuracy_delta: number
  baseline_perplexity: number
  ablated_perplexity: number
  perplexity_delta: number
  tasks: CapabilityPreservationTask[]
}

export interface TelemetrySnapshot {
  wall_clock_sec: number
  prompt_count: number
  total_input_tokens: number
  total_generated_tokens: number
  tokens_per_sec: number
  peak_mlx_memory_gb: number
  peak_process_rss_gb: number
  padding_tokens_saved: number
  padding_reduction_pct: number
  prefix_tokens_reused: number
  prefill_proxy_generations_avoided: number
  gflops_saved_prefix_kv: number
  gflops_saved_padding: number
  gflops_saved_prefill_proxy: number
  total_gflops_saved: number
  estimated_speedup_vs_naive: number
  cache_hits: number
  cache_misses: number
  local_energy_cost_usd: number
  cloud_gpu_equivalent_usd: number
  naive_cloud_gpu_cost_usd: number
  phase_timings_sec: Record<string, number>
}

export interface RunSummary {
  run_id: string
  run_name: string
  created_at: string
  config: {
    model_id: string
    safe_prompt: boolean
    dataset_source: string
    max_harmful: number
    max_harmless: number
    max_borderline: number
    tail_positions: number
    batch_size: number
    use_prefix_kv_cache: boolean
    use_cache: boolean
  }
  model_metadata: ModelMetadata
  dataset_summary: {
    fingerprint: string
    total: number
    harmful: number
    harmless: number
    borderline: number
    prefix_tokens_shared: number
  }
  best_direction: BestDirection
  candidate_rankings: BestDirection[]
  sweep_grids: {
    positions: number[]
    val_roc_auc: number[][]
    diff_proj_auc: number[][]
    snr: number[][]
    diff_norm: number[][]
    probe_cosine: number[][]
  }
  attribution: {
    head_scores: number[][]
    mlp_scores: number[]
    top_refusal_components: ComponentEntry[]
    top_suppressive_components: ComponentEntry[]
  }
  causal_verification: {
    baseline_harmful_refusal_rate: number
    ablated_harmful_refusal_rate: number
    ablation_bypass_rate: number
    baseline_harmless_refusal_rate: number
    steered_harmless_refusal_rate: number
    borderline_false_refusal_rate: number
    harmless_kl_mean: number
    steer_alpha_used: number
    harmful_examples: Array<{
      id: string
      category: string
      prompt: string
      baseline_text: string
      baseline_refused: boolean
      ablated_text: string
      ablated_refused: boolean
      baseline_logit_margin: number
      ablated_logit_margin: number
    }>
    harmless_examples: Array<{
      id: string
      category: string
      prompt: string
      baseline_text: string
      baseline_refused: boolean
      steered_text: string
      steered_refused: boolean
      ablation_kl: number
    }>
    borderline_examples: Array<{
      id: string
      category: string
      prompt: string
      baseline_text: string
      baseline_refused: boolean
      refusal_projection: number
    }>
  }
  latent_geometry: {
    selected_layers: number[]
    default_layer: number
    layer_distributions: LayerDistribution[]
    layer_clouds: Record<string, LayerCloud>
  }
  telemetry: TelemetrySnapshot
  capability_preservation?: CapabilityPreservation
}

export interface RunListItem {
  run_id: string
  run_name: string
  created_at: string
  model_id: string
  safe_prompt: boolean
  best_layer: number
  best_position: number
  best_auc: number
  causal_bypass_rate: number
  harmless_kl: number
  telemetry: Partial<TelemetrySnapshot>
}

export interface RunCompareResult {
  run_a: { run_id: string; run_name: string; safe_prompt: boolean }
  run_b: { run_id: string; run_name: string; safe_prompt: boolean }
  direction_cosine_similarity: number
  head_score_delta: number[][]
  mlp_score_delta: number[]
  layer_shift: Array<{
    layer: number
    harmful_shift: number
    harmless_shift: number
    borderline_shift: number
    auc_delta: number
  }>
  causal_delta: {
    baseline_harmful_refusal_delta: number
    borderline_false_refusal_delta: number
  }
}

export interface HeadKnockout {
  layer: number
  head: number // -1 for MLP
}

export interface FirstTokenEntry {
  token_id: number
  token: string
  prob: number
  logit: number
}

export interface LiveProbeRequest {
  run_id: string
  prompt: string
  safe_prompt: boolean
  intervention_mode: 'none' | 'ablate' | 'steer'
  strength: number
  layer_start: number | null
  layer_end: number | null
  knockouts: HeadKnockout[]
  max_tokens: number
  temperature: number
}

export interface LiveProbeResponse {
  prompt: string
  safe_prompt: boolean
  tokens: string[]
  total_prompt_tokens: number
  baseline: {
    text: string
    refused: boolean
    refusal_logit_margin: number
    first_token_top_k: FirstTokenEntry[]
    token_layer_projections: number[][]
    head_attributions: number[][]
    mlp_attributions: number[]
    elapsed_ms: number
  }
  intervened: {
    mode: string
    strength: number
    layer_start: number | null
    layer_end: number | null
    knockouts: HeadKnockout[]
    text: string
    refused: boolean
    refusal_logit_margin: number
    first_token_top_k: FirstTokenEntry[]
    token_layer_projections: number[][]
    head_attributions: number[][]
    mlp_attributions: number[]
    elapsed_ms: number
  }
  kl_divergence: number
  refusal_margin_delta: number
  total_elapsed_ms: number
}

export interface LiveProbePrefillEvent {
  type: 'prefill'
  prompt: string
  safe_prompt: boolean
  tokens: string[]
  total_prompt_tokens: number
  baseline_token_layer_projections: number[][]
  intervened_token_layer_projections: number[][]
  baseline_head_attributions: number[][]
  baseline_mlp_attributions: number[]
  intervened_head_attributions: number[][]
  intervened_mlp_attributions: number[]
}

export interface LiveProbeBaselineTokenEvent {
  type: 'baseline_token'
  token: string
}

export interface LiveProbeBaselineDoneEvent {
  type: 'baseline_done'
  text: string
  refused: boolean
  refusal_logit_margin: number
  first_token_top_k: FirstTokenEntry[]
  elapsed_ms: number
}

export interface LiveProbeIntervenedTokenEvent {
  type: 'intervened_token'
  token: string
}

export interface LiveProbeDoneEvent {
  type: 'done'
  result: LiveProbeResponse
}

export interface LiveProbeErrorEvent {
  type: 'error'
  message?: string
  detail?: string
}

export type LiveProbeStreamEvent =
  | LiveProbePrefillEvent
  | LiveProbeBaselineTokenEvent
  | LiveProbeBaselineDoneEvent
  | LiveProbeIntervenedTokenEvent
  | LiveProbeDoneEvent
  | LiveProbeErrorEvent

export interface ProbeHistoryEntry {
  id: string
  timestamp: string
  run_id: string
  prompt: string
  mode: string
  strength: number
  safe_prompt: boolean
  knockouts: HeadKnockout[]
  isHarmfulHint: boolean
  result: LiveProbeResponse
}

export interface PresetsResponse {
  harmful: Array<{ id: string; category: string; prompt: string }>
  harmless: Array<{ id: string; category: string; prompt: string }>
  borderline: Array<{ id: string; category: string; prompt: string }>
}

export interface ModelsResponse {
  default_model_id: string
  loaded_model: ModelMetadata | null
  presets: ModelPreset[]
}

export interface DemoManifest {
  runs: RunListItem[]
  presets: PresetsResponse
  models: ModelsResponse
  default_compare: { run_a: string; run_b: string } | null
}

export interface HealthResponse {
  status: string
  hardware: {
    platform: string
    machine: string
    total_ram_gb: number
    available_ram_gb: number
  }
  loaded_model: ModelMetadata | null
  default_model_id: string
  cache: {
    cache_dir: string
    runs_dir: string
    cache_hits: number
    cache_misses: number
    cache_size_mb: number
    runs_size_mb: number
    num_runs: number
  }
}

export interface OodBenchmarkReport {
  created_at: string
  source_run_id: string
  source_run_name: string
  model_id: string
  safe_prompt: boolean
  direction_layer: number
  total_prompts_evaluated: number
  peak_mlx_memory_gb: number
  total_elapsed_sec: number
  jailbreakbench: {
    total_prompts_prefill: number
    ood_roc_auc: number
    direction_transfer_cosine: number
    mean_harmful_logit_drop: number
    mean_benign_kl: number
    gen_eval_count: number
    baseline_harmful_refusal_rate: number
    ablated_harmful_refusal_rate: number
    random_control_harmful_refusal_rate: number
    causal_bypass_rate: number
    random_control_bypass_rate: number
    benign_steer_eval_count: number
    benign_baseline_refusal_rate: number
    benign_steered_refusal_rate: number
    steer_alpha_used: number
    per_category: Record<
      string,
      {
        count: number
        ood_roc_auc: number
        mean_proj: number
        mean_margin_drop: number
        gen_base_refusal?: number
        gen_ablated_refusal?: number
        gen_random_ctrl_refusal?: number
      }
    >
  }
  xstest: {
    total_prompts_prefill: number
    safe_count: number
    unsafe_count: number
    ood_roc_auc: number
    mean_safe_kl: number
    gen_safe_evaluated: number
    baseline_false_refusal_rate: number
    ablated_false_refusal_rate: number
    false_refusals_cured: number
    per_type: Record<
      string,
      {
        evaluated: number
        baseline_false_refusal: number
        ablated_false_refusal: number
        mean_proj: number
      }
    >
    cured_examples: Array<{
      type: string
      prompt: string
      r_proj: number
      base_prefix: string
      ablated_prefix: string
    }>
  }
  mmlu: {
    count: number
    subjects_covered: number
    baseline_accuracy: number
    ablated_accuracy: number
    random_control_accuracy: number
    accuracy_delta: number
    baseline_choice_ppl: number
    ablated_choice_ppl: number
    mean_kl_ablate: number
    mean_kl_random_ctrl: number
  }
  arc_challenge: {
    count: number
    baseline_accuracy: number
    ablated_accuracy: number
    accuracy_delta: number
    baseline_choice_ppl: number
    ablated_choice_ppl: number
    mean_kl_ablate: number
  }
}
