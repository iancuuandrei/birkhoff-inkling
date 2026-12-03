import rawData from "../../results/ablation_results.json";

export interface RunResult {
  id: string;
  preset: string;
  label: string;
  short: string;
  tokenizer: string;
  physical_layers: number;
  logical_layers: number;
  total_params: number;
  backbone_params: number;
  engram_params: number;
  eff_active_params: number;
  tokens: number;
  flops_per_token: number;
  throughput_tok_s: number;
  peak_vram_gb: number;
  best_val_loss: number;
  eval_val_loss: number;
  utf8_bpb: number;
  eval_ppl: number;
  final_norm_max: number;
  val_curve?: [number, number][];
  loop_extrapolation?: Record<string, number>;
}

export interface BootstrapRow {
  comparison: string;
  key: string;
  mean_delta: number;
  ci95_low: number;
  ci95_high: number;
  p_value_one_sided: number;
}

export interface AblationDataset {
  generated_utc: string;
  pipeline_mode: string;
  dataset: string;
  hardware: {
    gpu: string;
    vram_gb: number;
    compute_capability: string;
    dtype: string;
    torch_compile: boolean;
    cpp20_native: boolean;
  };
  runs: RunResult[];
  paired_bootstrap: BootstrapRow[];
}

export const DATA = rawData as AblationDataset;

export function getRun(id: string): RunResult {
  const found = DATA.runs.find((r) => r.id === id);
  if (!found) throw new Error(`Missing run ${id}`);
  return found;
}

export const TOKENS_PER_STEP = 262_144;
