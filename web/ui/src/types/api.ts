export interface TopScoreItem {
  esi_level: number;
  score: number;
}

export interface ReviewAssessment {
  status: "review_required" | "reference_only";
  label: string;
  reasons: string[];
  top_two: TopScoreItem[];
  decision_rule_shifted: boolean;
  score_margin: number;
  minimum_margin: number | null;
  threshold_selected_on: string | null;
  probability_calibrated: boolean;
  clinical_cutoff: boolean;
}

export interface EmergencyReport {
  esi_level: number;
  priority: string;
  recommendation: string;
}

export interface CascadeStep {
  stage: number;
  name: string;
  clinical_question: string;
  probability: number;
  threshold: number;
  status: string;
  verdict: string;
  feature_count: number;
  signals: string[];
}

export interface CascadeTrace {
  predicted_esi: number;
  probabilities: Record<string, number>;
  expected_clinical_costs: Record<string, number>;
  steps: CascadeStep[];
}

export interface PredictResponse {
  model_id: string;
  model_label: string;
  is_ordinal?: boolean;
  uses_labs: boolean;
  uses_complaint_stage4?: boolean;
  predicted_esi: number;
  scores: Record<string, number>;
  expected_clinical_costs?: Record<string, number>;
  cascade_trace?: CascadeTrace | null;
  missing_fields: string[];
  ignored_fields: string[];
  out_of_training_range_fields: string[];
  probability_calibrated: boolean;
  review: ReviewAssessment;
  emergency_report: EmergencyReport | null;
  payload: Record<string, string | number | null>;
  created_at_utc: string;
  demo_version: string;
}

export interface ConsensusSummary {
  consensus_esi: number;
  agreement_count: number;
  total_models: number;
  unanimous: boolean;
}

export interface CompareResponse {
  primary: PredictResponse;
  comparisons: PredictResponse[];
  consensus: ConsensusSummary;
  created_at_utc: string;
  demo_version: string;
}

export interface VerifiedModelHealth {
  model_id: string;
  label: string;
  algorithm: string;
  model_role?: string;
  is_ordinal?: boolean;
  uses_labs: boolean;
  uses_complaint_stage4?: boolean;
  selected_on_validation: boolean;
  is_demo_default?: boolean;
  file: string;
  sha256: string;
  size_bytes: number;
  verified: boolean;
}

export interface HealthResponse {
  status: string;
  demo_version: string;
  dataset: string;
  selected_model: string;
  runtime_versions: Record<string, string>;
  provenance: Record<string, string | boolean>;
  models_verified_count: number;
  startup_sha256_ok: boolean;
  verified_models: VerifiedModelHealth[];
  checked_at_utc: string;
}

export interface RegistryModelMeta {
  model_id: string;
  label: string;
  algorithm: string;
  strategy: string;
  uses_labs: boolean;
  selected_on_validation: boolean;
  sha256: string;
  file: string;
  has_test_metrics: boolean;
  validation_rows: number | null;
  review_policy: {
    minimum_margin: number;
    coverage: number;
    severe_coverage: number;
    selection_split: string;
  } | null;
}

export interface ExampleCase {
  id: string;
  label: string;
  source_split: string;
  observed_esi: number;
  input: Record<string, string | number | null>;
}

export interface RegistryResponse {
  demo_version: string;
  dataset: string;
  classes: number[];
  selected_model: string;
  runtime_versions: Record<string, string>;
  provenance: Record<string, string | boolean>;
  test_rows: number;
  test_patients: number;
  independent_2023_test_rows?: number;
  independent_2023_test_patients?: number;
  models: Record<string, RegistryModelMeta>;
  examples: ExampleCase[];
  categories: {
    sex: string[];
    site_id: number[];
    country: string[];
  };
  known_complaints?: string[];
  training_ranges: Record<string, { minimum: number; maximum: number }>;
  schema: {
    core_vitals: string[];
    vitals: string[];
    labs: string[];
    categorical: string[];
    input_fields: string[];
    model_features: string[];
    model_feature_count: number;
    encoded_feature_count: number;
    forbidden_columns: string[];
    bounds: Record<string, [number, number]>;
    field_labels: Record<string, string>;
    vital_names: Record<string, string>;
  };
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  "f1-score": number;
  support: number;
}

export interface EvalMetrics {
  macro_f1: number;
  macro_recall: number;
  roc_auc_macro_ovr: number;
  accuracy: number;
  recall_esi_1: number;
  recall_esi_2: number;
  quadratic_weighted_kappa?: number;
  ordinal_mae?: number;
  off_by_one_accuracy?: number;
  mean_clinical_cost?: number;
  undertriage_rate?: number;
  overtriage_rate?: number;
  critical_undertriage_to_3_5?: number;
  critical_undertriage_to_4_5?: number;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix: number[][];
  rows: number;
  severe_rows?: number;
  severe_to_3_5?: number;
  severe_undertriage_rate?: number;
}

export interface HistoricalModelSummary {
  model_id: string;
  label: string;
  algorithm: string;
  is_ordinal?: boolean;
  selected_on_validation: boolean;
  sha256: string;
  test_metrics: EvalMetrics;
  independent_2023_metrics?: EvalMetrics | null;
  validation_metrics: EvalMetrics;
  severe_audit: {
    severe_rows: number;
    severe_to_3_5: number;
    severe_to_4_5: number;
  };
  train_macro_f1?: number | null;
  decision_tuning?: {
    source: string;
    argmax_macro_f1: number;
    tuned_macro_f1: number;
    class_weights: number[];
  } | null;
  best_parameters?: Record<string, string | number | boolean | null> | null;
}

export interface StabilityStat {
  mean: number;
  std: number;
  min: number;
  max: number;
  ci95_low: number;
  ci95_high: number;
}

export interface ExperimentsSummaryResponse {
  demo_version: string;
  provenance: Record<string, string | boolean>;
  test_rows: number;
  test_patients: number;
  splits: Record<
    string,
    { rows: number; patients: number; class_counts: Record<string, number>; sha256: string }
  > | null;
  historical_models: HistoricalModelSummary[];
  independent_2023_test_rows?: number | null;
  independent_2023_test_patients?: number | null;
  v3_ordinal_summary?: Record<string, unknown> | null;
  lab_free_study?: {
    study_id: string;
    validation_rows: number;
    all_validation_rows: number;
    excluded_validation_rows: number;
    selected_template: string;
    promoted_on_validation: boolean;
    masked_reference: EvalMetrics;
    candidates: Record<string, { algorithm: string; validation_metrics: EvalMetrics }>;
    promoted_model: {
      model_id: string;
      label: string;
      algorithm: string;
      sha256: string;
      validation_metrics: EvalMetrics;
      severe_audit: { severe_rows: number; severe_to_3_5: number; severe_to_4_5: number };
    } | null;
  } | null;
  stability_study: {
    study_id: string;
    total_splits: number;
    total_encounters: number;
    total_patients: number;
    max_patient_overlap: number;
    soft_voting_rf_weight: number;
    split_winner_counts: Record<string, number>;
    models: Record<string, Record<string, StabilityStat>>;
  } | null;
  specialist_45_study: {
    study_id: string;
    base_model: string;
    base_binary_45_auc_validation: number;
    base_validation_metrics: {
      macro_f1: number;
      f1_esi_4: number;
      f1_esi_5: number;
      recall_esi_5: number;
    };
    promoted_on_validation: boolean;
    candidates: Record<
      string,
      {
        algorithm: string;
        oof_macro_f1: number;
        val_macro_f1: number;
        val_f1_esi_4: number;
        val_f1_esi_5: number;
        val_recall_esi_5: number;
        binary_roc_auc_oof: number;
        binary_roc_auc_val: number;
        eligible_for_promotion: boolean;
      }
    >;
  } | null;
  balancing_study: {
    study_id: string;
    promoted_on_validation: boolean;
    selected_algorithm: string;
    selected_strategy: string;
    new_test_inference: boolean;
  } | null;
}

export interface BatchRowResult {
  row_index: number;
  ok: boolean;
  error: string | null;
  predicted_esi: number | null;
  scores: Record<string, number> | null;
  review_status: string | null;
  review_reasons: string[];
  decision_rule_shifted: boolean | null;
  emergency_priority: string | null;
  missing_fields: string[];
}

export interface BatchResponse {
  model_id: string;
  model_label: string;
  uses_labs: boolean;
  total_rows: number;
  succeeded_rows: number;
  failed_rows: number;
  review_required_rows: number;
  esi_distribution: Record<string, number>;
  stripped_forbidden_columns: string[];
  ignored_extra_columns: string[];
  rows: BatchRowResult[];
  created_at_utc: string;
  demo_version: string;
}
