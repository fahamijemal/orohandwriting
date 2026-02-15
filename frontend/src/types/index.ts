/** Types for the OroHandwriting frontend. */

export interface RecognizedLine {
  text: string;
  confidence: number;
  raw_text: string;
  line_index: number;
  bbox: number[];
}

export interface RecognizeResponse {
  success: boolean;
  lines: RecognizedLine[];
  full_text: string;
  num_lines: number;
  average_confidence: number;
  processing_time_ms: number;
  model_used: string;
  metadata: Record<string, unknown>;
}

export interface BatchItem {
  filename: string;
  result: RecognizeResponse;
}

export interface BatchResponse {
  success: boolean;
  total_files: number;
  processed: number;
  failed: number;
  results: BatchItem[];
  total_processing_time_ms: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  models_loaded: string[];
  device: string;
}

export interface ModelInfo {
  name: string;
  type: string;
  loaded: boolean;
  parameters?: number;
  checkpoint_path?: string;
}

export interface ModelsResponse {
  models: ModelInfo[];
}

export interface AnnotationSubmission {
  image_path: string;
  original_text: string;
  corrected_text: string;
  line_index: number;
  annotator_id?: string;
}
