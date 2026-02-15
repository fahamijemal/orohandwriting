/** API client for the OroHandwriting backend. */

import axios, { AxiosInstance, AxiosError } from "axios";
import type {
  RecognizeResponse,
  BatchResponse,
  HealthResponse,
  ModelsResponse,
  AnnotationSubmission,
} from "../types";

const API_BASE = "/api";

const client: AxiosInstance = axios.create({
  baseURL: API_BASE,
  timeout: 120000, // 2 min timeout for large batch jobs
});

/** Recognize text from a single document image. */
export async function recognizeImage(
  file: File,
  modelName: string = "crnn",
  useLanguageModel: boolean = true
): Promise<RecognizeResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_name", modelName);
  formData.append("use_language_model", String(useLanguageModel));

  const response = await client.post<RecognizeResponse>(
    "/recognize",
    formData,
    {
      headers: { "Content-Type": "multipart/form-data" },
    }
  );
  return response.data;
}

/** Batch recognize text from a ZIP file of images. */
export async function batchRecognize(
  file: File,
  modelName: string = "crnn"
): Promise<BatchResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_name", modelName);

  const response = await client.post<BatchResponse>("/batch", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return response.data;
}

/** Check API health status. */
export async function getHealth(): Promise<HealthResponse> {
  const response = await client.get<HealthResponse>("/health");
  return response.data;
}

/** List available models. */
export async function getModels(): Promise<ModelsResponse> {
  const response = await client.get<ModelsResponse>("/models");
  return response.data;
}

/** Submit an annotation correction. */
export async function submitAnnotation(
  annotation: AnnotationSubmission
): Promise<{ success: boolean; message: string }> {
  const response = await client.post("/annotate", annotation);
  return response.data;
}

/** Format API errors for display. */
export function formatError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosError = error as AxiosError<{ detail?: string }>;
    if (axiosError.response?.data?.detail) {
      return axiosError.response.data.detail;
    }
    if (axiosError.response?.status === 503) {
      return "Model not loaded. Please ensure the API server is running with a trained model.";
    }
    if (axiosError.code === "ECONNREFUSED" || axiosError.code === "ERR_NETWORK") {
      return "Cannot connect to API server. Please ensure it is running on port 8000.";
    }
    return axiosError.message;
  }
  return String(error);
}
