/** Hook for managing recognition state and API calls. */

import { useState, useCallback } from "react";
import type { RecognizeResponse, BatchResponse } from "../types";
import { recognizeImage, batchRecognize, formatError } from "../services/api";

interface RecognitionState {
  result: RecognizeResponse | null;
  batchResult: BatchResponse | null;
  loading: boolean;
  error: string | null;
}

export function useRecognition() {
  const [state, setState] = useState<RecognitionState>({
    result: null,
    batchResult: null,
    loading: false,
    error: null,
  });

  const recognize = useCallback(
    async (
      file: File,
      modelName: string = "crnn",
      useLanguageModel: boolean = true
    ) => {
      setState((prev) => ({ ...prev, loading: true, error: null }));
      try {
        const result = await recognizeImage(file, modelName, useLanguageModel);
        setState({ result, batchResult: null, loading: false, error: null });
        return result;
      } catch (err) {
        const errorMsg = formatError(err);
        setState((prev) => ({ ...prev, loading: false, error: errorMsg }));
        throw err;
      }
    },
    []
  );

  const recognizeBatch = useCallback(
    async (file: File, modelName: string = "crnn") => {
      setState((prev) => ({ ...prev, loading: true, error: null }));
      try {
        const batchResult = await batchRecognize(file, modelName);
        setState({
          result: null,
          batchResult,
          loading: false,
          error: null,
        });
        return batchResult;
      } catch (err) {
        const errorMsg = formatError(err);
        setState((prev) => ({ ...prev, loading: false, error: errorMsg }));
        throw err;
      }
    },
    []
  );

  const reset = useCallback(() => {
    setState({ result: null, batchResult: null, loading: false, error: null });
  }, []);

  return {
    ...state,
    recognize,
    recognizeBatch,
    reset,
  };
}
