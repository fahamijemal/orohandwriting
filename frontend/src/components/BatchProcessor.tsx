/** Batch processing component for multiple document images. */

import React, { useState } from "react";
import { useDropzone } from "react-dropzone";
import {
  Archive,
  Play,
  Download,
  CheckCircle,
  XCircle,
  Loader2,
} from "lucide-react";
import { useRecognition } from "../hooks/useRecognition";

export default function BatchProcessor() {
  const [zipFile, setZipFile] = useState<File | null>(null);
  const [modelName, setModelName] = useState("crnn");
  const { batchResult, loading, error, recognizeBatch } = useRecognition();

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop: (files) => files[0] && setZipFile(files[0]),
    accept: { "application/zip": [".zip"] },
    multiple: false,
  });

  const handleProcess = async () => {
    if (!zipFile) return;
    await recognizeBatch(zipFile, modelName);
  };

  const downloadResults = () => {
    if (!batchResult) return;
    const blob = new Blob([JSON.stringify(batchResult, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "batch_results.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadCSV = () => {
    if (!batchResult) return;
    const lines = ["filename,text,confidence,num_lines"];
    for (const item of batchResult.results) {
      const escapedText = `"${item.result.full_text.replace(/"/g, '""')}"`;
      lines.push(
        `${item.filename},${escapedText},${item.result.average_confidence.toFixed(3)},${item.result.num_lines}`
      );
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "batch_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Upload Zone */}
      <div
        {...getRootProps()}
        className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 cursor-pointer transition-colors ${
          isDragActive
            ? "border-primary-500 bg-primary-50"
            : zipFile
              ? "border-green-300 bg-green-50"
              : "border-gray-300 bg-white hover:border-primary-400"
        }`}
      >
        <input {...getInputProps()} />
        <Archive
          className={`mb-3 h-10 w-10 ${zipFile ? "text-green-600" : "text-gray-400"}`}
        />
        {zipFile ? (
          <p className="text-sm font-medium text-green-700">{zipFile.name}</p>
        ) : (
          <>
            <p className="text-sm font-medium text-gray-700">
              Upload a ZIP file containing document images
            </p>
            <p className="mt-1 text-xs text-gray-500">
              Supported formats: JPG, PNG, TIFF
            </p>
          </>
        )}
      </div>

      {/* Controls */}
      <div className="flex items-center gap-4">
        <select
          value={modelName}
          onChange={(e) => setModelName(e.target.value)}
          className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
        >
          <option value="crnn">CRNN</option>
          <option value="trocr">TrOCR</option>
        </select>

        <button
          onClick={handleProcess}
          disabled={!zipFile || loading}
          className="btn-primary gap-2"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Play className="h-4 w-4" />
          )}
          {loading ? "Processing..." : "Process Batch"}
        </button>
      </div>

      {/* Error */}
      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Results */}
      {batchResult && (
        <div className="card space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold">Batch Results</h3>
            <div className="flex gap-2">
              <button onClick={downloadResults} className="btn-secondary gap-1.5 text-xs">
                <Download className="h-3.5 w-3.5" />
                JSON
              </button>
              <button onClick={downloadCSV} className="btn-secondary gap-1.5 text-xs">
                <Download className="h-3.5 w-3.5" />
                CSV
              </button>
            </div>
          </div>

          {/* Summary */}
          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-lg bg-green-50 p-3 text-center">
              <p className="text-xl font-bold text-green-700">
                {batchResult.processed}
              </p>
              <p className="text-xs text-green-600">Processed</p>
            </div>
            <div className="rounded-lg bg-red-50 p-3 text-center">
              <p className="text-xl font-bold text-red-700">
                {batchResult.failed}
              </p>
              <p className="text-xs text-red-600">Failed</p>
            </div>
            <div className="rounded-lg bg-gray-50 p-3 text-center">
              <p className="text-xl font-bold text-gray-700">
                {(batchResult.total_processing_time_ms / 1000).toFixed(1)}s
              </p>
              <p className="text-xs text-gray-500">Total Time</p>
            </div>
          </div>

          {/* Per-file results */}
          <div className="max-h-96 overflow-y-auto space-y-2">
            {batchResult.results.map((item, idx) => (
              <div
                key={idx}
                className="flex items-start gap-3 rounded-lg border border-gray-100 p-3"
              >
                {item.result.success ? (
                  <CheckCircle className="mt-0.5 h-4 w-4 shrink-0 text-green-500" />
                ) : (
                  <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-500" />
                )}
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-medium text-gray-700 truncate">
                    {item.filename}
                  </p>
                  <p className="mt-1 text-xs text-gray-500 truncate">
                    {item.result.full_text || "No text recognized"}
                  </p>
                </div>
                <span className="text-xs text-gray-400">
                  {item.result.num_lines} lines
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
