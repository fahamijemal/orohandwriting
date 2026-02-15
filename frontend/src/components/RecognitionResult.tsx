/** Display OCR recognition results with confidence indicators. */

import React from "react";
import { CheckCircle, AlertCircle, Copy, Download } from "lucide-react";
import type { RecognizeResponse } from "../types";

interface RecognitionResultProps {
  result: RecognizeResponse;
}

function confidenceColor(confidence: number): string {
  if (confidence >= 0.9) return "text-green-600 bg-green-50";
  if (confidence >= 0.7) return "text-yellow-600 bg-yellow-50";
  return "text-red-600 bg-red-50";
}

function confidenceLabel(confidence: number): string {
  if (confidence >= 0.9) return "High";
  if (confidence >= 0.7) return "Medium";
  return "Low";
}

export default function RecognitionResult({
  result,
}: RecognitionResultProps) {
  const copyToClipboard = () => {
    navigator.clipboard.writeText(result.full_text);
  };

  const downloadText = () => {
    const blob = new Blob([result.full_text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "recognized_text.txt";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="card space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold text-gray-900">
          Recognition Result
        </h3>
        <div className="flex items-center gap-2">
          <button
            onClick={copyToClipboard}
            className="btn-secondary gap-1.5 text-xs"
            title="Copy to clipboard"
          >
            <Copy className="h-3.5 w-3.5" />
            Copy
          </button>
          <button
            onClick={downloadText}
            className="btn-secondary gap-1.5 text-xs"
            title="Download as text file"
          >
            <Download className="h-3.5 w-3.5" />
            Export
          </button>
        </div>
      </div>

      {/* Summary Stats */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-lg bg-gray-50 p-3 text-center">
          <p className="text-2xl font-bold text-primary-600">
            {result.num_lines}
          </p>
          <p className="text-xs text-gray-500">Lines</p>
        </div>
        <div className="rounded-lg bg-gray-50 p-3 text-center">
          <p className="text-2xl font-bold text-primary-600">
            {(result.average_confidence * 100).toFixed(1)}%
          </p>
          <p className="text-xs text-gray-500">Avg Confidence</p>
        </div>
        <div className="rounded-lg bg-gray-50 p-3 text-center">
          <p className="text-2xl font-bold text-primary-600">
            {result.processing_time_ms.toFixed(0)}
          </p>
          <p className="text-xs text-gray-500">Time (ms)</p>
        </div>
        <div className="rounded-lg bg-gray-50 p-3 text-center">
          <p className="text-2xl font-bold text-primary-600 uppercase">
            {result.model_used}
          </p>
          <p className="text-xs text-gray-500">Model</p>
        </div>
      </div>

      {/* Full Text */}
      <div>
        <h4 className="mb-2 text-sm font-medium text-gray-700">
          Recognized Text
        </h4>
        <div className="rounded-lg border border-gray-200 bg-gray-50 p-4 font-mono text-sm leading-relaxed whitespace-pre-wrap">
          {result.full_text || (
            <span className="text-gray-400 italic">No text recognized</span>
          )}
        </div>
      </div>

      {/* Per-line Results */}
      {result.lines.length > 0 && (
        <div>
          <h4 className="mb-2 text-sm font-medium text-gray-700">
            Line-by-Line Results
          </h4>
          <div className="space-y-2">
            {result.lines.map((line, idx) => (
              <div
                key={idx}
                className="flex items-start gap-3 rounded-lg border border-gray-100 bg-white p-3"
              >
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                  {idx + 1}
                </span>
                <div className="min-w-0 flex-1">
                  <p className="font-mono text-sm">{line.text}</p>
                  {line.raw_text && line.raw_text !== line.text && (
                    <p className="mt-1 text-xs text-gray-400 line-through">
                      {line.raw_text}
                    </p>
                  )}
                </div>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-xs font-medium ${confidenceColor(line.confidence)}`}
                >
                  {(line.confidence * 100).toFixed(0)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
