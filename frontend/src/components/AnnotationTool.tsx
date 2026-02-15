/** Annotation tool for correcting OCR results and building ground truth. */

import React, { useState } from "react";
import { Save, Edit3, Check, X } from "lucide-react";
import { submitAnnotation } from "../services/api";
import type { RecognizeResponse } from "../types";

interface AnnotationToolProps {
  result: RecognizeResponse;
  imagePath?: string;
}

export default function AnnotationTool({
  result,
  imagePath = "",
}: AnnotationToolProps) {
  const [corrections, setCorrections] = useState<Record<number, string>>({});
  const [editingLine, setEditingLine] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  const startEditing = (lineIndex: number) => {
    setEditingLine(lineIndex);
    if (!(lineIndex in corrections)) {
      setCorrections((prev) => ({
        ...prev,
        [lineIndex]: result.lines[lineIndex].text,
      }));
    }
  };

  const cancelEditing = () => {
    if (editingLine !== null) {
      const newCorrections = { ...corrections };
      if (newCorrections[editingLine] === result.lines[editingLine].text) {
        delete newCorrections[editingLine];
      }
      setCorrections(newCorrections);
    }
    setEditingLine(null);
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      for (const [lineIdx, correctedText] of Object.entries(corrections)) {
        const idx = parseInt(lineIdx);
        if (correctedText !== result.lines[idx].text) {
          await submitAnnotation({
            image_path: imagePath,
            original_text: result.lines[idx].text,
            corrected_text: correctedText,
            line_index: idx,
          });
        }
      }
      setSaved(true);
      setTimeout(() => setSaved(false), 3000);
    } catch {
      // Error handled by API client
    } finally {
      setSaving(false);
    }
  };

  const hasCorrections = Object.entries(corrections).some(
    ([idx, text]) => text !== result.lines[parseInt(idx)].text
  );

  return (
    <div className="card space-y-4">
      <div className="flex items-center justify-between">
        <h3 className="text-lg font-semibold text-gray-900">
          Annotation Tool
        </h3>
        <div className="flex items-center gap-2">
          {saved && (
            <span className="text-sm text-green-600 flex items-center gap-1">
              <Check className="h-4 w-4" /> Saved
            </span>
          )}
          <button
            onClick={handleSave}
            disabled={!hasCorrections || saving}
            className="btn-primary gap-1.5 text-sm"
          >
            <Save className="h-3.5 w-3.5" />
            {saving ? "Saving..." : "Save Corrections"}
          </button>
        </div>
      </div>

      <p className="text-sm text-gray-500">
        Click the edit button to correct any recognition errors. Corrections
        are saved as ground truth for model improvement.
      </p>

      <div className="space-y-2">
        {result.lines.map((line, idx) => (
          <div
            key={idx}
            className={`flex items-start gap-3 rounded-lg border p-3 transition-colors ${
              editingLine === idx
                ? "border-primary-300 bg-primary-50"
                : corrections[idx] && corrections[idx] !== line.text
                  ? "border-yellow-200 bg-yellow-50"
                  : "border-gray-100 bg-white"
            }`}
          >
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-gray-100 text-xs font-medium text-gray-600 mt-0.5">
              {idx + 1}
            </span>

            <div className="min-w-0 flex-1">
              {editingLine === idx ? (
                <div className="flex items-start gap-2">
                  <textarea
                    value={corrections[idx] || ""}
                    onChange={(e) =>
                      setCorrections((prev) => ({
                        ...prev,
                        [idx]: e.target.value,
                      }))
                    }
                    className="w-full rounded-md border border-primary-300 bg-white px-3 py-1.5 font-mono text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                    rows={2}
                    autoFocus
                  />
                  <div className="flex flex-col gap-1">
                    <button
                      onClick={() => setEditingLine(null)}
                      className="rounded p-1 text-green-600 hover:bg-green-100"
                      title="Confirm"
                    >
                      <Check className="h-4 w-4" />
                    </button>
                    <button
                      onClick={cancelEditing}
                      className="rounded p-1 text-red-600 hover:bg-red-100"
                      title="Cancel"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex items-start gap-2">
                  <div className="flex-1">
                    <p className="font-mono text-sm">
                      {corrections[idx] !== undefined ? corrections[idx] : line.text}
                    </p>
                    {corrections[idx] && corrections[idx] !== line.text && (
                      <p className="mt-1 text-xs text-gray-400 line-through">
                        Original: {line.text}
                      </p>
                    )}
                  </div>
                  <button
                    onClick={() => startEditing(idx)}
                    className="shrink-0 rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-600"
                    title="Edit line"
                  >
                    <Edit3 className="h-4 w-4" />
                  </button>
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
