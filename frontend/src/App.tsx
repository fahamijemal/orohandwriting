/** Main application component for OroHandwriting frontend. */

import React, { useState, useEffect, useCallback } from "react";
import {
  FileText,
  Layers,
  PenTool,
  Eye,
  Activity,
  BookOpen,
} from "lucide-react";
import DocumentUpload from "./components/DocumentUpload";
import RecognitionResult from "./components/RecognitionResult";
import BatchProcessor from "./components/BatchProcessor";
import DocumentViewer from "./components/DocumentViewer";
import AnnotationTool from "./components/AnnotationTool";
import { useRecognition } from "./hooks/useRecognition";
import { getHealth } from "./services/api";
import type { HealthResponse } from "./types";

type Tab = "recognize" | "batch" | "viewer" | "annotate";

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>("recognize");
  const [modelName, setModelName] = useState("crnn");
  const [useLM, setUseLM] = useState(true);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const { result, loading, error, recognize, reset } = useRecognition();

  // Check API health on mount
  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const handleFileSelect = useCallback(
    async (file: File) => {
      // Create preview URL
      const url = URL.createObjectURL(file);
      setImageUrl(url);

      await recognize(file, modelName, useLM);
    },
    [modelName, useLM, recognize]
  );

  const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: "recognize", label: "Recognize", icon: <FileText className="h-4 w-4" /> },
    { id: "batch", label: "Batch", icon: <Layers className="h-4 w-4" /> },
    { id: "viewer", label: "Viewer", icon: <Eye className="h-4 w-4" /> },
    { id: "annotate", label: "Annotate", icon: <PenTool className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="border-b border-gray-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex h-16 items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary-600 text-white">
                <BookOpen className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-lg font-bold text-gray-900">
                  OroHandwriting
                </h1>
                <p className="text-xs text-gray-500">
                  Afaan Oromo Handwriting Recognition
                </p>
              </div>
            </div>

            <div className="flex items-center gap-4">
              {/* Model Selector */}
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                className="rounded-lg border border-gray-300 bg-white px-3 py-1.5 text-sm"
              >
                <option value="crnn">CRNN</option>
                <option value="trocr">TrOCR</option>
              </select>

              {/* LM Toggle */}
              <label className="flex items-center gap-2 text-sm text-gray-600">
                <input
                  type="checkbox"
                  checked={useLM}
                  onChange={(e) => setUseLM(e.target.checked)}
                  className="rounded border-gray-300 text-primary-600 focus:ring-primary-500"
                />
                Language Model
              </label>

              {/* Health Status */}
              <div className="flex items-center gap-1.5">
                <div
                  className={`h-2 w-2 rounded-full ${
                    health ? "bg-green-500" : "bg-red-500"
                  }`}
                />
                <span className="text-xs text-gray-500">
                  {health ? `API: ${health.device}` : "API Offline"}
                </span>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Navigation Tabs */}
      <div className="border-b border-gray-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <nav className="flex gap-1" aria-label="Tabs">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 border-b-2 px-4 py-3 text-sm font-medium transition-colors ${
                  activeTab === tab.id
                    ? "border-primary-600 text-primary-600"
                    : "border-transparent text-gray-500 hover:border-gray-300 hover:text-gray-700"
                }`}
              >
                {tab.icon}
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </div>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {/* Recognize Tab */}
        {activeTab === "recognize" && (
          <div className="space-y-6">
            <DocumentUpload
              onFileSelect={handleFileSelect}
              label="Upload a handwritten Afaan Oromo document"
            />

            {loading && (
              <div className="card flex items-center justify-center gap-3 py-12">
                <div className="h-6 w-6 animate-spin rounded-full border-2 border-primary-200 border-t-primary-600" />
                <p className="text-sm text-gray-600">
                  Recognizing handwriting...
                </p>
              </div>
            )}

            {error && (
              <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
                {error}
              </div>
            )}

            {result && <RecognitionResult result={result} />}
          </div>
        )}

        {/* Batch Tab */}
        {activeTab === "batch" && <BatchProcessor />}

        {/* Viewer Tab */}
        {activeTab === "viewer" && (
          <DocumentViewer
            imageUrl={imageUrl || ""}
            result={result}
          />
        )}

        {/* Annotate Tab */}
        {activeTab === "annotate" && (
          <>
            {result ? (
              <AnnotationTool result={result} />
            ) : (
              <div className="card flex flex-col items-center justify-center py-16 text-center">
                <PenTool className="mb-4 h-12 w-12 text-gray-300" />
                <h3 className="text-lg font-medium text-gray-700">
                  No Recognition Result
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  First recognize a document in the Recognize tab, then come
                  here to correct any errors.
                </p>
              </div>
            )}
          </>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-200 bg-white py-4">
        <div className="mx-auto max-w-7xl px-4 text-center text-xs text-gray-400 sm:px-6 lg:px-8">
          OroHandwriting v0.1.0 — Afaan Oromo Handwriting Recognition System
          for Digital Transformation of Ethiopian Educational Records
        </div>
      </footer>
    </div>
  );
}
