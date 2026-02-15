/** Side-by-side document image and recognized text viewer. */

import React, { useState } from "react";
import { ZoomIn, ZoomOut, RotateCw } from "lucide-react";
import type { RecognizeResponse } from "../types";

interface DocumentViewerProps {
  imageUrl: string;
  result: RecognizeResponse | null;
}

export default function DocumentViewer({
  imageUrl,
  result,
}: DocumentViewerProps) {
  const [zoom, setZoom] = useState(100);
  const [rotation, setRotation] = useState(0);

  return (
    <div className="card">
      <div className="mb-4 flex items-center justify-between">
        <h3 className="text-lg font-semibold text-gray-900">
          Document Viewer
        </h3>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setZoom((z) => Math.max(25, z - 25))}
            className="rounded-lg border border-gray-200 p-1.5 hover:bg-gray-50"
            title="Zoom out"
          >
            <ZoomOut className="h-4 w-4" />
          </button>
          <span className="text-sm text-gray-500 min-w-[3rem] text-center">
            {zoom}%
          </span>
          <button
            onClick={() => setZoom((z) => Math.min(300, z + 25))}
            className="rounded-lg border border-gray-200 p-1.5 hover:bg-gray-50"
            title="Zoom in"
          >
            <ZoomIn className="h-4 w-4" />
          </button>
          <button
            onClick={() => setRotation((r) => (r + 90) % 360)}
            className="rounded-lg border border-gray-200 p-1.5 hover:bg-gray-50"
            title="Rotate"
          >
            <RotateCw className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* Image Panel */}
        <div className="overflow-auto rounded-lg border border-gray-200 bg-gray-100 p-2"
             style={{ maxHeight: "500px" }}>
          <img
            src={imageUrl}
            alt="Document"
            style={{
              transform: `scale(${zoom / 100}) rotate(${rotation}deg)`,
              transformOrigin: "top left",
              transition: "transform 0.2s ease",
            }}
            className="max-w-none"
          />
        </div>

        {/* Text Panel */}
        <div className="overflow-auto rounded-lg border border-gray-200 bg-white p-4"
             style={{ maxHeight: "500px" }}>
          {result ? (
            <div className="space-y-3">
              {result.lines.map((line, idx) => (
                <div
                  key={idx}
                  className="group rounded-lg border border-transparent p-2 hover:border-primary-200 hover:bg-primary-50/50 transition-colors"
                >
                  <div className="flex items-start gap-2">
                    <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded bg-gray-100 text-[10px] font-medium text-gray-500">
                      {idx + 1}
                    </span>
                    <p className="font-mono text-sm leading-relaxed">
                      {line.text}
                    </p>
                  </div>
                  <div className="mt-1 ml-7 flex items-center gap-2">
                    <div className="h-1.5 w-20 rounded-full bg-gray-200">
                      <div
                        className="h-full rounded-full bg-primary-500"
                        style={{ width: `${line.confidence * 100}%` }}
                      />
                    </div>
                    <span className="text-[10px] text-gray-400">
                      {(line.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-gray-400">
              Upload and recognize a document to see results here
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
