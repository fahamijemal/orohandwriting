/** Document upload component with drag-and-drop support. */

import React, { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { Upload, FileImage, X } from "lucide-react";

interface DocumentUploadProps {
  onFileSelect: (file: File) => void;
  accept?: Record<string, string[]>;
  maxSize?: number;
  label?: string;
}

export default function DocumentUpload({
  onFileSelect,
  accept = {
    "image/*": [".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"],
  },
  maxSize = 50 * 1024 * 1024, // 50MB
  label = "Upload a document image",
}: DocumentUploadProps) {
  const [preview, setPreview] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);

  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      const file = acceptedFiles[0];
      if (file) {
        setFileName(file.name);
        onFileSelect(file);

        // Generate preview
        if (file.type.startsWith("image/")) {
          const reader = new FileReader();
          reader.onload = (e) => setPreview(e.target?.result as string);
          reader.readAsDataURL(file);
        }
      }
    },
    [onFileSelect]
  );

  const { getRootProps, getInputProps, isDragActive, fileRejections } =
    useDropzone({
      onDrop,
      accept,
      maxSize,
      multiple: false,
    });

  const clearFile = (e: React.MouseEvent) => {
    e.stopPropagation();
    setPreview(null);
    setFileName(null);
  };

  return (
    <div className="w-full">
      <div
        {...getRootProps()}
        className={`relative flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 transition-colors cursor-pointer
          ${
            isDragActive
              ? "border-primary-500 bg-primary-50"
              : preview
                ? "border-primary-300 bg-primary-50/50"
                : "border-gray-300 bg-white hover:border-primary-400 hover:bg-gray-50"
          }`}
      >
        <input {...getInputProps()} />

        {preview ? (
          <div className="w-full">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2 text-sm text-gray-600">
                <FileImage className="h-4 w-4" />
                <span className="font-medium truncate max-w-xs">
                  {fileName}
                </span>
              </div>
              <button
                onClick={clearFile}
                className="rounded-full p-1 text-gray-400 hover:bg-gray-200 hover:text-gray-600"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img
              src={preview}
              alt="Document preview"
              className="max-h-64 w-full rounded-lg object-contain bg-gray-100"
            />
            <p className="mt-3 text-center text-xs text-gray-500">
              Click or drop another file to replace
            </p>
          </div>
        ) : (
          <>
            <div className="mb-4 rounded-full bg-primary-100 p-4">
              <Upload className="h-8 w-8 text-primary-600" />
            </div>
            <p className="mb-1 text-base font-medium text-gray-700">{label}</p>
            <p className="text-sm text-gray-500">
              {isDragActive
                ? "Drop the file here..."
                : "Drag and drop or click to browse"}
            </p>
            <p className="mt-2 text-xs text-gray-400">
              JPG, PNG, TIFF up to {Math.round(maxSize / 1024 / 1024)}MB
            </p>
          </>
        )}
      </div>

      {fileRejections.length > 0 && (
        <p className="mt-2 text-sm text-red-600">
          File rejected: {fileRejections[0].errors[0]?.message}
        </p>
      )}
    </div>
  );
}
