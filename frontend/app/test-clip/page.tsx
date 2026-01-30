'use client'

import { useState } from 'react'

export default function TestClipPage() {
  const [selectedImage, setSelectedImage] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<any>(null)

  const handleImageSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      setSelectedImage(file)
      setPreviewUrl(URL.createObjectURL(file))
      setResult(null)
    }
  }

  const testClipDetection = async () => {
    if (!selectedImage) return

    setLoading(true)
    const formData = new FormData()
    formData.append('image', selectedImage)

    try {
      const response = await fetch('http://localhost:8001/test-clip', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()
      setResult(data)
    } catch (error) {
      console.error('Error:', error)
      alert('Error testing CLIP detection')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 p-8">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-4xl font-bold mb-8 text-gray-800">
          🧪 Test CLIP Detection & Query Building
        </h1>

        {/* Upload Section */}
        <div className="bg-white rounded-lg shadow p-6 mb-6">
          <h2 className="text-2xl font-semibold mb-4">Upload Image</h2>
          <input
            type="file"
            accept="image/*"
            onChange={handleImageSelect}
            className="mb-4 p-2 border rounded"
          />

          {previewUrl && (
            <div className="mb-4">
              <img src={previewUrl} alt="Preview" className="max-w-md rounded border" />
            </div>
          )}

          <button
            onClick={testClipDetection}
            disabled={!selectedImage || loading}
            className="bg-blue-600 text-white px-6 py-3 rounded-lg font-semibold hover:bg-blue-700 disabled:bg-gray-400"
          >
            {loading ? 'Processing...' : 'Test CLIP Detection'}
          </button>
        </div>

        {/* Results Section */}
        {result && (
          <div className="space-y-6">
            {/* OCR Results */}
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-2xl font-semibold mb-4 text-green-600">📝 OCR Text Extraction</h2>
              <div className="space-y-2">
                <p className="text-lg"><strong>Texts found:</strong> {result.ocr_texts?.length || 0}</p>
                {result.ocr_texts && result.ocr_texts.length > 0 ? (
                  <div className="bg-gray-50 p-4 rounded">
                    <ul className="list-disc list-inside">
                      {result.ocr_texts.map((text: string, idx: number) => (
                        <li key={idx} className="text-gray-700">{text}</li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  <p className="text-gray-500 italic">No text detected</p>
                )}
              </div>
            </div>

            {/* CLIP Detection */}
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-2xl font-semibold mb-4 text-purple-600">🎯 CLIP Object Detection</h2>
              <div className="bg-purple-50 p-4 rounded-lg mb-4">
                <p className="text-3xl font-bold text-purple-800">{result.clip_detection}</p>
              </div>
              <p className="text-sm text-gray-600">CLIP analyzed the image and detected this object</p>
            </div>

            {/* Color Detection */}
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-2xl font-semibold mb-4 text-orange-600">🎨 Color Analysis</h2>
              <div className="space-y-3">
                <div>
                  <p className="text-lg mb-2"><strong>Dominant Colors (RGB):</strong></p>
                  <div className="flex gap-4">
                    {result.dominant_colors?.map((color: number[], idx: number) => (
                      <div key={idx} className="text-center">
                        <div
                          className="w-20 h-20 rounded border-2 border-gray-300"
                          style={{ backgroundColor: `rgb(${color[0]}, ${color[1]}, ${color[2]})` }}
                        />
                        <p className="text-xs mt-1 text-gray-600">
                          RGB({color[0]}, {color[1]}, {color[2]})
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {result.color_name && (
                  <div className="mt-4 bg-orange-50 p-4 rounded">
                    <p className="text-lg"><strong>Detected Color Name:</strong> <span className="text-orange-700 font-bold">{result.color_name}</span></p>
                  </div>
                )}

                <div className="mt-4">
                  <p className="text-lg">
                    <strong>Is Color-Sensitive Item:</strong>{' '}
                    <span className={result.is_color_sensitive ? 'text-green-600 font-bold' : 'text-gray-500'}>
                      {result.is_color_sensitive ? 'YES (clothing/accessories)' : 'NO'}
                    </span>
                  </p>
                </div>
              </div>
            </div>

            {/* Query Building */}
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-2xl font-semibold mb-4 text-blue-600">🔍 Search Query Building</h2>
              <div className="space-y-4">
                <div className="bg-blue-50 p-4 rounded-lg">
                  <p className="text-sm text-gray-600 mb-2">Final Search Query:</p>
                  <p className="text-2xl font-bold text-blue-800">{result.search_query}</p>
                </div>

                <div className="bg-gray-50 p-4 rounded">
                  <p className="font-semibold mb-2">Query Components:</p>
                  <ul className="space-y-1 text-sm">
                    {result.color_name && result.is_color_sensitive && (
                      <li>✓ Color keyword: <strong>{result.color_name}</strong></li>
                    )}
                    <li>✓ CLIP detection: <strong>{result.clip_detection}</strong></li>
                    {result.ocr_texts && result.ocr_texts.length > 0 && (
                      <li>✓ OCR texts: <strong>{result.ocr_texts.slice(0, 2).join(', ')}</strong></li>
                    )}
                  </ul>
                </div>
              </div>
            </div>

            {/* Visual Features */}
            <div className="bg-white rounded-lg shadow p-6">
              <h2 className="text-2xl font-semibold mb-4 text-indigo-600">📊 Visual Features Extracted</h2>
              <div className="grid grid-cols-2 gap-4">
                {result.visual_features && Object.entries(result.visual_features).map(([key, value]: [string, any]) => (
                  <div key={key} className="bg-indigo-50 p-3 rounded">
                    <p className="text-sm text-gray-600 capitalize">{key.replace('_', ' ')}:</p>
                    <p className="text-xl font-bold text-indigo-700">{value.toFixed(3)}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
