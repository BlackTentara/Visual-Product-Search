'use client'

import { useState, useRef } from 'react'
import ReactCrop, { Crop, PixelCrop } from 'react-image-crop'
import 'react-image-crop/dist/ReactCrop.css'

export default function TestSimilarityPage() {
  const [inputImage, setInputImage] = useState<File | null>(null)
  const [inputPreview, setInputPreview] = useState<string>('')
  const [productImage, setProductImage] = useState<File | null>(null)
  const [productPreview, setProductPreview] = useState<string>('')
  const [productUrl, setProductUrl] = useState<string>('')
  const [useUrl, setUseUrl] = useState(true)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<any>(null)

  // Crop states - using react-image-crop with corner handles
  const [cropMode, setCropMode] = useState<'auto' | 'manual'>('auto')
  const [crop, setCrop] = useState<Crop>({
    unit: '%',
    x: 10,
    y: 10,
    width: 80,
    height: 80
  })
  const [completedCrop, setCompletedCrop] = useState<PixelCrop | null>(null)
  const imgRef = useRef<HTMLImageElement>(null)

  const handleInputImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      setInputImage(file)
      setInputPreview(URL.createObjectURL(file))
      setResult(null)
      setCropMode('auto')
      setCrop({
        unit: '%',
        x: 10,
        y: 10,
        width: 80,
        height: 80
      })
      setCompletedCrop(null)
    }
  }

  const handleProductImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      setProductImage(file)
      setProductPreview(URL.createObjectURL(file))
      setResult(null)
    }
  }

  const testSimilarity = async () => {
    if (!inputImage) {
      alert('Please upload an input image')
      return
    }

    if (useUrl && !productUrl.trim()) {
      alert('Please provide a product image URL')
      return
    }

    if (!useUrl && !productImage) {
      alert('Please upload a product image')
      return
    }

    setLoading(true)
    const formData = new FormData()
    formData.append('input_image', inputImage)

    if (useUrl) {
      formData.append('product_url', productUrl)
    } else {
      formData.append('product_image', productImage!)
    }

    // Add user crop coordinates if in manual mode
    if (cropMode === 'manual' && completedCrop && imgRef.current) {
      const cropData = {
        x: Math.round(completedCrop.x),
        y: Math.round(completedCrop.y),
        width: Math.round(completedCrop.width),
        height: Math.round(completedCrop.height)
      }
      formData.append('user_crop', JSON.stringify(cropData))
      console.log('Sending user crop:', cropData)
    }

    try {
      const response = await fetch('http://localhost:8001/test-similarity', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()
      setResult(data)
    } catch (error) {
      console.error('Error:', error)
      alert('Error testing similarity')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50 p-8">
      <div className="max-w-7xl mx-auto">
        <h1 className="text-4xl font-bold mb-8 text-gray-800">
          🔬 Test Similarity Matching (Two-Stage System)
        </h1>

        {/* Input Section */}
        <div className="grid grid-cols-2 gap-6 mb-6">
          {/* Input Image */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-2xl font-semibold mb-4">Input Image</h2>
            <input
              type="file"
              accept="image/*"
              onChange={handleInputImage}
              className="mb-4 p-2 border rounded w-full"
            />
            {inputPreview && (
              <div>
                <img src={inputPreview} alt="Input" className="w-full rounded border mb-4" />

                {/* Crop Mode Toggle */}
                <div className="flex gap-2 mb-3">
                  <button
                    onClick={() => setCropMode('auto')}
                    className={`flex-1 px-3 py-2 rounded font-semibold text-sm transition-colors ${
                      cropMode === 'auto'
                        ? 'bg-blue-600 text-white'
                        : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                    }`}
                  >
                    ✨ Auto Crop
                  </button>
                  <button
                    onClick={() => setCropMode('manual')}
                    className={`flex-1 px-3 py-2 rounded font-semibold text-sm transition-colors ${
                      cropMode === 'manual'
                        ? 'bg-blue-600 text-white'
                        : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                    }`}
                  >
                    ✂️ Manual Crop
                  </button>
                </div>

                {/* Manual Crop UI with 4 Corner Handles */}
                {cropMode === 'manual' && (
                  <div className="bg-gray-50 rounded-lg p-3 border-2 border-blue-200">
                    <p className="text-xs text-gray-700 mb-2 font-semibold">
                      📐 Drag corners to adjust crop area:
                    </p>
                    <div className="relative rounded overflow-hidden">
                      <ReactCrop
                        crop={crop}
                        onChange={(c) => setCrop(c)}
                        onComplete={(c) => setCompletedCrop(c)}
                      >
                        <img
                          ref={imgRef}
                          src={inputPreview}
                          alt="Crop preview"
                          className="max-w-full max-h-64 mx-auto"
                        />
                      </ReactCrop>
                    </div>
                    <p className="text-xs text-gray-500 mt-2">
                      💡 Use corner handles for precise selection
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Product Image - Toggle between URL and Upload */}
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-2xl font-semibold mb-4">Product Image</h2>

            {/* Toggle Buttons */}
            <div className="flex gap-2 mb-4">
              <button
                onClick={() => setUseUrl(true)}
                className={`px-4 py-2 rounded ${useUrl ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
              >
                Use URL
              </button>
              <button
                onClick={() => setUseUrl(false)}
                className={`px-4 py-2 rounded ${!useUrl ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
              >
                Upload Image
              </button>
            </div>

            {/* URL Input */}
            {useUrl ? (
              <>
                <input
                  type="text"
                  value={productUrl}
                  onChange={(e) => setProductUrl(e.target.value)}
                  placeholder="https://example.com/product-image.jpg"
                  className="mb-4 p-2 border rounded w-full"
                />
                <p className="text-sm text-gray-600 mb-4">
                  Paste a direct image URL from Tokopedia/Lazada product listing
                </p>
                {productUrl && (
                  <div className="mt-4">
                    <p className="text-sm text-gray-600 mb-2">Preview:</p>
                    <img
                      src={productUrl}
                      alt="Product"
                      className="w-full rounded border"
                      onError={(e) => {
                        e.currentTarget.src = 'https://via.placeholder.com/400?text=Invalid+URL'
                      }}
                    />
                  </div>
                )}
              </>
            ) : (
              <>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleProductImage}
                  className="mb-4 p-2 border rounded w-full"
                />
                <p className="text-sm text-gray-600 mb-4">
                  Upload a product image to compare
                </p>
                {productPreview && (
                  <div className="mt-4">
                    <p className="text-sm text-gray-600 mb-2">Preview:</p>
                    <img src={productPreview} alt="Product" className="w-full rounded border" />
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        <button
          onClick={testSimilarity}
          disabled={!inputImage || (useUrl && !productUrl) || (!useUrl && !productImage) || loading}
          className="bg-blue-600 text-white px-8 py-4 rounded-lg font-semibold text-lg hover:bg-blue-700 disabled:bg-gray-400 mb-6"
        >
          {loading ? 'Comparing...' : 'Compare Similarity'}
        </button>

        {/* Results Section */}
        {result && (
          <div className="space-y-6">
            {/* Final Score - Big Display */}
            <div className={`rounded-xl shadow-lg p-8 text-center ${
              result.similarity_score >= 0.8 ? 'bg-gradient-to-r from-green-50 to-green-100 border-4 border-green-500' :
              result.similarity_score >= 0.6 ? 'bg-gradient-to-r from-yellow-50 to-yellow-100 border-4 border-yellow-500' :
              'bg-gradient-to-r from-red-50 to-red-100 border-4 border-red-500'
            }`}>
              <p className="text-xl text-gray-700 mb-2">Overall Similarity</p>
              <p className={`text-7xl font-bold mb-4 ${
                result.similarity_score >= 0.8 ? 'text-green-600' :
                result.similarity_score >= 0.6 ? 'text-yellow-600' :
                'text-red-600'
              }`}>
                {(result.similarity_score * 100).toFixed(1)}%
              </p>
              <p className={`text-2xl font-semibold ${
                result.similarity_score >= 0.8 ? 'text-green-700' :
                result.similarity_score >= 0.6 ? 'text-yellow-700' :
                'text-red-700'
              }`}>
                {result.similarity_score >= 0.8 ? '✅ EXACT MATCH - Same Product' :
                 result.similarity_score >= 0.6 ? '⚠️ SIMILAR - Likely Same Brand/Type' :
                 '❌ DIFFERENT - Not the Same Product'}
              </p>
            </div>

            {/* Pinterest-Inspired Breakdown */}
            <div className="bg-white rounded-xl shadow-lg p-6">
              <h2 className="text-2xl font-bold mb-4 text-gray-800">
                🔍 Detailed Similarity Analysis
              </h2>
              <p className="text-sm text-gray-600 mb-6">
                Using Pinterest-inspired deep learning embeddings + feature matching
              </p>

              {/* Metric Cards with Detailed Explanations */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-6">

                {/* 1. CLIP Embedding Similarity */}
                <div className="bg-gradient-to-br from-purple-50 to-purple-100 p-6 rounded-xl border-2 border-purple-300">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-lg font-bold text-purple-900">🧠 CLIP Embeddings</h3>
                    <span className="text-sm bg-purple-200 px-3 py-1 rounded-full font-semibold">70% Weight</span>
                  </div>

                  <div className="text-5xl font-bold text-purple-600 mb-2">
                    {((result.clip_score || 0) * 100).toFixed(1)}%
                  </div>

                  <div className="w-full bg-gray-200 rounded-full h-3 mb-4">
                    <div className="bg-purple-600 h-3 rounded-full" style={{width: `${(result.clip_score || 0) * 100}%`}}></div>
                  </div>

                  <div className="text-sm text-gray-700 space-y-2">
                    <p className="font-semibold">What it measures:</p>
                    <p>Deep learned visual features - colors, shapes, logos, text, overall appearance (trained on 400M images)</p>

                    <p className="font-semibold mt-3">Why similar/different:</p>
                    <p className={result.clip_score >= 0.8 ? 'text-green-700' : result.clip_score >= 0.6 ? 'text-yellow-700' : 'text-red-700'}>
                      {result.clip_score >= 0.8 ? '✅ CLIP sees nearly identical visual features - same product likely' :
                       result.clip_score >= 0.6 ? '⚠️ CLIP sees some differences - different variant or similar product' :
                       '❌ CLIP sees significant differences - different products'}
                    </p>
                  </div>
                </div>

                {/* 2. Color Histogram */}
                <div className="bg-gradient-to-br from-orange-50 to-orange-100 p-6 rounded-xl border-2 border-orange-300">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-lg font-bold text-orange-900">🎨 Color Distribution</h3>
                    <span className="text-sm bg-orange-200 px-3 py-1 rounded-full font-semibold">20% Weight</span>
                  </div>

                  <div className="text-5xl font-bold text-orange-600 mb-2">
                    {((result.hist_score || 0) * 100).toFixed(1)}%
                  </div>

                  <div className="w-full bg-gray-200 rounded-full h-3 mb-4">
                    <div className="bg-orange-600 h-3 rounded-full" style={{width: `${(result.hist_score || 0) * 100}%`}}></div>
                  </div>

                  <div className="text-sm text-gray-700 space-y-2">
                    <p className="font-semibold">What it measures:</p>
                    <p>Color distribution matching - distinguishes blue vs teal variants of same product</p>

                    <p className="font-semibold mt-3">Why similar/different:</p>
                    <p className={result.hist_score >= 0.8 ? 'text-green-700' : result.hist_score >= 0.5 ? 'text-yellow-700' : 'text-red-700'}>
                      {result.hist_score >= 0.8 ? '✅ Very similar color palette - same color variant' :
                       result.hist_score >= 0.5 ? '⚠️ Different but related colors - different color variant' :
                       '❌ Very different colors - different product or variant'}
                    </p>
                  </div>
                </div>

                {/* 4. SSIM Structure */}
                <div className="bg-gradient-to-br from-green-50 to-green-100 p-6 rounded-xl border-2 border-green-300">
                  <div className="flex items-center justify-between mb-4">
                    <h3 className="text-lg font-bold text-green-900">📐 Structure (SSIM)</h3>
                    <span className="text-sm bg-green-200 px-3 py-1 rounded-full font-semibold">10% Weight</span>
                  </div>

                  <div className="text-5xl font-bold text-green-600 mb-2">
                    {((result.ssim_score || 0) * 100).toFixed(1)}%
                  </div>

                  <div className="w-full bg-gray-200 rounded-full h-3 mb-4">
                    <div className="bg-green-600 h-3 rounded-full" style={{width: `${(result.ssim_score || 0) * 100}%`}}></div>
                  </div>

                  <div className="text-sm text-gray-700 space-y-2">
                    <p className="font-semibold">What it measures:</p>
                    <p>Structural similarity - shape, edges, texture patterns (backup signal)</p>

                    <p className="font-semibold mt-3">Why similar/different:</p>
                    <p className={result.ssim_score >= 0.7 ? 'text-green-700' : result.ssim_score >= 0.5 ? 'text-yellow-700' : 'text-red-700'}>
                      {result.ssim_score >= 0.7 ? '✅ Same general shape and structure' :
                       result.ssim_score >= 0.5 ? '⚠️ Somewhat similar structure' :
                       '❌ Different shape/structure'}
                    </p>
                  </div>
                </div>
              </div>

              {/* Final Calculation */}
              <div className="bg-gray-100 p-6 rounded-xl border-2 border-gray-300">
                <p className="font-semibold text-gray-900 mb-3">📊 Final Score Calculation:</p>
                <div className="font-mono text-sm bg-white p-4 rounded">
                  <p className="text-gray-700 mb-2">
                    (70% × {((result.clip_score || 0) * 100).toFixed(1)}%) +
                    (20% × {((result.hist_score || 0) * 100).toFixed(1)}%) +
                    (10% × {((result.ssim_score || 0) * 100).toFixed(1)}%)
                  </p>
                  <p className="text-gray-700">
                    = ({(0.7 * (result.clip_score || 0) * 100).toFixed(1)} +
                       {(0.2 * (result.hist_score || 0) * 100).toFixed(1)} +
                       {(0.1 * (result.ssim_score || 0) * 100).toFixed(1)})%
                  </p>
                  <p className="text-xl font-bold text-purple-600 mt-3">
                    = {(result.similarity_score * 100).toFixed(1)}%
                  </p>
                </div>
              </div>
            </div>

            {/* Cropped Object Detection - Show what regions were compared */}
            {result.input_cropped_image && result.product_cropped_image && (
              <div className="bg-white rounded-lg shadow p-6">
                <h2 className="text-2xl font-semibold mb-4 text-indigo-600">📦 Object Detection & Bounding Boxes</h2>
                <p className="text-gray-600 mb-6">
                  The system automatically detects and crops the main object in each image,
                  then compares ONLY these cropped regions (excluding backgrounds).
                </p>

                <div className="grid grid-cols-2 gap-6">
                  {/* Input Cropped */}
                  <div className="border-2 border-blue-300 rounded-lg p-4 bg-blue-50">
                    <h3 className="font-semibold text-lg mb-3 text-blue-800">Input Image (Cropped)</h3>
                    <img
                      src={result.input_cropped_image}
                      alt="Cropped Input"
                      className="w-full rounded border-2 border-blue-400 mb-3"
                    />
                    <div className="bg-white p-3 rounded text-sm">
                      <p className="font-semibold text-gray-700 mb-1">Bounding Box:</p>
                      <p className="font-mono text-xs text-gray-600">
                        Left: {result.input_bbox[0]}px, Top: {result.input_bbox[1]}px<br/>
                        Right: {result.input_bbox[2]}px, Bottom: {result.input_bbox[3]}px
                      </p>
                      <p className="mt-2 text-xs text-gray-500">
                        Size: {result.input_bbox[2] - result.input_bbox[0]} × {result.input_bbox[3] - result.input_bbox[1]} pixels
                      </p>
                    </div>
                  </div>

                  {/* Product Cropped */}
                  <div className="border-2 border-green-300 rounded-lg p-4 bg-green-50">
                    <h3 className="font-semibold text-lg mb-3 text-green-800">Product Image (Cropped)</h3>
                    <img
                      src={result.product_cropped_image}
                      alt="Cropped Product"
                      className="w-full rounded border-2 border-green-400 mb-3"
                    />
                    <div className="bg-white p-3 rounded text-sm">
                      <p className="font-semibold text-gray-700 mb-1">Bounding Box:</p>
                      <p className="font-mono text-xs text-gray-600">
                        Left: {result.product_bbox[0]}px, Top: {result.product_bbox[1]}px<br/>
                        Right: {result.product_bbox[2]}px, Bottom: {result.product_bbox[3]}px
                      </p>
                      <p className="mt-2 text-xs text-gray-500">
                        Size: {result.product_bbox[2] - result.product_bbox[0]} × {result.product_bbox[3] - result.product_bbox[1]} pixels
                      </p>
                    </div>
                  </div>
                </div>

                <div className="mt-4 bg-indigo-50 p-4 rounded border border-indigo-200">
                  <p className="text-sm text-indigo-900">
                    <span className="font-semibold">💡 How it works:</span> The system uses GrabCut segmentation
                    to separate the foreground object from the background, then extracts colors and features
                    ONLY from the cropped regions shown above. This ensures backgrounds don't affect the comparison.
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
