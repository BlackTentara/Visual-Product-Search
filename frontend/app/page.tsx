'use client'

import { useState, useRef, ChangeEvent } from 'react'
import axios from 'axios'
import ReactCrop, { Crop, PixelCrop } from 'react-image-crop'
import 'react-image-crop/dist/ReactCrop.css'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8001'

interface Platform {
  name: string
  price: number
  url: string
  shop_name: string
  rating: number
  sold: number
  image_url: string
  is_cheapest?: boolean
}

interface ProductResult {
  product_name: string
  similarity_score: number
  platforms: Platform[]
  price_comparison: {
    cheapest_platform: string
    cheapest_price: number
    most_expensive_price: number
    price_difference: number
    savings_percentage: number
  }
}

interface SearchResponse {
  found: boolean
  total_matches: number
  results: ProductResult[]
  metadata: {
    query: string
    detected_brand?: string
    detected_category?: string
    extracted_text: string[]
    keywords: {
      brand: string
      product: string
      variant: string
    }
    total_scraped: number
    total_matched: number
    processing_time: number
    new_vocabulary?: {
      brand: string | null
      category: string | null
    }
  }
  message?: string
}

export default function Home() {
  const [selectedImage, setSelectedImage] = useState<string | null>(null)
  const [isSearching, setIsSearching] = useState(false)
  const [result, setResult] = useState<SearchResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [requestId, setRequestId] = useState<string>('')
  const fileInputRef = useRef<HTMLInputElement>(null)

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

  const resetState = () => {
    // Complete state reset to prevent stale data
    setResult(null)
    setError(null)
    setIsSearching(false)
    setRequestId(Date.now().toString()) // Generate unique request ID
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

  const handleImageSelect = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) {
      resetState()
      processImageFile(file)
    }
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      resetState()
      processImageFile(file)
    }
  }

  const processImageFile = (file: File) => {
    const reader = new FileReader()
    reader.onload = (e) => {
      setSelectedImage(e.target?.result as string)
    }
    reader.readAsDataURL(file)
  }

  const handleSearch = async () => {
    if (!selectedImage) return

    // Generate unique request ID for this search
    const currentRequestId = Date.now().toString()
    setRequestId(currentRequestId)
    setIsSearching(true)
    setError(null)
    setResult(null)

    try {
      const formData = new FormData()

      // If manual crop mode, create and send the cropped image directly
      if (cropMode === 'manual' && imgRef.current && (completedCrop || crop)) {
        console.log('📐 Manual crop mode: Creating cropped image')

        const image = imgRef.current
        const activeCrop = completedCrop || crop

        const scaleX = image.naturalWidth / image.width
        const scaleY = image.naturalHeight / image.height

        let pixelCrop
        if (completedCrop) {
          // completedCrop is already in pixels relative to displayed image
          pixelCrop = {
            x: completedCrop.x * scaleX,
            y: completedCrop.y * scaleY,
            width: completedCrop.width * scaleX,
            height: completedCrop.height * scaleY
          }
        } else {
          // crop is in percentages
          pixelCrop = {
            x: (crop.x / 100) * image.naturalWidth,
            y: (crop.y / 100) * image.naturalHeight,
            width: (crop.width / 100) * image.naturalWidth,
            height: (crop.height / 100) * image.naturalHeight
          }
        }

        console.log('Crop coordinates (pixels):', pixelCrop)

        // Create canvas and draw cropped portion
        const canvas = document.createElement('canvas')
        canvas.width = pixelCrop.width
        canvas.height = pixelCrop.height
        const ctx = canvas.getContext('2d')

        if (ctx) {
          ctx.drawImage(
            image,
            pixelCrop.x,
            pixelCrop.y,
            pixelCrop.width,
            pixelCrop.height,
            0,
            0,
            pixelCrop.width,
            pixelCrop.height
          )

          // Convert canvas to blob
          const croppedBlob = await new Promise<Blob>((resolve) => {
            canvas.toBlob((blob) => {
              resolve(blob!)
            }, 'image/jpeg', 0.95)
          })

          console.log('✅ Cropped image created:', croppedBlob.size, 'bytes')
          formData.append('image', croppedBlob, `${currentRequestId}_cropped.jpg`)
          formData.append('is_pre_cropped', 'true') // Tell backend this is already cropped
        }
      } else {
        // Auto mode: send original image
        console.log('🤖 Auto crop mode: Sending original image')
        const blob = await fetch(selectedImage).then(r => r.blob())
        formData.append('image', blob, `${currentRequestId}_image.jpg`)
      }

      console.log('Starting search with request ID:', currentRequestId)

      const response = await axios.post<SearchResponse>(
        `${API_URL}/search`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
            'X-Request-ID': currentRequestId // Send request ID to backend
          },
          timeout: 300000 // 5 minutes (300 seconds)
        }
      )

      console.log('Search completed successfully', response.data)
      setResult(response.data)
      setIsSearching(false)
    } catch (err: any) {
      console.error('Search error:', err)

      if (err.response?.status === 404) {
        const errorData = err.response.data
        let errorMsg = errorData.message || 'No products found for this image'

        // Add suggestions if available
        if (errorData.suggestions && Array.isArray(errorData.suggestions)) {
          errorMsg += '\n\nSuggestions:\n' + errorData.suggestions.map((s: string) => `• ${s}`).join('\n')
        }

        setError(errorMsg)
      } else if (err.code === 'ECONNABORTED' || err.message.includes('timeout')) {
        setError('Search timed out. The request took too long. Please try again with a different image.')
      } else {
        setError(err.response?.data?.detail || err.message || 'Search failed. Please try again.')
      }

      setIsSearching(false)
    }
  }

  const handleReset = () => {
    setSelectedImage(null)
    resetState()
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const formatPrice = (price: number) => {
    return new Intl.NumberFormat('id-ID', {
      style: 'currency',
      currency: 'IDR',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    }).format(price)
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8 pt-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            🔍 Visual Product Search
          </h1>
          <p className="text-gray-600">
            Upload gambar produk untuk mencari & membandingkan harga
          </p>
          <p className="text-sm text-gray-500 mt-2">
            Menggunakan CLIP + OCR (Sustainable ML)
          </p>
        </div>

        {/* Upload Area */}
        <div className="bg-white rounded-2xl shadow-lg p-8 mb-6">
          <div
            onDrop={handleDrop}
            onDragOver={(e) => e.preventDefault()}
            onClick={() => fileInputRef.current?.click()}
            className="border-4 border-dashed border-gray-300 rounded-xl p-12 text-center cursor-pointer hover:border-blue-500 transition-colors"
          >
            {selectedImage ? (
              <div className="space-y-4">
                <img
                  src={selectedImage}
                  alt="Selected"
                  className="max-h-64 mx-auto rounded-lg shadow-md"
                />
                <p className="text-sm text-gray-600">
                  Click untuk ganti gambar
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="text-6xl">📸</div>
                <p className="text-xl font-semibold text-gray-700">
                  Upload Gambar Produk
                </p>
                <p className="text-gray-500">
                  Drag & drop atau click untuk memilih gambar
                </p>
              </div>
            )}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleImageSelect}
            className="hidden"
          />

          {selectedImage && !isSearching && (
            <div className="mt-6 space-y-3">
              {/* Crop Mode Toggle */}
              <div className="flex gap-2 justify-center">
                <button
                  onClick={() => setCropMode('auto')}
                  className={`px-4 py-2 rounded-lg font-semibold transition-colors ${
                    cropMode === 'auto'
                      ? 'bg-blue-600 text-white'
                      : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                  }`}
                >
                  ✨ Auto Crop
                </button>
                <button
                  onClick={() => setCropMode('manual')}
                  className={`px-4 py-2 rounded-lg font-semibold transition-colors ${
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
                <div className="bg-gray-50 rounded-xl p-4 border-2 border-blue-200">
                  <p className="text-sm text-gray-700 mb-3 font-semibold">
                    📐 Drag the corners to adjust crop area around the product:
                  </p>
                  <div className="relative rounded-lg overflow-hidden">
                    <ReactCrop
                      crop={crop}
                      onChange={(c) => setCrop(c)}
                      onComplete={(c) => setCompletedCrop(c)}
                    >
                      <img
                        ref={imgRef}
                        src={selectedImage}
                        alt="Crop preview"
                        className="max-w-full max-h-96 mx-auto"
                      />
                    </ReactCrop>
                  </div>
                  <p className="text-xs text-gray-500 mt-2">
                    💡 Tip: Drag the corner handles to select only the product area for better search results
                  </p>

                  {/* Show cropped preview */}
                  {(completedCrop || crop) && (
                    <div className="mt-4 p-4 bg-white rounded-lg border-2 border-green-200">
                      <p className="text-sm font-semibold text-gray-700 mb-2">
                        ✅ Cropped Preview (This will be searched):
                      </p>
                      <canvas
                        ref={(canvas) => {
                          if (!canvas || !imgRef.current) return

                          const image = imgRef.current
                          const activeCrop = completedCrop || crop

                          if (!activeCrop) return

                          const scaleX = image.naturalWidth / image.width
                          const scaleY = image.naturalHeight / image.height

                          let pixelCrop
                          if (completedCrop) {
                            // completedCrop is already in pixels
                            pixelCrop = {
                              x: completedCrop.x * scaleX,
                              y: completedCrop.y * scaleY,
                              width: completedCrop.width * scaleX,
                              height: completedCrop.height * scaleY
                            }
                          } else {
                            // crop is in percentages
                            pixelCrop = {
                              x: (crop.x / 100) * image.naturalWidth,
                              y: (crop.y / 100) * image.naturalHeight,
                              width: (crop.width / 100) * image.naturalWidth,
                              height: (crop.height / 100) * image.naturalHeight
                            }
                          }

                          // Set canvas size to cropped area
                          canvas.width = pixelCrop.width
                          canvas.height = pixelCrop.height

                          const ctx = canvas.getContext('2d')
                          if (!ctx) return

                          // Draw cropped portion
                          ctx.drawImage(
                            image,
                            pixelCrop.x,
                            pixelCrop.y,
                            pixelCrop.width,
                            pixelCrop.height,
                            0,
                            0,
                            pixelCrop.width,
                            pixelCrop.height
                          )
                        }}
                        className="max-w-full max-h-48 mx-auto border border-gray-300 rounded"
                      />
                      <p className="text-xs text-green-600 mt-2 text-center">
                        This cropped area will be sent to the backend for detection
                      </p>
                    </div>
                  )}
                </div>
              )}

              <button
                onClick={handleSearch}
                disabled={isSearching}
                className="w-full bg-blue-600 hover:bg-blue-700 text-white font-bold py-4 px-6 rounded-xl transition-colors disabled:bg-gray-400 disabled:cursor-not-allowed"
              >
                🔍 Cari Produk & Bandingkan Harga
              </button>

              <button
                onClick={handleReset}
                disabled={isSearching}
                className="w-full bg-gray-200 hover:bg-gray-300 text-gray-700 font-semibold py-3 px-6 rounded-xl transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
              >
                🔄 Reset & Upload Gambar Baru
              </button>
            </div>
          )}

          {isSearching && (
            <div className="mt-6">
              <button
                disabled
                className="w-full bg-gray-400 text-white font-bold py-4 px-6 rounded-xl cursor-not-allowed"
              >
                <span className="flex items-center justify-center">
                  <svg className="animate-spin h-5 w-5 mr-3" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  Searching... (Enhanced OCR + CLIP + Category Detection)
                </span>
              </button>
            </div>
          )}
        </div>

        {/* Error Message with Suggestions */}
        {error && (
          <div className="bg-red-50 border-2 border-red-200 rounded-xl p-6 mb-6">
            <div className="flex items-start">
              <span className="text-2xl mr-3">⚠️</span>
              <div className="flex-1">
                <h3 className="font-bold text-red-800 mb-2">Error</h3>
                <div className="text-red-600 whitespace-pre-line">{error}</div>
                <button
                  onClick={handleReset}
                  className="mt-4 bg-red-600 hover:bg-red-700 text-white font-semibold py-2 px-4 rounded-lg transition-colors"
                >
                  Try Again with New Image
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Results */}
        {result && result.found && (
          <div className="space-y-6">
            {/* Metadata */}
            <div className="bg-white rounded-2xl shadow-lg p-6">
              <div className="flex items-start justify-between mb-4">
                <div>
                  <h2 className="text-2xl font-bold text-gray-800 mb-2">
                    📊 Search Results
                  </h2>
                  <p className="text-sm text-gray-600">
                    Products are ranked by visual similarity using AI
                  </p>
                </div>
                <div className="text-right text-xs text-gray-500 space-y-1">
                  <div className="flex items-center gap-1">
                    <span className="w-3 h-3 bg-green-500 rounded-full"></span>
                    <span>High Match (70%+)</span>
                  </div>
                  <div className="flex items-center gap-1">
                    <span className="w-3 h-3 bg-yellow-500 rounded-full"></span>
                    <span>Moderate (50-70%)</span>
                  </div>
                  <div className="flex items-center gap-1">
                    <span className="w-3 h-3 bg-orange-500 rounded-full"></span>
                    <span>Low (&lt;50%)</span>
                  </div>
                </div>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-center mb-4">
                <div className="bg-blue-50 rounded-lg p-4">
                  <p className="text-sm text-gray-600">Query</p>
                  <p className="font-bold text-blue-600 text-sm">{result.metadata.query}</p>
                </div>
                <div className="bg-green-50 rounded-lg p-4">
                  <p className="text-sm text-gray-600">Matched</p>
                  <p className="font-bold text-green-600">{result.total_matches}</p>
                </div>
                <div className="bg-purple-50 rounded-lg p-4">
                  <p className="text-sm text-gray-600">Scraped</p>
                  <p className="font-bold text-purple-600">{result.metadata.total_scraped}</p>
                </div>
                <div className="bg-orange-50 rounded-lg p-4">
                  <p className="text-sm text-gray-600">Time</p>
                  <p className="font-bold text-orange-600">{result.metadata.processing_time}s</p>
                </div>
              </div>

              {/* Input Cropped Image - Verify cropping is correct */}
              {result.metadata.input_cropped_image && (
                <div className="mt-4 p-4 bg-purple-50 border-2 border-purple-200 rounded-lg">
                  <p className="text-sm font-semibold text-gray-800 mb-2">📸 Your Product (Auto-Cropped):</p>
                  <img
                    src={result.metadata.input_cropped_image}
                    alt="Cropped Input"
                    className="w-48 h-48 object-contain mx-auto bg-white rounded-lg border-2 border-purple-300"
                  />
                  <p className="text-xs text-gray-500 mt-2 text-center">
                    Bounding Box: {result.metadata.input_bbox ?
                      `(${result.metadata.input_bbox[0]}, ${result.metadata.input_bbox[1]}) to (${result.metadata.input_bbox[2]}, ${result.metadata.input_bbox[3]})`
                      : 'N/A'}
                  </p>
                </div>
              )}

              {/* Detected Object */}
              {result.metadata.detected_object && (
                <div className="mt-4 p-4 bg-gray-50 rounded-lg">
                  <p className="text-sm text-gray-600 mb-2">Detected Object:</p>
                  <span className="bg-blue-100 text-blue-700 px-3 py-1 rounded-full text-sm">
                    {result.metadata.detected_object}
                  </span>
                </div>
              )}

              {/* Vocabulary Feedback - Ask user to confirm new brand/category */}
              {result.metadata.new_vocabulary && (result.metadata.new_vocabulary.brand || result.metadata.new_vocabulary.category) && (
                <div className="mt-4 p-4 bg-yellow-50 border-2 border-yellow-300 rounded-lg">
                  <p className="text-sm font-semibold text-gray-800 mb-2">🤔 Is this detection correct?</p>

                  <div className="space-y-2 mb-3">
                    {result.metadata.new_vocabulary.brand && (
                      <div className="flex items-center gap-2">
                        <span className="text-sm text-gray-600">Brand:</span>
                        <span className="bg-yellow-100 text-yellow-800 px-2 py-1 rounded text-sm font-semibold">
                          {result.metadata.new_vocabulary.brand}
                        </span>
                      </div>
                    )}
                    {result.metadata.new_vocabulary.category && (
                      <div className="flex items-center gap-2">
                        <span className="text-sm text-gray-600">Category:</span>
                        <span className="bg-yellow-100 text-yellow-800 px-2 py-1 rounded text-sm font-semibold">
                          {result.metadata.new_vocabulary.category}
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="flex gap-2">
                    <button
                      onClick={async () => {
                        try {
                          const formData = new FormData()
                          if (result.metadata.new_vocabulary?.brand) {
                            formData.append('brand', result.metadata.new_vocabulary.brand)
                          }
                          if (result.metadata.new_vocabulary?.category) {
                            formData.append('category', result.metadata.new_vocabulary.category)
                          }
                          formData.append('is_correct', 'true')

                          await axios.post(`${API_URL}/feedback/vocabulary`, formData)
                          alert('✅ Saved to vocabulary! This will help improve future searches.')

                          // Clear the new_vocabulary so the prompt disappears
                          setResult({
                            ...result,
                            metadata: {
                              ...result.metadata,
                              new_vocabulary: { brand: null, category: null }
                            }
                          })
                        } catch (err) {
                          console.error('Failed to save feedback:', err)
                          alert('❌ Failed to save feedback')
                        }
                      }}
                      className="flex-1 bg-green-600 hover:bg-green-700 text-white font-semibold py-2 px-4 rounded-lg transition-colors"
                    >
                      ✅ Yes, Correct
                    </button>
                    <button
                      onClick={async () => {
                        try {
                          const formData = new FormData()
                          if (result.metadata.new_vocabulary?.brand) {
                            formData.append('brand', result.metadata.new_vocabulary.brand)
                          }
                          if (result.metadata.new_vocabulary?.category) {
                            formData.append('category', result.metadata.new_vocabulary.category)
                          }
                          formData.append('is_correct', 'false')

                          await axios.post(`${API_URL}/feedback/vocabulary`, formData)

                          // Clear the new_vocabulary so the prompt disappears
                          setResult({
                            ...result,
                            metadata: {
                              ...result.metadata,
                              new_vocabulary: { brand: null, category: null }
                            }
                          })
                        } catch (err) {
                          console.error('Failed to save feedback:', err)
                        }
                      }}
                      className="flex-1 bg-red-600 hover:bg-red-700 text-white font-semibold py-2 px-4 rounded-lg transition-colors"
                    >
                      ❌ No, Incorrect
                    </button>
                  </div>

                  <p className="text-xs text-gray-500 mt-2">
                    💡 Your feedback helps the system learn and improve detection accuracy
                  </p>
                </div>
              )}
            </div>

            {/* Products */}
            {result.results.map((product, idx) => {
              // Find cheapest platform for main link
              const cheapestPlatform = product.platforms.find(p => p.is_cheapest) || product.platforms[0]

              return (
                <div key={idx} className="bg-white rounded-2xl shadow-lg overflow-hidden hover:shadow-2xl transition-shadow">
                  {/* Clickable Card Header */}
                  <a
                    href={cheapestPlatform?.url || '#'}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="block p-6 hover:bg-gray-50 transition-colors cursor-pointer"
                  >
                    <div className="flex flex-col md:flex-row gap-6">
                      {/* Product Image */}
                      <div className="flex-shrink-0 relative group">
                        <img
                          src={(product as any).cropped_image || product.platforms[0]?.image_url || 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="200" height="200"%3E%3Crect fill="%23e5e7eb" width="200" height="200"/%3E%3Ctext fill="%239ca3af" font-size="16" x="50%25" y="45%25" text-anchor="middle" dy=".3em"%3E%F0%9F%96%BC%EF%B8%8F%3C/text%3E%3Ctext fill="%239ca3af" font-size="12" x="50%25" y="60%25" text-anchor="middle"%3EImage Not Available%3C/text%3E%3C/svg%3E'}
                          alt={product.product_name}
                          className="w-full md:w-48 h-48 object-contain rounded-xl shadow-md group-hover:scale-105 transition-transform bg-white border-2 border-gray-200"
                          loading="lazy"
                          onError={(e) => {
                            const img = e.target as HTMLImageElement
                            // Prevent infinite loop
                            if (!img.src.includes('data:image/svg')) {
                              // Try to find alternative image from other platforms
                              const altImage = product.platforms.find(p => p.image_url && p.image_url !== product.platforms[0]?.image_url)?.image_url

                              if (altImage && !img.dataset.triedAlt) {
                                img.dataset.triedAlt = 'true'
                                img.src = altImage
                              } else {
                                // Final fallback to placeholder
                                img.src = 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="200" height="200"%3E%3Crect fill="%23e5e7eb" width="200" height="200"/%3E%3Ctext fill="%239ca3af" font-size="16" x="50%25" y="45%25" text-anchor="middle" dy=".3em"%3E%F0%9F%96%BC%EF%B8%8F%3C/text%3E%3Ctext fill="%239ca3af" font-size="12" x="50%25" y="60%25" text-anchor="middle"%3EImage Not Available%3C/text%3E%3C/svg%3E'
                              }
                            }
                          }}
                        />
                        <div className="absolute inset-0 bg-black bg-opacity-0 group-hover:bg-opacity-10 rounded-xl transition-all flex items-center justify-center">
                          <span className="text-white opacity-0 group-hover:opacity-100 font-semibold">
                            🛒 View Product
                          </span>
                        </div>
                        {(product as any).cropped_image && (
                          <div className="absolute top-2 right-2 bg-blue-500 text-white text-[10px] px-2 py-1 rounded-full font-semibold shadow-lg">
                            ✂️ Cropped
                          </div>
                        )}
                      </div>

                      {/* Product Info */}
                      <div className="flex-1">
                        <h3 className="text-xl font-bold text-gray-800 mb-2 group-hover:text-blue-600 transition-colors">
                          {product.product_name}
                        </h3>
                        <div className="flex items-center gap-2 mb-2 flex-wrap">
                          {/* Similarity Score with Color Coding */}
                          <span className={`px-3 py-1 rounded-full text-sm font-semibold ${
                            product.similarity_score >= 0.7 ? 'bg-green-100 text-green-700' :
                            product.similarity_score >= 0.5 ? 'bg-yellow-100 text-yellow-700' :
                            'bg-orange-100 text-orange-700'
                          }`}>
                            {product.similarity_score >= 0.7 ? '✓' :
                             product.similarity_score >= 0.5 ? '~' : '?'}
                            {' '}Match: {(product.similarity_score * 100).toFixed(1)}%
                          </span>

                          {/* Detailed Score Breakdown (if available) */}
                          {(product as any).similarity_breakdown && (
                            <details className="inline-block">
                              <summary className="cursor-pointer text-xs text-blue-600 hover:text-blue-800 underline">
                                📊 View breakdown
                              </summary>
                              <div className="absolute z-10 mt-2 p-4 bg-white border-2 border-purple-200 rounded-lg shadow-xl text-xs space-y-2 min-w-[320px]">
                                <div className="font-bold text-gray-800 mb-2 border-b pb-2">🎯 Pinterest VGG16 Binary Features</div>
                                <div className="flex justify-between gap-4">
                                  <span className="text-gray-600">🧠 VGG16 fc6 Binary (60%):</span>
                                  <span className="font-semibold text-purple-600">{((product as any).similarity_breakdown.vgg16_score * 100).toFixed(1)}%</span>
                                </div>
                                <div className="text-[10px] text-gray-400 ml-4 mb-2">
                                  Hamming distance on 4096-bit features (+34% accuracy)
                                </div>
                                <div className="flex justify-between gap-4">
                                  <span className="text-gray-600">🎨 Color Histogram (20%):</span>
                                  <span className="font-semibold text-orange-600">{((product as any).similarity_breakdown.histogram_score * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between gap-4">
                                  <span className="text-gray-600">🔍 Perceptual Hash (10%):</span>
                                  <span className="font-semibold text-blue-600">{((product as any).similarity_breakdown.phash_score * 100).toFixed(1)}%</span>
                                </div>
                                <div className="flex justify-between gap-4">
                                  <span className="text-gray-600">📐 SSIM Structure (10%):</span>
                                  <span className="font-semibold text-green-600">{((product as any).similarity_breakdown.ssim_score * 100).toFixed(1)}%</span>
                                </div>
                                <div className="border-t pt-2 mt-2">
                                  <div className="text-gray-500 font-semibold mb-1 text-[10px]">Reference metrics (not used):</div>
                                  <div className="flex justify-between gap-4 text-gray-400 text-[10px]">
                                    <span>ORB (failed - always 0%):</span>
                                    <span>{((product as any).similarity_breakdown.feature_score * 100).toFixed(1)}%</span>
                                  </div>
                                  <div className="flex justify-between gap-4 text-gray-400 text-[10px]">
                                    <span>CLIP (failed - 70-80% all):</span>
                                    <span>{((product as any).similarity_breakdown.clip_score * 100).toFixed(1)}%</span>
                                  </div>
                                </div>
                                <div className="border-t pt-2 mt-2 text-purple-600 text-[10px] font-semibold">
                                  Formula: (60% × VGG16) + (20% × Color) + (10% × pHash) + (10% × SSIM)
                                </div>
                                <div className="text-[9px] text-gray-400 mt-1">
                                  Based on Pinterest Visual Discovery Paper
                                </div>
                              </div>
                            </details>
                          )}

                          {/* Quality Indicator */}
                          {product.similarity_score >= 0.7 && (
                            <span className="bg-green-500 text-white text-xs px-2 py-1 rounded-full">
                              High Match
                            </span>
                          )}
                          {product.similarity_score >= 0.5 && product.similarity_score < 0.7 && (
                            <span className="bg-yellow-500 text-white text-xs px-2 py-1 rounded-full">
                              Moderate Match
                            </span>
                          )}
                          {product.similarity_score < 0.5 && (
                            <span className="bg-orange-500 text-white text-xs px-2 py-1 rounded-full">
                              Low Match
                            </span>
                          )}

                          {cheapestPlatform && (
                            <span className="bg-blue-100 text-blue-700 px-3 py-1 rounded-full text-xs font-semibold">
                              Click to view on {cheapestPlatform.name}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  </a>

                  {/* Price Comparison Summary */}
                  <div className="px-6">
                  {product.price_comparison && (
                    <div className="bg-gradient-to-r from-green-50 to-blue-50 rounded-xl p-4 mb-4">
                    <div className="grid grid-cols-3 gap-4 text-center">
                      <div>
                        <p className="text-sm text-gray-600">Termurah</p>
                        <p className="font-bold text-green-600">
                          {formatPrice(product.price_comparison.cheapest_price)}
                        </p>
                        <p className="text-xs text-gray-500 capitalize">
                          {product.price_comparison.cheapest_platform}
                        </p>
                      </div>
                      <div>
                        <p className="text-sm text-gray-600">Selisih</p>
                        <p className="font-bold text-orange-600">
                          {formatPrice(product.price_comparison.price_difference)}
                        </p>
                        <p className="text-xs text-gray-500">
                          ({product.price_comparison.savings_percentage.toFixed(1)}%)
                        </p>
                      </div>
                      <div>
                        <p className="text-sm text-gray-600">Termahal</p>
                        <p className="font-bold text-red-600">
                          {formatPrice(product.price_comparison.most_expensive_price)}
                        </p>
                      </div>
                    </div>
                  </div>
                )}

                {/* Platform Prices */}
                <div className="grid md:grid-cols-2 gap-4">
                  {product.platforms.map((platform, pIdx) => (
                    <div
                      key={pIdx}
                      className={`border-2 rounded-xl p-4 ${
                        platform.is_cheapest
                          ? 'border-green-400 bg-green-50'
                          : 'border-gray-200'
                      }`}
                    >
                      <div className="flex gap-4 mb-3">
                        {/* Platform Product Image */}
                        <img
                          src={platform.image_url || 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="80" height="80"%3E%3Crect fill="%23e5e7eb" width="80" height="80"/%3E%3Ctext fill="%239ca3af" font-size="24" x="50%25" y="50%25" text-anchor="middle" dy=".3em"%3E%F0%9F%93%A6%3C/text%3E%3C/svg%3E'}
                          alt={`${platform.name} product`}
                          className="w-20 h-20 object-cover rounded-lg shadow-sm bg-gray-100 flex-shrink-0"
                          loading="lazy"
                          onError={(e) => {
                            const img = e.target as HTMLImageElement
                            if (!img.src.includes('data:image/svg')) {
                              img.src = 'data:image/svg+xml,%3Csvg xmlns="http://www.w3.org/2000/svg" width="80" height="80"%3E%3Crect fill="%23e5e7eb" width="80" height="80"/%3E%3Ctext fill="%239ca3af" font-size="24" x="50%25" y="50%25" text-anchor="middle" dy=".3em"%3E%F0%9F%93%A6%3C/text%3E%3C/svg%3E'
                            }
                          }}
                        />

                        {/* Platform Info */}
                        <div className="flex-1">
                          <div className="flex items-center justify-between mb-2">
                            <span className="font-bold text-gray-700 capitalize">
                              {platform.name}
                            </span>
                            {platform.is_cheapest && (
                              <span className="bg-green-500 text-white text-xs px-2 py-1 rounded-full">
                                TERMURAH
                              </span>
                            )}
                          </div>
                          <p className="text-2xl font-bold text-blue-600 mb-1">
                            {formatPrice(platform.price)}
                          </p>
                          {platform.shop_name && (
                            <p className="text-sm text-gray-600 mb-2">
                              🏪 {platform.shop_name}
                            </p>
                          )}
                        </div>
                      </div>

                      {/* Action Button */}
                      {platform.url && (
                        <a
                          href={platform.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-block w-full text-center bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold py-2 px-4 rounded-lg transition-colors"
                        >
                          🛒 Beli di {platform.name}
                        </a>
                      )}
                    </div>
                  ))}
                </div>
                  </div>
                </div>
              )
            })}
          </div>
        )}

        {/* Footer */}
        <div className="text-center mt-8 pb-8">
          <p className="text-gray-500 text-sm">
            🤖 Powered by CLIP + OCR + Category Classification | Enhanced Error Handling
          </p>
        </div>
      </div>
    </div>
  )
}
