import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { UploadCloud, ArrowRight, Loader2 } from 'lucide-react'
import { useScreening } from '../ScreeningContext'

function Upload() {
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const navigate = useNavigate()
  const {
    imageFile,
    setImageFile,
    setImagePrediction,
    setGradcamImages, // { overlay_image, heatmap_image } — add this to ScreeningContext.jsx if not there yet
  } = useScreening()

  const handleFile = (selectedFile) => {
    if (!selectedFile) return
    setImageFile(selectedFile)
    setPreview(URL.createObjectURL(selectedFile))
    setError(null)
  }

  const handleDrop = (e) => {
    e.preventDefault()
    handleFile(e.dataTransfer.files[0])
  }

  // Fire-and-forget: fetch Grad-CAM in the background, don't block navigation on it
  const fetchGradcam = async (file) => {
    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch('http://127.0.0.1:8000/gradcam', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) throw new Error('Grad-CAM request failed')

      const data = await response.json()
      // Expected shape: { overlay_image: "data:image/png;base64,...", heatmap_image: "data:image/png;base64,..." }
      setGradcamImages(data)
    } catch (err) {
      console.error('Grad-CAM fetch failed:', err)
      // Non-fatal — Results page just won't show the heatmap if this fails
      setGradcamImages(null)
    }
  }

  const handleContinue = async () => {
    setLoading(true)
    setError(null)
    try {
      const formData = new FormData()
      formData.append('file', imageFile)

      const response = await fetch('http://127.0.0.1:8000/predict-image', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) throw new Error('Backend returned an error')

      const data = await response.json()

      // Gatekeeper check — backend flags non-cell images via valid_image: false.
      // This must run BEFORE navigating or firing Grad-CAM, otherwise invalid
      // images (like your amoeba photo) slip through and produce a meaningless risk score.
      if (data.valid_image === false) {
        setError(data.message || 'This doesn\'t appear to be a valid pap smear cell image.')
        setLoading(false)
        return
      }

      setImagePrediction(data)

      // Kick off Grad-CAM right after the prediction succeeds.
      // Not awaited on purpose — no need to make the user wait longer to move on.
      fetchGradcam(imageFile)

      navigate('/symptoms')
    } catch (err) {
      console.error(err)
      setError('Could not analyze the image. Make sure the backend server is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-mint flex flex-col items-center px-6 py-16">
      <span className="uppercase tracking-[0.25em] text-xs font-semibold text-rose mb-3">
        Step 1 of 3
      </span>
      <h2 className="font-display text-4xl font-semibold text-teal-ink mb-2">
        Upload Cell Sample
      </h2>
      <p className="text-gray-600 mb-10 text-center max-w-md">
        Upload a clear, well-lit image of the pap smear cell sample.
      </p>

      <div
        onDrop={handleDrop}
        onDragOver={(e) => e.preventDefault()}
        onClick={() => document.getElementById('fileInput').click()}
        className="w-72 h-72 rounded-full border-2 border-dashed border-teal-deep/40 bg-white flex flex-col items-center justify-center text-center cursor-pointer hover:border-rose transition-colors duration-300 overflow-hidden"
      >
        {preview ? (
          <img src={preview} alt="preview" className="w-full h-full object-cover rounded-full scale-125" />
        ) : (
          <>
            <UploadCloud className="w-10 h-10 text-teal-deep/50 mb-3" />
            <p className="text-gray-500 text-sm px-8">
              Click or drag an image here
            </p>
          </>
        )}
        <input
          id="fileInput"
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => handleFile(e.target.files[0])}
        />
      </div>

      {imageFile && (
        <p className="text-sm text-gray-500 mt-4">{imageFile.name}</p>
      )}

      {error && (
        <p className="text-sm text-rose mt-3 max-w-md text-center">{error}</p>
      )}

      <button
        disabled={!imageFile || loading}
        onClick={handleContinue}
        className="group mt-10 flex items-center gap-2 bg-teal-deep hover:bg-teal-ink disabled:bg-gray-300 disabled:cursor-not-allowed text-white font-medium px-7 py-3.5 rounded-full transition-all duration-300"
      >
        {loading ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" /> Analyzing image...
          </>
        ) : (
          <>
            Continue to Symptoms
            <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
          </>
        )}
      </button>
    </div>
  )
}

export default Upload