import { useNavigate } from 'react-router-dom'
import { AlertCircle, MapPin, Download, RotateCcw, ScanEye, CheckCircle2, AlertTriangle, HelpCircle } from 'lucide-react'
import { useScreening } from '../ScreeningContext'

// Same rule as result_category() in main.py. Used only if the backend did not send "category".
const NORMAL_MAX = 0.20     // abnormal-cell probability below this, with both models agreeing -> normal
const ABNORMAL_MIN = 0.50   // abnormal-cell probability at or above this -> abnormal

function categoryFor(p, disagree) {
  if (p === null) return null
  if (p >= ABNORMAL_MIN) return 'abnormal'
  if (p < NORMAL_MAX && !disagree) return 'normal'
  return 'uncertain'
}

const CATEGORIES = {
  normal: {
    title: 'No abnormal changes seen',
    Icon: CheckCircle2,
    box: 'bg-green-50 border-green-200', icon: 'text-green-700', text: 'text-green-900',
    message: (cls) => `The cell in this image looks like a normal cell type (${cls}). ` +
      'This is a screening result, not a diagnosis: one image can miss abnormal cells, ' +
      'so keep up regular cervical screening with your doctor.',
  },
  abnormal: {
    title: 'Abnormal cells found',
    Icon: AlertTriangle,
    box: 'bg-rose-50 border-rose-200', icon: 'text-rose', text: 'text-rose',
    message: (cls) => `The image shows features of abnormal cervical cells (${cls}), which are often ` +
      'linked to HPV infection. This is not a cancer diagnosis, but please see a gynecologist soon ' +
      'for a follow-up test.',
  },
  uncertain: {
    title: 'Uncertain result',
    Icon: HelpCircle,
    box: 'bg-amber-50 border-amber-200', icon: 'text-amber-700', text: 'text-amber-900',
    message: (cls, disagree) => 'The image analysis could not reach a clear answer' +
      (disagree ? ' (the two image models disagreed)' : '') +
      '. A specialist should review this sample, so please consult a gynecologist.',
  },
}

function riskColor(percent) {
  if (percent < 35) return { text: 'text-green-600', ring: '#3C9660', bg: 'bg-green-50', label: 'Low' }
  if (percent < 65) return { text: 'text-amber-600', ring: '#C99A3B', bg: 'bg-amber-50', label: 'Moderate' }
  return { text: 'text-rose', ring: '#D6536D', bg: 'bg-rose-50', label: 'High' }
}

function Results() {
  const navigate = useNavigate()
  const { imagePrediction, symptomRisk, finalRisk, hospitals, gradcamImages } = useScreening()

  // Guard: if someone lands here directly without going through the flow
  if (!imagePrediction || finalRisk === null) {
    return (
      <div className="min-h-screen bg-mint flex flex-col items-center justify-center px-6 text-center">
        <p className="text-gray-600 mb-6">No screening result found. Please start from the beginning.</p>
        <button
          onClick={() => navigate('/')}
          className="bg-teal-deep hover:bg-teal-ink text-white font-medium px-6 py-3 rounded-full transition"
        >
          Go to Start
        </button>
      </div>
    )
  }

  const risk = riskColor(finalRisk)
  const circumference = 2 * Math.PI * 80
  const offset = circumference - (finalRisk / 100) * circumference

  // Sent by the backend's /predict-image (older backends may not send it)
  const pAbnormal = typeof imagePrediction.abnormal_probability === 'number'
    ? imagePrediction.abnormal_probability
    : null
  const modelsDisagree = Boolean(imagePrediction.models_disagree)
  const categoryKey = CATEGORIES[imagePrediction.category]
    ? imagePrediction.category
    : categoryFor(pAbnormal, modelsDisagree)
  const category = categoryKey ? CATEGORIES[categoryKey] : null

  const handleDownloadReport = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/generate-report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_class: imagePrediction.class,
          image_confidence: imagePrediction.confidence,
          symptom_risk: symptomRisk,
          final_risk_percent: finalRisk,
          category: categoryKey,
          hospitals: hospitals.length ? hospitals : [],
        }),
      })
      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'cervisense_screening_report.pdf'
      a.click()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      alert('Could not generate report. Make sure the backend server is running.')
      console.error(err)
    }
  }

  return (
    <div className="min-h-screen bg-mint px-6 py-16 flex flex-col items-center">
      <span className="uppercase tracking-[0.25em] text-xs font-semibold text-rose mb-3">
        Step 3 of 3
      </span>
      <h2 className="font-display text-4xl font-semibold text-teal-ink mb-10">
        Your Screening Result
      </h2>

      {category ? (
        <div className={`w-full max-w-xl flex gap-4 border rounded-2xl p-6 mb-4 ${category.box}`}>
          <category.Icon className={`w-8 h-8 shrink-0 ${category.icon}`} />
          <div className={category.text}>
            <p className="font-display text-2xl font-semibold mb-2">{category.title}</p>
            <p className="text-sm">{category.message(imagePrediction.class, modelsDisagree)}</p>
          </div>
        </div>
      ) : (
        <div className="relative w-56 h-56 mb-4">
          <svg className="w-full h-full -rotate-90" viewBox="0 0 200 200">
            <circle cx="100" cy="100" r="80" fill="none" stroke="#E5E7EB" strokeWidth="14" />
            <circle
              cx="100" cy="100" r="80" fill="none"
              stroke={risk.ring} strokeWidth="14" strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={offset}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className={`text-4xl font-bold ${risk.text}`}>{finalRisk}%</span>
            <span className="text-sm text-gray-500">{risk.label} Risk</span>
          </div>
        </div>
      )}

      <p className="w-full max-w-xl text-xs text-gray-500 text-center mb-4">
        {category && <>Combined screening score: <span className="font-semibold">{finalRisk}% ({risk.label})</span>. </>}
        The score combines the image analysis (80%) and risk factors (20%).
        It is <span className="font-semibold">not</span> the chance of having cancer.
      </p>

      <div className="flex items-center gap-2 text-sm bg-white text-gray-600 border border-gray-200 rounded-full px-4 py-2 mb-10">
        <AlertCircle className="w-4 h-4" />
        Screening result — not a diagnosis. Consult a doctor for confirmation.
      </div>

      <div className="w-full max-w-xl grid grid-cols-2 gap-4 mb-10">
        <div className="bg-white rounded-2xl border border-teal-deep/10 p-5">
          <p className="text-xs uppercase tracking-wide text-gray-400 mb-2">Image Analysis</p>
          <p className="font-display text-xl font-semibold text-teal-ink mb-1">{imagePrediction.class}</p>
          <p className="text-sm text-gray-500">{Math.round(imagePrediction.confidence * 100)}% confidence</p>
          {pAbnormal !== null && (
            <p className="text-sm text-gray-500">{Math.round(pAbnormal * 100)}% abnormal-cell probability</p>
          )}
        </div>
        <div className="bg-white rounded-2xl border border-teal-deep/10 p-5">
          <p className="text-xs uppercase tracking-wide text-gray-400 mb-2">Symptom Analysis</p>
          <p className="font-display text-xl font-semibold text-teal-ink mb-1">{Math.round(symptomRisk * 100)}%</p>
          <p className="text-sm text-gray-500">risk factor score</p>
        </div>
      </div>

      {/* Grad-CAM explainability section — only renders once /gradcam has returned */}
      {gradcamImages && (
        <div className="w-full max-w-xl bg-white rounded-2xl border border-teal-deep/10 p-5 mb-10">
          <div className="flex items-center gap-2 mb-4">
            <ScanEye className="w-4 h-4 text-teal-deep" />
            <p className="text-xs uppercase tracking-wide text-gray-400">
              Model Explainability (Grad-CAM)
            </p>
          </div>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <img
                src={gradcamImages.overlay_image}
                alt="Grad-CAM overlay on cell image"
                className="w-full aspect-square object-cover rounded-xl border border-teal-deep/10"
              />
              <p className="text-xs text-gray-500 text-center mt-2">Overlay</p>
            </div>
            <div>
              <img
                src={gradcamImages.heatmap_image}
                alt="Grad-CAM heatmap"
                className="w-full aspect-square object-cover rounded-xl border border-teal-deep/10"
              />
              <p className="text-xs text-gray-500 text-center mt-2">Heatmap</p>
            </div>
          </div>
          <p className="text-xs text-gray-400 mt-4 text-center">
            Warmer colors show the regions the model focused on most when making its prediction.
          </p>
        </div>
      )}

      <div className="flex flex-wrap gap-3 justify-center">
        <button
          onClick={() => navigate('/hospitals')}
          className="flex items-center gap-2 bg-teal-deep hover:bg-teal-ink text-white font-medium px-6 py-3 rounded-full transition"
        >
          <MapPin className="w-4 h-4" /> Find Nearby Hospitals
        </button>
        <button
          onClick={handleDownloadReport}
          className="flex items-center gap-2 bg-white border border-teal-deep/20 hover:border-teal-deep/40 text-teal-ink font-medium px-6 py-3 rounded-full transition"
        >
          <Download className="w-4 h-4" /> Download Report
        </button>
        <button
          onClick={() => navigate('/')}
          className="flex items-center gap-2 text-gray-500 hover:text-gray-700 font-medium px-6 py-3 rounded-full transition"
        >
          <RotateCcw className="w-4 h-4" /> Start Over
        </button>
      </div>
    </div>
  )
}

export default Results