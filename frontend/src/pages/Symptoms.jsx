import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, Languages, Loader2, Mic, MicOff, X, CheckCircle, AlertCircle } from 'lucide-react'
import { useScreening } from '../ScreeningContext'
import { API_BASE_URL } from '../config'

const YES_NO_FIELDS = [
  { key: 'smokes', label: 'Smoking', backendField: 'Smokes' },
  { key: 'contraceptives', label: 'Hormonal contraceptive use', backendField: 'Hormonal Contraceptives' },
  { key: 'iud', label: 'IUD use', backendField: 'IUD' },
  { key: 'stdHistory', label: 'History of STDs', backendField: 'STDs' },
  { key: 'hpv', label: 'HPV diagnosis', backendField: 'STDs:HPV' },
]

const LANGUAGES = [
  { value: 'English',  label: 'English' },
  { value: 'Hindi',    label: 'हिन्दी' },
  { value: 'Telugu',   label: 'తెలుగు' },
  { value: 'Kannada',  label: 'ಕನ್ನಡ' },
  { value: 'Tamil',    label: 'தமிழ்' },
  { value: 'Marathi',  label: 'मराठी' },
]

// What the browser's SpeechRecognition API expects for each language
const LANG_CODES = {
  English: 'en-IN',
  Hindi: 'hi-IN',
  Telugu: 'te-IN',
  Kannada: 'kn-IN',
  Tamil: 'ta-IN',
  Marathi: 'mr-IN',
}

// Prompt shown to the user before they start recording
const RECORDING_PROMPT = {
  English: "Please mention: your age, number of pregnancies, whether you smoke, contraceptive use, IUD use, STD history, and HPV status.",
  Hindi: "कृपया बताएं: आपकी उम्र, गर्भधारण की संख्या, क्या आप धूम्रपान करती हैं, गर्भनिरोधक उपयोग, IUD, STD इतिहास, और HPV।",
  Telugu: "దయచేసి చెప్పండి: మీ వయస్సు, గర్భాల సంఖ్య, ధూమపానం చేస్తారా, గర్భనిరోధకాలు, IUD, STD చరిత్ర మరియు HPV.",
  Kannada: "ದಯವಿಟ್ಟು ಹೇಳಿ: ನಿಮ್ಮ ವಯಸ್ಸು, ಗರ್ಭಾವಸ್ಥೆಗಳ ಸಂಖ್ಯೆ, ಧೂಮಪಾನ, ಗರ್ಭನಿರೋಧಕ ಬಳಕೆ, IUD, STD ಇತಿಹಾಸ ಮತ್ತು HPV.",
  Tamil: "தயவுசெய்து கூறுங்கள்: உங்கள் வயது, கர்ப்பங்களின் எண்ணிக்கை, புகைபிடிக்கிறீர்களா, கருத்தடை, IUD, STD வரலாறு மற்றும் HPV.",
  Marathi: "कृपया सांगा: तुमचे वय, गर्भधारणांची संख्या, धूम्रपान, गर्भनिरोधक वापर, IUD, STD इतिहास आणि HPV.",
}

function Symptoms() {
  const navigate = useNavigate()
  const { imagePrediction, setSymptomAnswers, setSymptomRisk, setFinalRisk } = useScreening()

  // Form state
  const [age, setAge] = useState('')
  const [pregnancies, setPregnancies] = useState('')
  const [answers, setAnswers] = useState({})
  const [language, setLanguage] = useState('English')
  const [freeText, setFreeText] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Voice input state
  const [showPrompt, setShowPrompt] = useState(false)   // pre-recording prompt modal
  const [recording, setRecording] = useState(false)
  const [voiceLoading, setVoiceLoading] = useState(false)
  const [voiceResult, setVoiceResult] = useState(null)  // { captured, unmapped, transcript }
  const recognitionRef = useRef(null)

  const toggleAnswer = (key) => {
    setAnswers((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  // ─── Voice recording ────────────────────────────────────────────────────────

  const startRecording = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SpeechRecognition) {
      setError('Voice input is not supported in this browser. Please use Chrome or Edge.')
      return
    }

    const recognition = new SpeechRecognition()
    recognition.lang = LANG_CODES[language] || 'en-IN'
    recognition.interimResults = false
    recognition.maxAlternatives = 1

    recognition.onstart = () => {
      setRecording(true)
      setShowPrompt(false)
      setVoiceResult(null)
    }

    recognition.onresult = async (event) => {
      const transcript = event.results[0][0].transcript
      setRecording(false)
      setVoiceLoading(true)
      await processVoiceTranscript(transcript)
    }

    recognition.onerror = (event) => {
      setRecording(false)
      setVoiceLoading(false)
      if (event.error === 'no-speech') {
        setError('No speech detected. Please try again.')
      } else if (event.error === 'not-allowed') {
        setError('Microphone access was denied. Please allow microphone permission in your browser.')
      } else {
        setError(`Voice recognition error: ${event.error}`)
      }
    }

    recognition.onend = () => {
      setRecording(false)
    }

    recognitionRef.current = recognition
    recognition.start()
  }

  const stopRecording = () => {
    if (recognitionRef.current) {
      recognitionRef.current.stop()
    }
    setRecording(false)
  }

  const processVoiceTranscript = async (transcript) => {
    try {
      // Step 1: translate to English if needed
      let englishText = transcript
      if (language !== 'English') {
        const translateRes = await fetch(`${API_BASE_URL}/translate-symptoms`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: transcript, language: language.toLowerCase() }),
        })
        const translateData = await translateRes.json()
        englishText = translateData.translated_text
      }

      // Step 2: send to backend for LLM-based field extraction
      const extractRes = await fetch(`${API_BASE_URL}/extract-symptoms`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: englishText, original_transcript: transcript }),
      })
      const extractData = await extractRes.json()

      // Step 3: auto-fill whatever fields were extracted
      const captured = []
      const newAnswers = { ...answers }

      if (extractData.age !== null && extractData.age !== undefined) {
        setAge(String(extractData.age))
        captured.push(`Age: ${extractData.age}`)
      }
      if (extractData.pregnancies !== null && extractData.pregnancies !== undefined) {
        setPregnancies(String(extractData.pregnancies))
        captured.push(`Pregnancies: ${extractData.pregnancies}`)
      }
      const boolFields = [
        { extractKey: 'smokes', formKey: 'smokes', label: 'Smoking' },
        { extractKey: 'hormonal_contraceptives', formKey: 'contraceptives', label: 'Hormonal contraceptives' },
        { extractKey: 'iud', formKey: 'iud', label: 'IUD use' },
        { extractKey: 'stds', formKey: 'stdHistory', label: 'STD history' },
        { extractKey: 'hpv', formKey: 'hpv', label: 'HPV' },
      ]
      boolFields.forEach(({ extractKey, formKey, label }) => {
        if (extractData[extractKey] !== null && extractData[extractKey] !== undefined) {
          newAnswers[formKey] = extractData[extractKey]
          captured.push(`${label}: ${extractData[extractKey] ? 'Yes' : 'No'}`)
        }
      })
      setAnswers(newAnswers)

      // Step 4: show summary
      setVoiceResult({
        transcript,
        captured,
        unmapped: extractData.unmapped || [],
      })
      // also put the transcript in the freeText box
      setFreeText(transcript)

    } catch (err) {
      console.error(err)
      setError('Could not process voice input. Please try typing your symptoms instead.')
    } finally {
      setVoiceLoading(false)
    }
  }

  // ─── Form submit ─────────────────────────────────────────────────────────────

  const handleSubmit = async () => {
    setLoading(true)
    setError(null)
    try {
      let translatedText = freeText
      if (freeText && language !== 'English') {
        const translateRes = await fetch(`${API_BASE_URL}/translate-symptoms`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: freeText, language: language.toLowerCase() }),
        })
        const translateData = await translateRes.json()
        translatedText = translateData.translated_text
      }

      const symptomPayload = {
        Age: Number(age) || 27,
        'Num of pregnancies': Number(pregnancies) || 0,
      }
      YES_NO_FIELDS.forEach(({ key, backendField }) => {
        symptomPayload[backendField] = answers[key] ? 1 : 0
      })

      const symptomRes = await fetch(`${API_BASE_URL}/predict-symptoms`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(symptomPayload),
      })
      const symptomData = await symptomRes.json()
      setSymptomRisk(symptomData.symptom_risk)
      setSymptomAnswers({ ...answers, age, pregnancies, freeText: translatedText, language })

      const fuseRes = await fetch(`${API_BASE_URL}/fuse-risk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_confidence: imagePrediction?.confidence || 0,
          image_is_abnormal: imagePrediction?.is_abnormal || false,
          image_abnormal_probability: imagePrediction?.abnormal_probability,
          symptom_risk: symptomData.symptom_risk,
        }),
      })
      const fuseData = await fuseRes.json()
      setFinalRisk(fuseData.final_risk_percent)

      navigate('/results')
    } catch (err) {
      console.error(err)
      setError('Could not process symptoms. Make sure the backend server is running.')
    } finally {
      setLoading(false)
    }
  }

  // ─── Render ──────────────────────────────────────────────────────────────────

  return (
    <div className="min-h-screen bg-mint px-6 py-16 flex flex-col items-center">

      {/* Pre-recording prompt modal */}
      {showPrompt && (
        <div className="fixed inset-0 bg-black/40 flex items-center justify-center z-50 px-4">
          <div className="bg-white rounded-3xl shadow-xl p-8 max-w-md w-full">
            <div className="flex items-start justify-between mb-4">
              <h3 className="font-semibold text-teal-ink text-lg">Before you speak</h3>
              <button onClick={() => setShowPrompt(false)} className="text-gray-400 hover:text-gray-600">
                <X className="w-5 h-5" />
              </button>
            </div>
            <p className="text-sm text-gray-500 mb-3">
              For best results, please mention only these details in your recording:
            </p>
            <div className="bg-mint rounded-2xl px-4 py-3 text-sm text-teal-ink leading-relaxed mb-6">
              {RECORDING_PROMPT[language]}
            </div>
            <p className="text-xs text-gray-400 mb-6">
              Anything else you say (e.g. other symptoms) cannot be captured by this form and will be shown separately so you can add it manually.
            </p>
            <button
              onClick={() => { setShowPrompt(false); startRecording() }}
              className="w-full flex items-center justify-center gap-2 bg-teal-deep text-white font-medium py-3 rounded-full hover:bg-teal-ink transition-colors"
            >
              <Mic className="w-4 h-4" /> Start Recording
            </button>
          </div>
        </div>
      )}

      <span className="uppercase tracking-[0.25em] text-xs font-semibold text-rose mb-3">
        Step 2 of 3
      </span>
      <h2 className="font-display text-4xl font-semibold text-teal-ink mb-2">
        Tell Us About Your Symptoms
      </h2>
      <p className="text-gray-600 mb-10 text-center max-w-md">
        This helps refine the screening result alongside the image analysis.
      </p>

      <div className="w-full max-w-xl bg-white rounded-3xl shadow-sm border border-teal-deep/10 p-8 space-y-6">

        {/* Age + Pregnancies */}
        <div className="grid grid-cols-2 gap-4 max-w-xs">
          <div>
            <label className="text-sm text-gray-600 block mb-1">Age</label>
            <input
              type="number"
              value={age}
              min="0"
              max="120"
              onChange={(e) => {
                const val = Math.min(120, Math.max(0, Number(e.target.value)))
                setAge(val === 0 && e.target.value === '' ? '' : String(val))
              }}
              className="w-full border border-gray-200 rounded-xl px-3 py-2 focus:outline-none focus:ring-2 focus:ring-teal-deep/40"
            />
          </div>
          <div>
            <label className="text-sm text-gray-600 block mb-1">Pregnancies</label>
            <input
              type="number"
              value={pregnancies}
              min="0"
              max="20"
              onChange={(e) => {
                const val = Math.min(20, Math.max(0, Number(e.target.value)))
                setPregnancies(val === 0 && e.target.value === '' ? '' : String(val))
              }}
              className="w-full border border-gray-200 rounded-xl px-3 py-2 focus:outline-none focus:ring-2 focus:ring-teal-deep/40"
            />
          </div>
        </div>

        {/* Yes/No toggles */}
        <div className="grid grid-cols-2 gap-3">
          {YES_NO_FIELDS.map(({ key, label }) => (
            <button
              key={key}
              onClick={() => toggleAnswer(key)}
              className={`text-sm text-left px-4 py-3 rounded-xl border transition-colors ${
                answers[key]
                  ? 'bg-teal-deep text-white border-teal-deep'
                  : 'bg-white text-gray-600 border-gray-200 hover:border-teal-deep/40'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Free text + language + voice button */}
        <div>
          <div className="flex items-center justify-between mb-1">
            <label className="text-sm text-gray-600">Describe symptoms in your own words</label>
            <div className="flex items-center gap-2 text-gray-400">
              <Languages className="w-4 h-4" />
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="text-sm text-gray-600 bg-transparent focus:outline-none"
              >
                {LANGUAGES.map(({ value, label }) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="relative">
            <textarea
              value={freeText}
              onChange={(e) => setFreeText(e.target.value)}
              rows={3}
              placeholder="Optional — type or use the mic to speak in any supported language"
              className="w-full border border-gray-200 rounded-xl px-3 py-2 pr-12 focus:outline-none focus:ring-2 focus:ring-teal-deep/40 resize-none"
            />

            {/* Mic button inside textarea */}
            <button
              type="button"
              onClick={() => recording ? stopRecording() : setShowPrompt(true)}
              disabled={voiceLoading}
              title={recording ? 'Stop recording' : 'Speak your symptoms'}
              className={`absolute bottom-3 right-3 p-1.5 rounded-full transition-colors ${
                recording
                  ? 'bg-rose text-white animate-pulse'
                  : voiceLoading
                  ? 'bg-gray-100 text-gray-400 cursor-wait'
                  : 'bg-teal-deep/10 text-teal-deep hover:bg-teal-deep/20'
              }`}
            >
              {voiceLoading
                ? <Loader2 className="w-4 h-4 animate-spin" />
                : recording
                ? <MicOff className="w-4 h-4" />
                : <Mic className="w-4 h-4" />
              }
            </button>
          </div>

          {/* Recording indicator */}
          {recording && (
            <p className="text-xs text-rose mt-1 flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-rose inline-block animate-ping" />
              Recording... tap the mic to stop
            </p>
          )}
          {voiceLoading && (
            <p className="text-xs text-gray-400 mt-1">Processing your voice input...</p>
          )}
        </div>

        {/* Voice result: captured + unmapped */}
        {voiceResult && (
          <div className="rounded-2xl border border-gray-100 bg-gray-50 p-4 space-y-3 text-sm">
            <p className="text-xs text-gray-400 italic">
              You said: "{voiceResult.transcript}"
            </p>

            {voiceResult.captured.length > 0 && (
              <div>
                <p className="font-medium text-teal-ink mb-1 flex items-center gap-1">
                  <CheckCircle className="w-3.5 h-3.5 text-green-500" /> Captured and filled in:
                </p>
                <ul className="space-y-0.5 pl-5">
                  {voiceResult.captured.map((item, i) => (
                    <li key={i} className="text-gray-600 list-disc">{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {voiceResult.unmapped.length > 0 && (
              <div>
                <p className="font-medium text-amber-600 mb-1 flex items-center gap-1">
                  <AlertCircle className="w-3.5 h-3.5" /> Not captured (please fill in manually if relevant):
                </p>
                <ul className="space-y-0.5 pl-5">
                  {voiceResult.unmapped.map((item, i) => (
                    <li key={i} className="text-gray-500 list-disc">{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {voiceResult.captured.length === 0 && (
              <p className="text-gray-500">
                We couldn't extract any of the required fields from your recording. Please try again or fill in the form manually.
              </p>
            )}
          </div>
        )}
      </div>

      {error && <p className="text-sm text-rose mt-4 max-w-md text-center">{error}</p>}

      <button
        onClick={handleSubmit}
        disabled={loading}
        className="group mt-8 flex items-center gap-2 bg-teal-deep hover:bg-teal-ink disabled:bg-gray-300 text-white font-medium px-7 py-3.5 rounded-full transition-all duration-300"
      >
        {loading ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" /> Calculating your risk...
          </>
        ) : (
          <>
            Get My Results
            <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
          </>
        )}
      </button>
    </div>
  )
}

export default Symptoms