import { ArrowRight } from 'lucide-react'
import { useNavigate } from 'react-router-dom'

function Landing() {
  const navigate = useNavigate()

  return (
    <div className="min-h-screen bg-mint flex flex-col items-center justify-center px-6 text-center relative overflow-hidden">
      {/* Scattered cell cluster motif — top left */}
      <svg className="absolute -top-10 -left-16 w-96 h-96 opacity-70" viewBox="0 0 400 400">
        <circle cx="80" cy="90" r="46" fill="none" stroke="#0F626C" strokeWidth="1.2" opacity="0.25" />
        <circle cx="80" cy="90" r="6" fill="#0F626C" opacity="0.3" />
        <circle cx="170" cy="60" r="26" fill="none" stroke="#D6536D" strokeWidth="1.2" opacity="0.3" />
        <circle cx="170" cy="60" r="4" fill="#D6536D" opacity="0.35" />
        <circle cx="140" cy="160" r="14" fill="none" stroke="#0F626C" strokeWidth="1" opacity="0.2" />
        <circle cx="230" cy="130" r="60" fill="none" stroke="#0F626C" strokeWidth="1" opacity="0.15" />
      </svg>

      {/* Scattered cell cluster motif — bottom right */}
      <svg className="absolute -bottom-16 -right-10 w-96 h-96 opacity-70" viewBox="0 0 400 400">
        <circle cx="300" cy="300" r="54" fill="none" stroke="#D6536D" strokeWidth="1.2" opacity="0.25" />
        <circle cx="300" cy="300" r="6" fill="#D6536D" opacity="0.3" />
        <circle cx="220" cy="340" r="22" fill="none" stroke="#0F626C" strokeWidth="1.2" opacity="0.3" />
        <circle cx="220" cy="340" r="4" fill="#0F626C" opacity="0.35" />
        <circle cx="340" cy="220" r="16" fill="none" stroke="#D6536D" strokeWidth="1" opacity="0.2" />
      </svg>

      <div className="relative z-10 flex flex-col items-center">
        <h1 className="font-display text-6xl font-semibold text-teal-ink mb-5 tracking-tight">
          CerviSense
        </h1>
        <p className="text-lg text-gray-600 max-w-lg mb-7 leading-relaxed">
          Combines pap smear cell analysis with symptom-based risk assessment
          to help flag early signs of cervical cancer — built for accessible
          screening across India.
        </p>
        <div className="border border-gold/40 bg-white/80 backdrop-blur text-sm text-gray-700 rounded-2xl px-5 py-4 max-w-lg mb-9 text-left">
          <span className="font-semibold text-gold">Please note — </span>
          this is a screening tool, not a medical diagnosis. Always consult a
          gynecologist or oncologist for clinical evaluation.
        </div>
        <button
          onClick={() => navigate('/upload')}
          className="group flex items-center gap-2 bg-teal-deep hover:bg-teal-ink text-white font-medium px-7 py-3.5 rounded-full transition-all duration-300"
        >
          Start Screening
          <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
        </button>
        <span className="uppercase tracking-[0.25em] text-xs font-semibold text-rose mt-16">
          Screening &amp; Decision Support
        </span>
      </div>
    </div>
  )
}

export default Landing