import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { MapContainer, TileLayer, Marker, Popup } from 'react-leaflet'
import { Phone, MapPinned, ArrowLeft, Loader2 } from 'lucide-react'
import L from 'leaflet'
import { useScreening } from '../ScreeningContext'
import { API_BASE_URL } from '../config'

delete L.Icon.Default.prototype._getIconUrl
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
})

function Hospitals() {
  const navigate = useNavigate()
  const { hospitals, setHospitals } = useScreening()
  const [center, setCenter] = useState([12.9716, 77.5946])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!navigator.geolocation) {
      setError('Geolocation not supported by your browser. Showing default location.')
      fetchHospitals(center[0], center[1])
      return
    }

    navigator.geolocation.getCurrentPosition(
      (position) => {
        const lat = position.coords.latitude
        const lng = position.coords.longitude
        setCenter([lat, lng])
        fetchHospitals(lat, lng)
      },
      (err) => {
        console.error(err)
        setError('Location permission denied. Showing hospitals near a default location.')
        fetchHospitals(center[0], center[1])
      }
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const fetchHospitals = async (lat, lng) => {
    setLoading(true)
    try {
      const response = await fetch(`${API_BASE_URL}/nearby-hospitals?lat=${lat}&lng=${lng}&radius_km=10`)
      const data = await response.json()
      setHospitals(data.hospitals || [])
    } catch (err) {
      console.error(err)
      setError('Could not fetch hospitals. Make sure the backend server is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-mint px-6 py-16 flex flex-col items-center">
      <button
        onClick={() => navigate('/results')}
        className="self-start ml-[max(1.5rem,calc(50%-320px))] flex items-center gap-1 text-gray-500 hover:text-teal-ink text-sm mb-4"
      >
        <ArrowLeft className="w-4 h-4" /> Back to results
      </button>

      <h2 className="font-display text-4xl font-semibold text-teal-ink mb-2">
        Nearby Hospitals
      </h2>
      <p className="text-gray-600 mb-8 text-center max-w-md">
        Gynecology and oncology centers near your location.
      </p>

      {error && <p className="text-sm text-amber-600 mb-4 max-w-md text-center">{error}</p>}

      <div className="w-full max-w-2xl h-72 rounded-3xl overflow-hidden border border-teal-deep/10 mb-8">
        <MapContainer center={center} zoom={12} className="w-full h-full">
          <TileLayer
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; OpenStreetMap contributors'
          />
          {hospitals.map((h, i) => (
            h.lat && h.lng && (
              <Marker key={i} position={[h.lat, h.lng]}>
                <Popup>{h.name}</Popup>
              </Marker>
            )
          ))}
        </MapContainer>
      </div>

      {loading ? (
        <div className="flex items-center gap-2 text-gray-500">
          <Loader2 className="w-4 h-4 animate-spin" /> Finding hospitals near you...
        </div>
      ) : (
        <div className="w-full max-w-2xl space-y-4">
          {hospitals.length === 0 ? (
            <p className="text-gray-500 text-center">No hospitals found nearby.</p>
          ) : (
            hospitals.map((h, i) => (
              <div key={i} className="bg-white rounded-2xl border border-teal-deep/10 p-5 flex items-start justify-between">
                <div>
                  <p className="font-display text-lg font-semibold text-teal-ink mb-1">{h.name}</p>
                  <p className="text-sm text-gray-500 flex items-center gap-1">
                    <MapPinned className="w-3.5 h-3.5" /> {h.address}
                  </p>
                </div>
                <a
                  href={`tel:${h.phone}`}
                  className="flex items-center gap-1.5 text-sm bg-teal-deep/5 hover:bg-teal-deep/10 text-teal-deep font-medium px-3 py-2 rounded-full transition"
                >
                  <Phone className="w-3.5 h-3.5" /> {h.phone}
                </a>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}

export default Hospitals