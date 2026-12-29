import { createContext, useContext, useState } from 'react'

const ScreeningContext = createContext(null)

export function ScreeningProvider({ children }) {
  const [imageFile, setImageFile] = useState(null)
  const [imagePrediction, setImagePrediction] = useState(null)
  const [gradcamImages, setGradcamImages] = useState(null) // { overlay_image, heatmap_image }
  const [symptomAnswers, setSymptomAnswers] = useState({})
  const [symptomRisk, setSymptomRisk] = useState(null)
  const [finalRisk, setFinalRisk] = useState(null)
  const [hospitals, setHospitals] = useState([])

  const value = {
    imageFile, setImageFile,
    imagePrediction, setImagePrediction,
    gradcamImages, setGradcamImages,
    symptomAnswers, setSymptomAnswers,
    symptomRisk, setSymptomRisk,
    finalRisk, setFinalRisk,
    hospitals, setHospitals,
  }

  return (
    <ScreeningContext.Provider value={value}>
      {children}
    </ScreeningContext.Provider>
  )
}

export function useScreening() {
  return useContext(ScreeningContext)
}