import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { ScreeningProvider } from './ScreeningContext'
import Landing from './pages/Landing'
import Upload from './pages/Upload'
import Symptoms from './pages/Symptoms'
import Results from './pages/Results'
import Hospitals from './pages/Hospitals'

function App() {
  return (
    <ScreeningProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<Landing />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/symptoms" element={<Symptoms />} />
          <Route path="/results" element={<Results />} />
          <Route path="/hospitals" element={<Hospitals />} />
        </Routes>
      </BrowserRouter>
    </ScreeningProvider>
  )
}

export default App