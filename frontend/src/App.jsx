import { useEffect, useState } from 'react'
import { getHealth, predictImage, simulateEvent } from './api'
import SimulatorPanel from './components/SimulatorPanel'
import UploadPanel from './components/UploadPanel'
import PredictionCard from './components/PredictionCard'
import WaveformChart from './components/WaveformChart'
import ImagePanel from './components/ImagePanel'
import EventDetails from './components/EventDetails'
import './App.css'

export default function App() {
  const [health, setHealth] = useState(null)      // /api/health response
  const [result, setResult] = useState(null)      // last result, with source 'simulate' or 'upload'
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // Ask the backend once, on page load, whether it is up and which classes exist.
  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setError('Cannot reach the API. Start it with: uvicorn api.main:app --reload --port 8000'))
  }, [])

  // Shared wrapper: loading flag + error handling for both input modes.
  async function run(source, call) {
    setLoading(true)
    setError('')
    try {
      setResult({ source, ...(await call()) })
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleSimulate = (eventType, seed) => run('simulate', () => simulateEvent(eventType, seed))
  const handleUpload = (file) => run('upload', () => predictImage(file))

  const modelReady = health?.model_found
  const simulated = result?.source === 'simulate'

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Feeder fault detector</h1>
          <p className="subtitle">
            CNN that tells faults from load changes using three sparse current sensors
          </p>
        </div>
        <span className={`status ${health ? (modelReady ? 'ok' : 'warn') : 'bad'}`}>
          {!health ? 'API offline' : modelReady ? 'Model loaded' : 'Model file missing'}
        </span>
      </header>

      {error && <div className="alert">{error}</div>}
      {health && !modelReady && (
        <div className="alert warn">
          Put <code>custom_cnn.keras</code> in the <code>models/</code> folder and restart the API.
        </div>
      )}

      <section className="grid-top">
        <div className="stack">
          <SimulatorPanel
            classes={health?.classes ?? []}
            onSimulate={handleSimulate}
            loading={loading}
            disabled={!modelReady}
          />
          <UploadPanel onUpload={handleUpload} loading={loading} disabled={!modelReady} />
        </div>
        {result ? (
          <PredictionCard
            prediction={result.prediction}
            trueLabel={simulated ? result.true_label : null}
            truePretty={simulated ? result.true_pretty : null}
            source={simulated ? null : result.filename}
          />
        ) : (
          <div className="card placeholder">
            <p>
              Simulate an event or upload a spectrogram image to see the CNN&apos;s prediction.
            </p>
          </div>
        )}
      </section>

      {simulated && (
        <WaveformChart
          signals={result.signals}
          eventTimeMs={result.meta.cls === 'normal' ? null : result.meta.t0_ms}
        />
      )}
      {result && (
        <section className={simulated ? 'grid-bottom' : ''}>
          <ImagePanel imagePng={result.image_png} gradcamPng={result.prediction.gradcam_png} />
          {simulated && (
            <EventDetails meta={result.meta} seed={result.seed} truePretty={result.true_pretty} />
          )}
        </section>
      )}

      <footer className="footer">
        Pattern Recognition project · custom CNN on STFT spectrograms of simulated feeder currents
      </footer>
    </div>
  )
}
