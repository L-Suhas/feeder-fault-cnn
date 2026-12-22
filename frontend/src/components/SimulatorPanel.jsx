import { useState } from 'react'

// Left panel: choose an event type and an optional seed, then ask the API to simulate it.
export default function SimulatorPanel({ classes, onSimulate, loading, disabled }) {
  const [eventType, setEventType] = useState('fault_3ph')
  const [seed, setSeed] = useState('')
  const [seedError, setSeedError] = useState('')

  function handleSubmit(e) {
    e.preventDefault()
    // seed is optional; if given it must be a whole number >= 0
    if (seed !== '' && !/^\d+$/.test(seed)) {
      setSeedError('Seed must be a whole number (or leave it empty for random).')
      return
    }
    onSimulate(eventType, seed)
  }

  return (
    <form className="card" onSubmit={handleSubmit}>
      <h2>Simulate an event</h2>

      <label htmlFor="event-type">Event type</label>
      <select id="event-type" value={eventType} onChange={(e) => setEventType(e.target.value)}>
        {classes.map((c) => (
          <option key={c.class} value={c.class}>
            {c.pretty}
          </option>
        ))}
      </select>

      <label htmlFor="seed">Seed (optional)</label>
      <div className="row">
        <input
          id="seed"
          inputMode="numeric"
          placeholder="random"
          value={seed}
          onChange={(e) => {
            setSeed(e.target.value.trim())
            setSeedError('')
          }}
        />
        <button type="button" className="ghost" onClick={() => setSeed('')}>
          Random
        </button>
      </div>
      {seedError && <p className="field-error">{seedError}</p>}
      <p className="hint">The same seed always gives the same event, useful for demos.</p>

      <button type="submit" className="primary" disabled={loading || disabled}>
        {loading ? 'Simulating…' : 'Simulate and classify'}
      </button>
    </form>
  )
}
