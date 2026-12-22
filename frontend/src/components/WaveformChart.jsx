import { useMemo } from 'react'
import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

const PHASE_COLORS = { a: '#d64545', b: '#2f9e44', c: '#1c7ed6' }

// One small chart per sensor, phases a/b/c as three lines, event start as a dashed line.
export default function WaveformChart({ signals, eventTimeMs }) {
  // Recharts wants an array of rows: [{ t, a, b, c }, ...] for each sensor.
  const sensors = useMemo(
    () =>
      signals.sensors.map((s) => ({
        name: s.name,
        rows: signals.time_ms.map((t, i) => ({ t, a: s.a[i], b: s.b[i], c: s.c[i] })),
      })),
    [signals],
  )

  return (
    <section className="card">
      <h2>Measured currents</h2>
      <p className="hint">
        Current (A) at each sensor over the 200 ms window
        {eventTimeMs != null && ' — the dashed line marks the event start'}.
      </p>
      <div className="wave-grid">
        {sensors.map((s) => (
          <div key={s.name}>
            <h3>{s.name}</h3>
            <ResponsiveContainer width="100%" height={170}>
              <LineChart data={s.rows} margin={{ top: 5, right: 10, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#eee" />
                <XAxis dataKey="t" type="number" domain={[0, 200]} unit=" ms" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} width={55} />
                <Tooltip
                  formatter={(v) => `${Math.round(v)} A`}
                  labelFormatter={(t) => `${t} ms`}
                />
                {eventTimeMs != null && (
                  <ReferenceLine x={eventTimeMs} stroke="#888" strokeDasharray="4 4" />
                )}
                {['a', 'b', 'c'].map((ph) => (
                  <Line
                    key={ph}
                    dataKey={ph}
                    name={`phase ${ph}`}
                    stroke={PHASE_COLORS[ph]}
                    dot={false}
                    strokeWidth={1.2}
                    isAnimationActive={false}
                  />
                ))}
                <Legend wrapperStyle={{ fontSize: 11 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ))}
      </div>
    </section>
  )
}
