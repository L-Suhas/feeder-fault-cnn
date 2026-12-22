// Right panel: what the CNN predicted, how sure it is, and whether it was right.
const pct = (p) => `${(p * 100).toFixed(1)}%`

export default function PredictionCard({ prediction, trueLabel, truePretty, source }) {
  const correct = trueLabel ? prediction.label === trueLabel : null
  const probs = [...prediction.probabilities].sort((a, b) => b.prob - a.prob)

  return (
    <div className="card">
      <div className="row">
        <span className={`badge ${groupClass(prediction.group)}`}>{prediction.group}</span>
        {correct !== null && (
          <span className={correct ? 'verdict ok' : 'verdict bad'}>
            {correct ? '✓ matches the simulated event' : `✗ true event: ${truePretty}`}
          </span>
        )}
        {source && <span className="verdict">from {source}</span>}
      </div>

      <p className="prediction">{prediction.label_pretty}</p>
      <p className="confidence">Confidence {pct(prediction.confidence)}</p>

      <div className="bars">
        {probs.map((p) => (
          <div className="bar-row" key={p.class}>
            <span className="bar-label">{p.pretty}</span>
            <div className="bar-track">
              <div
                className={`bar-fill ${groupClass(p.group)}`}
                style={{ width: `${Math.max(p.prob * 100, 0.5)}%` }}
              />
            </div>
            <span className="bar-value">{pct(p.prob)}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

// fault -> red, load change -> amber, normal -> green
export function groupClass(group) {
  return group === 'fault' ? 'fault' : group === 'load change' ? 'load' : 'normal'
}
