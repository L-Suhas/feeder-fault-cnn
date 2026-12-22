// Table of the simulated event's parameters (from the backend's metadata).
const LOCATIONS = ['Segment 0 (near substation)', 'Segment 1 (mid-feeder)', 'Segment 2 (feeder end)']

export default function EventDetails({ meta, seed, truePretty }) {
  const rows = [
    ['Simulated event', truePretty],
    ['Location', meta.segment >= 0 ? LOCATIONS[meta.segment] : 'No event'],
    ['Event start', meta.segment >= 0 ? `${meta.t0_ms} ms` : null],
    ['Faulted phases', meta.phases ? meta.phases.split('').join(', ') : null],
    ['Fault resistance', meta.fault_r_ohm != null ? `${meta.fault_r_ohm} Ω` : null],
    ['Load step', meta.step_pct != null ? `${meta.step_pct > 0 ? '+' : ''}${meta.step_pct} %` : null],
    ['Motor-start inrush', meta.cls === 'load_increase' ? (meta.inrush ? 'Yes' : 'No') : null],
    ['Noise level (SNR)', `${meta.snr_db} dB`],
    ['Seed', seed],
  ].filter(([, v]) => v !== null && v !== undefined)

  return (
    <section className="card">
      <h2>Event details</h2>
      <table className="details">
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <th scope="row">{k}</th>
              <td>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
