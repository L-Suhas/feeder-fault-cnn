// Small wrapper around fetch: returns JSON, or throws the backend's error message.
async function request(path, options = {}) {
  const res = await fetch(path, options)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`)
  return body
}

export const getHealth = () => request('/api/health')

export const simulateEvent = (eventType, seed) =>
  request('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      event_type: eventType,
      seed: seed === '' || seed == null ? null : Number(seed),
    }),
  })

export const predictImage = (file) => {
  const form = new FormData()
  form.append('file', file)
  return request('/api/predict', { method: 'POST', body: form })
}