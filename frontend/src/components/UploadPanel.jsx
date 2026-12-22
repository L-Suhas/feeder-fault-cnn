import { useRef, useState } from 'react'

// Second input mode: drop or choose a spectrogram PNG/JPG (e.g. from data/images/) and classify it.
export default function UploadPanel({ onUpload, loading, disabled }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const [fileError, setFileError] = useState('')

  function handleFile(file) {
    if (!file) return
    if (!['image/png', 'image/jpeg'].includes(file.type)) {
      setFileError('Please choose a PNG or JPG image.')
      return
    }
    setFileError('')
    onUpload(file)
  }

  const blocked = loading || disabled

  return (
    <div className="card">
      <h2>Or classify an image</h2>
      <div
        className={`dropzone ${dragging ? 'dragging' : ''} ${blocked ? 'blocked' : ''}`}
        role="button"
        tabIndex={0}
        aria-disabled={blocked}
        onClick={() => !blocked && inputRef.current.click()}
        onKeyDown={(e) => {
          if (!blocked && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault()
            inputRef.current.click()
          }
        }}
        onDragOver={(e) => {
          e.preventDefault()
          if (!blocked) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          if (!blocked) handleFile(e.dataTransfer.files[0])
        }}
      >
        <strong>Drop a spectrogram here</strong>
        <span>or click to choose a PNG from data/images/</span>
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg"
        hidden
        onChange={(e) => {
          handleFile(e.target.files[0])
          e.target.value = ''   // allow choosing the same file again
        }}
      />
      {fileError && <p className="field-error">{fileError}</p>}
    </div>
  )
}
