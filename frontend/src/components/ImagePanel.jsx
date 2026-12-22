// The spectrogram the CNN received, and the Grad-CAM heatmap of where it looked.
export default function ImagePanel({ imagePng, gradcamPng }) {
  return (
    <section className="card">
      <h2>What the CNN saw</h2>
      <div className="image-pair">
        <figure>
          <img src={`data:image/png;base64,${imagePng}`} alt="Spectrogram image given to the CNN" />
          <figcaption>Spectrogram input (R = S1, G = S2, B = S3)</figcaption>
        </figure>
        <figure>
          <img src={`data:image/png;base64,${gradcamPng}`} alt="Grad-CAM heatmap over the spectrogram" />
          <figcaption>Grad-CAM: red = most important for the decision</figcaption>
        </figure>
      </div>
      <p className="hint">
        Each image has three bands (phase a, b, c from top to bottom); time runs left to right.
      </p>
    </section>
  )
}
