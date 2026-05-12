import { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [audioFile, setAudioFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    setAudioFile(e.target.files[0]);
    setResult(null);
  };

  const handleUpload = async () => {
    if (!audioFile) {
      alert("Please select an audio file first");
      return;
    }

    const formData = new FormData();
    formData.append("audio", audioFile);

    try {
      setLoading(true);

      const response = await axios.post(
        "http://127.0.0.1:5000/predict",
        formData,
        {
          headers: {
            "Content-Type": "multipart/form-data",
          },
        }
      );

      setResult(response.data);
    } catch (error) {
      console.error(error);

      if (error.response && error.response.data) {
        setResult(error.response.data);
      } else {
        alert("Error while sending audio to backend");
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <h1>Deepfake Audio Detection</h1>
      <p>Upload an audio file to check whether it is real or fake.</p>

      <input type="file" accept="audio/*" onChange={handleFileChange} />

      <br />

      <button onClick={handleUpload} disabled={loading}>
        {loading ? "Checking..." : "Predict"}
      </button>

      {result && (
        <div className="result">
          <h2>Prediction Result</h2>

          {result.error ? (
            <p className="error">
              <strong>Error:</strong> {result.error}
            </p>
          ) : (
            <>
              <p>
                <strong>Model Used:</strong>{" "}
                {result.model_used || "AST Audio Classification Model"}
              </p>
              <p>
                <strong>Prediction:</strong> {result.prediction}
              </p>
              <p>
                <strong>Confidence Score:</strong> {result.confidence}%
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default App;