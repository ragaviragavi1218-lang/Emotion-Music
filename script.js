let video = document.getElementById("video");
let canvas = document.getElementById("overlay");
let context = canvas.getContext("2d");
let detecting = false;

async function loadModels() {
  const MODEL_URL = "/models";
  await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
  await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL);
  document.getElementById("status").innerText = "Models loaded!";
}

async function startVideo() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: {} });
  video.srcObject = stream;
}

async function detect() {
  if (!detecting) return;
  const detections = await faceapi.detectAllFaces(
    video,
    new faceapi.TinyFaceDetectorOptions()
  ).withFaceExpressions();

  context.clearRect(0, 0, canvas.width, canvas.height);
  if (detections.length > 0) {
    const expr = detections[0].expressions;
    let topEmotion = Object.keys(expr).reduce((a, b) => expr[a] > expr[b] ? a : b);
    document.getElementById("emotion").innerText = topEmotion;

    // Call backend for recommendations
    fetch("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ emotion: topEmotion })
    })
    .then(res => res.json())
    .then(data => {
      let recList = document.getElementById("recommendations");
      recList.innerHTML = "";
      data.tracks.forEach(song => {
        let li = document.createElement("li");
        li.innerText = song;
        recList.appendChild(li);
      });
    });
  }

  requestAnimationFrame(detect);
}

function startDetection() {
  detecting = true;
  detect();
}

function stopDetection() {
  detecting = false;
}

window.onload = async () => {
  await loadModels();
  await startVideo();
};
