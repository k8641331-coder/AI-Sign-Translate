// app.js — MVP client-side, uses TF.js handpose model and simple KNN on landmarks

let video = document.getElementById('video');
let overlay = document.getElementById('overlay');
let ctx = overlay.getContext('2d');

const labelSelect = document.getElementById('labelSelect');
const addSampleBtn = document.getElementById('addSampleBtn');
const startPredictBtn = document.getElementById('startPredictBtn');
const stopPredictBtn = document.getElementById('stopPredictBtn');
const exportBtn = document.getElementById('exportBtn');
const importBtn = document.getElementById('importBtn');
const importFile = document.getElementById('importFile');
const samplesCountSpan = document.getElementById('samplesCount');
const resultText = document.getElementById('resultText');
const confidenceText = document.getElementById('confidence');

let model = null;
let isPredicting = false;
let samples = []; // {label: "A", vector: [...63 numbers...]}

const K = 3; // k for KNN

// Fill label select A..Z (русский — если хочешь, замени на русский буквы)
(function fillLabels(){
  const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  for (let ch of letters){
    const opt = document.createElement('option');
    opt.value = ch;
    opt.textContent = ch;
    labelSelect.appendChild(opt);
  }
})();

// UTILS: normalize landmarks (relative to wrist and scale by bbox)
function normalizeLandmarks(landmarks){
  // landmarks: array of [x,y,z] in pixel coords (handpose returns approx coordinates)
  // we'll convert to relative coords: subtract wrist (0), then divide by max distance
  const base = landmarks[0]; // wrist
  let coords = [];
  for (let p of landmarks){
    coords.push(p[0]-base[0], p[1]-base[1]); // ignore z for now (optional)
  }
  // compute scale = max distance from origin
  let maxD = 0;
  for (let i=0;i<coords.length;i+=2){
    const dx = coords[i], dy = coords[i+1];
    const d = Math.hypot(dx,dy);
    if (d>maxD) maxD=d;
  }
  if (maxD === 0) maxD = 1;
  // normalize
  const normalized = coords.map(v => v / maxD);
  return normalized; // length 42 (21 points * 2)
}

// KNN predict
function knnPredict(vec){
  if (samples.length === 0) return {label:null, confidence:0};
  // compute distances
  const dists = samples.map(s => {
    let sum = 0;
    for (let i=0;i<vec.length;i++){
      const diff = (vec[i] ?? 0) - (s.vector[i] ?? 0);
      sum += diff*diff;
    }
    return {label: s.label, dist: Math.sqrt(sum)};
  });
  dists.sort((a,b) => a.dist - b.dist);
  const top = dists.slice(0, K);
  // majority vote (simple)
  const counts = {};
  for (let t of top){
    counts[t.label] = (counts[t.label]||0) + 1;
  }
  let bestLabel = null, bestCount = -1;
  for (let l in counts){
    if (counts[l] > bestCount){ bestLabel = l; bestCount = counts[l]; }
  }
  // confidence heuristic: inverse avg distance
  const avgDist = top.reduce((s,t)=>s+t.dist,0)/top.length;
  const confidence = Math.max(0, 1 - avgDist); // rough
  return {label: bestLabel, confidence: Math.min(1, Math.max(0, confidence))};
}

// Download helper for export
function downloadJSON(obj, filename='dataset.json'){
  const blob = new Blob([JSON.stringify(obj)], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// CAMERA setup
async function setupCamera(){
  overlay.width = 640;
  overlay.height = 480;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: {width:640, height:480}});
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    return true;
  } catch (e) {
    alert('Ошибка доступа к камере: ' + e.message);
    console.error(e);
    return false;
  }
}

// LOAD model
async function loadModel(){
  resultText.textContent = 'Загрузка модели...';
  model = await handpose.load(); // tf-models/handpose
  resultText.textContent = 'Модель загружена — готово';
}

// draw function — draws keypoints
function drawKeypoints(predictions){
  ctx.clearRect(0,0,overlay.width, overlay.height);
  if (!predictions || predictions.length === 0) return;
  const hand = predictions[0];
  ctx.fillStyle = 'rgba(255,193,7,0.9)';
  for (let p of hand.landmarks){
    ctx.beginPath();
    ctx.arc(p[0], p[1], 5, 0, Math.PI*2);
    ctx.fill();
  }
}

// MAIN loop for prediction (runs when isPredicting = true)
async function predictionLoop(){
  if (!isPredicting) return;
  if (!model) return;
  const predictions = await model.estimateHands(video, true); // stride true for single hand
  if (predictions && predictions.length>0){
    const lm = predictions[0].landmarks; // array of 21 [x,y,z]
    drawKeypoints(predictions);
    const vec = normalizeLandmarks(lm); // length 42
    const {label, confidence} = knnPredict(vec);
    if (label){
      resultText.textContent = label;
      confidenceText.textContent = `Доверие: ${(confidence*100).toFixed(0)}%`;
      // speak (optional) — use speechSynthesis, but avoid constant speaking
      // We'll only speak if high confidence and lastSpoken != label
      if (confidence > 0.85 && lastSpoken !== label){
        speak(label);
        lastSpoken = label;
      }
    } else {
      resultText.textContent = '—';
      confidenceText.textContent = '';
    }
  } else {
    ctx.clearRect(0,0, overlay.width, overlay.height);
    resultText.textContent = 'Рука не найдена';
    confidenceText.textContent = '';
  }
  // run again
  setTimeout(()=>{ requestAnimationFrame(predictionLoop); }, 120); // ~8 FPS
}

let lastSpoken = null;
function speak(text){
  if (!('speechSynthesis' in window)) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = 'ru-RU';
  speechSynthesis.cancel(); // stop previous
  speechSynthesis.speak(utter);
}

// add sample button handler
addSampleBtn.addEventListener('click', async ()=>{
  if (!model) { alert('Сначала дождитесь загрузки модели'); return; }
  const predictions = await model.estimateHands(video, true);
  if (!predictions || predictions.length===0){ alert('Рука не найдена — попробуйте снова'); return; }
  const vec = normalizeLandmarks(predictions[0].landmarks);
  const label = labelSelect.value;
  samples.push({label, vector: vec});
  samplesCountSpan.textContent = `Образцов: ${samples.length}`;
});

// export
exportBtn.addEventListener('click', ()=>{
  downloadJSON(samples, 'sign-samples.json');
});

// import
importBtn.addEventListener('click', ()=> importFile.click());
importFile.addEventListener('change', (ev)=>{
  const file = ev.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e)=>{
    try {
      const obj = JSON.parse(e.target.result);
      if (Array.isArray(obj)){
        samples = obj;
        samplesCountSpan.textContent = `Образцов: ${samples.length}`;
        alert('Датасет импортирован');
      } else {
        alert('Неверный формат JSON');
      }
    } catch(err){
      alert('Ошибка чтения JSON: ' + err.message);
    }
  };
  reader.readAsText(file);
});

// start/stop predict
startPredictBtn.addEventListener('click', ()=>{
  if (!model){ alert('Подождите загрузки модели'); return; }
  if (samples.length === 0){ if (!confirm('В датасете нет образцов — точность будет низкой. Продолжить?')) return; }
  isPredicting = true;
  startPredictBtn.disabled = true;
  stopPredictBtn.disabled = false;
  predictionLoop();
});
stopPredictBtn.addEventListener('click', ()=>{
  isPredicting = false;
  startPredictBtn.disabled = false;
  stopPredictBtn.disabled = true;
});

// init
(async function init(){
  const ready = await setupCamera();
  if (!ready) return;
  await loadModel();
  // clear text
  resultText.textContent = 'Готово';
})();
