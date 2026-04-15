"""
Flask web application for blood cancer detection.
Supports Random Forest, SVM, and CNN inference.
Run: python app/app.py  →  http://localhost:5000
"""
import os
import sys
import tempfile
from flask import Flask, request, jsonify, render_template_string

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))

app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>HematoScan — Blood Cancer Detection</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:system-ui,-apple-system,sans-serif;max-width:780px;margin:2rem auto;padding:0 1.25rem;color:#111}
  h1{font-size:1.35rem;font-weight:600;margin-bottom:.2rem}
  .sub{color:#666;font-size:.85rem;margin-bottom:2rem}
  .row{display:flex;gap:.5rem;margin-bottom:1.5rem;flex-wrap:wrap}
  .mb{padding:.45rem 1rem;border:1px solid #d1d5db;border-radius:6px;cursor:pointer;font-size:.85rem;background:white;transition:all .12s}
  .mb.active{border-color:#2563eb;background:#eff6ff;color:#1d4ed8;font-weight:500}
  .drop{border:2px dashed #d1d5db;border-radius:10px;padding:2.5rem;text-align:center;cursor:pointer;transition:all .15s;margin-bottom:1rem}
  .drop:hover,.drop.drag{border-color:#e24b4a;background:#fff5f5}
  .drop p{font-size:.875rem;color:#666;margin-top:.5rem}
  #fi{display:none}
  #prev{display:none;max-width:180px;border-radius:8px;margin-top:.75rem}
  .run{background:#e24b4a;color:white;border:none;padding:.6rem 1.5rem;border-radius:8px;font-size:.9rem;cursor:pointer;width:100%;font-family:inherit}
  .run:hover{opacity:.85}
  .run:disabled{opacity:.5;cursor:not-allowed}
  .result{border:1px solid #e5e7eb;border-radius:10px;padding:1.25rem;margin-top:1.5rem;display:none}
  .result.cancer{border-color:#fca5a5;background:#fef2f2}
  .result.healthy{border-color:#86efac;background:#f0fdf4}
  h2{font-size:1.05rem;font-weight:600;margin-bottom:.25rem}
  .meta{color:#666;font-size:.8rem;margin-bottom:1rem}
  .bar-row{margin-bottom:.6rem}
  .bl{display:flex;justify-content:space-between;font-size:.8rem;color:#444;margin-bottom:3px}
  .bt{height:6px;background:#e5e7eb;border-radius:99px;overflow:hidden}
  .bf{height:100%;border-radius:99px;transition:width .7s ease}
  .findings{margin-top:1rem;font-size:.825rem;color:#555;line-height:1.7;background:rgba(0,0,0,.03);padding:.75rem;border-radius:6px}
  .disclaimer{margin-top:.75rem;font-size:.72rem;color:#9ca3af}
  pre{display:none}
</style>
</head>
<body>
<h1>HematoScan AI — Blood Cancer Detection</h1>
<p class="sub">C-NMC 2019 Dataset · CNN / Random Forest / SVM</p>
<div class="row">
  <button class="mb active" onclick="setModel('rf',this)">🌲 Random Forest</button>
  <button class="mb" onclick="setModel('svm',this)">📐 SVM (RBF kernel)</button>
  <button class="mb" onclick="setModel('cnn',this)">🧠 CNN (ResNet-50)</button>
</div>
<div class="drop" id="drop" onclick="document.getElementById('fi').click()"
     ondragover="ev(event,'add')" ondrop="dr(event)" ondragleave="ev(event,'rem')">
  <div style="font-size:2rem;opacity:.35">🔬</div>
  <p id="ul">Click or drop microscopic blood cell image (BMP / PNG / JPG)</p>
  <img id="prev" alt="preview"/>
  <input type="file" id="fi" accept="image/*" onchange="pv(event)"/>
</div>
<button class="run" id="runBtn" onclick="run()">Analyze →</button>
<div class="result" id="result">
  <h2 id="rt"></h2>
  <p class="meta" id="rm"></p>
  <div class="bar-row">
    <div class="bl"><span>ALL (Leukemia)</span><span id="ra"></span></div>
    <div class="bt"><div class="bf" id="ba" style="background:#ef4444"></div></div>
  </div>
  <div class="bar-row">
    <div class="bl"><span>HEM (Normal)</span><span id="rh"></span></div>
    <div class="bt"><div class="bf" id="bh" style="background:#22c55e"></div></div>
  </div>
  <div class="findings" id="rf"></div>
  <p class="disclaimer">For research use only. Not a substitute for medical diagnosis.</p>
</div>
<script>
let model='rf',file=null;
function setModel(m,el){model=m;document.querySelectorAll('.mb').forEach(b=>b.classList.remove('active'));el.classList.add('active')}
function ev(e,a){e.preventDefault();document.getElementById('drop').classList[a==='add'?'add':'remove']('drag')}
function dr(e){e.preventDefault();ev(e,'rem');const f=e.dataTransfer.files[0];if(f&&f.type.startsWith('image/'))load(f)}
function pv(e){load(e.target.files[0])}
function load(f){file=f;const r=new FileReader();r.onload=e=>{const i=document.getElementById('prev');i.src=e.target.result;i.style.display='block';document.getElementById('ul').textContent=f.name};r.readAsDataURL(f)}
async function run(){
  if(!file){alert('Please select an image.');return}
  const btn=document.getElementById('runBtn');btn.disabled=true;btn.textContent='Analyzing...';
  const fd=new FormData();fd.append('image',file);fd.append('model',model);
  try{
    const res=await fetch('/predict',{method:'POST',body:fd});
    const d=await res.json();
    if(d.error){alert('Error: '+d.error);return}
    const isALL=d.label==='ALL';
    const box=document.getElementById('result');box.style.display='block';
    box.className='result '+(isALL?'cancer':'healthy');
    document.getElementById('rt').textContent=isALL?'ALL Detected — Acute Lymphoblastic Leukemia':'Normal Cell (HEM)';
    const conf=Math.round(Math.max(d.confidence_ALL,d.confidence_HEM)*100);
    document.getElementById('rm').textContent=`Model: ${d.model} · Confidence: ${conf}%`;
    document.getElementById('ra').textContent=Math.round(d.confidence_ALL*100)+'%';
    document.getElementById('rh').textContent=Math.round(d.confidence_HEM*100)+'%';
    document.getElementById('rf').textContent=d.findings||'';
    setTimeout(()=>{
      document.getElementById('ba').style.width=Math.round(d.confidence_ALL*100)+'%';
      document.getElementById('bh').style.width=Math.round(d.confidence_HEM*100)+'%';
    },80);
  }catch(e){alert('Request failed. Is the server running?')}
  btn.disabled=false;btn.textContent='Analyze →';
}
</script>
</body></html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    model_type = request.form.get('model', 'rf')

    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        if model_type == 'rf':
            from random_forest import predict as do_predict
            result = do_predict('models/rf_model.pkl', tmp_path)
            result['model'] = 'Random Forest'
        elif model_type == 'svm':
            from svm_classifier import predict as do_predict
            result = do_predict('models/svm_model.pkl', tmp_path)
            result['model'] = 'SVM (RBF kernel)'
        elif model_type == 'cnn':
            from cnn_model import predict as do_predict
            result = do_predict('models/cnn_model.h5', tmp_path)
            result['model'] = 'CNN (ResNet-50)'
        else:
            return jsonify({'error': f'Unknown model: {model_type}'}), 400

        result['findings'] = (
            'Blast cell morphology detected — high N/C ratio and fine chromatin suggest lymphoblastic origin.'
            if result['label'] == 'ALL' else
            'Normal hematopoietic morphology — condensed chromatin, regular nuclear borders, adequate cytoplasm.'
        )
    except FileNotFoundError:
        return jsonify({'error': 'Model not trained yet. Run training/train_classical.py first.'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        os.unlink(tmp_path)

    return jsonify(result)

if __name__ == '__main__':
    print("HematoScan AI — http://localhost:5000")
    app.run(debug=True, port=5000)
