"""Primary Flask interface for the cached still-image Sulphur LoRA trainer.
Read TODO.md and dev_notes.md before changing this file. Child scripts own all model/training work.
"""
from __future__ import annotations
import csv, json, logging, os, subprocess, sys, threading, time
from pathlib import Path
from typing import Any
from flask import Flask, jsonify, render_template_string, request
ROOT=Path(__file__).resolve().parent
TRAINER=ROOT/"scripts"/"train_image_dataset.py"
PREPROCESSOR=ROOT/"scripts"/"preprocess_image_dataset.py"
RUNS=ROOT/"training_runs"; CHECKPOINTS=RUNS/"checkpoints"; ADAPTERS=RUNS/"adapters"
from inference.lite_video.management.settings import CONNECTOR_PROJECTION,GEMMA_GGUF,GEMMA_N_GPU_LAYERS,LTX_GGUF,VIDEO_VAE
app=Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
LOCK=threading.RLock(); LIMIT=450
def defaults():
 return {"dataset":"","checkpoint":str(CHECKPOINTS/"training_state_001.pt"),"adapter":str(ADAPTERS/"adapter_001.safetensors"),"loss_log":str(RUNS/"loss_history.csv"),"epochs":5,"accumulation":2,"limit":20,"width":768,"height":768,"rank":2,"lr":0.0001,"trim_interval":7,"seed":1234,"keep_last_states":3,"keep_last_adapters":10,"resume":False,"migrate_legacy_gate_checkpoint":False,"pre_dataset":str(Path(r"C:\Users\User\PycharmProjects\anotherVideo\captioned_feet")),"latents":str(ROOT/"cached_latents"),"conditioning":str(ROOT/"cached_conditioning"),"vae":str(VIDEO_VAE),"gemma":str(GEMMA_GGUF),"projection":str(CONNECTOR_PROJECTION),"gguf":str(LTX_GGUF),"pre_width":768,"pre_height":768,"pre_limit":0,"gpu_layers":GEMMA_N_GPU_LAYERS,"force":False}
def settings_file():
 base=Path(os.environ.get("APPDATA",Path.home()/ "AppData"/"Roaming")) if os.name=="nt" else Path(os.environ.get("XDG_CONFIG_HOME",Path.home()/".config"))
 return base/"SulphurLoRATrainer"/"web_settings.json"
def load_settings():
 d=defaults()
 try:
  saved=json.loads(settings_file().read_text(encoding="utf-8"))
  if isinstance(saved,dict): d.update({k:v for k,v in saved.items() if k in d})
 except (OSError,json.JSONDecodeError): pass
 return d
settings=load_settings()
state={"status":"idle","mode":None,"started_at":None,"finished_at":None,"exit_code":None,"error":None,"last_event":{},"metrics":{},"progress":{"stage":"Idle","completed":0,"total":48,"percent":0},"logs":[],"process":None,"stop_requested":False}
def log(msg,level="info"):
 with LOCK:
  state["logs"].append({"time":time.strftime("%H:%M:%S"),"level":level,"message":str(msg)[:3000]})
  del state["logs"][:-LIMIT]
def running():
 p=state.get("process"); return p is not None and p.poll() is None
def dims(w,h):
 if w<32 or h<32 or w%32 or h%32: raise ValueError("Width and height must be positive multiples of 32.")
def training_command(d):
 ds=Path(str(d["dataset"]).strip()).expanduser()
 if not ds.is_dir(): raise ValueError("Select an existing training dataset folder.")
 epochs=int(d["epochs"]); accum=int(d["accumulation"]); limit=int(d["limit"]); w=int(d["width"]); h=int(d["height"]); rank=int(d["rank"]); trim=int(d["trim_interval"]); seed=int(d["seed"]); lr=float(d["lr"]); keep_last=int(d["keep_last_states"]); keep_adapters=int(d["keep_last_adapters"])
 dims(w,h)
 if epochs<1 or accum<1 or limit<0 or rank<1 or trim<1 or keep_last<1 or keep_adapters<1 or lr<=0: raise ValueError("Epochs, accumulation, rank, trim interval, keep-last count and learning rate must be positive; image limit cannot be negative.")
 ck=Path(str(d["checkpoint"]).strip()).expanduser(); ad=Path(str(d["adapter"]).strip()).expanduser(); loss=Path(str(d["loss_log"]).strip()).expanduser()
 cmd=[sys.executable,str(TRAINER),"--dataset-root",str(ds),"--epochs",str(epochs),"--gradient-accumulation",str(accum),"--limit",str(limit),"--width",str(w),"--height",str(h),"--rank",str(rank),"--lr",str(lr),"--trim-interval",str(trim),"--seed",str(seed),"--keep-last-states",str(keep_last),"--keep-last-adapters",str(keep_adapters),"--checkpoint",str(ck),"--adapter",str(ad),"--loss-log",str(loss)]
 if d.get("resume"):
  if not ck.is_file(): raise ValueError("Resume is enabled but the selected checkpoint does not exist.")
  cmd.append("--resume")
  if d.get("migrate_legacy_gate_checkpoint"):
   cmd.append("--migrate-legacy-gate-checkpoint")
 elif d.get("migrate_legacy_gate_checkpoint"):
  raise ValueError("Legacy gate migration requires Resume selected checkpoint.")
 return cmd
def preprocess_command(d):
 ds=Path(str(d["pre_dataset"]).strip()).expanduser()
 if not ds.is_dir(): raise ValueError("Select an existing preprocessing dataset folder.")
 w=int(d["pre_width"]); h=int(d["pre_height"]); limit=int(d["pre_limit"]); gpu=int(d["gpu_layers"]); dims(w,h)
 if limit<0 or gpu<0: raise ValueError("Image limit and Gemma GPU layers cannot be negative.")
 assets=[Path(str(d[k]).strip()).expanduser() for k in ("vae","gemma","projection","gguf")]
 for name,path in zip(("Video VAE","Gemma GGUF","Connector projection","Sulphur GGUF"),assets):
  if not path.is_file(): raise ValueError(name+" file not found: "+str(path))
 cmd=[sys.executable,str(PREPROCESSOR),"--dataset-root",str(ds),"--latents-dir",str(d["latents"]),"--conditioning-dir",str(d["conditioning"]),"--width",str(w),"--height",str(h),"--vae",str(assets[0]),"--gemma",str(assets[1]),"--projection",str(assets[2]),"--gguf",str(assets[3]),"--gpu-layers",str(gpu),"--limit",str(limit)]
 if d.get("force"): cmd.append("--force")
 return cmd
def consume(proc,mode):
 try:
  for raw in proc.stdout:
   line=raw.rstrip()
   if not line: continue
   try: item=json.loads(line)
   except json.JSONDecodeError:
    log(line,"error" if "Traceback" in line or "Error:" in line else "info"); continue
   if not isinstance(item,dict): log(line); continue
   if item.get("status")=="error":
    msg=str(item.get("error","Process reported an error"))
    with LOCK: state["error"]={"type":item.get("error_type","ProcessError"),"message":msg,"details":item}; state["status"]="error"
    log(str(item.get("error_type","Error"))+": "+msg,"error")
   elif item.get("event")=="block_progress":
    with LOCK:
     state["last_event"]=item
     for k in ("loss","rolling_loss_10","epoch","optimizer_step","micro_step","ram_rss_bytes","vram_allocated_bytes","vram_reserved_bytes"):
      if k in item: state["metrics"][k]=item[k]
     stage=item.get("stage","Working")
     if stage in ("working_set_trim","checkpoint_retention","adapter_retention"):
      # These are activity events, not new progress measurements.
      pass
     elif stage in ("dataset_sample_started","dataset_sample_complete","dataset_sample_skipped_cache_current"):
      total=int(item.get("total",state["progress"].get("total",0)) or 0)
      done=int(item.get("sample",0) or 0)+(1 if stage!="dataset_sample_started" else 0)
      state["progress"]={"stage":"Preprocessing · "+stage.replace("dataset_sample_","").replace("_"," "),"completed":done,"total":total,"percent":(100.0*done/max(1,total)),"image":item.get("image")}
     else:
      completed=int(item.get("completed",0) or 0); total=int(item.get("total",48) or 48)
      percent=float(item.get("percent",100.0*completed/max(1,total)) or 0)
      state["progress"]={"stage":stage,"completed":completed,"total":total,"percent":percent,"image":item.get("image") or state["progress"].get("image")}
    if stage in ("training_progress","optimizer_update_complete","working_set_trim","checkpoint_retention","adapter_retention","bank_initialization_started","bank_initialization_complete"):
     log(stage.replace("_"," ")+((" · loss %.6f"%item["loss"]) if stage=="training_progress" and "loss" in item else ""))
   elif item.get("event"):
    with LOCK:
     state["last_event"]=item
     if item.get("event") in ("dataset_sample_started","dataset_sample_skipped_cache_current"):
      state["progress"]={"stage":"Preprocessing","completed":int(item.get("sample",0) or 0),"total":int(item.get("total",0) or 0),"percent":0,"image":item.get("image")}
    if item.get("event") in ("dataset_sample_started","dataset_sample_complete","dataset_sample_skipped_cache_current"): log(str(item["event"]).replace("_"," ")+": "+str(item.get("image","")))
   elif item.get("status")=="ok": log("Process completed successfully."); state["last_event"]=item
   else: log(json.dumps(item,ensure_ascii=False))
 except Exception as exc:
  with LOCK: state["error"]={"type":type(exc).__name__,"message":str(exc)}
  log("Output reader failure: "+repr(exc),"error")
 code=proc.wait()
 with LOCK:
  stopped=state["stop_requested"]; state["process"]=None; state["exit_code"]=code; state["finished_at"]=time.time(); state["stop_requested"]=False
  if stopped: state["status"]="stopped"
  elif code==0 and state["status"]!="error": state["status"]="completed"
  elif code!=0:
   state["status"]="error"
   if not state["error"]: state["error"]={"type":"ProcessExit","message":mode.title()+" exited with code "+str(code)+". Inspect the activity log."}
 log(mode.title()+" exited with code "+str(code),"error" if code and not stopped else "info")
def launch(mode,cmd):
 with LOCK:
  if running(): raise ValueError("Another GPU process is already running.")
  state.update(status="running",mode=mode,started_at=time.time(),finished_at=None,exit_code=None,error=None,last_event={},metrics={},progress={"stage":"Starting","completed":0,"total":48,"percent":0},logs=[],stop_requested=False)
 log("Launching "+mode); log(subprocess.list2cmdline(cmd))
 flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
 try: p=subprocess.Popen(cmd,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1,creationflags=flags)
 except OSError as exc:
  with LOCK: state["status"]="error"; state["error"]={"type":type(exc).__name__,"message":str(exc)}
  log("Launch failed: "+str(exc),"error"); raise
 with LOCK: state["process"]=p
 threading.Thread(target=consume,args=(p,mode),daemon=True).start()
@app.get("/")
def home(): return render_template_string(HTML,values=settings)
@app.get("/api/state")
def get_state():
 with LOCK:
  result={k:v for k,v in state.items() if k!="process"}; p=state.get("process"); result["pid"]=p.pid if p else None; result["running"]=running(); return jsonify(result)
@app.get("/api/loss-history")
def loss_history():
 path=Path(str(settings.get("loss_log","")).strip()).expanduser()
 points=[]
 try:
  with path.open("r",encoding="utf-8-sig",newline="") as handle:
   reader=csv.DictReader(handle)
   for index,row in enumerate(reader,1):
    try:
     x=float(row.get("micro_step") or index)
     loss=float(row["loss"])
     rolling=float(row["rolling_loss_10"]) if row.get("rolling_loss_10") not in (None,"") else None
     if not (loss==loss and abs(loss)<1e100): continue
     if rolling is not None and not (rolling==rolling and abs(rolling)<1e100): rolling=None
     points.append({"step":x,"loss":loss,"rolling":rolling})
    except (TypeError,ValueError,KeyError):
     continue
 except (OSError,csv.Error):
  pass
 return jsonify(points=points[-500:],source=str(path),count=len(points))

@app.post("/api/start/<mode>")
def start(mode):
 incoming=request.get_json(silent=True) or {}
 settings.update({k:v for k,v in incoming.items() if k in defaults()})
 try:
  f=settings_file(); f.parent.mkdir(parents=True,exist_ok=True); tmp=f.with_suffix(".tmp"); tmp.write_text(json.dumps(settings,indent=2),encoding="utf-8"); os.replace(tmp,f)
  if not TRAINER.is_file() or not PREPROCESSOR.is_file(): raise FileNotFoundError("Trainer or preprocessor script is missing.")
  cmd=training_command(settings) if mode=="training" else preprocess_command(settings) if mode=="preprocessing" else None
  if cmd is None: return jsonify(error="Unknown process type"),404
  launch(mode,cmd)
 except (ValueError,OSError) as exc: return jsonify(error=str(exc)),400
 return jsonify(ok=True)
@app.post("/api/stop")
def stop():
 with LOCK:
  p=state.get("process")
  if p is None or p.poll() is not None: return jsonify(error="No active process."),409
  state["stop_requested"]=True
 try:
  if os.name=="nt": subprocess.run(["taskkill","/PID",str(p.pid),"/T","/F"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False,creationflags=subprocess.CREATE_NO_WINDOW)
  else: p.terminate()
 except OSError as exc:
  with LOCK: state["stop_requested"]=False
  return jsonify(error=str(exc)),500
 log("Stop requested; terminating child process tree.","warning"); return jsonify(ok=True)
HTML=r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sulphur · LoRA Studio</title><style>
:root{color-scheme:dark;--bg:#151716;--panel:#1e211f;--surface:#252a26;--line:#363d37;--ink:#edf0e9;--muted:#9da79e;--accent:#bd8965;--red:#d9857b;--green:#8eb69a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 "Segoe UI",sans-serif}header{height:66px;padding:0 28px;background:#191c1a;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between}.brand{font-weight:700;letter-spacing:.1em}.brand small{display:block;font-size:9px;color:var(--muted);letter-spacing:.2em}.status{font-size:11px;letter-spacing:.12em;color:var(--muted)}.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#778078;margin-right:8px}.running .dot{background:#d6b27c}.error .dot{background:var(--red)}.completed .dot{background:var(--green)}
main{max-width:1500px;margin:auto;padding:22px 26px}.layout{display:grid;grid-template-columns:minmax(350px,430px) minmax(0,1fr);gap:17px;align-items:start}.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:17px;margin-bottom:13px}h2{font-size:10px;text-transform:uppercase;letter-spacing:.15em;color:#c6ccc4;margin:0 0 14px}.tabs{display:flex;gap:6px;margin-bottom:12px}.tab,.btn{cursor:pointer;border:1px solid var(--line);border-radius:5px;padding:9px 13px;background:#292e2a;color:var(--ink);font:600 12px "Segoe UI"}.tab{background:transparent;color:var(--muted)}.tab.active{background:#3b3029;border-color:#795a44;color:#f2d6c1}.field{margin-bottom:11px}.field label{display:block;color:var(--muted);font-size:10px;margin-bottom:5px}.field input:not([type=checkbox]){width:100%;padding:9px;background:#151917;border:1px solid #3a423b;border-radius:5px;color:var(--ink);font:12px "Segoe UI"}.field input:focus{outline:1px solid var(--accent)}.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 10px}.actions{display:flex;gap:8px;margin-top:14px}.primary{background:#805b43;border-color:#9d7357;flex:1}.stop{background:#482b29;border-color:#71423d}.btn:disabled{opacity:.4;cursor:default}details{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}summary{cursor:pointer;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.1em;margin-bottom:12px}.hint{color:var(--muted);font-size:10px}.hidden{display:none!important}
.hero{display:flex;justify-content:space-between}.eyebrow{font-size:10px;color:var(--muted);letter-spacing:.14em;text-transform:uppercase}.stage{font-size:20px;font-weight:600;margin-top:4px}.progress{height:6px;background:#111412;border-radius:5px;margin:18px 0 8px;overflow:hidden}.progress span{height:100%;display:block;width:0;background:var(--accent);transition:width .25s}.between{display:flex;justify-content:space-between;color:var(--muted);font-size:10px}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.metric{background:var(--surface);padding:11px;border:1px solid #303731;border-radius:5px;min-width:0}.metric label{display:block;color:var(--muted);font-size:9px;text-transform:uppercase;letter-spacing:.09em}.metric b{display:block;margin-top:4px;font-size:15px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.details{display:grid;grid-template-columns:1fr 1fr;gap:13px}.chart-wrap{height:230px;position:relative;margin-top:8px}.chart-wrap canvas{display:block;width:100%;height:100%}.chart-legend{display:flex;gap:18px;flex-wrap:wrap;margin-top:9px;color:var(--muted);font-size:10px}.chart-legend span{display:flex;align-items:center;gap:7px}.chart-legend i{display:inline-block;width:18px;height:3px;border-radius:2px}.legend-raw{background:#bd8965}.legend-average{background:#8eb69a}.details span{display:block;color:var(--muted);font-size:9px;text-transform:uppercase;letter-spacing:.1em}.details b{display:block;margin-top:3px;font-size:12px;font-weight:500;overflow-wrap:anywhere}.log{height:285px;overflow:auto;background:#121513;border:1px solid #2d342e;border-radius:5px;padding:10px;font:11px/1.6 Consolas,monospace;overflow-wrap:anywhere}.log div{padding:1px 0}.log .error{color:#e49a91}.log .warning{color:#d9bc89}.time{color:#718075;margin-right:8px}.alert{display:none;padding:12px 14px;background:#382422;border:1px solid #75433e;border-radius:6px;color:#f0c4bd;margin-bottom:13px}.alert.show{display:block}.alert b{display:block;font-size:12px;margin-bottom:3px}.alert p{margin:0;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:930px){.layout{grid-template-columns:1fr}main{padding:14px}}@media(max-width:540px){header{padding:0 15px}.grid,.details{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}}
</style></head><body><header><div class="brand">SULPHUR <small>LORA TRAINING STUDIO</small></div><div id="status" class="status"><i class="dot"></i>IDLE</div></header><main><div id="alert" class="alert"><b id="alertTitle"></b><p id="alertText"></p></div><div class="layout"><section>
<div class="tabs"><button class="tab active" data-tab="training">Training</button><button class="tab" data-tab="preprocessing">Preprocessing</button></div>
<form id="training" class="panel"><h2>Dataset & output</h2>
<div class="field"><label>Dataset folder</label><input name="dataset" value="{{values.dataset}}"></div><div class="field"><label>Checkpoint</label><input name="checkpoint" value="{{values.checkpoint}}"></div><div class="field"><label>Adapter filename / prefix</label><input name="adapter" value="{{values.adapter}}"></div><div class="field"><label>Loss CSV</label><input name="loss_log" value="{{values.loss_log}}"></div>
<h2>Training configuration</h2><div class="grid">
<div class="field"><label>Epochs</label><input name="epochs" type="number" min="1" value="{{values.epochs}}"></div><div class="field"><label>Image limit · 0 = all</label><input name="limit" type="number" min="0" value="{{values.limit}}"></div>
<div class="field"><label>Gradient accumulation</label><input name="accumulation" type="number" min="1" value="{{values.accumulation}}"></div><div class="field"><label>LoRA rank</label><input name="rank" type="number" min="1" value="{{values.rank}}"></div>
<div class="field"><label>Width</label><input name="width" type="number" step="32" value="{{values.width}}"></div><div class="field"><label>Height</label><input name="height" type="number" step="32" value="{{values.height}}"></div>
<div class="field"><label>Learning rate</label><input name="lr" type="number" step="any" value="{{values.lr}}"></div><div class="field"><label>Trim interval</label><input name="trim_interval" type="number" min="1" value="{{values.trim_interval}}"></div></div>
<details><summary>Advanced settings</summary><div class="grid"><div class="field"><label>Seed</label><input name="seed" type="number" value="{{values.seed}}"></div><div class="field"><label>Keep last N training states (.pt)</label><input name="keep_last_states" type="number" min="1" value="{{values.keep_last_states}}"></div><div class="field"><label>Keep last N inference adapters (.safetensors)</label><input name="keep_last_adapters" type="number" min="1" value="{{values.keep_last_adapters}}"></div><div class="field"><label><input name="resume" type="checkbox" {% if values.resume %}checked{% endif %}> Resume selected checkpoint</label></div><div class="field"><label><input name="migrate_legacy_gate_checkpoint" type="checkbox" {% if values.migrate_legacy_gate_checkpoint %}checked{% endif %}> Migrate older checkpoint (remove old gate LoRAs)</label><small>Only enable when resuming a checkpoint created before gate LoRAs were frozen.</small></div></div></details>
<div class="actions"><button class="btn primary" id="trainBtn">Start training</button><button class="btn stop" type="button" id="stop1" disabled>Stop</button></div><p class="hint">Training and preprocessing use the GPU and cannot run together.</p></form>
<form id="preprocessing" class="panel hidden"><h2>Dataset & cache</h2>
<div class="field"><label>Dataset folder</label><input name="pre_dataset" value="{{values.pre_dataset}}"></div><div class="field"><label>Latent cache</label><input name="latents" value="{{values.latents}}"></div><div class="field"><label>Conditioning cache</label><input name="conditioning" value="{{values.conditioning}}"></div>
<h2>Model assets</h2><div class="field"><label>Video VAE</label><input name="vae" value="{{values.vae}}"></div><div class="field"><label>Gemma GGUF</label><input name="gemma" value="{{values.gemma}}"></div><div class="field"><label>Projection</label><input name="projection" value="{{values.projection}}"></div><div class="field"><label>Sulphur GGUF</label><input name="gguf" value="{{values.gguf}}"></div>
<h2>Preprocessing configuration</h2><div class="grid"><div class="field"><label>Width</label><input name="pre_width" type="number" step="32" value="{{values.pre_width}}"></div><div class="field"><label>Height</label><input name="pre_height" type="number" step="32" value="{{values.pre_height}}"></div><div class="field"><label>Image limit · 0 = all</label><input name="pre_limit" type="number" min="0" value="{{values.pre_limit}}"></div><div class="field"><label>Gemma GPU layers</label><input name="gpu_layers" type="number" min="0" value="{{values.gpu_layers}}"></div></div>
<div class="field"><label><input name="force" type="checkbox" {% if values.force %}checked{% endif %}> Force rebuild existing cache entries</label></div><div class="actions"><button class="btn primary" id="preBtn">Run preprocessing</button><button class="btn stop" type="button" id="stop2" disabled>Stop</button></div></form>
</section><section>
<div class="panel"><div class="hero"><div><div class="eyebrow">Live activity</div><div class="stage" id="stage">Waiting for a task</div><div class="hint" id="runmeta">No active process</div></div><div class="eyebrow" id="mode">READY</div></div><div class="progress"><span id="bar"></span></div><div class="between"><span id="progressText">No progress reported yet</span><span id="percent">0%</span></div></div>
<div class="panel"><h2>Run metrics</h2><div class="metrics">
<div class="metric"><label>Epoch</label><b id="epoch">—</b></div><div class="metric"><label>Optimizer / micro</label><b id="steps">—</b></div><div class="metric"><label>Current loss</label><b id="loss">—</b></div><div class="metric"><label>Rolling loss · 10</label><b id="rolling">—</b></div><div class="metric"><label>Trainer process RAM</label><b id="ram">—</b></div><div class="metric"><label>GPU allocated</label><b id="vram">—</b></div><div class="metric"><label>GPU reserved</label><b id="reserved">—</b></div><div class="metric"><label>Batch-1 equivalent</label><b id="batch1">—</b></div></div></div>
<div class="panel"><h2>Current operation</h2><div class="details"><div><span>Image / sample</span><b id="image">—</b></div><div><span>Operation</span><b id="operation">Idle</b></div><div><span>Block progress</span><b id="blocks">—</b></div><div><span>Exit code</span><b id="exit">—</b></div></div></div>
<div class="panel loss-panel"><div class="between"><h2>Loss trend</h2><span id="lossCount">NO DATA</span></div><div class="chart-wrap"><canvas id="lossChart" aria-label="Training loss and rolling average chart"></canvas></div><div class="chart-legend"><span><i class="legend-raw"></i>Per-image loss</span><span><i class="legend-average"></i>Rolling average · 10</span></div><div class="hint" id="lossSource">Waiting for loss CSV data.</div></div>
<div class="panel"><div class="between"><h2>Activity log</h2><span id="count">0 EVENTS</span></div><div id="log" class="log">Waiting for process output.</div></div>
</section></div></main><script>
const forms={training:document.getElementById('training'),preprocessing:document.getElementById('preprocessing')};let activeTab='training',logCount=-1;
function data(f){let o={};for(const e of f.elements)if(e.name)o[e.name]=e.type==='checkbox'?e.checked:e.type==='number'?(e.value===''?null:Number(e.value)):e.value;return o}
async function post(url,obj){let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj||{})});let j=await r.json();if(!r.ok)throw Error(j.error||'Request failed');return j}
function alertBox(t,m){document.getElementById('alertTitle').textContent=t;document.getElementById('alertText').textContent=m;document.getElementById('alert').classList.add('show')}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{activeTab=b.dataset.tab;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x===b));Object.keys(forms).forEach(k=>forms[k].classList.toggle('hidden',k!==activeTab))});
forms.training.onsubmit=async e=>{e.preventDefault();try{await post('/api/start/training',data(forms.training))}catch(x){alertBox('Could not start training',x.message)}};
forms.preprocessing.onsubmit=async e=>{e.preventDefault();try{await post('/api/start/preprocessing',data(forms.preprocessing))}catch(x){alertBox('Could not start preprocessing',x.message)}};
async function stop(){try{await post('/api/stop')}catch(x){alertBox('Stop failed',x.message)}}document.getElementById('stop1').onclick=stop;document.getElementById('stop2').onclick=stop;
function bytes(v){if(v==null)return'—';v=Number(v);for(const u of ['B','KB','MB','GB']){if(v<1024||u==='GB')return v.toFixed(1)+' '+u;v/=1024}return'—'}
function num(v,n){return v==null?'—':Number(v).toFixed(n)}
function safe(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(s){
let st=document.getElementById('status');st.className='status '+s.status;st.innerHTML='<i class="dot"></i>'+safe((s.status||'idle').toUpperCase());
['trainBtn','preBtn'].forEach(id=>document.getElementById(id).disabled=!!s.running);['stop1','stop2'].forEach(id=>document.getElementById(id).disabled=!s.running);
document.getElementById('mode').textContent=(s.mode||'READY').toUpperCase();document.getElementById('stage').textContent=s.progress?.stage||'Idle';document.getElementById('runmeta').textContent=s.running?'Process running · PID '+(s.pid??'—'):s.finished_at?'Last run finished':'No active process';
let p=s.progress||{},pct=Math.max(0,Math.min(100,Number(p.percent)||0));document.getElementById('bar').style.width=pct+'%';document.getElementById('percent').textContent=pct.toFixed(1)+'%';document.getElementById('progressText').textContent=p.total?(p.completed||0)+' / '+p.total:'Progress awaiting first event';
let m=s.metrics||{};document.getElementById('epoch').textContent=m.epoch??'—';document.getElementById('steps').textContent=m.optimizer_step==null?'—':m.optimizer_step+' / '+(m.micro_step??'—');document.getElementById('loss').textContent=num(m.loss,6);document.getElementById('rolling').textContent=num(m.rolling_loss_10,6);document.getElementById('ram').textContent=bytes(m.ram_rss_bytes);document.getElementById('vram').textContent=bytes(m.vram_allocated_bytes);document.getElementById('reserved').textContent=bytes(m.vram_reserved_bytes);document.getElementById('batch1').textContent=m.micro_step==null?'—':Number(m.micro_step).toLocaleString();document.getElementById('image').textContent=p.image||s.last_event?.image||'—';document.getElementById('operation').textContent=p.stage||'Idle';document.getElementById('blocks').textContent=p.total?(p.completed||0)+' / '+p.total+' ('+pct.toFixed(1)+'%)':'—';document.getElementById('exit').textContent=s.exit_code??'—';
let logs=s.logs||[];document.getElementById('count').textContent=logs.length+' EVENTS';if(logs.length!==logCount){document.getElementById('log').innerHTML=logs.map(x=>'<div class="'+safe(x.level)+'"><span class="time">'+safe(x.time)+'</span>'+safe(x.message)+'</div>').join('')||'Waiting for process output.';let box=document.getElementById('log');box.scrollTop=box.scrollHeight;logCount=logs.length}
if(s.error)alertBox((s.error.type||'Process')+' · failure',s.error.message||'Check the activity log.');else if(s.status==='completed')document.getElementById('alert').classList.remove('show');
}
let lossPoints=[];
function drawLoss(){
 const canvas=document.getElementById('lossChart'),rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
 if(!rect.width||!rect.height)return;
 canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);
 const c=canvas.getContext('2d');c.scale(dpr,dpr);
 const w=rect.width,h=rect.height,L=48,R=12,T=12,B=28,pw=w-L-R,ph=h-T-B;
 c.clearRect(0,0,w,h);c.font='10px Segoe UI';c.lineWidth=1;c.strokeStyle='#343b35';c.fillStyle='#9da79e';
 if(lossPoints.length<1){c.textAlign='center';c.fillText('Loss data will appear when the first CSV row is written.',w/2,h/2);return}
 const xs=lossPoints.map(p=>p.step),ys=lossPoints.flatMap(p=>p.rolling==null?[p.loss]:[p.loss,p.rolling]);
 let xmin=Math.min(...xs),xmax=Math.max(...xs);if(xmin===xmax){xmin-=1;xmax+=1}
 let ymin=Math.min(...ys),ymax=Math.max(...ys);if(ymin===ymax){ymin-=.05;ymax+=.05}
 const pad=(ymax-ymin)*.12;ymin-=pad;ymax+=pad;
 const X=x=>L+(x-xmin)/(xmax-xmin)*pw,Y=y=>T+(ymax-y)/(ymax-ymin)*ph;
 for(let i=0;i<=4;i++){let y=T+ph*i/4,val=ymax-(ymax-ymin)*i/4;c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke();c.textAlign='right';c.fillText(val.toFixed(3),L-7,y+3)}
 c.textAlign='center';for(let i=0;i<=4;i++){let x=L+pw*i/4;c.fillText((xmin+(xmax-xmin)*i/4).toFixed(0),x,h-8)}
 function line(key,color,width){c.beginPath();let started=false;for(const p of lossPoints){let v=p[key];if(v==null){started=false;continue}let x=X(p.step),y=Y(v);if(!started){c.moveTo(x,y);started=true}else c.lineTo(x,y)}c.strokeStyle=color;c.lineWidth=width;c.lineJoin='round';c.lineCap='round';c.stroke()}
 line('loss','#bd8965',1.35);line('rolling','#8eb69a',2.5);
}
async function refreshLoss(){
 try{let r=await fetch('/api/loss-history',{cache:'no-store'});if(!r.ok)return;let j=await r.json();lossPoints=j.points||[];document.getElementById('lossCount').textContent=lossPoints.length+' POINTS';document.getElementById('lossSource').textContent=j.source||'';drawLoss()}catch(e){}
}
window.addEventListener('resize',drawLoss);
async function poll(){try{let r=await fetch('/api/state',{cache:'no-store'});if(r.ok)render(await r.json())}catch(e){}refreshLoss();setTimeout(poll,1200)}poll();
</script></body></html>"""
@app.errorhandler(Exception)
def unexpected(exc):
 app.logger.exception("Unhandled web application error")
 return jsonify(error=type(exc).__name__+": "+str(exc)),500
if __name__=="__main__":
 app.run(host="127.0.0.1",port=5000,debug=False,use_reloader=False,threaded=True)
