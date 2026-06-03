"""FastAPI application with web UI for prompt management."""

import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .config import settings
from .database import init_db, get_db, Prompt, PromptVersion, Experiment, ExperimentVariant
from .templates.engine import PromptTemplate, execute_prompt, execute_prompt_with_stats, PromptChain
from .ab_testing.engine import ABTestEngine

app = FastAPI(
    title="AI Prompt Engine",
    description="Prompt engineering toolkit with templates, versioning, and A/B testing",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


# ---- Pydantic Models ----

class PromptCreate(BaseModel):
    name: str
    template: str
    system_message: str = ""
    category: str = "general"
    tags: list[str] = []
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048


class PromptUpdate(BaseModel):
    template: str
    system_message: str = ""
    notes: str = ""
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048


class PromptRun(BaseModel):
    variables: dict = {}
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048


class ExperimentCreate(BaseModel):
    name: str
    description: str = ""
    variants: list[dict]  # [{"name": "A", "version_id": "...", "weight": 1.0}]


class ExperimentRun(BaseModel):
    input_data: dict
    score: float | None = None


# ---- Prompt CRUD ----

@app.get("/api/prompts")
def list_prompts(category: str = "", db: Session = Depends(get_db)):
    query = db.query(Prompt)
    if category:
        query = query.filter(Prompt.category == category)
    prompts = query.all()
    return [
        {
            "id": p.id,
            "name": p.name,
            "description": p.description,
            "category": p.category,
            "tags": p.tags,
            "versions_count": len(p.versions),
            "created_at": p.created_at.isoformat() if p.created_at else None,
        }
        for p in prompts
    ]


@app.post("/api/prompts")
def create_prompt(data: PromptCreate, db: Session = Depends(get_db)):
    prompt_id = str(uuid.uuid4())
    version_id = str(uuid.uuid4())

    template_obj = PromptTemplate(template=data.template, system_message=data.system_message)

    prompt = Prompt(
        id=prompt_id,
        name=data.name,
        category=data.category,
        tags=data.tags,
    )
    db.add(prompt)

    version = PromptVersion(
        id=version_id,
        prompt_id=prompt_id,
        version=1,
        template=data.template,
        variables=template_obj.variables,
        system_message=data.system_message,
        model=data.model,
        temperature=data.temperature,
        max_tokens=data.max_tokens,
        is_active=True,
    )
    db.add(version)
    db.commit()

    return {"id": prompt_id, "version_id": version_id, "variables": template_obj.variables}


@app.get("/api/prompts/{prompt_id}")
def get_prompt(prompt_id: str, db: Session = Depends(get_db)):
    prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
    if not prompt:
        raise HTTPException(404, "Prompt not found")

    active_version = next((v for v in prompt.versions if v.is_active), None)
    return {
        "id": prompt.id,
        "name": prompt.name,
        "description": prompt.description,
        "category": prompt.category,
        "tags": prompt.tags,
        "active_version": {
            "id": active_version.id,
            "version": active_version.version,
            "template": active_version.template,
            "system_message": active_version.system_message,
            "variables": active_version.variables,
            "model": active_version.model,
            "temperature": active_version.temperature,
        } if active_version else None,
        "versions": [
            {
                "id": v.id,
                "version": v.version,
                "template": v.template[:100] + "..." if len(v.template) > 100 else v.template,
                "is_active": v.is_active,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in prompt.versions
        ],
    }


@app.put("/api/prompts/{prompt_id}")
def update_prompt(prompt_id: str, data: PromptUpdate, db: Session = Depends(get_db)):
    prompt = db.query(Prompt).filter(Prompt.id == prompt_id).first()
    if not prompt:
        raise HTTPException(404, "Prompt not found")

    latest = max(prompt.versions, key=lambda v: v.version, default=None)
    latest_version = latest.version if latest else 0

    # Deactivate old
    if latest:
        latest.is_active = False

    template_obj = PromptTemplate(template=data.template, system_message=data.system_message)

    new_version = PromptVersion(
        id=str(uuid.uuid4()),
        prompt_id=prompt_id,
        version=latest_version + 1,
        template=data.template,
        variables=template_obj.variables,
        system_message=data.system_message,
        model=data.model,
        temperature=data.temperature,
        max_tokens=data.max_tokens,
        notes=data.notes,
        is_active=True,
    )
    db.add(new_version)
    db.commit()

    return {"version": new_version.version, "variables": template_obj.variables}


@app.post("/api/prompts/{prompt_id}/run")
async def run_prompt(prompt_id: str, data: PromptRun, db: Session = Depends(get_db)):
    version = (
        db.query(PromptVersion)
        .filter(PromptVersion.prompt_id == prompt_id, PromptVersion.is_active == True)
        .first()
    )
    if not version:
        raise HTTPException(404, "No active version found")

    template = PromptTemplate(template=version.template, system_message=version.system_message)
    rendered = template.render(**data.variables)
    system = template.render_system(**data.variables)

    result = await execute_prompt_with_stats(
        prompt=rendered,
        system_message=system,
        model=data.model or version.model or "",
        temperature=data.temperature,
        max_tokens=data.max_tokens,
    )

    return {
        "rendered_prompt": rendered,
        "system_message": system,
        **result,
    }


# ---- A/B Testing ----

@app.post("/api/experiments")
def create_experiment(data: ExperimentCreate, prompt_id: str = "", db: Session = Depends(get_db)):
    engine = ABTestEngine(db)
    experiment = engine.create_experiment(prompt_id, data.name, data.description)

    for v in data.variants:
        engine.add_variant(experiment.id, v["name"], v["version_id"], v.get("weight", 1.0))

    return {"id": experiment.id, "name": experiment.name, "variants": len(data.variants)}


@app.post("/api/experiments/{exp_id}/start")
def start_experiment(exp_id: str, db: Session = Depends(get_db)):
    engine = ABTestEngine(db)
    exp = engine.start_experiment(exp_id)
    return {"id": exp.id, "status": exp.status}


@app.post("/api/experiments/{exp_id}/stop")
def stop_experiment(exp_id: str, db: Session = Depends(get_db)):
    engine = ABTestEngine(db)
    exp = engine.stop_experiment(exp_id)
    return {"id": exp.id, "status": exp.status}


@app.post("/api/experiments/{exp_id}/run")
async def run_experiment(exp_id: str, data: ExperimentRun, db: Session = Depends(get_db)):
    engine = ABTestEngine(db)
    run = await engine.run_single(exp_id, data.input_data, data.score)
    return {
        "run_id": run.id,
        "variant_id": run.variant_id,
        "output": run.output,
        "latency_ms": run.latency_ms,
        "tokens_used": run.tokens_used,
    }


@app.get("/api/experiments/{exp_id}/results")
def get_results(exp_id: str, db: Session = Depends(get_db)):
    engine = ABTestEngine(db)
    results = engine.get_results(exp_id)
    return [
        {
            "variant_id": r.variant_id,
            "variant_name": r.variant_name,
            "runs": r.runs,
            "avg_score": round(r.avg_score, 4),
            "avg_latency_ms": round(r.avg_latency_ms, 2),
            "avg_tokens": round(r.avg_tokens, 1),
            "score_std": round(r.score_std, 4),
        }
        for r in results
    ]


# ---- Web UI ----

@app.get("/", response_class=HTMLResponse)
def web_ui():
    """Serve the web UI."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Prompt Engine</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; }
        .header { background: #1e293b; padding: 1.5rem 2rem; border-bottom: 1px solid #334155; }
        .header h1 { font-size: 1.5rem; color: #38bdf8; }
        .header p { color: #94a3b8; margin-top: 0.25rem; font-size: 0.9rem; }
        .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .tabs { display: flex; gap: 0.5rem; margin-bottom: 1.5rem; }
        .tab { padding: 0.5rem 1.25rem; background: #1e293b; border: 1px solid #334155; border-radius: 0.5rem; cursor: pointer; color: #94a3b8; transition: all 0.2s; }
        .tab.active { background: #38bdf8; color: #0f172a; border-color: #38bdf8; }
        .card { background: #1e293b; border: 1px solid #334155; border-radius: 0.75rem; padding: 1.5rem; margin-bottom: 1rem; }
        .card h3 { color: #38bdf8; margin-bottom: 0.75rem; }
        input, textarea, select { width: 100%; padding: 0.5rem; background: #0f172a; border: 1px solid #334155; border-radius: 0.375rem; color: #e2e8f0; font-family: monospace; }
        textarea { min-height: 120px; resize: vertical; }
        label { display: block; margin-bottom: 0.25rem; color: #94a3b8; font-size: 0.85rem; }
        .field { margin-bottom: 1rem; }
        button { padding: 0.5rem 1.25rem; background: #38bdf8; color: #0f172a; border: none; border-radius: 0.375rem; cursor: pointer; font-weight: 600; }
        button:hover { background: #7dd3fc; }
        .btn-secondary { background: #334155; color: #e2e8f0; }
        .output { background: #0f172a; border: 1px solid #334155; border-radius: 0.5rem; padding: 1rem; margin-top: 1rem; white-space: pre-wrap; font-family: monospace; max-height: 400px; overflow-y: auto; }
        .prompt-list { max-height: 500px; overflow-y: auto; }
        .prompt-item { padding: 0.75rem; border: 1px solid #334155; border-radius: 0.5rem; margin-bottom: 0.5rem; cursor: pointer; transition: all 0.2s; }
        .prompt-item:hover { border-color: #38bdf8; }
        .prompt-item.active { border-color: #38bdf8; background: #1e3a5f; }
        .badge { display: inline-block; padding: 0.15rem 0.5rem; background: #334155; border-radius: 1rem; font-size: 0.75rem; margin-right: 0.25rem; }
        .split { display: grid; grid-template-columns: 300px 1fr; gap: 1.5rem; }
        #loading { display: none; color: #38bdf8; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🧠 AI Prompt Engine</h1>
        <p>Prompt engineering toolkit with templates, versioning, and A/B testing</p>
    </div>
    <div class="container">
        <div class="tabs">
            <div class="tab active" onclick="switchTab('editor')">📝 Editor</div>
            <div class="tab" onclick="switchTab('library')">📚 Library</div>
            <div class="tab" onclick="switchTab('experiments')">🧪 A/B Testing</div>
        </div>
        <div id="editor-tab">
            <div class="split">
                <div>
                    <div class="card">
                        <h3>Settings</h3>
                        <div class="field"><label>Name</label><input id="prompt-name" placeholder="my-prompt" /></div>
                        <div class="field"><label>Category</label><input id="prompt-cat" placeholder="general" value="general" /></div>
                        <div class="field"><label>Temperature</label><input id="prompt-temp" type="number" step="0.1" value="0.7" /></div>
                        <div class="field"><label>Max Tokens</label><input id="prompt-tokens" type="number" value="2048" /></div>
                    </div>
                    <div class="card">
                        <h3>Variables</h3>
                        <div id="vars-container"><p style="color:#64748b;font-size:0.85rem">Add {{variables}} to template</p></div>
                    </div>
                </div>
                <div>
                    <div class="card">
                        <h3>System Message</h3>
                        <textarea id="system-msg" placeholder="You are a helpful assistant..."></textarea>
                    </div>
                    <div class="card">
                        <h3>Template (Jinja2)</h3>
                        <textarea id="template" rows="8" placeholder="Write about {{topic}} in {{style}} style..."></textarea>
                    </div>
                    <div style="display:flex;gap:0.5rem;margin-bottom:1rem">
                        <button onclick="renderPreview()">👁️ Preview</button>
                        <button onclick="runPrompt()">▶️ Run</button>
                        <button class="btn-secondary" onclick="savePrompt()">💾 Save</button>
                    </div>
                    <div id="loading">⏳ Generating response...</div>
                    <div id="preview-output"></div>
                </div>
            </div>
        </div>
        <div id="library-tab" style="display:none">
            <div class="card"><h3>Saved Prompts</h3><div id="prompts-list" class="prompt-list"><p style="color:#64748b">Loading...</p></div></div>
        </div>
        <div id="experiments-tab" style="display:none">
            <div class="card"><h3>A/B Experiments</h3><p style="color:#64748b">Create experiments via the API to compare prompt variants.</p><div class="output">POST /api/experiments - Create experiment
POST /api/experiments/{id}/start - Start
POST /api/experiments/{id}/run - Run a test
GET  /api/experiments/{id}/results - View results</div></div>
        </div>
    </div>
    <script>
        let currentPrompts = [];
        function switchTab(tab) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            event.target.classList.add('active');
            ['editor','library','experiments'].forEach(t => {
                document.getElementById(t+'-tab').style.display = t===tab?'':'none';
            });
            if(tab==='library') loadPrompts();
        }
        function extractVars() {
            const t = document.getElementById('template').value;
            const vars = [...new Set(t.match(/\\{\\{\\s*(\\w+)\\s*\\}\\}/g)||[])].map(v=>v.replace(/[{}\\s]/g,''));
            const c = document.getElementById('vars-container');
            c.innerHTML = vars.map(v=>`<div class="field"><label>${v}</label><input class="var-val" data-var="${v}" placeholder="${v} value" /></div>`).join('') || '<p style="color:#64748b">No variables detected</p>';
            return vars;
        }
        document.getElementById('template').addEventListener('input', extractVars);
        async function renderPreview() {
            const vars = extractVars();
            const vals = {};
            document.querySelectorAll('.var-val').forEach(i => vals[i.dataset.var] = i.value);
            let preview = document.getElementById('template').value;
            Object.entries(vals).forEach(([k,v]) => preview = preview.replace(new RegExp(`\\{\\{\\s*${k}\\s*\\}\\}`,'g'), v||`{{${k}}}`));
            document.getElementById('preview-output').innerHTML = '<div class="output">'+preview+'</div>';
        }
        async function runPrompt() {
            const vars = {};
            document.querySelectorAll('.var-val').forEach(i => vars[i.dataset.var] = i.value);
            document.getElementById('loading').style.display='block';
            try {
                const resp = await fetch('/api/run', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({
                    template: document.getElementById('template').value,
                    system_message: document.getElementById('system-msg').value,
                    variables: vars,
                    temperature: parseFloat(document.getElementById('prompt-temp').value),
                    max_tokens: parseInt(document.getElementById('prompt-tokens').value)
                })});
                const data = await resp.json();
                document.getElementById('preview-output').innerHTML = '<div class="output">'+(data.output||data.error||JSON.stringify(data))+'</div>';
            } catch(e) { document.getElementById('preview-output').innerHTML = '<div class="output" style="color:#ef4444">Error: '+e.message+'</div>'; }
            document.getElementById('loading').style.display='none';
        }
        async function savePrompt() {
            try {
                const resp = await fetch('/api/prompts', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({
                    name: document.getElementById('prompt-name').value || 'untitled',
                    template: document.getElementById('template').value,
                    system_message: document.getElementById('system-msg').value,
                    category: document.getElementById('prompt-cat').value || 'general',
                    temperature: parseFloat(document.getElementById('prompt-temp').value),
                    max_tokens: parseInt(document.getElementById('prompt-tokens').value)
                })});
                const data = await resp.json();
                alert('Saved! ID: ' + data.id);
            } catch(e) { alert('Error: '+e.message); }
        }
        async function loadPrompts() {
            try {
                const resp = await fetch('/api/prompts');
                currentPrompts = await resp.json();
                const el = document.getElementById('prompts-list');
                if(!currentPrompts.length) { el.innerHTML='<p style="color:#64748b">No prompts saved yet.</p>'; return; }
                el.innerHTML = currentPrompts.map(p => `<div class="prompt-item" onclick="loadPrompt('${p.id}')"><strong>${p.name}</strong> <span class="badge">${p.category}</span><span class="badge">v${p.versions_count}</span></div>`).join('');
            } catch(e) { console.error(e); }
        }
        async function loadPrompt(id) {
            try {
                const resp = await fetch('/api/prompts/'+id);
                const p = await resp.json();
                if(p.active_version) {
                    document.getElementById('template').value = p.active_version.template;
                    document.getElementById('system-msg').value = p.active_version.system_message || '';
                    document.getElementById('prompt-name').value = p.name;
                    document.getElementById('prompt-cat').value = p.category;
                    extractVars();
                    switchTab('editor');
                    document.querySelectorAll('.tab')[0].click();
                }
            } catch(e) { console.error(e); }
        }
    </script>
</body>
</html>"""


@app.post("/api/run")
async def run_direct(data: dict):
    """Execute a template directly without saving."""
    template_str = data.get("template", "")
    system_msg = data.get("system_message", "")
    variables = data.get("variables", {})
    temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 2048)

    template = PromptTemplate(template=template_str, system_message=system_msg)
    try:
        rendered = template.render(**variables)
    except ValueError as e:
        return {"error": str(e)}

    system = template.render_system(**variables)

    result = await execute_prompt_with_stats(
        prompt=rendered,
        system_message=system,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return result
