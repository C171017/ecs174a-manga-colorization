'use client';
import {useEffect,useState,useRef, type ReactNode} from 'react';
import Link from 'next/link';
import {Layers3,ArrowUpRight,ChevronDown,GitBranch,Upload,Download,Plus,X,RefreshCw,Check,SlidersHorizontal,Image as ImageIcon,Activity,Database,Copy,CheckCircle2,Ellipsis,History} from 'lucide-react';
import ModelExplorer from './ModelExplorer';
import TrainingPanel from './TrainingPanel';
import PreviewGallery from './PreviewGallery';
import {supportsActivationReplay,type LayerEntry} from './ActivationWalkthrough';
import {Architecture,Run,Saved,totalParameters,baseline} from '@/lib/contract';

const views = [
 {id:'training', label:'Training', Icon: Activity},
 {id:'results', label:'Results', Icon: ImageIcon},
 {id:'config', label:'Configuration', Icon: SlidersHorizontal},
 {id:'history', label:'Version history', Icon: History},
] as const;
type View = typeof views[number]['id'];

type Data={architectures:Saved<Architecture>[];runs:Saved<Run>[];currentVersionId:string;lastImportAt:string|null;checkedAt:string;updateMode:string;writeAuthRequired?:boolean};
const trainedBaselineId='runpod-tinycnn-ca23b40f2578e3f9a918'; // Trial A
function visibleVersions(data:Data){
 const hasTrainedBaseline=data.runs.some(r=>r.architectureId===trainedBaselineId&&r.status==='completed');
 const proposalHasRuns=data.runs.some(r=>r.architectureId===baseline.id);
 return hasTrainedBaseline&&!proposalHasRuns?data.architectures.filter(a=>a.id!==baseline.id):data.architectures;
}
function visibleCurrent(data:Data,versions:Saved<Architecture>[]){
 return versions.some(a=>a.id===data.currentVersionId)?data.currentVersionId:
  versions.find(a=>a.id===trainedBaselineId)?.id??versions[0]?.id??'';
}
const date=(s?:string|null)=>s?new Date(s).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'Not yet';
const clean=(x:Architecture|Run)=>Object.fromEntries(Object.entries(x).filter(([k])=>!k.startsWith('_')));
function download(name:string,body:unknown){const u=URL.createObjectURL(new Blob([JSON.stringify(body,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),500);}
function Field({label,value}:{label:string;value:ReactNode}){return <div className="field"><span>{label}</span><strong>{value??'Not set'}</strong></div>;}
export default function Lab(){
 const [layerEntry,setLayerEntry]=useState<(LayerEntry&{architectureId:string})|undefined>(),[localLayers,setLocalLayers]=useState(false);
 useEffect(()=>{setLocalLayers(true);},[]);
 const dialogRef=useRef<HTMLElement>(null);
 const menuRef=useRef<HTMLDetailsElement>(null);
 const versionsRef=useRef<HTMLDetailsElement>(null);
 const returnFocus=useRef<HTMLElement|null>(null);
 const [data,setData]=useState<Data|null>(null),[requestedVersion,setVersion]=useState(''),[selected,setSelected]=useState('conv1'),[pinned,setPinned]=useState<{version:string; id:string}|null>(null),[panel,setPanel]=useState<View|'layers'|null>(null),[modal,setModal]=useState<'import'|'new'|'sync'|'compare'|null>(null),[draft,setDraft]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState(''),[notice,setNotice]=useState(''),[other,setOther]=useState(''),[uploaded,setUploaded]=useState<{name:string;url:string}[]>([]);const file=useRef<HTMLInputElement>(null),images=useRef<HTMLInputElement>(null),refreshing=useRef(false),currentVersion=useRef('');
 async function refresh(){if(refreshing.current)return;refreshing.current=true;try{const r=await fetch('/api/experiments',{cache:'no-store'}),j=await r.json() as Data & {error?:string};if(!r.ok)throw new Error(j.error||'Unable to load experiments');const versions=visibleVersions(j),nextCurrent=visibleCurrent(j,versions),previousCurrent=currentVersion.current;currentVersion.current=nextCurrent;setData(prev=>({...j,architectures:j.architectures.map((x:Saved<Architecture>)=>prev?.architectures.find(v=>v.id===x.id&&v._hash===x._hash)||x)}));setVersion(v=>!v||v===previousCurrent||!versions.some(a=>a.id===v)?nextCurrent:v);setError('');}catch(e){setError(String(e));}finally{refreshing.current=false;}}
 useEffect(()=>{let active=true;const update=()=>{if(active&&document.visibilityState==='visible')void refresh();};update();const timer=window.setInterval(update,15000);window.addEventListener('focus',update);document.addEventListener('visibilitychange',update);return()=>{active=false;window.clearInterval(timer);window.removeEventListener('focus',update);document.removeEventListener('visibilitychange',update);};},[]);
 const [writeToken,setWriteToken]=useState('');
 const writeHeaders=(contentType:string)=>({
  'Content-Type':contentType,
  ...(data?.writeAuthRequired&&writeToken ? {Authorization:'Bearer '+writeToken} : {}),
 });
 const dialogOpen=modal!==null;
 useEffect(()=>{if(!dialogOpen)return;dialogRef.current?.querySelector<HTMLElement>('textarea,button')?.focus();return()=>returnFocus.current?.focus();},[dialogOpen]);
 useEffect(()=>{if(notice){const t=setTimeout(()=>setNotice(''),5000);return()=>clearTimeout(t);}},[notice]);
 const architectures=data?visibleVersions(data):[],displayCurrent=data?visibleCurrent(data,architectures):'';
 const version=architectures.some(a=>a.id===requestedVersion)?requestedVersion:displayCurrent;
 const runId=pinned?.version===version?pinned.id:'';
 const a=architectures.find(a=>a.id===version),runs=(data?.runs.filter(r=>r.architectureId===version)||[]).sort((x,y)=>x._savedAt.localeCompare(y._savedAt)||x.createdAt.localeCompare(y.createdAt)||x.id.localeCompare(y.id)),run=runs.find(r=>r.id===runId)||runs.at(-1),node=a?.nodes.find(n=>n.id===selected)||a?.nodes[0];
 async function save(bundle:unknown){setBusy(true);setError('');try{const r=await fetch('/api/import',{method:'POST',headers:writeHeaders('application/json'),body:JSON.stringify(bundle)}),j=await r.json() as {error?:string};if(!r.ok)throw new Error(j.error||'Unable to save experiment');await refresh();setModal(null);setNotice('Saved to the project database');if(bundle&&typeof bundle==='object'&&'currentVersionId' in bundle&&typeof bundle.currentVersionId==='string'){setVersion(bundle.currentVersionId);setPinned(null);}}catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}}
 function open(mode:typeof modal){if(!modal){const active=document.activeElement as HTMLElement|null;returnFocus.current=active?.closest('.lab-menu')?menuRef.current?.querySelector('summary')??null:active;}menuRef.current?.removeAttribute('open');setError('');setModal(mode);if(mode==='new'&&a){const v={...clean(a),id:'arch-'+crypto.randomUUID().slice(0,8),name:a.name+' · next',parentId:a.id,createdAt:new Date().toISOString(),status:'proposed'};setDraft(JSON.stringify({schemaVersion:1,architectures:[v],runs:[],currentVersionId:v.id},null,2));}else if(mode==='import')setDraft('');else if(mode==='compare')setOther(architectures.find(x=>x.id!==version)?.id||version);}
 function template(){download('experiment-template.json',{schemaVersion:1,architectures:[],runs:[{id:'run-001-snapshot-001',runId:'run-001',architectureId:a?.id||baseline.id,createdAt:new Date().toISOString(),status:'proposed',datasetVersion:null,splitVersion:null,seed:null,imageSize:null,cropSize:null,hyperparameters:{},hardware:null,durationSeconds:null,cost:null,checkpoint:null,source:null,history:[],metrics:[],samples:[],coreML:null}]});}
 async function upload(files:FileList|null){if(!files)return;setBusy(true);try{for(const f of Array.from(files)){const r=await fetch('/api/assets',{method:'POST',headers:writeHeaders(f.type),body:f}),j=await r.json() as {url:string;error?:string};if(!r.ok)throw new Error(j.error||'Unable to upload image');setUploaded(v=>[...v,{name:f.name,url:j.url}]);}setNotice('Images saved. Use their URLs in a run snapshot.');}catch(e){setError(String(e));}finally{setBusy(false);}}
 function openActivations(sample?:string,checkpoint?:string){
  setLayerEntry(previous=>({architectureId:version,sample:sample||'shadows-house-page-03',checkpoint:checkpoint||'',requestId:(previous?.requestId||0)+1}));
  versionsRef.current?.removeAttribute('open');setPanel(null);
 }
 const compare=architectures.find(x=>x.id===other);
 const tab=panel==='layers'?null:panel;
 const toggle=(view:View|'layers')=>setPanel(current=>current===view?null:view);
 function closePanel(){
  if(panel) document.getElementById(`lab-dock-${panel}`)?.focus();
  setPanel(null);
 }
 return <main className="lab lab-workspace" onKeyDown={e=>{
  if(e.key!=='Escape'||modal||e.defaultPrevented)return;
  if(versionsRef.current?.open){versionsRef.current.open=false;versionsRef.current.querySelector('summary')?.focus();}
  else if(panel)closePanel();
 }}>
  <div className="lab-shell lab-content">
   {error&&!modal&&<div className="error" role="alert">{error}<button onClick={refresh}>Retry</button></div>}
   {!a||!data?<div className="loading"><Layers3 size={25}/><p>{error?'Saved experiments are unavailable.':'Loading experiments…'}</p><button className="primary" onClick={()=>open('import')}><Upload size={16}/>Import experiment</button></div>:<>
    <ModelExplorer key={a.id} architecture={a} selected={node?.id||''} onSelect={id=>{setSelected(id);setPanel('layers');}} open={panel==='layers'} onClose={closePanel} realActivations={localLayers&&supportsActivationReplay(a.id)} activationEntry={layerEntry?.architectureId===a.id?layerEntry:undefined} controlsVisible={panel===null} keyboardEnabled={!modal}/>
    <details className="workspace-versions workspace-glass" ref={versionsRef}>
    <summary><GitBranch size={16}/><span>Versions</span><span className="workspace-version-name">{a.name}</span><ChevronDown size={14}/></summary>
    <section className="lab-context" data-has-runs={!!runs.length} aria-label="Experiment selection">
     <label className="lab-control"><span><GitBranch size={14}/>Architecture version</span>
      <span className="lab-select"><select value={version} onChange={e=>{setVersion(e.target.value);setPinned(null);setSelected('');if(versionsRef.current){versionsRef.current.open=false;versionsRef.current.querySelector('summary')?.focus();}}} aria-label="Architecture version">
       {architectures.map(v=><option key={v.id} value={v.id}>{v.name}{v.status==='proposed'?' · proposed':''}{v.id===displayCurrent?' · current':''}</option>)}
      </select><ChevronDown size={15}/></span>
     </label>
     {!!runs.length && <><label className="lab-control"><span><History size={14}/>Run snapshot</span>
      <span className="lab-select"><select value={runs.some(r=>r.id===runId)?runId:''} onChange={e=>setPinned(e.target.value?{version,id:e.target.value}:null)} aria-label="Run snapshot">
       <option value="">Latest saved snapshot</option>
       {runs.map(r=><option key={r.id} value={r.id}>{r.runId} · {date(r._savedAt)} · {r.status} · {r.id}</option>)}
      </select><ChevronDown size={15}/></span>
     </label>
     <div className="lab-snapshot">
      <span className="run-status" data-status={run?.status ?? 'none'}>{run?.status==='completed'?<CheckCircle2 size={14}/>:<span className="status-dot"/>}{run?.status ?? 'No snapshot'}</span>
      {run&&<span>Saved {date(run._savedAt)}</span>}
     </div></>}
    <div className="lab-actions">
     <button className="lab-compare" onClick={()=>open('compare')} disabled={architectures.length < 2}><GitBranch size={16}/>Compare<span className="lab-action-detail"> versions</span></button>
     <button className="primary" onClick={()=>open('import')}><Upload size={16}/>Import<span className="lab-action-detail"> experiment</span></button>
     <details className="lab-menu" ref={menuRef} onKeyDown={e=>{if(e.key==='Escape'){e.stopPropagation();e.currentTarget.open=false;e.currentTarget.querySelector('summary')?.focus();}}} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))e.currentTarget.open=false;}}>
      <summary aria-label="More actions"><Ellipsis size={21}/></summary>
      <div>
       <button onClick={()=>open('new')} disabled={!a}><Plus size={16}/>New version</button>
       <Link href="/settings"><SlidersHorizontal size={16}/>Settings catalog</Link>
       <button onClick={()=>open('sync')}><RefreshCw size={16}/>Data sync</button>
      </div>
     </details>
    </div>
    </section>
    <footer className="lab-footer"><span><Database size={14}/>Project database</span><span>Last import: {date(data.lastImportAt)} · Checked {date(data.checkedAt)}</span><button onClick={refresh}><RefreshCw size={14}/>Refresh</button></footer>
    </details>
    <nav className="workspace-dock workspace-glass" aria-label="Workspace panels">
      <button id="lab-dock-layers" aria-expanded={panel==='layers'} aria-controls="lab-layers" onClick={()=>toggle('layers')}><Layers3 size={16}/>Layers</button>
      {views.map(({id,label,Icon})=><button key={id} id={`lab-dock-${id}`} aria-expanded={panel===id} aria-controls="lab-run-content" onClick={()=>toggle(id)}>
       <Icon size={16}/>{id==='history'?'History':label}
      </button>)}
    </nav>
    <section className="lab-card experiment-panel workspace-experiment workspace-glass" id="lab-run-content" aria-label={views.find(v=>v.id===tab)?.label??'Experiment data'} hidden={!tab}>
     <div className="workspace-panel-heading"><h2>{views.find(v=>v.id===tab)?.label}</h2><button onClick={closePanel} aria-label="Close experiment panel"><X size={16}/></button></div>
     {tab==='training'&&<TrainingPanel run={run} objective={a.loss}/>}
 {tab==='results'&&<div className="results-panel">{run?.notes?.startsWith('INTEGRATION TEST')&&<p className="preview-qa" role="note">Synthetic QA only · this integration test is not a trained model result. {run.notes}</p>}{!!run?.metrics.length&&<section aria-labelledby="checkpoint-metrics"><div className="lab-panel-heading"><h3 id="checkpoint-metrics">Evaluation metrics</h3></div><div className="metric-grid">{run.metrics.map((m,i)=><div className="metric" key={i}><span>{m.name}{!m.name.toLowerCase().split(/[^a-z]+/).includes(m.split)&&` · ${m.split}`}</span><strong>{m.value.toPrecision(5)}</strong><small>{m.definition}</small><details className="run-details"><summary>Metric details <ChevronDown size={14}/></summary><dl><div><dt>Dataset</dt><dd>{m.datasetVersion}</dd></div><div><dt>Checkpoint</dt><dd>{m.checkpoint}</dd></div></dl></details></div>)}</div></section>}<PreviewGallery run={run} onLayers={localLayers&&supportsActivationReplay(a.id)?openActivations:undefined}/>{run&&Number(run.hyperparameters?.preview_requested)>Number(run.hyperparameters?.preview_available)&&<p className="subtle-note" role="note">{Number(run.hyperparameters.preview_available)} of {Number(run.hyperparameters.preview_requested)} saved preview images are available. Missing images will be retried; the complete recorded loss history is included.</p>}</div>}
 {tab==='config'&&<div className="config-grid"><div><h3>Training setup</h3><Field label="Objective" value={a.loss}/><Field label="Seed" value={run?.seed}/><Field label="Image size" value={run?.imageSize}/><Field label="Crop size" value={run?.cropSize}/>{Object.entries(run?.hyperparameters||{}).map(([k,v])=><Field key={k} label={k} value={String(v)}/>)}{!Object.keys(run?.hyperparameters||{}).length&&<p className="subtle-note">Optimizer, learning rate, batch size, and epochs are not selected.</p>}</div><div><h3>Reproducibility</h3><Field label="Architecture ID" value={a.id}/><Field label="Checkpoint" value={run?.checkpoint}/><Field label="Code / source" value={run?.source||a.source}/><Field label="Core ML" value={run?.coreML||a.coreML}/><p className="subtle-note">{a.receptiveField===7?'A 7 × 7 receptive field sees only local context; long-range color consistency is a future comparison.':'Record conversion, numerical parity and device performance with the checkpoint.'}</p></div></div>}
 {tab==='history'&&<div className="history"><div className="history-heading"><p>Immutable architecture snapshots. Runs stay linked to the version that produced them.</p><button className="quiet" onClick={()=>download('manga-lab-backup.json',{schemaVersion:1,architectures:data.architectures.map(clean),runs:data.runs.map(clean),currentVersionId:data.currentVersionId})}><Download size={14}/>Export all</button></div>{[...architectures].reverse().map(v=><div className={'history-row '+(v.id===version?'viewing':'')} key={v.id}><GitBranch size={18}/><button className="history-name" onClick={()=>{setVersion(v.id);setSelected('');setPinned(null);}}><b>{v.name}</b><small>{v.id} · SHA-256 {v._hash.slice(0,12)} · saved {date(v._savedAt)}</small></button><span className="badge">{v.status}</span><span>{new Set(data.runs.filter(r=>r.architectureId===v.id).map(r=>r.runId)).size} runs</span>{v.id===displayCurrent?<span className="current"><CheckCircle2 size={13}/>Current</span>:<button className="quiet" disabled={busy} onClick={()=>save({schemaVersion:1,currentVersionId:v.id})}>Make current</button>}</div>)}</div>}
    </section>
   </>}
  </div>
 {notice&&<div className="toast" role="status"><Check size={15}/>{notice}</div>}
 {modal&&<div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget&&!busy)setModal(null);}}><section ref={dialogRef} className={'modal '+(modal==='compare'?'wide':'')} role="dialog" aria-modal="true" aria-label={modal==='new'?'Save new architecture version':modal==='compare'?'Compare versions':modal==='sync'?'Data connection':'Import experiment'} onKeyDown={e=>{if(e.key==='Escape'&&!busy)setModal(null);if(e.key==='Tab'){const els=Array.from(e.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled),a[href],select,textarea,input:not([hidden]),summary'));const first=els[0],last=els.at(-1);if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus();}}}}><div className="modal-header"><h2>{modal==='new'?'Save a new version':modal==='compare'?'Compare versions':modal==='sync'?'Your experiment data':'Import experiment'}</h2><button aria-label="Close dialog" disabled={busy} onClick={()=>setModal(null)}><X size={20}/></button></div>
 {error&&<div className="error" role="alert">{error}</div>}
 {(modal==='import'||modal==='new')&&<><p>{modal==='new'?'A copy of the selected architecture, with a new ID. Edit the configuration before saving. Existing versions and their runs stay intact.':'Import architecture versions and run snapshots as JSON. Existing IDs are immutable; new training logs need a new snapshot ID.'}</p><div className="modal-actions"><button onClick={()=>file.current?.click()}><Upload size={14}/>Choose JSON</button><button onClick={template}><Download size={14}/>Run template</button><button onClick={()=>download('architecture-baseline.json',{schemaVersion:1,architectures:[clean(a||baseline)],runs:[]})}><Download size={14}/>Architecture</button></div>{data?.writeAuthRequired&&<label>Write token <input type="password" autoComplete="off" value={writeToken} onChange={e=>setWriteToken(e.target.value)}/></label>}<textarea autoFocus spellCheck={false} aria-label="Experiment JSON" value={draft} onChange={e=>setDraft(e.target.value)} placeholder={'{ "schemaVersion": 1, "architectures": [], "runs": [] }'}/><details><summary>Upload result images</summary><p>PNG, JPEG, WebP · up to 10 MB each. Saved in project storage. Add the returned URLs to a run’s samples array.</p><button disabled={busy} onClick={()=>images.current?.click()}><ImageIcon size={14}/>Upload images</button>{uploaded.map((u,i)=><div className="uploaded" key={i}><b>{u.name}</b><code>{u.url}</code><button onClick={()=>{navigator.clipboard.writeText(u.url);setNotice('Asset URL copied');}}><Copy size={12}/></button></div>)}</details><div className="modal-bottom"><span>Validated before saving · no records overwritten</span><button className="primary" disabled={busy||!draft.trim()} onClick={()=>{try{save(JSON.parse(draft));}catch{setError('Invalid JSON. Check commas, quotation marks and braces.');}}}>{busy?'Saving…':'Validate & save'}</button></div></>}
 {modal==='sync'&&<><div className="connection-state"><span className="status-dot"/><div><b>Saved training results → Manga Lab</b><p>The dashboard checks saved data every 15 seconds while visible. This does not confirm a training job or publisher is running.</p></div></div><h3>How updates arrive</h3><ol><li>Training produces measured logs, checkpoints and aligned predictions.</li><li>A configured collector imports completed RunPod sessions; MLflow publishers can also provide snapshots.</li><li>This page reloads saved database records every 15 seconds while visible and when you return to it.</li><li>Choose “Latest saved snapshot” to follow new imports. Earlier snapshots remain available.</li></ol><p>Manual JSON imports and image uploads also go to the dashboard instance you are using. Localhost has a separate database and does not automatically receive hosted updates.</p><p className="subtle-note">Automatic collection depends on the configured source and its availability. A recent database check confirms this page refreshed; it does not confirm the source has delivered its newest run. Opening this page does not start training or connect a running job.</p><div className="modal-actions"><button onClick={template}><Download size={14}/>Run template</button><a className="button" href="/integration.md" target="_blank">Integration guide<ArrowUpRight size={14}/></a><button className="primary" onClick={()=>open('import')}>Import now</button></div></>}

 {modal==='compare'&&a&&<><p>Compare declared architecture and the most recently saved run snapshot. Different datasets or metric definitions are not directly comparable.</p><select aria-label="Comparison version" value={other} onChange={e=>setOther(e.target.value)}>{architectures.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select>{compare&&<div className="comparison">{[a,compare].map((v,i)=>{const t=totalParameters(v),r=data?.runs.filter(r=>r.architectureId===v.id).sort((x,y)=>x._savedAt.localeCompare(y._savedAt)||x.createdAt.localeCompare(y.createdAt)||x.id.localeCompare(y.id)).at(-1);return <article key={i}><span className="tiny-label">{i?'COMPARISON':'SELECTED'}</span><h3>{v.name}</h3><Field label="Version" value={v.id}/><Field label="Status" value={v.status}/><Field label="Layers" value={v.nodes.length}/><Field label="Parameters" value={`${t.count.toLocaleString()}${t.exact?'':' + unset bias / unknown'}`}/><Field label="Receptive field" value={v.receptiveField?`${v.receptiveField} × ${v.receptiveField}`:null}/><Field label="Latest snapshot" value={r?.id}/><Field label="Dataset / split" value={r?.datasetVersion?`${r.datasetVersion} / ${r.splitVersion}`:null}/><Field label="Checkpoint" value={r?.checkpoint}/><Field label="Duration" value={r?.durationSeconds!=null?`${r.durationSeconds} s`:null}/><Field label="Cost" value={r?.cost?`${r.cost.amount} ${r.cost.currency} · ${r.cost.basis}`:null}/>{r?.metrics.map((m,j)=><Field key={j} label={`${m.name} · ${m.split}`} value={`${m.value} (${m.definition})`}/>)}<div className="compare-layers">{v.nodes.map(n=><p key={n.id}><b>{n.label}</b><span>{n.shape.join(' × ')}</span></p>)}</div></article>;})}</div>}{architectures.length===1&&<p className="subtle-note">Only one architecture is saved. Save or import a second version for a meaningful comparison.</p>}</>}
 </section></div>}
 <input ref={file} hidden type="file" accept="application/json,.json" onChange={async e=>{const f=e.target.files?.[0];if(f)setDraft(await f.text());e.target.value='';}}/><input ref={images} hidden type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>{upload(e.target.files);e.target.value='';}}/>
 </main>;
}
