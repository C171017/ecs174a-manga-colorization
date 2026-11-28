'use client';
import {useEffect,useState,useRef, type ReactNode} from 'react';
import Link from 'next/link';
import {Layers3,ArrowUpRight,ChevronDown,GitBranch,Upload,Download,Plus,X,RefreshCw,Check,SlidersHorizontal,Image as ImageIcon,Activity,Copy,CheckCircle2,Ellipsis,History} from 'lucide-react';
import ModelExplorer from './ModelExplorer';
import VersionPicker from './VersionPicker';
import TrainingPanel from './TrainingPanel';
import PreviewGallery from './PreviewGallery';
import {supportsActivationReplay,type LayerEntry} from './ActivationWalkthrough';
import {Architecture,Run,Saved,totalParameters,baseline} from '@/lib/contract';
import {trainedBaselineId} from '@/lib/version-tree-layout';
import {latestSavedRun} from '@/lib/run-history';

const views = [
 {id:'training', label:'Training', Icon: Activity},
 {id:'results', label:'Results', Icon: ImageIcon},
 {id:'config', label:'Configuration', Icon: SlidersHorizontal},
] as const;
type View = typeof views[number]['id'];
type Panel = View | 'history';

type Data={architectures:Saved<Architecture>[];runs:Saved<Run>[];currentVersionId:string;lastImportAt:string|null;checkedAt:string;updateMode:string;writeAuthRequired?:boolean};
function visibleVersions(data:Data){
 const hasTrainedBaseline=data.runs.some(r=>r.architectureId===trainedBaselineId&&r.status==='completed');
 if(!hasTrainedBaseline)return data.architectures;
 // Keep the early implementation diagnostic in exports without adding an untrained branch to the experiment tree.
 const diagnosticId='cnn-3-bias-v1';
 const diagnosticIsUsed=data.currentVersionId===diagnosticId||data.runs.some(r=>r.architectureId===diagnosticId)
  ||data.architectures.some(a=>a.parentId===diagnosticId);
 const versions=diagnosticIsUsed?data.architectures:data.architectures.filter(a=>a.id!==diagnosticId);
 const proposalIsUsed=data.runs.some(r=>r.architectureId===baseline.id)||versions.some(a=>a.parentId===baseline.id);
 return proposalIsUsed?versions:versions.filter(a=>a.id!==baseline.id);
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
 const [layerEntry,setLayerEntry]=useState<(LayerEntry&{architectureId:string})|undefined>();
 const dialogRef=useRef<HTMLElement>(null);
 const menuRef=useRef<HTMLDetailsElement>(null);
 const returnFocus=useRef<HTMLElement|null>(null);
 const [data,setData]=useState<Data|null>(null),[requestedVersion,setVersion]=useState(''),[selected,setSelected]=useState('conv1'),[panel,setPanel]=useState<Panel|null>('history'),[modal,setModal]=useState<'import'|'new'|'sync'|'compare'|null>(null),[draft,setDraft]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState(''),[notice,setNotice]=useState(''),[other,setOther]=useState(''),[uploaded,setUploaded]=useState<{name:string;url:string}[]>([]);const file=useRef<HTMLInputElement>(null),images=useRef<HTMLInputElement>(null),refreshing=useRef(false),currentVersion=useRef('');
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
 const a=architectures.find(a=>a.id===version);
 const run=latestSavedRun(data?.runs,version);
 const node=a?.nodes.find(n=>n.id===selected)||a?.nodes[0];
 async function save(bundle:unknown){setBusy(true);setError('');try{const r=await fetch('/api/import',{method:'POST',headers:writeHeaders('application/json'),body:JSON.stringify(bundle)}),j=await r.json() as {error?:string};if(!r.ok)throw new Error(j.error||'Unable to save experiment');await refresh();setModal(null);setNotice('Saved to the project database');if(bundle&&typeof bundle==='object'&&'currentVersionId' in bundle&&typeof bundle.currentVersionId==='string'){setVersion(bundle.currentVersionId);}}catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}}
 function open(mode:typeof modal){if(!modal){const active=document.activeElement as HTMLElement|null;returnFocus.current=active?.closest('.lab-menu')?menuRef.current?.querySelector('summary')??null:active;}menuRef.current?.removeAttribute('open');setError('');setModal(mode);if(mode==='new'&&a){const v={...clean(a),id:'arch-'+crypto.randomUUID().slice(0,8),name:a.name+' · next',parentId:a.id,createdAt:new Date().toISOString(),status:'proposed'};setDraft(JSON.stringify({schemaVersion:1,architectures:[v],runs:[],currentVersionId:v.id},null,2));}else if(mode==='import')setDraft('');else if(mode==='compare')setOther(architectures.find(x=>x.id!==version)?.id||version);}
 function template(){download('experiment-template.json',{schemaVersion:1,architectures:[],runs:[{id:'run-001-snapshot-001',runId:'run-001',architectureId:a?.id||baseline.id,createdAt:new Date().toISOString(),status:'proposed',datasetVersion:null,splitVersion:null,seed:null,imageSize:null,cropSize:null,hyperparameters:{},hardware:null,durationSeconds:null,cost:null,checkpoint:null,source:null,history:[],metrics:[],samples:[],coreML:null}]});}
 async function upload(files:FileList|null){if(!files)return;setBusy(true);try{for(const f of Array.from(files)){const r=await fetch('/api/assets',{method:'POST',headers:writeHeaders(f.type),body:f}),j=await r.json() as {url:string;error?:string};if(!r.ok)throw new Error(j.error||'Unable to upload image');setUploaded(v=>[...v,{name:f.name,url:j.url}]);}setNotice('Images saved. Use their URLs in a run snapshot.');}catch(e){setError(String(e));}finally{setBusy(false);}}
 function openActivations(sample?:string,checkpoint?:string){
  setLayerEntry(previous=>({architectureId:version,sample:sample||'shadows-house-page-03',checkpoint:checkpoint||'',requestId:(previous?.requestId||0)+1}));
  setPanel(null);
 }
 const compare=architectures.find(x=>x.id===other);
 const toggle=(view:Panel)=>setPanel(current=>current===view?null:view);
 function selectVersion(id:string){
  if(id===version)return;
  setVersion(id);
  setSelected('');
 }
 function runHistoryAction(action:()=>void){
  menuRef.current?.removeAttribute('open');
  menuRef.current?.querySelector('summary')?.focus();
  action();
 }
 function closePanel(){
  if(panel) document.getElementById(`lab-dock-${panel}`)?.focus();
  setPanel(null);
 }
 return <main className="lab lab-workspace" onKeyDown={e=>{
  if(e.key!=='Escape'||modal||e.defaultPrevented)return;
  if(panel)closePanel();
 }}>
  <div className="lab-shell lab-content">
   {error&&!modal&&<div className="error" role="alert">{error}<button onClick={refresh}>Retry</button></div>}
   {!a||!data?<div className="loading"><Layers3 size={25}/><p>{error?'Saved experiments are unavailable.':'Loading experiments…'}</p><button className="primary" onClick={()=>open('import')}><Upload size={16}/>Import experiment</button></div>:<>
    <ModelExplorer key={a.id} architecture={a} selected={node?.id||''} onSelect={setSelected} realActivations={supportsActivationReplay(a.id)} activationEntry={layerEntry?.architectureId===a.id?layerEntry:undefined} controlsVisible={panel===null} keyboardEnabled={!modal&&panel===null}/>
    <nav className="workspace-dock workspace-glass" aria-label="Workspace panels">
      {views.map(({id,label,Icon})=><button key={id} id={`lab-dock-${id}`} aria-expanded={panel===id} aria-controls="lab-run-content" onClick={()=>toggle(id)}>
       <Icon size={16}/>{label}
      </button>)}
    </nav>
    <section className="lab-card experiment-panel workspace-experiment workspace-glass" id="lab-run-content" aria-label={views.find(v=>v.id===panel)?.label??'Experiment data'} hidden={!panel||panel==='history'}>
     <div className="workspace-experiment-content">
     {panel==='training'&&<TrainingPanel run={run} objective={a.loss}/>}
 {panel==='results'&&<div className="results-panel">{run?.notes?.startsWith('INTEGRATION TEST')&&<p className="preview-qa" role="note">Synthetic QA only · this integration test is not a trained model result. {run.notes}</p>}{!!run?.metrics.length&&<section aria-label="Evaluation metrics"><div className="metric-grid">{run.metrics.map((m,i)=><div className="metric" key={i}><span>{m.name}{!m.name.toLowerCase().split(/[^a-z]+/).includes(m.split)&&` · ${m.split}`}</span><strong>{m.value.toPrecision(5)}</strong><small>{m.definition}</small><details className="run-details"><summary>Metric details <ChevronDown size={14}/></summary><dl><div><dt>Dataset</dt><dd>{m.datasetVersion}</dd></div><div><dt>Checkpoint</dt><dd>{m.checkpoint}</dd></div></dl></details></div>)}</div></section>}<PreviewGallery run={run} onLayers={supportsActivationReplay(a.id)?openActivations:undefined}/>{run&&Number(run.hyperparameters?.preview_requested)>Number(run.hyperparameters?.preview_available)&&<p className="subtle-note" role="note">{Number(run.hyperparameters.preview_available)} of {Number(run.hyperparameters.preview_requested)} saved preview images are available. Missing images will be retried; the complete recorded loss history is included.</p>}</div>}
 {panel==='config'&&<div className="config-grid"><div><h3>Training setup</h3><Field label="Objective" value={a.loss}/><Field label="Seed" value={run?.seed}/><Field label="Image size" value={run?.imageSize}/><Field label="Crop size" value={run?.cropSize}/>{Object.entries(run?.hyperparameters||{}).map(([k,v])=><Field key={k} label={k} value={String(v)}/>)}{!Object.keys(run?.hyperparameters||{}).length&&<p className="subtle-note">Optimizer, learning rate, batch size, and epochs are not selected.</p>}</div><div><h3>Reproducibility</h3><Field label="Architecture ID" value={a.id}/><Field label="Checkpoint" value={run?.checkpoint}/><Field label="Code / source" value={run?.source||a.source}/><Field label="Core ML" value={run?.coreML||a.coreML}/><p className="subtle-note">{a.receptiveField===7?'A 7 × 7 receptive field sees only local context; long-range color consistency is a future comparison.':'Record conversion, numerical parity and device performance with the checkpoint.'}</p></div></div>}
     </div>
     <button type="button" className="workspace-experiment-close" onClick={closePanel} aria-label="Close experiment panel"><X size={16}/></button>
    </section>
    <div className="workspace-history-controls">
     <button id="lab-dock-history" className="workspace-history-toggle" type="button"
       aria-label="Version history" title="Version history" aria-expanded={panel==='history'}
       aria-controls="lab-history-content" onClick={()=>toggle('history')}>
      <History size={20}/>
     </button>
     {panel==='history'&&(
      <details className="lab-menu history-menu" ref={menuRef} onKeyDown={e=>{
       if(e.key!=='Escape'||!e.currentTarget.open)return;
       e.stopPropagation();
       e.currentTarget.open=false;
       e.currentTarget.querySelector('summary')?.focus();
      }} onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))e.currentTarget.open=false;}}>
       <summary aria-label="More history actions" title="More history actions"><Ellipsis size={19}/></summary>
       <div>
        <button type="button" onClick={()=>open('compare')} disabled={architectures.length<2}><GitBranch size={16}/>Compare versions</button>
        <button type="button" onClick={()=>open('new')}><Plus size={16}/>New version</button>
        <button type="button" onClick={()=>runHistoryAction(()=>void save({schemaVersion:1,currentVersionId:a.id}))}
          disabled={busy||version===displayCurrent}><CheckCircle2 size={16}/>Make selected current</button>
        <button type="button" onClick={()=>open('import')}><Upload size={16}/>Import experiment</button>
        <button type="button" onClick={()=>runHistoryAction(()=>download('manga-lab-backup.json',{
          schemaVersion:1,architectures:data.architectures.map(clean),runs:data.runs.map(clean),currentVersionId:data.currentVersionId,
        }))}><Download size={16}/>Export all</button>
        <button type="button" onClick={()=>runHistoryAction(()=>void refresh())}><RefreshCw size={16}/>Refresh history</button>
        <button type="button" onClick={()=>open('sync')}><Activity size={16}/>Data sync</button>
        <Link href="/settings"><SlidersHorizontal size={16}/>Settings catalog</Link>
       </div>
      </details>
     )}
    </div>
    <section className="workspace-history" id="lab-history-content" aria-label="Architecture version tree" hidden={panel!=='history'}>
     {panel==='history'&&<VersionPicker architectures={architectures} runs={data.runs} selected={version} current={displayCurrent} onSelect={selectVersion}/>}
    </section>
   </>}
  </div>
 {notice&&<div className="toast" role="status"><Check size={15}/>{notice}</div>}
 {modal&&<div className="modal-backdrop" onMouseDown={e=>{if(e.target===e.currentTarget&&!busy)setModal(null);}}><section ref={dialogRef} className={'modal '+(modal==='compare'?'wide':'')} role="dialog" aria-modal="true" aria-label={modal==='new'?'Save new architecture version':modal==='compare'?'Compare versions':modal==='sync'?'Data connection':'Import experiment'} onKeyDown={e=>{if(e.key==='Escape'&&!busy)setModal(null);if(e.key==='Tab'){const els=Array.from(e.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled),a[href],select,textarea,input:not([hidden]),summary'));const first=els[0],last=els.at(-1);if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus();}}}}><div className="modal-header"><h2>{modal==='new'?'Save a new version':modal==='compare'?'Compare versions':modal==='sync'?'Your experiment data':'Import experiment'}</h2><button aria-label="Close dialog" disabled={busy} onClick={()=>setModal(null)}><X size={20}/></button></div>
 {error&&<div className="error" role="alert">{error}</div>}
 {(modal==='import'||modal==='new')&&<><p>{modal==='new'?'A copy of the selected architecture, with a new ID. Edit the configuration before saving. Existing versions and their runs stay intact.':'Import architecture versions and run snapshots as JSON. Existing IDs are immutable; new training logs need a new snapshot ID.'}</p><div className="modal-actions"><button onClick={()=>file.current?.click()}><Upload size={14}/>Choose JSON</button><button onClick={template}><Download size={14}/>Run template</button><button onClick={()=>download('architecture-baseline.json',{schemaVersion:1,architectures:[clean(a||baseline)],runs:[]})}><Download size={14}/>Architecture</button></div>{data?.writeAuthRequired&&<label>Write token <input type="password" autoComplete="off" value={writeToken} onChange={e=>setWriteToken(e.target.value)}/></label>}<textarea autoFocus spellCheck={false} aria-label="Experiment JSON" value={draft} onChange={e=>setDraft(e.target.value)} placeholder={'{ "schemaVersion": 1, "architectures": [], "runs": [] }'}/><details><summary>Upload result images</summary><p>PNG, JPEG, WebP · up to 10 MB each. Saved in project storage. Add the returned URLs to a run’s samples array.</p><button disabled={busy} onClick={()=>images.current?.click()}><ImageIcon size={14}/>Upload images</button>{uploaded.map((u,i)=><div className="uploaded" key={i}><b>{u.name}</b><code>{u.url}</code><button onClick={()=>{navigator.clipboard.writeText(u.url);setNotice('Asset URL copied');}}><Copy size={12}/></button></div>)}</details><div className="modal-bottom"><span>Validated before saving · no records overwritten</span><button className="primary" disabled={busy||!draft.trim()} onClick={()=>{try{save(JSON.parse(draft));}catch{setError('Invalid JSON. Check commas, quotation marks and braces.');}}}>{busy?'Saving…':'Validate & save'}</button></div></>}
 {modal==='sync'&&<><div className="connection-state"><span className="status-dot"/><div><b>Saved training results → Manga Lab</b><p>The dashboard checks saved data every 15 seconds while visible. This does not confirm a training job or publisher is running.</p>{data&&<p>Last import {date(data.lastImportAt)} · Checked {date(data.checkedAt)}</p>}</div></div><h3>How updates arrive</h3><ol><li>Training produces measured logs, checkpoints and aligned predictions.</li><li>A configured collector imports completed RunPod sessions; MLflow publishers can also provide snapshots.</li><li>This page reloads saved database records every 15 seconds while visible and when you return to it.</li><li>Training, Results, and Configuration show the latest saved snapshot for the selected model.</li></ol><p>Manual JSON imports and image uploads also go to the dashboard instance you are using. Localhost has a separate database and does not automatically receive hosted updates.</p><p className="subtle-note">Automatic collection depends on the configured source and its availability. A recent database check confirms this page refreshed; it does not confirm the source has delivered its newest run. Opening this page does not start training or connect a running job.</p><div className="modal-actions"><button onClick={template}><Download size={14}/>Run template</button><a className="button" href="/integration.md" target="_blank">Integration guide<ArrowUpRight size={14}/></a><button className="primary" onClick={()=>open('import')}>Import now</button></div></>}

 {modal==='compare'&&a&&<><p>Compare declared architecture and the most recently saved run snapshot. Different datasets or metric definitions are not directly comparable.</p><select aria-label="Comparison version" value={other} onChange={e=>setOther(e.target.value)}>{architectures.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select>{compare&&<div className="comparison">{[a,compare].map((v,i)=>{const t=totalParameters(v),r=latestSavedRun(data?.runs,v.id);return <article key={i}><span className="tiny-label">{i?'COMPARISON':'SELECTED'}</span><h3>{v.name}</h3><Field label="Version" value={v.id}/><Field label="Status" value={v.status}/><Field label="Layers" value={v.nodes.length}/><Field label="Parameters" value={`${t.count.toLocaleString()}${t.exact?'':' + unset bias / unknown'}`}/><Field label="Receptive field" value={v.receptiveField?`${v.receptiveField} × ${v.receptiveField}`:null}/><Field label="Latest snapshot" value={r?.id}/><Field label="Dataset / split" value={r?.datasetVersion?`${r.datasetVersion} / ${r.splitVersion}`:null}/><Field label="Checkpoint" value={r?.checkpoint}/><Field label="Duration" value={r?.durationSeconds!=null?`${r.durationSeconds} s`:null}/><Field label="Cost" value={r?.cost?`${r.cost.amount} ${r.cost.currency} · ${r.cost.basis}`:null}/>{r?.metrics.map((m,j)=><Field key={j} label={`${m.name} · ${m.split}`} value={`${m.value} (${m.definition})`}/>)}<div className="compare-layers">{v.nodes.map(n=><p key={n.id}><b>{n.label}</b><span>{n.shape.join(' × ')}</span></p>)}</div></article>;})}</div>}{architectures.length===1&&<p className="subtle-note">Only one architecture is saved. Save or import a second version for a meaningful comparison.</p>}</>}
 </section></div>}
 <input ref={file} hidden type="file" accept="application/json,.json" onChange={async e=>{const f=e.target.files?.[0];if(f)setDraft(await f.text());e.target.value='';}}/><input ref={images} hidden type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>{upload(e.target.files);e.target.value='';}}/>
 </main>;
}
