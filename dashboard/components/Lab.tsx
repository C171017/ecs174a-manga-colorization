'use client';
import {useEffect,useState,useRef, type ReactNode} from 'react';
import {Layers3,Upload,Download,X,Check,SlidersHorizontal,Image as ImageIcon,Activity,Copy,History,Settings as SettingsIcon,CodeXml} from 'lucide-react';
import ModelExplorer from './ModelExplorer';
import VersionPicker,{versionHistoryDragThreshold} from './VersionPicker';
import TrainingPanel from './TrainingPanel';
import ResultsPanel from './ResultsPanel';
import {FinalProjectConfiguration,FinalProjectResults,FinalProjectTraining,FinalProjectTrialConfiguration} from './FinalProjectPanels';
import {supportsActivationReplay,type LayerEntry} from './ActivationWalkthrough';
import {Architecture,Run,Saved,baseline} from '@/lib/contract';
import {trainedBaselineId} from '@/lib/version-tree-layout';
import {latestSavedRun} from '@/lib/run-history';
import {finalProjectArchivedUnet,finalProjectDiscriminator,finalProjectId,finalProjectOverview,finalProjectOverviewLayout,finalProjectTrialId} from '@/lib/final-project';

const finalProjectOverviewView = {model: finalProjectOverview, layout: finalProjectOverviewLayout};
const finalProjectModels = [finalProjectDiscriminator,finalProjectArchivedUnet] as const;
const noAlternateModels = [] as const;

const views = [
 {id:'training', label:'Training', Icon: Activity},
 {id:'results', label:'Results', Icon: ImageIcon},
 {id:'config', label:'Configuration', Icon: SlidersHorizontal},
] as const;
type View = typeof views[number]['id'];
type Panel = View | 'history';

const historyRegion = '[data-version-history-region]';
const historyClickMargin = 20;

function isNearHistoryRegion(x:number,y:number){
 const viewport=document.querySelector('.version-tree-viewport')?.getBoundingClientRect();
 return Array.from(document.querySelectorAll(historyRegion)).some(region=>{
  const rect=region.getBoundingClientRect();
  const clip=region.closest('.version-tree-viewport')?viewport:undefined;
  const left=Math.max(rect.left,clip?.left??0),right=Math.min(rect.right,clip?.right??window.innerWidth);
  const top=Math.max(rect.top,clip?.top??0),bottom=Math.min(rect.bottom,clip?.bottom??window.innerHeight);
  if(left>=right||top>=bottom)return false;
  const dx=Math.max(left-x,0,x-right),dy=Math.max(top-y,0,y-bottom);
  return Math.hypot(dx,dy)<=historyClickMargin;
 });
}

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
const clean=(x:Architecture|Run)=>Object.fromEntries(Object.entries(x).filter(([k])=>!k.startsWith('_')));
function download(name:string,body:unknown){const u=URL.createObjectURL(new Blob([JSON.stringify(body,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),500);}
function Field({label,value}:{label:string;value:ReactNode}){return <div className="field"><span>{label}</span><strong>{value??'Not set'}</strong></div>;}
export default function Lab(){
 const [layerEntry,setLayerEntry]=useState<(LayerEntry&{architectureId:string})|undefined>();
 const dialogRef=useRef<HTMLElement>(null);
 const returnFocus=useRef<HTMLElement|null>(null);
 const historyPress=useRef<{id:number;x:number;y:number}|null>(null);
 const [data,setData]=useState<Data|null>(null),[requestedVersion,setVersion]=useState(''),[selected,setSelected]=useState('conv1'),[panel,setPanel]=useState<Panel|null>('history'),[importOpen,setImportOpen]=useState(false),[draft,setDraft]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState(''),[notice,setNotice]=useState(''),[uploaded,setUploaded]=useState<{name:string;url:string}[]>([]);const file=useRef<HTMLInputElement>(null),images=useRef<HTMLInputElement>(null),refreshing=useRef(false),currentVersion=useRef('');
 async function refresh(){if(refreshing.current)return;refreshing.current=true;try{const r=await fetch('/api/experiments',{cache:'no-store'}),j=await r.json() as Data & {error?:string};if(!r.ok)throw new Error(j.error||'Unable to load experiments');const versions=visibleVersions(j),nextCurrent=visibleCurrent(j,versions),previousCurrent=currentVersion.current;currentVersion.current=nextCurrent;setData(prev=>({...j,architectures:j.architectures.map((x:Saved<Architecture>)=>prev?.architectures.find(v=>v.id===x.id&&v._hash===x._hash)||x)}));setVersion(v=>!v||v===previousCurrent||!versions.some(a=>a.id===v)?nextCurrent:v);setError('');}catch(e){setError(String(e));}finally{refreshing.current=false;}}
 useEffect(()=>{let active=true;const update=()=>{if(active&&document.visibilityState==='visible')void refresh();};update();const timer=window.setInterval(update,15000);window.addEventListener('focus',update);document.addEventListener('visibilitychange',update);return()=>{active=false;window.clearInterval(timer);window.removeEventListener('focus',update);document.removeEventListener('visibilitychange',update);};},[]);
 const [writeToken,setWriteToken]=useState('');
 const writeHeaders=(contentType:string)=>({
  'Content-Type':contentType,
  ...(data?.writeAuthRequired&&writeToken ? {Authorization:'Bearer '+writeToken} : {}),
 });
 useEffect(()=>{if(!importOpen)return;dialogRef.current?.querySelector<HTMLElement>('textarea,button')?.focus();return()=>returnFocus.current?.focus();},[importOpen]);
 useEffect(()=>{if(notice){const t=setTimeout(()=>setNotice(''),5000);return()=>clearTimeout(t);}},[notice]);
 const architectures=data?visibleVersions(data):[],displayCurrent=data?visibleCurrent(data,architectures):'';
 const version=architectures.some(a=>a.id===requestedVersion)?requestedVersion:displayCurrent;
 const a=architectures.find(a=>a.id===version);
 const isFinalProject=version===finalProjectId;
 const isFinalProjectTrial=version===finalProjectTrialId;
 const run=latestSavedRun(data?.runs,version);
 const node=a?.nodes.find(n=>n.id===selected)||a?.nodes[0];
 async function save(bundle:unknown){setBusy(true);setError('');try{const r=await fetch('/api/import',{method:'POST',headers:writeHeaders('application/json'),body:JSON.stringify(bundle)}),j=await r.json() as {error?:string};if(!r.ok)throw new Error(j.error||'Unable to save experiment');await refresh();setImportOpen(false);setNotice('Saved to the project database');if(bundle&&typeof bundle==='object'&&'currentVersionId' in bundle&&typeof bundle.currentVersionId==='string'){setVersion(bundle.currentVersionId);}}catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}}
 function openImport(trigger: HTMLButtonElement){
  returnFocus.current=trigger;
  setError('');
  setDraft('');
  setImportOpen(true);
 }
 function template(){download('experiment-template.json',{schemaVersion:1,architectures:[],runs:[{id:'run-001-snapshot-001',runId:'run-001',architectureId:a?.id||baseline.id,createdAt:new Date().toISOString(),status:'proposed',datasetVersion:null,splitVersion:null,seed:null,imageSize:null,cropSize:null,hyperparameters:{},hardware:null,durationSeconds:null,cost:null,checkpoint:null,source:null,history:[],metrics:[],samples:[],coreML:null}]});}
 async function upload(files:FileList|null){if(!files)return;setBusy(true);try{for(const f of Array.from(files)){const r=await fetch('/api/assets',{method:'POST',headers:writeHeaders(f.type),body:f}),j=await r.json() as {url:string;error?:string};if(!r.ok)throw new Error(j.error||'Unable to upload image');setUploaded(v=>[...v,{name:f.name,url:j.url}]);}setNotice('Images saved. Use their URLs in a run snapshot.');}catch(e){setError(String(e));}finally{setBusy(false);}}
 function openActivations(sample?:string,checkpoint?:string){
  setLayerEntry(previous=>({architectureId:version,sample:sample||'shadows-house-page-03',checkpoint:checkpoint||'',requestId:(previous?.requestId||0)+1}));
  setPanel(null);
 }
 const toggle=(view:Panel)=>setPanel(current=>current===view?null:view);
 function selectVersion(id:string){
  if(id===version)return;
  setVersion(id);
  setSelected('');
 }
 function closePanel(){
  if(panel) document.getElementById(`lab-dock-${panel}`)?.focus();
  setPanel(null);
 }
 return <main className="lab lab-workspace" onPointerDownCapture={event=>{
  historyPress.current=panel==='history'&&a&&!importOpen&&event.isPrimary&&event.button===0
   ? {id:event.pointerId,x:event.clientX,y:event.clientY}:null;
 }} onPointerMoveCapture={event=>{
  const press=historyPress.current;
  if(press?.id===event.pointerId&&Math.hypot(event.clientX-press.x,event.clientY-press.y)>versionHistoryDragThreshold){
   historyPress.current=null;
  }
 }} onPointerCancelCapture={()=>{historyPress.current=null;}} onClick={event=>{
  const press=historyPress.current;
  historyPress.current=null;
  if(!press||panel!=='history'||importOpen||event.defaultPrevented||event.detail===0||
   Math.hypot(event.clientX-press.x,event.clientY-press.y)>versionHistoryDragThreshold)return;
  if(event.target instanceof Element&&event.target.closest(`${historyRegion},button,a[href]`))return;
  if(!isNearHistoryRegion(event.clientX,event.clientY))closePanel();
 }} onKeyDown={e=>{
  if(e.key!=='Escape'||importOpen||e.defaultPrevented)return;
  if(panel)closePanel();
 }}>
  <div className="lab-shell lab-content">
   <a className="workspace-source-link workspace-glass" href="https://github.com/C171017/ecs174a-manga-colorization"
    target="_blank" rel="noopener noreferrer" aria-label="ECS 174A final project on GitHub" title="ECS 174A final project on GitHub">
    <CodeXml size={17} aria-hidden="true"/><span>GitHub</span>
   </a>
   {error&&!importOpen&&<div className="error" role="alert" data-version-history-region="">{error}<button onClick={refresh}>Retry</button></div>}
   {!a||!data?<div className="loading"><Layers3 size={25}/><p>{error?'Saved experiments are unavailable.':'Loading experiments…'}</p><button className="primary" onClick={event=>openImport(event.currentTarget)}><Upload size={16}/>Import experiment</button></div>:<>
    <ModelExplorer key={a.id} architecture={a} overview={isFinalProject?finalProjectOverviewView:undefined} alternateModels={isFinalProject?finalProjectModels:isFinalProjectTrial?noAlternateModels:undefined} selected={isFinalProject?selected:node?.id||''} onSelect={setSelected} realActivations={supportsActivationReplay(a.id)} activationEntry={layerEntry?.architectureId===a.id?layerEntry:undefined} controlsVisible={panel===null} keyboardEnabled={!importOpen&&panel===null}/>
    <nav className="workspace-dock workspace-glass" aria-label="Workspace panels" data-version-history-region="">
      {views.map(({id,label,Icon})=><button key={id} id={`lab-dock-${id}`} aria-expanded={panel===id} aria-controls="lab-run-content" onClick={()=>toggle(id)}>
       <Icon size={16}/>{label}
      </button>)}
      <a href="/settings" className="button"><SettingsIcon size={16}/>Settings</a>
    </nav>
    <section className="lab-card experiment-panel workspace-experiment workspace-glass" id="lab-run-content" aria-label={views.find(v=>v.id===panel)?.label??'Experiment data'} hidden={!panel||panel==='history'}>
     <div className="workspace-experiment-content">
     {panel==='training'&&(isFinalProject?<FinalProjectTraining/>:<TrainingPanel run={run} objective={a.loss}/>)}
     {panel==='results'&&(isFinalProject?<FinalProjectResults/>:<ResultsPanel key={run?.id} run={run}
      onLayers={supportsActivationReplay(a.id)?openActivations:undefined}/>)}
 {panel==='config'&&(isFinalProject?<FinalProjectConfiguration/>:isFinalProjectTrial&&!run?<FinalProjectTrialConfiguration/>:<div className="config-grid"><div><h3>Training setup</h3><Field label="Objective" value={a.loss}/><Field label="Seed" value={run?.seed}/><Field label="Image size" value={run?.imageSize}/><Field label="Crop size" value={run?.cropSize}/>{Object.entries(run?.hyperparameters||{}).map(([k,v])=><Field key={k} label={k} value={String(v)}/>)}{!Object.keys(run?.hyperparameters||{}).length&&<p className="subtle-note">Optimizer, learning rate, batch size, and epochs are not selected.</p>}</div><div><h3>Reproducibility</h3><Field label="Architecture ID" value={a.id}/><Field label="Checkpoint" value={run?.checkpoint}/><Field label="Code / source" value={run?.source||a.source}/><Field label="Core ML" value={run?.coreML||a.coreML}/><p className="subtle-note">{a.receptiveField===7?'A 7 × 7 receptive field sees only local context; long-range color consistency is a future comparison.':'Record conversion, numerical parity and device performance with the checkpoint.'}</p></div></div>)}
     </div>
     <button type="button" className="workspace-experiment-close" onClick={closePanel} aria-label="Close experiment panel"><X size={16}/></button>
    </section>
    {architectures.some(model=>model.id===finalProjectId)&&<button type="button" className="workspace-final-project"
      data-version-history-region="" aria-pressed={isFinalProject&&panel===null}
      onClick={()=>{selectVersion(finalProjectId);setPanel(null);}}>
     <Layers3 size={16} aria-hidden="true"/>Final project
    </button>}
    <div className="workspace-history-controls">
     <button id="lab-dock-history" className="workspace-history-toggle" type="button" data-version-history-region=""
       aria-label="Version history" title="Version history" aria-expanded={panel==='history'}
       aria-controls="lab-history-content" onClick={()=>toggle('history')}>
      <History size={20}/>
     </button>
    </div>
    <section className="workspace-history" id="lab-history-content" aria-label="Architecture version tree" hidden={panel!=='history'}>
     {panel==='history'&&<VersionPicker architectures={architectures} runs={data.runs} selected={version} current={displayCurrent} onSelect={selectVersion}/>}
    </section>
   </>}
  </div>
 {notice&&<div className="toast" role="status"><Check size={15}/>{notice}</div>}
 {importOpen&&(
  <div className="modal-backdrop" onMouseDown={event=>{
   if(event.target===event.currentTarget&&!busy)setImportOpen(false);
  }}>
   <section ref={dialogRef} className="modal" role="dialog" aria-modal="true" aria-label="Import experiment"
     onKeyDown={event=>{
      if(event.key==='Escape'&&!busy)setImportOpen(false);
      if(event.key!=='Tab')return;
      const controls=Array.from(event.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled),a[href],textarea,input:not([hidden]),summary'));
      const first=controls[0],last=controls.at(-1);
      if(event.shiftKey&&document.activeElement===first){
       event.preventDefault();
       last?.focus();
      }else if(!event.shiftKey&&document.activeElement===last){
       event.preventDefault();
       first?.focus();
      }
     }}>
    <div className="modal-header">
     <h2>Import experiment</h2>
     <button aria-label="Close dialog" disabled={busy} onClick={()=>setImportOpen(false)}><X size={20}/></button>
    </div>
    {error&&<div className="error" role="alert">{error}</div>}
    <p>Import architecture versions and run snapshots as JSON. Existing IDs are immutable, and new training logs need a new snapshot ID.</p>
    <div className="modal-actions">
     <button onClick={()=>file.current?.click()}><Upload size={14}/>Choose JSON</button>
     <button onClick={template}><Download size={14}/>Run template</button>
     <button onClick={()=>download('architecture-baseline.json',{schemaVersion:1,architectures:[clean(a||baseline)],runs:[]})}><Download size={14}/>Architecture</button>
    </div>
    {data?.writeAuthRequired&&<label>Write token <input type="password" autoComplete="off" value={writeToken} onChange={e=>setWriteToken(e.target.value)}/></label>}
    <textarea autoFocus spellCheck={false} aria-label="Experiment JSON" value={draft} onChange={e=>setDraft(e.target.value)}
      placeholder={'{ "schemaVersion": 1, "architectures": [], "runs": [] }'}/>
    <details>
     <summary>Upload result images</summary>
     <p>PNG, JPEG, WebP · up to 10 MB each. Saved in project storage. Add the returned URLs to a run’s samples array.</p>
     <button disabled={busy} onClick={()=>images.current?.click()}><ImageIcon size={14}/>Upload images</button>
     {uploaded.map((u,i)=><div className="uploaded" key={i}><b>{u.name}</b><code>{u.url}</code>
      <button onClick={()=>{navigator.clipboard.writeText(u.url);setNotice('Asset URL copied');}}><Copy size={12}/></button>
     </div>)}
    </details>
    <div className="modal-bottom">
     <span>Validated before saving · no records overwritten</span>
     <button className="primary" disabled={busy||!draft.trim()} onClick={()=>{
      try{save(JSON.parse(draft));}catch{setError('Invalid JSON. Check commas, quotation marks and braces.');}
     }}>{busy?'Saving…':'Validate & save'}</button>
    </div>
   </section>
  </div>
 )}
 <input ref={file} hidden type="file" accept="application/json,.json" onChange={async e=>{const f=e.target.files?.[0];if(f)setDraft(await f.text());e.target.value='';}}/><input ref={images} hidden type="file" accept="image/png,image/jpeg,image/webp" multiple onChange={e=>{upload(e.target.files);e.target.value='';}}/>
 </main>;
}
